# خطة العمل — ترقية RAG: استرجاع دقيق + Citations بالصفحة + توسعات

> **ملف تتبّع شخصي (Living Document).**
> آخر تحديث: 2026-12-18
> المسؤول: وكيل OpenCode
> الحالة العامة: `Phase 2 مكتمل كودياً (24 unittest ✅)` — الخطوة التالية: `Phase 3 (Evaluation Harness)` + اختبار حي على Qdrant.

---

## 0) قواعد الشغل (Non-negotiables)

هذه القواعد تُطبَّق على كل مرحلة وكل commit:

1. **لا كسر للسلوك الحالي:** الوضع الافتراضي يبقى `engine=auto` و`retrieval_mode=parent` حتى تثبت البدائل بالتقييم.
2. **كل ميزة جديدة خلف Feature Flag** (env أو `engine_runtime`) ويمكن إطفاؤها فوراً بدون deploy.
3. **Backward Compatible Contracts:** أي حقول جديدة في JSON/DB تكون **إضافية (additive)** واختيارية، والحقول القديمة تبقى كما هي.
4. **Isolation:** الميزات الجديدة في ملفات/موديولات جديدة. تعديل الملفات الكبيرة (`orchestrator.py`, `fanout_retriever.py`, `chunk_batcher.py`) يكون بأقل diff ممكن + delegation لموديول جديد.
5. **Commit صغير لكل خطوة منطقية**، مع رسالة واضحة، وعدم خلط تغييرات غير متعلقة.
6. **التحقق بعد كل مرحلة:** Unit tests + استدعاء حقيقي على `/api/v1/turath-rag/query` و`/api/v1/chat/ask` + فحص logs.
7. **عدم الرجوع عن أي تغييرات uncommitted موجودة** في `zad-rag` أو الويب أو الـ .NET؛ نتعامل معها كعمل مستخدم.
8. **تحديث هذا الملف** بعد كل مرحلة (تشيك القائمة + أي قرار جديد).

### المستودعات المعنية

| المستودع | المسار | الدور |
|---|---|---|
| RAG Engine | `E:\AI\AI-Code\ML Codes\zad-rag` | الاسترجاع، الـ ingestion، الـ citations، الـ LLM |
| Frontend | `E:\AI\AI-Code\ML Codes\UiUx-web\zad-islamic-ai-web` | عرض الـ citations، القارئ، الـ scope pills |
| .NET Backend | `E:\AI\AI-Code\ML Codes\Graduation Project Zad\Zad-AI\infrastructure\docker\Zad_Space\zad-backend` | Proxy للـ chat + تخزين الـ citations |

---

## 1) الوضع الحالي باختصار (Baseline)

```
Frontend / .NET
      │  POST /api/v1/chat/ask | ask-stream
      ▼
Orchestrator
  ├─ classify + preprocess
  ├─ engine_mode: auto | turath | mongo
  ├─ Turath path: Qdrant children → live parent (CDN) → RetrievedParent
  └─ Mongo path : Qdrant children → MongoDB parent → RetrievedParent
      ▼
LLMService → PromptBuilder + CitationsPayloads → answer + citations
```

### أهم القيود الحالية (اللي الخطة دي بتحلها)

| # | المشكلة | المكان |
|---|---|---|
| 1 | citations التراث بتطلع `page_id=None` و`part=None` لأن `citations.py` بيقرأ مفاتيح Mongo فقط | `pipeline/generation/citations.py` |
| 2 | مفيش نص مقتبس (`snippet`) لكل citation | `citations.py` + `CitationDTO` |
| 3 | `target_page` = بداية الباب، فالنافذة بتتاخد من أول الباب مش من صفحة أفضل child | `fanout_retriever.py` + `chunk_batcher.py` |
| 4 | كل child بياخد `start_page/end_page` بتاع الباب كله، مفيش صفحة خاصة بالـ child | `chunk_batcher.py` |
| 5 | البحث في Turath **dense فقط** رغم تخزين sparse | `fanout_retriever.py` |
| 6 | ingest من الأدمن بينشئ `TurathChunkBatcher` بدون embedder → متجهات أصفار | `turath_rag/api/routes.py` |
| 7 | `record_ingested_book` بيقرأ `collection_name` بينما الناتج `collection` | `routes.py` |
| 8 | .NET مش بيبعت `preferred_engine` ولا `retrieval_mode` | `AiRequestDto.cs` |
| 9 | .NET بيخزّن citations بدون `book_id/page/snippet` + dedupe يدمج صفحات نفس الكتاب | `AiCitationDto.cs`, `Citation.cs`, `QuestionService.cs` |
| 10 | روابط المصادر خارجية (`app.turath.io` / `ketabonline`) بدل القارئ الداخلي | `citations.py` + `ChatBubble.tsx` |
| 11 | Reading-assistant منفصل تماماً عن الـ RAG (HF Space) | `TurathReader.tsx` |

---

## 2) القرارات المعمارية (Design Decisions)

### 2.1 أوضاع الاسترجاع

نضيف بُعدين مستقلين:

- `engine_mode` (عبر `RAG_ENGINE_MODE` أو runtime config، الافتراضي `auto`): `auto | turath | mongo`
- `retrieval_mode` (عبر `RAG_RETRIEVAL_MODE` أو runtime config، الافتراضي `child_windows`): `parent | child_windows`
- متغيّرات البيئة (`RAG_ENGINE_MODE` / `RAG_RETRIEVAL_MODE`) لها الأولوية عند بدء التشغيل على `engine_runtime_config.json`.

مصفوفة السلوك الفعلية:

| `engine_mode` \ `retrieval_mode` | `parent` (النظام القديم) | `child_windows` (النظام الجديد) |
|---|---|---|
| `turath` | Turath legacy parent (بدون Mongo) | Turath child windows (مجموعات new-schema فقط: `c1_zad_fiqh`) + توسيع بالـ agent |
| `mongo` | Mongo + جلب الـ parent | Mongo + جلب الـ parent |
| `auto` | Mongo + جلب الـ parent (النظام القديم مباشرةً دون خلط مجموعات Turath القديمة) | Turath child windows (مجموعات new-schema فقط) مع fallback تلقائي إلى Mongo عند 0 نتائج أو خطأ |

> **عزل المجموعات:** المجموعات القديمة (`zad_hadith_collection`, `zad_nahwSarf_collection`, `zad_tarikh_collection`) تبقى حصرية للمسار القديم (`parent`) ولا تُستعلم من مسار `child_windows`.
> **توسيع السياق:** `ChildWindowExpansionAgent` هو صاحب القرار الوحيد للتوسيع (`keep`/`drop`/`prev`/`next`/`both`)، وعند تعذّر جميع المزوّدين يتم التدهور الآمن (`degraded`: الإبقاء على الـ center chunks بدون توسيع حتمي).

### 2.2 عقد الـ Citation (v2 — إضافي)

```jsonc
{
  // الحقول القديمة — تبقى كما هي
  "book_title": "المغني",
  "madhhab": "حنبلي",
  "author": "ابن قدامة",
  "author_death": "ت 620هـ",
  "total_parts": 10,
  "part": "3",
  "page_id": 245,
  "hierarchy": "كتاب الصلاة > باب الأذان",
  "source_url": "https://app.turath.io/book/1234?page=245",

  // الحقول الجديدة — اختيارية
  "book_id": 1234,
  "start_page": 245,
  "end_page": 246,
  "page_label": "3/245",        // الصفحة المطبوعة إن توفرت
  "snippet": "نص الشِلد الأصلي بالتشكيل...",
  "chunk_id": "turath_c_...",
  "parent_id": "turath_p_...",
  "engine": "turath",           // turath | mongo
  "source_type": "book"         // book | article | fatwa (للمراحل المتأخرة)
}
```

**قاعدة:** الواجهة تبني رابط القارئ الداخلي من `book_id` + `start_page` (لا نعتمد على `source_url` الداخلي). `source_url` يبقى مرجعاً خارجياً.

### 2.3 تجريد عنصر السياق (Isolation)

- لا نغيّر توقيع `RetrievedParent` ولا نكسر `prompt_builder` / `citations`.
- ننشئ `RetrievedWindow` بنفس الواجهة (نفس أسماء الخصائص):
  `parent_id`, `content`, `original_content`, `metadata`, `best_child_score`, `triggered_by`
  + خصائص إضافية: `chunk_id`, `page_start`, `page_end`, `snippet`.
- أي consumer موجود يشتغل مع الاثنين بدون تعديل (Duck Typing).

### 2.4 استراتيجية النافذة المحلية (بدون LLM إضافي)

1. Qdrant hybrid (dense + sparse) → أفضل `CHILD_WINDOW_CANDIDATES` (20–30).
2. اختيار أفضل `CHILD_WINDOW_TOP_N` (5–8) بشرط `score >= top_score * CHILD_WINDOW_SCORE_RATIO`.
3. توسيع deterministic:
   - **الأساسي:** جلب الـ children المجاورة من نفس `parent_id` بـ `child_index ∈ [i-1, i+1]` عبر Qdrant scroll (بدون vector search).
   - **Fallback:** جلب صفحة/صفحتين حول `child_start_page` من CDN (مع الكاش).
4. بناء context من "نوافذ" كل واحدة بعنوان صفحة واضح `[ص: X]`.
5. LLM call واحد فقط (نفس الـ generation الحالي) — **لا إعادة قراءة للأبواب**.

### 2.5 روابط القارئ والـ Scope

- رابط داخلي مقترح: `/library?book={book_id}&page={start_page}` (قابل للتغيير من مكان واحد في الواجهة).
- `TurathReader` يستقبل `initialBookId` / `initialPage` (أو event موحد) ويفتح على الصفحة.
- Reading Assistant Scope:
  - `page` = السلوك الحالي (HF endpoint).
  - `book` = RAG query بفلتر `book_id`.
  - `library` = RAG query عام.
  - التنفيذ عبر endpoint في .NET (proxy) لأن الـ reading-assistant الحالي منفصل عن الـ RAG.

### 2.6 Feature Flags الجديدة

| Flag | Default | الغرض |
|---|---|---|
| `TURATH_USE_SPARSE` | `true` | تفعيل sparse في بحث Turath |
| `RAG_RETRIEVAL_MODE` | `parent` | `parent` / `child_windows` |
| `CHILD_WINDOW_TOP_N` | `6` | عدد النوافذ النهائية |
| `CHILD_WINDOW_CANDIDATES` | `24` | عدد children المرشحة |
| `CHILD_WINDOW_NEIGHBORS` | `1` | عدد الجيران قبل/بعد |
| `CHILD_WINDOW_SCORE_RATIO` | `0.7` | حد نسبي للاختيار |
| `ENABLE_FATWA_MCP` | `false` | طبقة الفتاوى |
| `ENABLE_SALAFI_DAWAH_COLLECTION` | `false` | collection الدعوة |

---

## 3) المراحل بالترتيب

> كل مرحلة = مجموعة commits صغيرة + معيار قبول + Rollback.

---

### Phase 0 — إصلاحات آمنة (بدون تغيير سلوك)

**الهدف:** إصلاح الـ citations والباجز الواضحة وتجهيز الـ contracts، بدون تفعيل أي مسار جديد.

#### P0-1 — Citation mapping v1 (Turath + Mongo)
- [x] `citations.py`: helper `_pick(m, *keys)` للقراءة من `page_id` أو `start_page`.
- [x] إضافة `book_id`, `start_page`, `end_page`, `snippet`, `chunk_id`, `engine` للـ citation.
- [x] `snippet` fallback = `metadata.snippet` → `original_content[:400]` (مع التشكيل).
- [x] `prompt_builder.py`: نفس الـ fallback لـ `part` و`page`.
- [x] `models/schemas.py::CitationDict`: إضافة الحقول الاختيارية.
- [x] Unit test: parent تراثي وهمي → citation فيه صفحة + snippet.

**قبول:** استدعاء Turath query عبر `/chat/ask` يرجع `page_id` غير null و`snippet` غير فاضي.
**الحالة:** ✅ تم + 7 اختبارات unittest ناجحة (`services/ai_rag_engine/tests/test_phase0_citations.py`).

#### P0-2 — إصلاحات ingestion
- [x] `routes.py::_run_ingest_background`: تمرير `embedding_model=get_embedding_model()`.
- [x] قراءة `res["collection"]` بدل `collection_name`.
- [x] `chunk_batcher.ingest_book`: إرجاع `book_title`, `author`, `pages_count` (إضافي).
- [x] توحيد أسماء مراحل التقدم مع الواجهة (`chunking`/`uploading` أُضيفت لـ `IngestJobState` في `types.ts`، والباقي متوافق).
- [x] إضافة `import asyncio` و`import os` الناقصين في `routes.py` (كانا يسببان NameError).

**قبول:** ingest كتاب صغير من الأدمن → Query يرجع نتائج ذات معنى (المتجهات ليست أصفار).

#### P0-3 — إصلاح `target_page`
- [x] helper `extract_page_markers(text)` يستخرج أول/آخر `[ص: N]` من نص الشِلد.
- [x] `fanout_retriever`: `target_page` = صفحة أفضل child (من الـ markers) وليس `start_page` للباب.
- [x] `RetrievedParentLive` + `_retrieve_via_turath`: إضافة `matched_page` ومابّتها إلى `page_id`.

**قبول:** سؤال داخل باب > 8 صفحات → النافذة المرجعة تحتوي النص المطابق (فحص يدوي).

#### P0-4 — Sparse search في Turath
- [x] `orchestrator._retrieve_via_turath` + `routes /query`: تمرير `emb_res.sparse` كـ `sparse_query`.
- [x] `fanout_retriever._search_single_collection`: dense + sparse بالتوازي ثم RRF لكل collection (خلف `TURATH_USE_SPARSE`، مع fallback dense عند الفشل).
- [x] Logging: عدد نتائج dense/sparse.

**قبول:** استعلام بمصطلح فقهي دقيق يتحسن أو يثبت، والـ latency لا تزيد > 20%.

#### P0-5 — .NET plumbing (إضافي فقط)
- [x] `AiRequestDto`: `PreferredEngine` (`preferred_engine`) و`RetrievalMode` (`retrieval_mode`).
- [x] `AskQuestionRequest`: حقول اختيارية `PreferredEngine` / `RetrievalMode`.
- [x] `QuestionService` + `IQuestionService` + `QuestionController` + `ChatController`: تمريرهم إلى `AiRequestDto`.
- [x] بدون migration في هذه المرحلة.

**قبول:** إرسال `preferred_engine=turath` من الـ client يوصل للـ RAG (يظهر في logs).
**الحالة:** ✅ `dotnet build Zad.API.csproj` نجح (0 Errors).

#### P0-6 — تنظيف آمن
- [x] إزالة imports المكررة في `retrieval_service.py`.
- [x] إزالة `_prepare_generation_context` غير المستخدمة.
- [x] `compileall` + unittest + `dotnet build` ناجحون.

**Rollback Phase 0:** كلها إصلاحات متوافقة؛ يكفي revert للـ commit.

---

### Phase 1 — ترقية schema الـ Ingestion

**الهدف:** كل child يحمل صفحته الحقيقية + snippet + ميتاداتا موحدة.

- [x] `chunk_metadata.py`: `resolve_child_page_range` / `build_snippet` / `build_child_metadata` (ميتاداتا موحدة + legacy).
- [x] `chunk_batcher`: استخراج `child_start_page` / `child_end_page` من `[ص: N]` داخل `child_text`، مع 300 كلمة و50 كلمة تداخل.
- [x] إضافة `previous_chunk_id` و`next_chunk_id` لكل child (روابط داخل نفس الـparent)، مع إبقاء `child_index` و`parent_id`.
- [x] إضافة `snippet` (أول 400 حرف بعد التنظيف) لكل child.
- [x] إضافة `metadata.book_id`, `metadata.madhhab`, `metadata.category`, `metadata.sub_category`, `metadata.source_url`.
- [x] إبقاء الحقول القديمة كما هي (`start_page`/`end_page`/`chapter_url`... لا كسر للبيانات الموجودة).
- [x] تحديث `kaggle_turath_ingest.py` بنفس الحقول (للمسار البديل).
- [x] Backfill script: `app/scripts/backfill_turath_chunk_meta.py` (scroll + batch set payload + dry-run + `--book-id` + `--force`).
- [x] Unit tests: `test_phase0_citations.py::ChunkMetadataTests` (تعمل).
- [ ] ⏳ إعادة ingest كتاب تجريبي واحد + فحص payload في Qdrant (يتطلب Qdrant/Turath API حيّ + credentials — مؤجل للاختبار الحي).
- [ ] ⏳ تشغيل backfill على المجموعات الحالية (اختياري بعد التأكد من الاتصال).

**قبول:** payload child يحتوي `child_start_page/end_page` + `snippet`، وQuery يرجع الصفحة الصحيحة.
**Rollback:** الحقول إضافية؛ الكود القديم يتجاهلها.

---

### Phase 2 — Child-Window Retrieval (خلف Flag)

**الهدف:** استرجاع أفضل N children + نوافذ سياق محلية، بدون كسر مسار parent.

#### ملفات جديدة (Isolation)
- [x] `pipeline/retrieval/child_windows.py` — `select_best_windows` (top-N + score ratio + dedupe).
- [x] `turath_rag/retrieval/collection_search.py` — `TurathCollectionSearcher` (نفس dense+sparse+RRF+strict fallback).
- [x] `turath_rag/retrieval/neighbor_expander.py` — Qdrant scroll للجيران (`parent_id` + `child_index` range) + CDN fallback + center fallback.
- [x] `turath_rag/retrieval/child_window_retriever.py` — `TurathChildWindowRetriever` + `build_turath_window`.
- [x] `pipeline/retrieval/retrieved_window.py` — `RetrievedWindow` بنفس واجهة `RetrievedParent` + `chunk_id/page_start/page_end/snippet/neighbor_chunk_ids`.

#### تعديلات محدودة
- [x] `engine_runtime.py`: `retrieval_mode` + `get_retrieval_mode` + `set_retrieval_mode` + persistence في `engine_runtime_config.json` (افتراضي `parent` مع fallback لـ env/`settings.RAG_RETRIEVAL_MODE`).
- [x] `settings.py`: `RAG_RETRIEVAL_MODE` + إعدادات `CHILD_WINDOW_*` (`TOP_N=6`, `CANDIDATES=24`, `NEIGHBORS=1`, `SCORE_RATIO=0.7`).
- [x] `orchestrator`: `_resolve_retrieval_mode` + `_retrieve_via_turath_child_windows` + اختيار المسار في `_retrieve_via_turath` / `_run_retrieval_by_mode` (Mongo يبقى `parent` دائماً).
- [x] `schemas.ChatRequest`: `retrieval_mode` (اختياري) + `ChatResponse.retrieval_mode_used`.
- [x] `chat.py`: تمرير `retrieval_mode` لـ `/ask` و`/ask-stream`.
- [x] `admin_engine.py`: `/status` يعرض `retrieval_mode` + `POST /api/v1/admin/engine/retrieval-mode` + `retrieval_mode` في `/test` و`/compare`.
- [x] `stateless_parent_fetcher.py`: `fetch_pages_window` لـ CDN fallback بأنسب صفحات.
- [x] `fanout_retriever`: تفويض البحث إلى `TurathCollectionSearcher` (سلوك مطابق) + `child_index` في mapping.

#### الخطوات
- [x] استخراج `collection_search.py` وإعادة توصيل `TurathFanoutRetriever` به (بدون تغيير سلوك).
- [x] تنفيذ selector (top-N + score ratio + dedupe).
- [x] تنفيذ neighbor expansion (Qdrant أولاً، CDN fallback).
- [x] بناء `RetrievedWindow` + citation metadata (صفحة + snippet).
- [x] ربط المسار في `orchestrator` خلف `retrieval_mode=child_windows`.
- [x] إرجاع `retrieval_mode_used` في الـ response (مع `engine_used`).
- [x] Unit tests: `test_phase2_child_windows.py` (14 اختبار: selector/assembly/citations/retriever fake/contract).

**ملاحظات تنفيذ:**
- `retrieval_mode` يُفعّل عالمياً عبر `POST /api/v1/admin/engine/retrieval-mode` أو لكل طلب عبر `retrieval_mode` في body.
- المسار الجديد يستخدم `engine=turath_child_windows` في الميتاداتا و`engine_used="turath"` كما هو؛ عند fallback إلى Mongo يرجع `retrieval_mode_used="parent"`.
- ملاحظة للتقييم (Phase 3): `CHILD_WINDOW_SCORE_RATIO` يُطبق على `rrf_score` بعد الدمج؛ مع `k=60` و24 مرشحاً تكون النسب متقاربة جداً (أعلى/أدنى ≈ 0.73) فيبقى الفلتر الفعلي هو `top_n`. إن أردنا تقليماً حقيقياً للقطع الضعيفة نقيّم في Phase 3 استخدام درجة تشابه مطبّعة (dense cosine) أو RRF بـ k أصغر.
- الاختبار الحي (Qdrant/Turath API) لـ child_windows لم يُنفذ بعد (لا توجد credentials/بيانات Turath كاملة في البيئة الحالية) — مطلوب ضمن Phase 3.

**قبول:** على مجموعة التقييم (Phase 3): page-hit@1 لا يقل عن baseline، والدقة تتحسن، والـ latency < baseline + 30%.
**Rollback:** `retrieval_mode=parent` (default) — صفر تأثير.

---

### Phase 3 — Evaluation Harness

**الهدف:** مقارنة موضوعية قبل/بعد.

- [x] `docs/eval/rag_eval_questions.json` — 30 سؤالاً موثقاً (كتاب/صفحة) من CDN التراث (`11315` عمدة الفقه، `8463` المغني) بترقيم `raw_pages` (فهرس الصفحة + 1).
- [x] `app/scripts/eval_retrieval.py` — يشغّل الاستعلامات على الوضعين (`parent` / `child_windows`) ويحسب:
  - Page Hit@1 / @3
  - Citation page accuracy (precision@3)
  - Latency p50 / p95
  - متوسط عدد tokens الـ context
  - `--validate-only` + `--compare` (go/no-go) + تقرير JSON.
- [x] Unit tests: `test_phase3_eval_harness.py` (9 اختبارات: validation + matching + metrics + go/no-go).
- [ ] ⏳ تقرير baseline (parent) vs child_windows حي — متوقف على اتصال Qdrant Cloud (`WinError 10054`).
- [x] توثيق حالة Phase 3 في هذا الملف.

**قبول:** تقرير واضح + قرار go/no-go لتفعيل child_windows كافتراضي (بانتظار تشغيل الـ harness على بيانات Qdrant الحية).

---

### Phase 4 — Frontend: Citations + Deep Link + Scope

#### 4a — Citations UI
- [x] `features/chat/data.ts::CitationDTO`: الحقول الجديدة.
- [x] `ChatBubble.tsx::CitationCard`: عرض `snippet` كاقتباس مختصر.
- [x] زر/رابط يفتح القارئ الداخلي بدل `target="_blank"` لو `book_id` موجود.
- [x] `CitationsSection`: دعم ظهور نفس الكتاب بأكثر من صفحة (من غير دمج).

> **ملاحظة:** الحقول مضافة بشكل `additive` فقط (snake_case + camelCase aliases)، و`normalizeCitationList` تستقبل شكل الـ dictionary من RAG أو الـ array من .NET. نفس المصدر بصفحات مختلفة له مفاتيح React مستقلة (`book_id + page + chunk_id`).

#### 4b — Reader deep link
- [x] helper واحد `buildReaderPath(citation)` (مصدر الحقيقة للرابط).
- [x] دعم `/library?book=...&page=...` في `App.tsx` / `KnowledgeBase`.
- [x] `TurathReader` props `initialBookId` / `initialPage` + القفز للصفحة.

> **ملاحظة:** `src/features/knowledge/utils/readerDeepLink.ts` يحتوي `buildReaderPath` / `parseReaderPath` / `openReaderDeepLink` / `READER_DEEPLINK_EVENT`. حلّ `book_id` يتم في `KnowledgeBase` من `publishedBooks` (ثم `recentBook`) عبر `?book=&page=` أو الحدث، والـ `TurathReader` يستقبل `initialPage` ويقفز للصفحة (مع دعم تحميل الرابط مباشرة عند فتح الموقع).

#### 4c — Reading Assistant Scope
- [x] إضافة scope pills: `هذه الصفحة` (default) / `هذا الكتاب` / `المكتبة`.
- [x] `page` → السلوك الحالي.
- [x] `book` → RAG بفلتر `book_id` (عبر endpoint في .NET).
- [x] `library` → RAG عام.
- [x] بادج scope على الإجابة + citations قابلة للنقر.

> **ملاحظة:** `page` ما زال يستدعي HF `/api/v1/reading-assistant/explain`. `book`/`library` يستدعيان `POST /api/reading-assistant/ask` في .NET والذي يستدعي RAG `/api/v1/chat/ask` بـ `domain=0` و`book_id` عند scope=`book`، ويعيد `{answer, citations, scope}`. الـ `book_id` مدعوم في RAG عبر `ChatRequest.book_id` ويُحقن في كل `multi_filters` (`orchestrator._apply_forced_book_filter`)؛ `TurathCollectionSearcher` و`mongo` يظلان آمنين عند غيابه.

**قبول:** الضغط على citation يفتح القارئ على الصفحة الصحيحة، والـ scope badge يظهر صح.

**التحقق المنفّذ:**
- RAG: `python -m compileall -q services/ai_rag_engine/app` OK + `unittest discover` → 33 اختبار ناجح.
- Frontend: `npm run build` OK، و`npx tsc --noEmit` لا يوجد أخطاء في الملفات المعدّلة (توجد أخطاء سابقة في ملفات Study/Lessons غير المرتبطة).
- .NET: `dotnet build Zad.API\Zad.API.csproj` → Build succeeded.
- ⏳ Manual QA الحي (Qdrant ما زال محجوباً) لاختبار `book` scope وcitations الحقيقية.

---

### Phase 5 — .NET Persistence

- [x] `AiCitationDto` + `CitationDto`: الحقول الجديدة.
- [x] `Citation` entity + EF migration (nullable additive).
- [x] `QuestionService.PersistAnswerAsync`: dedupe key يشمل `BookId + StartPage + ChunkId` (أو Snippet).
- [x] `ApplicationMappingProfile`: تمرير الحقول.
- [x] History endpoint يرجع الحقول الجديدة.

> **ملاحظة:** الحقول الجديدة كلها nullable/additive: `BookId`, `StartPage`, `EndPage`, `Snippet`, `ChunkId`, `ParentId`, `Engine`, `SourceType`. الـ migration `AddCitationPageMetadata` (20261218023740) تستبدل الفهرس الفريد القديم `(MessageId, BookTitle, PageId)` بفهرس فريد مفلتر على `(MessageId, BookTitle, PageId, StartPage, ChunkId)`؛ الصفوف القديمة (`StartPage/ChunkId = NULL`) لا تتعارض. `ChatService.SendMessage` حُدّث أيضاً لنسخ الحقول الجديدة. `ReadingAssistantController` (`POST /api/reading-assistant/ask`, `[AllowAnonymous]`) أُضيف مع `ReadingAssistantRequest/Response` و`AiRequestDto.BookId` + `SessionId` أصبح nullable مع إغفال الحقول الفارغة عند الإرسال للـ RAG.

**قبول:** إعادة فتح محادثة قديمة تعرض snippets وصفحات صحيحة.
**Rollback:** الحقول nullable؛ لا كسر للقديم. (Down يعيد الفهرس القديم ويحذف الأعمدة الجديدة.)

**التحقق المنفّذ:** `dotnet build Zad.API\Zad.API.csproj` → Build succeeded (2026-12-18).

---

### Phase 6 — MCP للفتاوى (خلف Flag)

- [x] موديول `app/integrations/fatwa_mcp/`:
  - `client.py` (timeouts + retries + TTL cache + per-host rate limit)
  - `tools.py` (IslamQA, Ibn Baz, Ibn Uthaymeen, IslamWeb؛ JSON/HTML adapters)
  - `normalizer.py` (شكل موحد: title, url, scholar, date, snippet)
- [x] Hook في `orchestrator` بعد التصنيف/خطة البحث، خلف `ENABLE_FATWA_MCP` (default=false)، مع تخطي page/book/source-scoped requests.
- [x] إضافة النتائج كـ context `source_type="fatwa"` + citation badge مختلف، والرابط/المقتطف داخل citation.
- [x] Rate limit + cache + فشل هادئ لكل موقع + اختبارات وحدات.
- [ ] ⏳ تحقق حي من استجابات المواقع؛ موصلات البحث قابلة لتغيير عناوين البحث عبر environment variables.

**قبول:** سؤال معاصر يرجع فتوى موثقة برابطها بجانب/بدل RAG حسب الحالة.
**Rollback:** flag = false.

---

### Phase 7 — Salafi Da'wah RAG (خلف Flag)

- [x] collection مستقلة في `TurathCollectionRegistry` (`zad_salafi_dawah`) مع تسجيلها على الطلب/الاستدخال فقط.
- [x] ميتاداتا موحدة: `source_type`, `source`, `url`, `author`, `date`, `tags`.
- [x] Ingestion adapter للمقالات (`HTML → نص نظيف → chunk 300/50`) مع endpoint `POST /api/v1/turath-rag/salafi-dawah/ingest-articles`.
- [x] Scope اختياري `source_scope="salafi_dawah"` في `/ask`, `/ask-stream` وTurath retrieval، ويظل الـ collection خارج الاستعلامات العامة.
- [x] بادج "مصدر دعوي" في بطاقات citations وإظهار رابط المصدر.
- [ ] (مؤجل) transcripts للفيديو/الصوت + قسم اقتراحات المحتوى.
- [ ] ⏳ تفعيل/إنشاء collection والتحقق الحي يتطلب Qdrant متاحاً و`ENABLE_SALAFI_DAWAH=true`.

**قبول:** استعلام دعوي يرجع من الـ collection الجديدة فقط عند اختيارها.

---

## 4) خريطة الملفات

### RAG — ملفات جديدة
```
services/ai_rag_engine/app/
├─ pipeline/retrieval/child_windows.py          # selector + assembly
├─ pipeline/retrieval/retrieved_window.py       # context item موحد
├─ turath_rag/retrieval/collection_search.py    # بحث collections مشترك
├─ turath_rag/retrieval/neighbor_expander.py    # توسيع الجيران
├─ turath_rag/retrieval/child_window_retriever.py
├─ integrations/fatwa_mcp/{client,tools,normalizer}.py
├─ integrations/fatwa_mcp/service.py              # query aggregation → RetrievedParent
├─ turath_rag/ingestion/article_batcher.py        # HTML articles → 300/50 chunks
└─ scripts/{eval_retrieval,backfill_turath_chunk_meta}.py
```

### RAG — ملفات ستُعدَّل (بأقل diff)
```
config/engine_runtime.py
config/settings.py
models/schemas.py
pipeline/orchestrator.py
pipeline/generation/{citations,prompt_builder}.py
turath_rag/api/routes.py
turath_rag/ingestion/chunk_batcher.py
turath_rag/retrieval/{fanout_retriever,stateless_parent_fetcher}.py
```

### Frontend — ملفات ستُعدَّل
```
src/features/chat/data.ts
src/features/chat/components/ChatBubble.tsx
src/features/knowledge/TurathReader.tsx
src/features/knowledge/KnowledgeBase.tsx
src/App.tsx
```

### .NET — ملفات ستُعدَّل
```
Zad.Application/DTOs/{AiRequestDto,AiCitationDto,CitationDto,AskQuestionRequest}.cs
Zad.Application/Services/QuestionService.cs
Zad.Application/Mapping/ApplicationMappingProfile.cs
Zad.Domain/Entities/Citation.cs
Zad.Infrastructure/.../Migrations/*
```

---

## 5) الاختبارات

### Unit
- citation mapping (Turath/Mongo) + snippet fallback
- page marker extraction
- window selector (top-N / score ratio / dedupe)
- RRF dense+sparse

### Integration
- `POST /api/v1/turath-rag/query` (dense فقط ثم sparse)
- `POST /api/v1/chat/ask` مع `preferred_engine` و`retrieval_mode`
- `ask-stream` events (sources / token / complete)
- .NET `POST /api/chat/sessions/{id}/messages` ثم history

### Manual QA
- [ ] سؤال قصير داخل باب قصير
- [ ] سؤال داخل باب > 10 صفحات
- [ ] سؤال يخص كتاباً محدداً (book scope)
- [ ] citation لنفس الكتاب في 3 صفحات مختلفة
- [ ] فتح citation → القارئ على الصفحة الصحيحة
- [ ] تعطيل الـ flags → السلوك القديم كما هو

---

## 6) استراتيجية التنفيذ والـ Commits

- Branch لكل مرحلة: `feat/rag-phase-0-fixes`, `feat/rag-child-windows`, ...
- Commit واحد لكل بند منطقي (مثلاً: `fix(citations): map turath start_page and snippet`).
- قبل أي commit: `python -m compileall app` + الاختبارات المتاحة + فحص سريع للـ API.
- لا نلمس الملفات ذات التغييرات غير المرتبطة.

---

## 7) المخاطر وخطط الطوارئ

| الخطر | التخفيف |
|---|---|
| sparse يبطئ البحث | flag + timeout + fallback dense |
| النوافذ تزيد عدد الـ citations | top-N + ratio + دمج الجيران المتصلين |
| CDN بطيء/فشل | RAM cache + fallback لنص الشِلد المخزن |
| تغيير citations يكسر الواجهة | حقول إضافية فقط + دعم القديم |
| EF migration | nullable + additive + اختبار rollback |
| ingest دفعة كبيرة | دفعات صغيرة + مراقبة clusters + rollback_book |

---

## 8) Progress Checklist

### Phase 0
- [x] P0-1 Citation mapping
- [x] P0-2 Ingestion fixes
- [x] P0-3 target_page
- [x] P0-4 Sparse search
- [x] P0-5 .NET plumbing
- [x] P0-6 Cleanup
- [x] التحقق النهائي (compileall + 7 unit tests + `dotnet build Zad.API`) — بدون commit

### Phase 1
- [x] child page range + snippet
- [x] metadata موحدة
- [x] backfill script
- [ ] ⏳ ingest كتاب تجريبي حي (credentials/Qdrant)
- [ ] ⏳ backfill حي + التحقق النهائي (بدون commit)

### Phase 2
- [x] collection_search extraction
- [x] selector
- [x] neighbor expansion
- [x] RetrievedWindow
- [x] orchestrator wiring + flag + runtime persistence + admin endpoint
- [x] retrieval_mode_used + unit tests (24 total)
- [ ] ⏳ اختبار حي + التحقق النهائي (بدون commit)

### Phase 3
- [x] eval dataset (30 سؤالاً موثقاً)
- [x] eval script (`eval_retrieval.py` + `--validate-only` + `--compare`)
- [x] unit tests (48 إجمالي الاختبارات ناجحة بعد Phase 6/7)
- [ ] ⏳ baseline report حي (Qdrant blocked)
- [ ] ⏳ go/no-go (يعتمد على الـ baseline الحي)

### Phase 4
- [x] CitationDTO + snippet UI
- [x] deep link + reader page
- [x] scope pills + backend route
- [ ] ⏳ التحقق الحي + commit

### Phase 5
- [x] DTOs + entity + migration
- [x] persistence + history
- [ ] ⏳ التحقق الحي + commit

### Phase 6
- [x] MCP module (client/tools/normalizer/service)
- [x] orchestrator hook + flag
- [x] citations UI badge + metadata mapping
- [x] unit tests added (`test_phase6_fatwa_mcp.py`)
- [ ] ⏳ live site checks

### Phase 7
- [x] collection registry + flag-gated article ingestion adapter/endpoint
- [x] source scope routing + external metadata citations
- [x] citation badge
- [x] unit tests added (`test_phase7_salafi_dawah.py`)
- [ ] (لاحقاً) transcripts + suggestions
- [ ] ⏳ live Qdrant ingestion/retrieval checks

---

## 9) القرارات المفتوحة (مع افتراضات مؤقتة)

| السؤال | الافتراض المؤقت |
|---|---|
| رابط القارئ الداخلي | `/library?book={book_id}&page={start_page}` |
| أول كتب Turath للـ ingest | كتاب فقه صغير للاختبار ثم دفعة حسب الأولوية |
| مكان scope endpoint | .NET proxy جديد يستدعي RAG |
| تفعيل child_windows كافتراضي | بعد Phase 3 فقط |
| MCP الآن أم لاحقاً | لاحقاً بعد استقرار citations/retrieval |

> أي قرار يتغير يُحدَّث هنا قبل التنفيذ.
