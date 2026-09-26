<div dir="rtl">

# التوثيق الشامل والهندسي الكامل لمحرك «تراث» لاستخراج وتخزين واسترجاع الكتب
## (Turath Stateless Multi-Cluster RAG Engine)
### تاريخ التوثيق: سبتمبر 2026 | الإصدار: 2.0 Production

---

## فهرس المحتويات
1. [المقدمة ودوافع إنشاء المسار الجديد (Why Stateless RAG?)](#1-المقدمة-ودوافع-إنشاء-المسار-الجديد)
2. [المبادئ الهندسية والمعمارية العامة (Core Architectural Principles)](#2-المبادئ-الهندسية-والمعمارية-العامة)
3. [مخطط سير البيانات الكامل (End-to-End System Architecture)](#3-مخطط-سير-البيانات-الكامل)
4. [هندسة الاستخراج والتضمين (Ingestion & Embedding Pipeline)](#4-هندسة-الاستخراج-والتضمين)
   - سحب حزم الكتب من الـ CDN والـ API بدون استهلاك ديسك
   - خوارزمية القص الذكي الدقيق للفصول (Smart Heading-Anchor Slicer)
   - تجزئة الـ Parent-Child Chunks (400 كلمة / 50 Overlap)
   - حقن السياق الهرمي الاستدلالي (Context Injection)
   - نموذج التضمين الهجين BGE-M3 (Dense + Sparse)
   - ضمان الذرية والتراجع الآلي (Atomicity & Rollback)
5. [إدارة الكلاسترات السحابية الموزعة (Multi-Cluster Management)](#5-إدارة-الكلاسترات-السحابية-الموزعة)
   - معمارية سجل الكلاسترات (TurathClusterRegistry)
   - إضافة وحذف الحسابات ديناميكياً
   - إنشاء وحذف المجموعات (Collections) مع ضغط int8
   - سجل وتتبع تدقيق الكتب المضافة ووقت الإضافة (Audit Logs)
6. [محرك الاسترجاع اللحظي السحابي (Stateless Retrieval Engine)](#6-محرك-الاسترجاع-اللحظي-السحابي)
   - الاستعلام المتوازي وتوجيه المذاهب (Fan-out Query)
   - جلب الوالد لحظياً على الهواء (On-the-fly Parent Hydration)
   - التخزين المؤقت في ذاكرة الرام (In-Memory RAM LRU Cache)
7. [واجهة التحكم ولوحة الإدارة (Frontend Admin Hub - UI/UX)](#7-واجهة-التحكم-ولوحة-الإدارة)
   - الفصل التام والاستقلالية عن تبويب المكتبة
   - شريط التنقل والمحاذاة الصارمة RTL
   - بطاقات مراقبة الكلاسترات والسعة التقديرية
   - فهرس كتب المكتبة الشاملة والترقيم الحقيقي (Pagination)
   - نافذة الاستدخال والتضمين المخصصة لكل كتاب (BookIngestModal)
   - مختبر الاسترجاع التفاعلي (RAG Playground)
8. [خط أنابيب المعالجة السريعة عبر كاجل (Kaggle GPU 1-Click Pipeline)](#8-خط-أنابيب-المعالجة-السريعة-عبر-كاجل)
9. [دليل الواجهات البرمجية (REST API Endpoints Reference)](#9-دليل-الواجهات-البرمجية)
10. [دليل الملفات والشيفرات البرمجية المحدثة (File Catalog)](#10-دليل-الملفات-والشيفرات-البرمجية-المحدثة)

---

## 1. المقدمة ودوافع إنشاء المسار الجديد
في البداية، كان الاعتماد على تخزين كتب التراث الإسلامي وتضميناتها يمر عبر MongoDB ومساحة التخزين المحلية (Local Disk). ومع اتساع حجم أمهات الكتب (أكثر من 8,500 كتاب تضم عشرات الملايين من الصفحات)، ظهرت التحديات التالية:
1. **استنزاف مساحة الهاردسك المحلي:** تخزين ملفات الـ JSON والـ Chunks لكل كتاب يستهلك عشرات الجيجابايت بسرعة.
2. **استنزاف مساحة MongoDB المجانية:** وجود ملايين القطع كـ Documents يملأ الـ Cluster ويتطلب خططاً مدفوعة باهظة.
3. **استهلاك الرام (RAM) في السيرفر:** تحميل ومعالجة وتضمين الكتب محلياً يجهد المعالج والذاكرة.
4. **تجاوز قيود حساب Qdrant Cloud المجاني:** الحساب المجاني يمنح 1GB RAM فقط (~300,000 إلى 400,000 متجهة بحد أقصى).

**القرار المعماري الاستراتيجي:**
تم إنشاء مسار منفصل تماماً باسم **Turath Stateless Multi-Cluster RAG**؛ يهدف إلى:
- **صفر استهلاك للقرص الصلب المحلي (0% Disk Footprint):** لا يتم حفظ أي كتاب على الهاردسك.
- **صفر استهلاك لـ MongoDB (0% Mongo Usage):** استبعاد كامل لقاعدة البيانات في هذا المسار.
- **توزيع الحمل على كلاسترات وحسابات Qdrant سحابية متعددة مجانية.**
- **استغلال كروت شاشة Kaggle GPU (T4) المجانية للتضمين فائق السرعة.**

---

## 2. المبادئ الهندسية والمعمارية العامة

```
                                  +------------------------------------+
                                  |     Turath Public Cloud CDN & API  |
                                  |  (files.turath.io / api.turath.io) |
                                  +-----------------+------------------+
                                                    |
                                                    | 1-Request JSON Download
                                                    v
+-----------------------+         +-----------------+------------------+
|  User / Search Query  | ------> |  Turath Stateless RAG Controller   |
+-----------------------+         +--------+------------------+--------+
                                           |                  |
                       Dense + Sparse Vector|                  | On-the-fly Parent
                       Fan-out Query        |                  | RAM Hydration
                                            v                  v
                               +------------+----+      +-----+------------+
                               | Qdrant Cloud    |      | In-Memory RAM    |
                               | Multi-Clusters  |      | LRU Cache (25MB) |
                               | (int8 Scaled)   |      +------------------+
                               +-----------------+
```

1. **الاستدعاء اللحظي (Statelessness):** لا يتم تخزين نص الكتاب كاملاً (الـ Parent) في أي قاعدة بيانات دائمة، بل يتم سحب فصوله لحظياً في الرام فقط أثناء استعلام الباحث من CDN تراث الرسمي.
2. **عزل الحسابات وتوزيع المساحة (Multi-Account Sharding):** ربط عدة حسابات Qdrant Cloud مجانية (مثل US East و EU West وحسابات إضافية ديناميكية) وتوزيع تصنيفات العلوم والمذاهب عليها.
3. **تقنية التكميم العددي (Scalar Quantization int8):** ضغط متجهات التضمين بنسبة 75% لتخزين 4 أضعاف عدد المتجهات في نفس حجم الرام (300,000 متجهة في 1GB RAM).
4. **التخزين على القرص في السحابة (`on_disk_payload: True`):** حفظ النصوص والبيانات الوصفية في Qdrant على الديسك السحابي السريع لحماية الرام وجعل استهلاك الذاكرة مقتصراً على المتجهات فقط.
5. **البرمجة كائنية التوجه النظيفة (Pure OOP Design):** كل مكون يمثل كائناً قائماً بذاته (Single Responsibility Principle) مع الالتزام بالـ Typing والتوثيق البرمجي.

---

## 3. مخطط سير البيانات الكامل (End-to-End System Architecture)

```mermaid
flowchart TD
    A[اختيار الكتاب من الواجهة #11315] --> B{طريقة المعالجة}
    B -->|كود كاجل بنقرة واحدة| C[Kaggle T4 GPU Notebook]
    B -->|معالجة السيرفر| D[TurathChunkBatcher]
    
    C & D --> E[1. تنزيل الفهرس والنص من CDN تراث بطلب واحد]
    E --> F[2. تفكيك الشجرة الهرمية للعناوين TOC Parser]
    F --> G[3. القص الذكي الدقيق للفصل Smart Heading Slicer]
    G --> H[4. التقطيع لـ Child Chunks: 400 كلمة / 50 Overlap]
    H --> I[5. حقن ترويسة السياق الهرمي Context Injection]
    I --> J[6. توليد التضمين BGE-M3: Dense 1024 + Sparse]
    J --> K[7. رفع المتجهات إلى كولكشن الكلاستر المحدد في Qdrant]
    K --> L[8. تسجيل الكتاب وتاريخ ووقت الإضافة في سجل التدقيق]
```

---

## 4. هندسة الاستخراج والتضمين (Ingestion & Embedding Pipeline)

### أ) سحب حزم الكتب من الـ CDN بطلب واحد (`TurathCDNFetcher`)
- المسار البرمجي: [`services/ai_rag_engine/app/turath_rag/ingestion/cdn_fetcher.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/ingestion/cdn_fetcher.py)
- يقوم بسحب بيانات الفهرس والمؤلف والقرن الهجري من `https://api.turath.io/book?id={book_id}&include=indexes&ver=3`.
- يسحب صفحات الكتاب النصية بالكامل دفعة واحدة بصيغة JSON من الرابط المباشر السحابي السريع: `https://files.turath.io/books-v3/{book_id}.json`.
- لا يكتب الملف على الهاردسك إطلاقاً، بل يحتفظ به ككائن Python في الذاكرة المؤقتة حتى انتهاء التضمين.

### ب) خوارزمية القص الذكي الدقيق للفصول (`TurathHeadingAnchorSlicer`)
- المسار البرمجي: [`services/ai_rag_engine/app/turath_rag/ingestion/heading_slicer.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/ingestion/heading_slicer.py)
- **المشكلة التي حلتها:** كتب التراث لا تبدأ فصولها وأبوابها دائماً عند رأس الصفحة ولا تنتهي بنهايتها، بل قد يبدأ الفصل في السطر الرابع وينتهي في منتصف صفحة أخرى.
- **التصميم الكائني (OOP):**
  1. `ArabicTextNormalizer`: يزيل التشكيل (Tashkeel) والتطويل (Tatweel) ويوحد الهمزات (إ/أ/آ -> ا) والتاء المربوطة والألف المقصورة، وينظف الأقواس المعقوفة `[]` والدائرية `()`.
  2. `TurathHeadingAnchorSlicer`:
     - يفحص موضع عنوان الفصل (`current_title`) في صفحة البداية، ويقص الأسطر السابقة المهملة التابعة للباب القديم.
     - يفحص موضع عنوان الفصل التالي (`next_title`) في صفحة النهاية، ويقص ما بعده.
     - يدعم الفصول المنفردة في صفحة واحدة، أو الممتدة لعدة صفحات.
     - يوفر صمام أمان (Fallback) للاعتماد على كامل الصفحات في حال لم يطابق العنوان 100% منعاً لأي فقد نصي.

### ج) تجزئة الـ Parent-Child Chunks
- **حجم الـ Child Chunk:** تم اعتماده بدقة على **400 كلمة** (`CHILD_WORD_SIZE = 400`).
- **نسبة التداخل (Overlap):** تم اعتماد **50 كلمة** (`OVERLAP_SIZE = 50`) بنافذة منزلقة (Sliding Window) خطوتها 350 كلمة.
- **الوالد (Parent):** هو الفصل الفقهي كاملاً المحدد ببداية ونهاية صفحاته من الفهرس، وله معرف رمزي فقط `parent_id` ولا يُرفع كمتجه مستقل.

### د) حقن السياق الهرمي الاستدلالي (`TurathHierarchyInjector`)
- المسار البرمجي: [`services/ai_rag_engine/app/turath_rag/ingestion/hierarchy_injector.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/ingestion/hierarchy_injector.py)
- قبل تضمين أي Child Chunk، يُحقن بالمسار الكامل:
  ```
  السياق: [الكتاب: الروض المربع بشرح زاد المستقنع | التصنيف: الفقه الحنبلي | المسار: كتاب الطهارة > باب الوضوء > فصل فروض الوضوء]

  النص: فروض الوضوء ستة: غسل الوجه ومنه المضمضة والاستنشاق...
  ```
- هذا الحقن يضمن ألا يتشتت المتجه الدلالي للذكاء الاصطناعي ويوجهه بنسبة 100% نحو المسألة الفقهية المستهدفة.

### هـ) نموذج التضمين الهجين (`BAAI/bge-m3`)
- يعتمد النموذج الأقوى للغة العربية عالمياً:
  - **Dense Embedding:** متجه كثيف بحجم 1024 بعد لمطابقة المعاني الدلالية والعميقة.
  - **Sparse Lexical Weights:** أوزان معجمية لأسماء الأعلام والمصطلحات الدقيقة وأرقام المسائل.
- الرفع المجمع لـ Qdrant بحزم (Batches) حجمها 64 متجه بنقاط معرفة بـ UUID5 مستنتجة من معرّف الـ Chunk.

### و) ضمان الذرية والتراجع التلقائي (Atomic Rollback)
- في حال انقطاع الاتصال أو حدوث خطأ أثناء معالجة أي كتاب، يقوم كلاس `TurathChunkBatcher` فوراً بتنفيذ عملية **Rollback** وحذف أي قطع جزئية رُفعت لهذا الكتاب لمنع وجود كتب مبتورة أو متجهات مشوهة داخل الكلاستر.

---

## 5. إدارة الكلاسترات السحابية الموزعة (Multi-Cluster Management)

### أ) سجل الكلاسترات المركزي (`TurathClusterRegistry`)
- المسار البرمجي: [`services/ai_rag_engine/app/turath_rag/storage/cluster_registry.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/storage/cluster_registry.py)
- كلاس فردي نمطي (Singleton Pattern) يضمن عدم إنشاء اتصالات متكررة بـ Qdrant.
- يحفظ بيانات الاعتماد في ملف تكوين آمن: `turath_clusters_config.json`.
- يتم التهيئة المبدئية تلقائياً من ملف البيئة `.env`:
  - `cluster_1`: US East AWS Cloud
  - `cluster_2`: EU West AWS Cloud

### ب) إضافة وحذف الحسابات ديناميكياً
- يدعم ربط عدد غير محدود من حسابات Qdrant Cloud الإضافية من خلال الواجهة أو الـ API.
- يقوم النظام باختبار الاتصال والمصادقة (Handshake) فوراً قبل الاعتماد.
- إمكانية حذف أي كلاستر إضافي من لوحة التحكم مع تأكيد الأمان.

### ج) إنشاء وحذف المجموعات (Collections) بضغط int8
- إنشاء المجموعات ديناميكياً داخل أي كلاستر محدد.
- التفعيل التلقائي لـ:
  - `ScalarQuantizationConfig(type=ScalarType.INT8, quantile=0.99, always_ram=False)`
  - `on_disk_payload: True`
  - إنشاء فهارس سريعة (Payload Indexes) للحقول: `book_id`, `parent_id`, `chunk_id`, `metadata.domain`, `metadata.madhhab`, `metadata.author`.

### د) سجل وتتبع تدقيق الكتب المضافة ووقت الإضافة (Audit Logs)
- المسار البرمجي: `turath_ingested_books.json`.
- يسجل لكل كتاب استُدخل: (معرف الكتاب، اسمه، مؤلفه، عدد الفقرات Chunks، عدد الصفحات، وتاريخ ووقت الإضافة الدقيق بالساعة والدقيقة والثانية).

---

## 6. محرك الاسترجاع اللحظي السحابي (Stateless Retrieval Engine)

```
                            User Query: "ما حكم إزالة النجاسة بغير الماء؟"
                                                 |
                                                 v
                       +---------------------------------------------------+
                       | TurathFanoutRetriever                             |
                       | - Generates bge-m3 dense query (1024 dims)        |
                       | - Target collections: fiqh_hanbali, fiqh_aam      |
                       +-------------------------+-------------------------+
                                                 |
                       +-------------------------+-------------------------+
                       | Parallel Search in Qdrant (Cluster 1 & Cluster 2) |
                       +-------------------------+-------------------------+
                                                 |
                                                 v
                             Retrieved Top-15 Child Points (Clean Chunks)
                                                 |
                                                 v
                       +---------------------------------------------------+
                       | Grouping & Deduplication by parent_id             |
                       +-------------------------+-------------------------+
                                                 |
                                                 v
                       +---------------------------------------------------+
                       | TurathStatelessParentFetcher                      |
                       | - Check In-Memory RAM LRU Cache (2500 pages)      |
                       | - If miss: Async fetch from files.turath.io CDN   |
                       | - Apply Smart Heading Slicing for parent chapter  |
                       +-------------------------+-------------------------+
                                                 |
                                                 v
                              Returns 5 Enriched Live Parents to LLM
```

- **الملفات البرمجية:**
  - [`fanout_retriever.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/retrieval/fanout_retriever.py)
  - [`stateless_parent_fetcher.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/retrieval/stateless_parent_fetcher.py)
- **معدل استهلاك الذاكرة:** ذاكرة الرام محكومة بـ 2,500 صفحة كحد أقصى للـ LRU Cache أي ما يعادل **~25 ميجابايت فقط**، وعند امتلائها يتم طرد أقدم الصفحات تلقائياً دون أي تراكم للذاكرة.

---

## 7. واجهة التحكم ولوحة الإدارة (Frontend Admin Hub - UI/UX)

تم بناء الواجهة باستخدام **React + TypeScript + Tailwind CSS** وفق أرقى معايير التصميم الحديثة:
- **المسار في المشروع:** [`src/features/admin/turath-rag/`](file:///e:/AI/AI-Code/ML%20Codes/UiUx-web/zad-islamic-ai-web/src/features/admin/turath-rag/)
- **صفحة مستقلة بذاتها:** `TurathRagPage.tsx` مفصولة تماماً عن لوحة إدارة المكتبة العادية.
- **عنصر القائمة في الـ Navbar:** يظهر باسم **«إدارة استخراج الكتب وتخزينها»** بمحاذاة يمين كاملة `dir="rtl"` وأيقونة خادم سحابي مميزة.

### أبرز مكونات الواجهة:
1. **`ClusterMonitorCards.tsx`:**
   - بطاقات مراقبة متقدمة لكل كلاستر (US East, EU West, والكلاسترات الجديدة).
   - مؤشر السعة المتبقية ونسبة الاستهلاك بشريط تدرج لوني ذكي (أخضر/أصفر/أحمر).
   - زر **`+ إضافة حساب / كلاستر جديد`** بنافذة منبثقة تفحص الاتصال فوراً.
   - زر **`+ إنشاء مجموعة`** لكل كلاستر وزر حذف المجموعة `🗑️`.
   - زر **`📖 عرض الكتب المضافة`** لعرض سجل الكتب ووقت استدخالها.
2. **`TurathBookSelector.tsx`:**
   - إلغاء قيد الـ 150 كتاب واستبداله بنظام ترقيم صفحات حقيقي (Pagination) لكافة الـ 8,589 كتاب.
   - اختيار حجم الصفحة (25، 50، 100 كتاب) مع أزرار التنقل والقفز السريع.
   - فلاتر سريعة لأمهات الكتب الكلاسيكية (الروض المربع، المغني، المجموع، بداية المجتهد، إلخ).
   - زر مخصص أمام كل كتاب: **`+ إضافة إلى كلاستر`**.
3. **`BookIngestModal.tsx`:**
   - نافذة منبثقة متكاملة تفتح عند الضغط على إضافة أي كتاب:
     - بطاقة فحص المساحة: حجم الكتاب التقديري (~1,000 فقرة) مقابل المساحة المتبقية في الكلاستر.
     - اختيار الكلاستر المستهدف.
     - اختيار المجموعة أو **إنشاء مجموعة جديدة فوراً**.
     - تبويب لتوليد كود كاجل بنقرة واحدة، وتبويب للاستدخال المباشر عبر السيرفر.
4. **`RagPlaygroundModal.tsx`:**
   - مختبر اختبار استرجاع المتجهات؛ يسمح بكتابة أي سؤال واختيار المذهب وعرض النتائج وزمن الاستجابة (Latency بالملي ثانية).

---

## 8. خط أنابيب المعالجة السريعة عبر كاجل (Kaggle GPU 1-Click Pipeline)

- **الملف المرجعي:** [`kaggle_turath_ingest.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/scripts/kaggle_turath_ingest.py)
- **كيف يعمل؟**
  - يقوم خادم الـ API عبر مسار `/api/v1/turath-rag/generate-kaggle-script` بقراءة الكود المرجعي وحقن رابط الكلاستر، ومفتاح الـ API، ومعرفات الكتب المحددة، واسم المجموعة.
  - الكود المتولد مستقل تماماً (Self-Contained) يحتوي على:
    - التثبيت التلقائي لمكتبات الذكاء الاصطناعي (`qdrant-client`, `FlagEmbedding`, `httpx`).
    - كلاس التقطيع الذكي للفصول `TurathHeadingAnchorSlicer`.
    - معالج الـ Parent-Child Chunks بحجم 400 كلمة وتداخل 50 كلمة.
    - تحميل موديل `BAAI/bge-m3` وتضمين المتجهات على كرت الشاشة (GPU FP16) بسرعة فائقة.
    - الرفع السحابي لـ Qdrant.

---

## 9. دليل الواجهات البرمجية (REST API Endpoints Reference)

| المسار (Method & Path) | الوصف | المعاملات (Payload / Query) |
| :--- | :--- | :--- |
| `GET /api/v1/turath-rag/cluster-status` | فحص حالة وسعة ومجموعات جميع الكلاسترات | لا يوجد |
| `POST /api/v1/turath-rag/clusters/add` | إضافة حساب / كلاستر سحابي جديد | `{ "name": str, "url": str, "api_key": str }` |
| `DELETE /api/v1/turath-rag/clusters/{id}` | حذف كلاستر من لوحة التحكم | `cluster_id` في المسار |
| `POST /api/v1/turath-rag/clusters/{id}/collections/create` | إنشاء مجموعة جديدة بضغط int8 | `{ "collection_name": str }` |
| `DELETE /api/v1/turath-rag/clusters/{id}/collections/{name}` | مسح مجموعة ومتجهاتها بالكامل | `cluster_id` و `name` في المسار |
| `GET /api/v1/turath-rag/clusters/{id}/collections/{name}/books` | استعراض الكتب المضافة ووقت الإضافة | `cluster_id` و `name` في المسار |
| `POST /api/v1/turath-rag/generate-kaggle-script` | توليد كود كاجل GPU المخصص بنقرة واحدة | `{ "book_ids": [int], "target_collection": str, "target_cluster": str }` |
| `POST /api/v1/turath-rag/ingest` | بدء استدخال كتاب في الخلفية عبر السيرفر | `{ "book_id": int, "target_collection": str, "target_cluster": str }` |
| `GET /api/v1/turath-rag/ingest-status/{book_id}` | متابعة شريط تقدم استدخال الكتاب مباشرة | `book_id` في المسار |
| `POST /api/v1/turath-rag/query` | اختبار الاسترجاع متعدد الكلاسترات والمذاهب | `{ "query": str, "domain": str, "madhhab": str, "top_k": int }` |

---

## 10. دليل الملفات والشيفرات البرمجية المحدثة (File Catalog)

### أ) الباك إند والخادم (`services/ai_rag_engine/app/turath_rag/`):
- [`storage/cluster_registry.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/storage/cluster_registry.py): إدارة حسابات وكلاسترات Qdrant، إنشاء وحذف المجموعات، وتسجيل تدقيق الكتب.
- [`ingestion/heading_slicer.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/ingestion/heading_slicer.py): كلاس القص الذكي للفصول وتطبيع النص العربي.
- [`ingestion/chunk_batcher.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/ingestion/chunk_batcher.py): معالج الاستدخال الذري المجمع وتقطيع الـ Child (400 كلمة / 50 Overlap).
- [`ingestion/cdn_fetcher.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/ingestion/cdn_fetcher.py): سحب الكتب من CDN تراث بطلب واحد في الرام.
- [`ingestion/toc_parser.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/ingestion/toc_parser.py): تفكيك العناوين الهرمية لأبواب وفصول الكتب.
- [`retrieval/fanout_retriever.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/retrieval/fanout_retriever.py): محرك الاستعلام المتوازي وتجميع الأبناء بالوالد.
- [`retrieval/stateless_parent_fetcher.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/retrieval/stateless_parent_fetcher.py): سحب نص الوالد المباشر على الهواء بذاكرة الرام المؤقتة (LRU Cache).
- [`scripts/kaggle_turath_ingest.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/scripts/kaggle_turath_ingest.py): كود كاجل الشامل للتضمين على GPU.
- [`ingestion/turath_inspector.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/ingestion/turath_inspector.py): خدمة فحص بنية الكتاب وتوليد معاينة الـ Chunks مع النص الأصلي للباب كاملاً ومواقع التمييز البصري.
- [`ingestion/kaggle_runner.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/ingestion/kaggle_runner.py): خدمة إدارة وتوجيه مهام المعالجة السحابية على Kaggle T4 GPU وفحص الحالة الحية.
- [`api/routes.py`](file:///e:/AI/AI-Code/ML%20Codes/zad-rag/services/ai_rag_engine/app/turath_rag/api/routes.py): مسارات FastAPI المستقلة لعزل الـ Turath RAG بما فيها مسارات الفحص والتقطيع وكاجل.

### ب) الواجهة الأمامية (`src/features/admin/turath-rag/`):
- [`TurathRagPage.tsx`](file:///e:/AI/AI-Code/ML%20Codes/UiUx-web/zad-islamic-ai-web/src/features/admin/turath-rag/TurathRagPage.tsx): الصفحة الرئيسية المستقلة للإدارة.
- [`TurathRagHub.tsx`](file:///e:/AI/AI-Code/ML%20Codes/UiUx-web/zad-islamic-ai-web/src/features/admin/turath-rag/TurathRagHub.tsx): مركز التحكم والربط بين الحسابات والكتب.
- [`turathRagApi.ts`](file:///e:/AI/AI-Code/ML%20Codes/UiUx-web/zad-islamic-ai-web/src/features/admin/turath-rag/turathRagApi.ts): طبقة استدعاء الـ API الكاملة.
- [`components/ClusterMonitorCards.tsx`](file:///e:/AI/AI-Code/ML%20Codes/UiUx-web/zad-islamic-ai-web/src/features/admin/turath-rag/components/ClusterMonitorCards.tsx): بطاقات مراقبة الكلاسترات والسعة.
- [`components/TurathBookSelector.tsx`](file:///e:/AI/AI-Code/ML%20Codes/UiUx-web/zad-islamic-ai-web/src/features/admin/turath-rag/components/TurathBookSelector.tsx): فهرس الـ 8,589 كتاب مع نظام ترقيم الصفحات وزر الإضافة.
- [`components/BookIngestModal.tsx`](file:///e:/AI/AI-Code/ML%20Codes/UiUx-web/zad-islamic-ai-web/src/features/admin/turath-rag/components/BookIngestModal.tsx): نافذة تحديد الكلاستر والمجموعة والمساحة وتوليد كود كاجل لكل كتاب.
- [`components/CollectionBooksModal.tsx`](file:///e:/AI/AI-Code/ML%20Codes/UiUx-web/zad-islamic-ai-web/src/features/admin/turath-rag/components/CollectionBooksModal.tsx): جدول استعراض الكتب المضافة ووقت الإضافة.
- [`components/AddClusterModal.tsx`](file:///e:/AI/AI-Code/ML%20Codes/UiUx-web/zad-islamic-ai-web/src/features/admin/turath-rag/components/AddClusterModal.tsx): نافذة إضافة حساب كلاستر سحابي جديد.
- [`components/CreateCollectionModal.tsx`](file:///e:/AI/AI-Code/ML%20Codes/UiUx-web/zad-islamic-ai-web/src/features/admin/turath-rag/components/CreateCollectionModal.tsx): نافذة إنشاء مجموعة جديدة بداخل الكلاستر.
- [`components/RagPlaygroundModal.tsx`](file:///e:/AI/AI-Code/ML%20Codes/UiUx-web/zad-islamic-ai-web/src/features/admin/turath-rag/components/RagPlaygroundModal.tsx): مختبر فحص جودة الاسترجاع.

---

</div>
