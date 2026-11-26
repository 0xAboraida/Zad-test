# 📋 خطة عمل: ربط واجهة الـ Web UI بحاوية الـ RAG السحابية واستقلالية كاجل
## Task: Cloud Containerization of Turath RAG & Web UI Ingestion Orchestration

---

### 🎯 الهدف من المهمة (Objective)
تشغيل منظومة **Turath RAG** كاملة عبر السحابة، بحيث تعمل واجهة الـ **Web UI** في المتصفح بالتواصل المباشر مع حاوية الباك إند السحابية (**RAG Engine Container**)، مع تفويض عمليات التضمين الثقيلة (Embedding & Vectorization) بالكامل لسيرفرات **Kaggle GPU** السحابية دون الحاجة لتشغيل أي سيرفر محلي على جهاز المطور.

---

### 🏗️ المخطط المعماري للمنظومة (Target Architecture)

```mermaid
graph TD
    A[Web UI Dashboard / المتصفح] -->|1. اختيار الكتاب وضغط استدخال| B[Cloud RAG Container / الباك إند السحابي]
    B -->|2. إرسال أمر البدء عبر Kaggle API| C[Kaggle Cloud GPU / سيرفرات كاجل]
    C -->|3. جلب صفحات الكتاب| D[شبكة تراث Turath API]
    C -->|4. تقطيع وتضمين BGE-M3 GPU| C
    C -->|5. رفع المتجهات مباشرة| E[Qdrant Cloud Clusters]
    B -->|6. متابعة السجلات Logs| A
    E -->|7. استعلامات المستخدمين والـ RAG Chat| B
```

---

### 📌 تفاصيل المسؤوليات (Component Roles)

1. **الواجهة الرسومية (Web UI):**
   * عرض شجرة الكتب والتصنيفات والكلاسترات.
   * إرسال أوامر الفحص والبدء ومتابعة شاشة الـ Terminal الحية.
   * الاستغناء التام عن الاعتماد على `localhost:8550`.

2. **حاوية الباك إند (RAG Engine Container):**
   * **Serving Engine:** تقديم خدمات البحث والـ RAG Streaming للمستخدمين النهائيين.
   * **Control Plane / Dispatcher:** استقبال نقرات المدير من الـ Web UI وتمرير المهمة فوراً لكاجل عبر Kaggle API ومراقبة حالة الـ Kernel.
   * ميزة الحاوية: **خفيفة جداً** لأنها لا تحمّل أي أوزان ضخمة لتقطيع الكتب ولا تستهلك موارد السيرفر.

3. **سيرفرات كاجل (Kaggle Cloud GPU):**
   * المسؤولة الحصرية عن الجهد الحسابي العالي (Heavy Lifting):
     * تشغيل سكريبت `kaggle_turath_ingest.py`.
     * تنزيل آلاف الصفحات وتقطيعها وتضمينها (Dense & Sparse BGE-M3) على كروت Nvidia GPU.
     * رفع البيانات مباشرة إلى كلاسترات Qdrant Cloud.

---

### 🛠️ خطوات التنفيذ التفصيلية (Action Items)

#### الخطوة 1: تحديث إعدادات رابط الباك إند في الـ Web UI
* **الملف:** `src/features/admin/turath-rag/turathRagApi.ts`
* **المطلوب:**
  * تعديل دالة `getTurathRagBaseUrl`:
    * إزالة الاستثناء القديم الذي كان يتجاهل نطاقات `hf.space` ويجبر المتصفح على الرجوع إلى `localhost:8550`.
    * الاعتماد على المتغير البيئي `VITE_API_BASE_URL` أو القيمة المخزنة في `localStorage` ديناميكياً.
  * إضافة إمكانية ضبط وتعديل رابط الباك إند السحابي مباشرة من شاشة إعدادات الـ Admin في الواجهة.

#### الخطوة 2: تحسين تجربة الخطوة الثانية (Inspection & Preview Resilience)
* **الملف:** `src/features/admin/turath-rag/components/BookSteppedIngestModal.tsx`
* **المطلوب:**
  * في حال عدم توفر المعاينة السريعة أو بطء شبكة تراث، يتم تفعيل زر **«تخطي للمهمة السحابية فوراً»** تلقائياً ودون إيقاف المستخدم.
  * جعل فحص العينات عملية غير معطلة (Non-blocking) لمسار الإدخال.

#### الخطوة 3: تجهيز حاوية الباك إند (Container Dockerfile & Env)
* **المسار:** `zad-rag/services/ai_rag_engine/`
* **المطلوب:**
  * التأكد من وجود حزمة `kaggle` في `requirements.txt`.
  * إعداد ملف `Dockerfile` ليعمل على المنصات السحابية (مثل Hugging Face Spaces أو Render أو Cloud Run).
  * ضبط متغيرات البيئة السرية (Secrets / Environment Variables):
    * `KAGGLE_USERNAME`
    * `KAGGLE_KEY`
    * `TURATH_QDRANT_URL` و `TURATH_QDRANT_API_KEY`
    * `TURATH_QDRANT_URL2` و `TURATH_QDRANT_API_KEY2`

#### الخطوة 4: التحقق والاختبار (End-to-End Verification)
* فتح الـ Web UI من أي جهاز أو متصفح خارجي.
* اختيار كتاب وتحديد الكلاستر والمجموعة.
* الضغط على زر بدء الاستدخال والتأكد من إطلاق الـ Kernel على كاجل بنجاح وعرض السجلات في الـ Web UI.
* تجربة استعلام بحثي والتأكد من استجابة الـ RAG Engine بالنتائج المخزنة.

---
**تاريخ إنشاء التوثيق:** 2026-10-07
