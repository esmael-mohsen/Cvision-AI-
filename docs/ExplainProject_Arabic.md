# ExplainProject_Arabic.md

## 1. فكرة المشروع

### اسم المشروع
CVisionAI

### الهدف الأساسي
المشروع ده هدفه يعمل نظام ذكي يطابق بين:

- الـ CV
- والـ Job Description

وباستخدام:

- تنظيف النصوص
- TF-IDF
- Feature Selection
- Machine Learning Models
- Ensemble Models
- Explainable AI
- API

### جملة قصيرة تقولها في المناقشة
المشروع بياخد الـ CV والـ Job Description، يحولهم لتمثيل رقمي، يحسب درجة التطابق بينهم باستخدام موديلات ذكاء اصطناعي، وبعد كده يطلع النتيجة ومعاها تفسير ليه الماتش قوي أو ضعيف.

## 2. الريكوايرمنتس واتعمل فيها إيه

## Requirement 1: Data Engineering & Feature Selection

### المطلوب

- تنظيف وتجهيز الداتا
- تحويل النصوص إلى TF-IDF
- استخدام Feature Selection
  - Heuristic
  - Genetic Algorithm
- مقارنة الأداء قبل وبعد Feature Selection

### اللي اتعمل فعلاً

الجزء ده متغطي بشكل كويس جدًا في:

- تنظيف النصوص
- تحميل الـ jobs والـ resumes
- تحويل النصوص إلى TF-IDF
- Heuristic Feature Selection
- مقارنة الأداء قبل وبعد الـ Feature Selection

لكن:

- الـ Genetic Algorithm بقى داخل رسميًا في الـ final training pipeline
- واتقارن كـ variant أساسية جنب baseline وheuristic

### الملفات المهمة

- [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py)
- [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py)
- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)
- [code/engine/preprocessing.py](/d:/CVisonAI/project/code/engine/preprocessing.py)
- [code/feature_selection_ga.py](/d:/CVisonAI/project/code/feature_selection_ga.py)
- [results/analysis/feature_selection_comparison.csv](/d:/CVisonAI/project/results/analysis/feature_selection_comparison.csv)

### الشرح

#### 1. تنظيف النصوص

تنظيف النصوص موجود في:

- [code/engine/preprocessing.py](/d:/CVisonAI/project/code/engine/preprocessing.py)
- [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py)

اللي بيحصل:

- تحويل كل النصوص إلى lowercase
- حذف العلامات والرموز
- توحيد المسافات

وده مهم علشان النص يبقى أنضف قبل ما يدخل TF-IDF أو أي موديل.

#### 2. تحميل الداتا

في [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py) المشروع بيعمل:

- تحميل الـ jobs من `data/job_descriptions/data.csv`
- تحميل الـ resumes من `results/processed_resumes/*.txt`
- استخراج skills من النص
- تحديد family لكل CV أو job

أمثلة للـ family:

- `data_analyst`
- `business_analyst`
- `project_manager`

وده مهم جدًا لأن المشروع مش بيعتمد بس على تشابه الكلمات، لكنه كمان بيستخدم skill overlap وprofile family.

#### 3. بناء الـ dataset

أهم ملف هنا هو:

- [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py)

الملف ده بيعمل:

1. TF-IDF لكل الـ jobs والـ resumes
2. cosine similarity بين كل job وكل resume
3. حساب skill overlap
4. اختيار positive pairs
5. اختيار negative pairs
6. بناء dataset فيها pairs وlabels

النقطة المهمة جدًا:

إحنا ماكانش عندنا dataset جاهزة ومتعلمة يدويًا بالكامل، فبنينا weak-labeled dataset باستخدام:

- TF-IDF similarity
- skill overlap
- profile family

### حجم الداتا الحالية

من [results/analysis/dataset_summary.json](/d:/CVisonAI/project/results/analysis/dataset_summary.json):

- Jobs: 521
- Resumes: 223
- Total pairs: 2811
- Positive pairs: 1248
- Negative pairs: 1563

#### 4. TF-IDF

في [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py) المشروع بيبني vectorizer بالإعدادات دي:

- `stop_words="english"`
- `max_features=1500`
- `ngram_range=(1, 1)`
- `min_df=2`

ودي متخزنة في [offline_ml/config.py](/d:/CVisonAI/project/offline_ml/config.py).

#### 5. Heuristic Feature Selection

في نفس ملف التدريب، المشروع بيستخدم:

- `SelectKBest`
- `chi2`

والعدد المستخدم:

- `HEURISTIC_K = 400`

يعني المشروع قارن بين:

- baseline TF-IDF
- heuristic selected features

#### 6. مقارنة الـ Feature Selection

المقارنة موجودة في:

- [results/analysis/feature_selection_comparison.csv](/d:/CVisonAI/project/results/analysis/feature_selection_comparison.csv)

وأهم ملاحظة:

- الـ heuristic feature selection ماحسّنش النتيجة النهائية
- الـ baseline كان أفضل

وده طبيعي جدًا في المشاريع، ومهم تقول في المناقشة:

إحنا جربنا feature selection فعليًا، لكن النتائج أثبتت إن baseline features كانت أقوى على الداتا الحالية.

#### 7. Genetic Algorithm

الـ GA القديمة موجودة كتجربة في:

- [code/feature_selection_ga.py](/d:/CVisonAI/project/code/feature_selection_ga.py)

لكن الدمج الرسمي الحالي بقى موجود في:

- [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py)
- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)

اللي بيحصل الآن:

- بنبدأ من TF-IDF features
- بنختار candidate pool قوية
- بنشغّل Genetic Algorithm
- بنقيّم الـ chromosomes بجودة التصنيف
- بنطلع feature mask نهائية
- وبعدين بنقارن `ga` مع `baseline` و`heuristic` في نفس الـ training pipeline

النقطة اللي تقولها بصراحة:

- الـ GA متدمجة بالكامل الآن
- لكن نتائجها على الداتا الحالية لم تتفوق على baseline

## Requirement 2: Modeling & Ensemble

### المطلوب

- Random Forest
- Gradient Boosting
- SVM
- Voting Ensemble
- Stacking Ensemble

### اللي اتعمل فعلاً

الجزء ده متحقق بشكل قوي جدًا.

### الملفات المهمة

- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)
- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)
- [results/analysis/best_model_summary.json](/d:/CVisonAI/project/results/analysis/best_model_summary.json)

### الشرح

في [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py) المشروع جهز 5 موديلات:

- Random Forest
- Gradient Boosting
- SVM
- Soft Voting Ensemble
- Stacking Ensemble

### شكل الـ pipeline

كل موديل كان بيمر بالمراحل دي:

1. TF-IDF
2. optional feature selection
3. تحويل البيانات إلى dense
4. classifier

وده مهم لأنه بيخلي المقارنة عادلة بين كل الموديلات.

### Flowchart عام للمشروع

```mermaid
flowchart TD
    A[Input Data] --> B[Collect Jobs and Resumes]
    B --> C[Clean and Preprocess Text]
    C --> D[Build Labeled CV-JD Pairs]
    D --> E[TF-IDF Vectorization]
    E --> F1[Baseline Features]
    E --> F2[Heuristic Feature Selection]
    E --> F3[Genetic Algorithm Feature Selection]

    F1 --> G[Train ML Models]
    F2 --> G
    F3 --> G

    G --> G1[Random Forest]
    G --> G2[Gradient Boosting]
    G --> G3[SVM]

    G1 --> H[Evaluate on Validation/Test]
    G2 --> H
    G3 --> H

    H --> I[Build Ensemble Models]
    I --> I1[Soft Voting]
    I --> I2[Stacking]

    I1 --> J[Select Best Model]
    I2 --> J

    J --> K[Save Model and Metrics]
    K --> L[Offline Explainability]
    L --> L1[LIME Local Explanation]
    L --> L2[SHAP Global Explanation]

    J --> M[FastAPI Inference Layer]
    M --> N[CV Upload or Text Input]
    N --> O[Lexical Score]
    N --> P[Semantic Score]
    N --> Q[Skills Match]
    N --> R[Experience Score]
    N --> S[Ensemble Score]

    O --> T[Hybrid Final Score]
    Q --> T
    R --> T
    S --> T

    T --> U[Prediction: Match / Not Match]
    U --> V[XAI Response]
    V --> W[Final Output to User]
```

### تحفظها إزاي بسرعة

- الجزء الأول: بنجمع الداتا وننضفها ونحوّلها لـ `TF-IDF`
- الجزء الثاني: بنجرّب `baseline` و`heuristic` و`GA`
- الجزء الثالث: بندرّب `RF` و`GB` و`SVM`
- الجزء الرابع: بنبني `Voting` و`Stacking` ونختار أفضل موديل
- الجزء الخامس: بنطلع `LIME` و`SHAP`
- الجزء السادس: في الـ API بنحسب `Lexical` و`Semantic` و`Skills` و`Experience` و`Ensemble`
- الجزء السابع: بنطلع `Final Score` و`MATCH / NOT MATCH` ومعاهم `XAI`

### طريقة التدريب

الخطوات:

1. تحميل الـ dataset
2. تقسيمها إلى:
   - train
   - validation
   - test
3. تدريب كل موديل
4. تقييمه على validation
5. إعادة التدريب على train + validation
6. اختبار نهائي على test
7. حفظ أفضل موديلات

وده شغل ML صحيح.

### أفضل النتائج

من [results/analysis/best_model_summary.json](/d:/CVisonAI/project/results/analysis/best_model_summary.json):

- Best single model: `random_forest`
- Best ensemble model: `soft_voting`
- Best tree model: `random_forest`

### أهم أرقام تقولها

- Best single test macro F1 = `0.9121`
- Best ensemble test macro F1 = `0.9145`

وده معناه:

- الـ ensemble كان أفضل من أفضل single model بفارق بسيط
- وده يثبت إننا نفذنا requirement الـ ensemble بشكل صحيح

## Requirement 3: Explainability

### المطلوب

- LIME لشرح حالة فردية
- SHAP لشرح عام
- توضيح ليه النتيجة Match أو Not Match
- إظهار الكلمات أو العوامل المؤثرة

### اللي اتعمل فعلاً

الجزء ده متحقق في مستويين:

1. Offline explainability باستخدام LIME وSHAP
2. Online explainability داخل API response نفسها

### الملفات المهمة

- [offline_ml/explain_models.py](/d:/CVisonAI/project/offline_ml/explain_models.py)
- [code/app.py](/d:/CVisonAI/project/code/app.py)
- [results/analysis/lime_positive.html](/d:/CVisonAI/project/results/analysis/lime_positive.html)
- [results/analysis/lime_negative.html](/d:/CVisonAI/project/results/analysis/lime_negative.html)
- [results/analysis/shap_summary.png](/d:/CVisonAI/project/results/analysis/shap_summary.png)
- [results/analysis/shap_top_features.json](/d:/CVisonAI/project/results/analysis/shap_top_features.json)

### الشرح

#### 1. LIME

في [offline_ml/explain_models.py](/d:/CVisonAI/project/offline_ml/explain_models.py) المشروع:

- يحمّل أفضل single model
- يختار positive example قوية
- يختار negative example قوية
- يطبق `LimeTextExplainer`
- يحفظ النتائج كـ HTML

يعني LIME بيشرح:

ليه المثال الفردي ده اتصنف Match أو Not Match

#### 2. SHAP

في نفس الملف، المشروع:

- يحمّل أفضل tree model
- يجهز features من test set
- يطبق `TreeExplainer`
- يطلع SHAP summary plot
- يحفظ top features

يعني SHAP بيشرح:

أهم features المؤثرة على مستوى عام في الموديل كله

#### 3. XAI داخل الـ API

في [code/app.py](/d:/CVisonAI/project/code/app.py) أضفنا explainability مباشرة في الـ response.

دلوقتي الـ response فيها:

- `xai`
- `explainability`

وكل واحدة فيها:

- `decision`
- `recommendation`
- `score_breakdown`
- `why`
- `top_matching_keywords`
- `top_missing_keywords`
- `matched_skills`
- `missing_skills`
- `strengths`
- `weaknesses`

وده مهم جدًا في المناقشة لأنك تقدر تقول:

المشروع مش بس بيطلع score، لكنه كمان بيفسر النتيجة للمستخدم بشكل مباشر.

## Requirement 4: Evaluation & Dashboard

### المطلوب

- Accuracy
- F1-score
- مقارنة قبل وبعد Feature Selection
- مقارنة single model vs ensemble
- Dashboard

### اللي اتعمل فعلاً

المتحقق:

- Accuracy
- Precision
- Recall
- Macro F1
- مقارنة single vs ensemble
- مقارنة baseline vs heuristic feature selection
- benchmark بين النظام القديم والجديد

غير المتحقق بالكامل:

- لا يوجد Streamlit dashboard في الريبو الحالية

### الملفات المهمة

- [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py)
- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)
- [offline_ml/run_manual_benchmark.py](/d:/CVisonAI/project/offline_ml/run_manual_benchmark.py)
- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)
- [results/analysis/feature_selection_comparison.csv](/d:/CVisonAI/project/results/analysis/feature_selection_comparison.csv)
- [results/analysis/benchmark_summary.json](/d:/CVisonAI/project/results/analysis/benchmark_summary.json)

### الشرح

#### 1. الميتريكس

الميتريكس بتتحسب في [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py) وهي:

- accuracy
- precision
- recall
- macro F1

ليه macro F1 مهمة؟

لأنها أعدل في تقييم الكلاسين من الاعتماد على accuracy فقط.

#### 2. مقارنة single vs ensemble

دي موجودة بوضوح في:

- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)

والمشروع فعليًا قارن كل موديل مع الباقي واختار الأفضل بناءً على validation.

#### 3. مقارنة feature selection

دي موجودة في:

- [results/analysis/feature_selection_comparison.csv](/d:/CVisonAI/project/results/analysis/feature_selection_comparison.csv)

والنتيجة كانت:

- baseline أفضل من heuristic

وده still valid لأن المطلوب كان المقارنة، وده حصل.

#### 4. Manual Benchmark

المشروع عامل benchmark إضافي في:

- [offline_ml/run_manual_benchmark.py](/d:/CVisonAI/project/offline_ml/run_manual_benchmark.py)

الملف ده بيقارن بين:

- old scoring
- new ensemble-based scoring

### نتيجة الـ benchmark

من [results/analysis/benchmark_summary.json](/d:/CVisonAI/project/results/analysis/benchmark_summary.json):

- Old macro F1 = `0.3333`
- New macro F1 = `0.5238`
- Improvement = `0.1905`

يعني:

- النظام الجديد أحسن بفرق واضح جدًا من النظام القديم

#### 5. Dashboard

هنا لازم تبقى صريح:

الـ dashboard كـ Streamlit غير موجودة في الريبو.

الموجود بدلها:

- FastAPI API
- test scripts
- JSON response فيها scores وXAI

يعني requirement الـ dashboard:

- متحقق جزئيًا
- لكن ليس كـ Streamlit dashboard كاملة

## 3. شرح الفلو الكامل للمشروع من البداية للنهاية

دي أهم نقطة تحفظها كويس.

### Step 1: جمع الداتا

الداتا جاية من:

- job descriptions في `data/job_descriptions/data.csv`
- resumes موجودة كنصوص في `results/processed_resumes/`

### Step 2: تنظيف النص

كل النصوص بتتنضف عن طريق:

- lowercase
- حذف الرموز
- توحيد المسافات

### Step 3: استخراج skills وتحديد الـ family

المشروع بيطلع skills مهمة من النص:

- Python
- SQL
- Docker
- AWS
- NLP
- Machine Learning
- Power BI
- Tableau

وبعد كده بيحدد نوع الـ profile.

### Step 4: بناء dataset للتدريب

لكل job:

- نحسب similarity مع كل resume
- نحسب skill overlap
- نحدد positive pairs
- نحدد negative pairs

وبكده نبني training dataset.

### Step 5: تقسيم الداتا

الداتا بتتقسم إلى:

- train
- validation
- test

### Step 6: تدريب الموديلات

المشروع بيدرّب:

- Random Forest
- Gradient Boosting
- SVM
- Voting
- Stacking

على:

- baseline features
- heuristic selected features

### Step 7: حفظ أفضل موديلات

المشروع بيحفظ:

- أفضل single model
- أفضل ensemble model
- أفضل tree model

### Step 8: Explainability

المشروع بيعمل:

- LIME لحالتين
- SHAP global summary
- XAI response في الـ API

### Step 9: API

المشروع يفتح API تستقبل:

- نص CV + نص job
- أو ملف CV + job text

وبعدها يرجّع:

- lexical score
- semantic score
- skills score
- experience score
- final score
- recommendation
- XAI

### Step 10: Benchmark

في الآخر المشروع قارن بين النظام القديم والجديد، وأثبت إن الجديد أحسن.

## 4. شرح أهم الملفات

## `offline_ml/config.py`

وظيفته:

- يجمع كل الإعدادات والمسارات والثوابت

أهم متغيرات فيه:

- `VECTOR_MAX_FEATURES = 1500`
- `HEURISTIC_K = 400`
- `RANDOM_STATE = 42`

## `offline_ml/common.py`

وظيفته:

- utility layer مشتركة

أهم الحاجات فيه:

- preprocessing
- skill extraction
- profile family inference
- load jobs
- load resumes
- metrics

## `offline_ml/prepare_dataset.py`

وظيفته:

- بناء weak-labeled dataset

وده من أهم ملفات المشروع كله.

## `offline_ml/train_models.py`

وظيفته:

- تدريب كل الموديلات
- مقارنة النتائج
- حفظ الأفضل

## `offline_ml/explain_models.py`

وظيفته:

- إنتاج LIME وSHAP

## `offline_ml/run_manual_benchmark.py`

وظيفته:

- مقارنة النظام القديم بالجديد

## `code/app.py`

وظيفته:

- الـ API الرئيسية للمشروع

وده الملف اللي يعتبر أقرب حاجة للنسخة النهائية القابلة للاستخدام.

## 5. الـ API بتشتغل إزاي

لما user يبعث على `/analyze`:

1. validate input
2. preprocess text
3. lexical score
4. semantic score
5. skills matching
6. experience score
7. legacy score
8. ensemble score
9. hybrid final score
10. XAI response

ولما user يبعث على `/analyze-upload`:

1. يرفع ملف CV
2. لو PDF يتقري بـ `pdfplumber`
3. لو DOCX يتقري بـ `python-docx`
4. بعدين يطبق نفس التحليل

## 6. النتائج الحالية المهمة

### حجم الداتا

- Jobs = 521
- Resumes = 223
- Pairs = 2811

### أفضل موديلات

- Best single = Random Forest
- Best ensemble = Soft Voting

### أهم أرقام

- Best single test macro F1 = `0.9121`
- Best ensemble test macro F1 = `0.9145`

### Benchmark

- Old macro F1 = `0.3333`
- New macro F1 = `0.5238`
- Improvement = `0.1905`

## 7. نقاط القوة في المشروع

دي نقاط لازم تذكرها بثقة:

- المشروع modular
- فيه pipeline واضحة
- فيه أكتر من موديل
- فيه ensemble
- فيه evaluation حقيقية
- فيه LIME وSHAP
- فيه API usable
- فيه XAI في الـ response
- فيه benchmark يثبت التحسن

## 8. نقاط النقص اللي لازم تبقى عارفها

دي تقولها بصراحة لو اتسألت:

### 1. Genetic Algorithm

متدمجة بالكامل، لكن لسه لم تتفوق على baseline في النتائج الحالية.

### 2. Dashboard

لا يوجد Streamlit dashboard حاليًا.

### 3. Dataset

الداتا weak-labeled وليست fully human-labeled.

### 4. بعض ملفات engine القديمة

فيه ملفات قديمة أو incomplete، لكن النسخة العملية النهائية متمركزة في:

- `offline_ml/`
- `code/app.py`

## 9. أفضل طريقة تحكي بها المشروع في المناقشة

قولها بالشكل ده:

1. بدأنا من مشكلة matching بين CV وjob description.
2. نظفنا النصوص وجهزناها.
3. حولنا النصوص إلى TF-IDF features.
4. لأننا ماكانش عندنا labeled dataset كاملة، بنينا weak-labeled pair dataset.
5. دربنا عدة موديلات Machine Learning.
6. دربنا كمان ensemble models.
7. قارنّا بين baseline وfeature selection.
8. اخترنا أفضل single model وأفضل ensemble model.
9. أضفنا explainability باستخدام LIME وSHAP.
10. وفي النهاية طلعنا API بترجع score + explanation.

## 10. أسئلة متوقعة وإجابات قصيرة

### ليه استخدمت TF-IDF؟

لأنه يحول النص إلى تمثيل رقمي ويبرز الكلمات المهمة.

### ليه استخدمت أكثر من موديل؟

علشان أقارن وأختار الأفضل بناءً على النتائج الفعلية.

### ليه استخدمت ensemble؟

لأن دمج الموديلات يحسن الثبات والأداء.

### ليه استخدمت macro F1؟

لأنها أعدل من accuracy فقط، خصوصًا في تصنيف ثنائي.

### ليه الداتا weak-labeled؟

لأنه لم يكن عندنا dataset جاهزة fully labeled، فبنينا labels باستخدام similarity وskills وfamily rules.

### LIME بتفيد في إيه؟

بتشرح prediction واحدة بالتفصيل.

### SHAP بتفيد في إيه؟

بتوضح أهم features المؤثرة على مستوى الموديل ككل.

### الـ API فايدتها إيه؟

إنها تحول المشروع من experiment إلى نظام قابل للاستخدام.

## 11. تقييم نهائي للـ requirement coverage

### متحقق بشكل قوي

- preprocessing
- TF-IDF
- multiple ML models
- ensemble learning
- evaluation
- explainability
- API
- response-level XAI

### متحقق جزئيًا

- dashboard

## 12. أوامر التشغيل المهمة

```bash
python offline_ml/prepare_dataset.py
python offline_ml/train_models.py
python offline_ml/run_manual_benchmark.py
python offline_ml/explain_models.py
```

تشغيل الـ API:

```bash
python -m uvicorn app:app --app-dir code --host 127.0.0.1 --port 8002
```

## 13. خلاصة قصيرة جدًا

CVisionAI هو مشروع end-to-end لمطابقة الـ CVs مع الـ jobs:

- يبدأ من النصوص الخام
- يبني dataset للتدريب
- يدرّب موديلات ML وensemble
- يقيّمها بميتركس واضحة
- يضيف explainability
- ويعرض النتيجة من خلال API مع تفسير مباشر
