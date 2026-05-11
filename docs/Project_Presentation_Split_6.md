# Project Presentation Split for 6 Members

## الهدف من التقسيم

الملف ده معمول علشان نقسم مشروع `CVisionAI` على 6 أشخاص في المناقشة، بشكل:

- مرتب
- مبني على متطلبات المشروع
- كل واحد يبقى ماسك جزء واضح
- وكل جزء يكون مرتبط بملفات معينة في الكود

الترتيب المقترح هنا مناسب جدًا لو هتشرحوا المشروع من البداية للنهاية.

---

## التقسيم المقترح على 6 أشخاص

### Member 1: Project Overview + System Architecture + Inference Flow

### الجزء اللي يشرحه

- فكرة المشروع بشكل سريع
- المشكلة والهدف
- الـ system architecture
- الفلو العام وقت الـ inference من أول الـ input لحد الـ output

### الكلام اللي يقوله

`CVisionAI` هو نظام ذكاء اصطناعي بيعمل matching بين الـ CV والـ Job Description.

الفكرة إن بدل الفحص اليدوي فقط، النظام بيستقبل:

- CV
- Job Description

وبعدها بيمر على architecture واضحة:

1. preprocessing للنصوص
2. تشغيل الـ trained ensemble model
3. حساب scores مساعدة زي:
   - lexical
   - semantic
   - skills
   - experience
4. دمج النتائج في `final score`
5. إرجاع `MATCH / NOT MATCH` مع `XAI`

يعني الجزء بتاعي مش بس فكرة المشروع، لكن كمان إزاي النظام شغال technically وقت الاستخدام الحقيقي.

### الملفات اللي يذاكرها

- [ExplainProject.md](/d:/CVisonAI/project/ExplainProject.md)
- [ExplainProject_Arabic.md](/d:/CVisonAI/project/ExplainProject_Arabic.md)
- [code/app.py](/d:/CVisonAI/project/code/app.py)
- [results/analysis/best_model_summary.json](/d:/CVisonAI/project/results/analysis/best_model_summary.json)

### أهم جملة يقولها

المشروع بيشتغل كـ end-to-end inference pipeline: بياخد الـ CV والـ job description، يحللهم، يطلع scores مختلفة، وبعدها يدمجها مع ensemble prediction علشان يرجع قرار نهائي مفسر.

---

### Member 2: Data Engineering + Preprocessing + Dataset Building

### الجزء اللي يشرحه

Requirement 1 - الجزء الأول:

- تنظيف وتجهيز الداتا
- تحميل الـ jobs والـ resumes
- بناء الـ dataset
- تكوين pairs وlabels

### الكلام اللي يقوله

في البداية كان لازم نجهز الداتا قبل التدريب.

اللي اتعمل:

- تنظيف النصوص
- توحيد الـ format
- تحميل الـ job descriptions
- تحميل الـ processed resumes
- استخراج skills
- تحديد profile family

بعد كده بنينا dataset من أزواج:

- `Job Description`
- `Resume`

وكل pair بقت لها label:

- `1 = Match`
- `0 = Not Match`

الـ labels هنا weak labels، واتعملت باستخدام:

- TF-IDF similarity
- skill overlap
- profile family

### الملفات اللي يذاكرها

- [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py)
- [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py)
- [code/engine/preprocessing.py](/d:/CVisonAI/project/code/engine/preprocessing.py)
- [results/analysis/dataset_summary.json](/d:/CVisonAI/project/results/analysis/dataset_summary.json)

### أهم أرقام يقولها

- Jobs: `521`
- Resumes: `223`
- Total Pairs: `2811`
- Positive Pairs: `1248`
- Negative Pairs: `1563`

### أهم جملة يقولها

لأن ماكانش عندنا labeled dataset جاهزة، بنينا dataset تدريب باستخدام weak labeling مبني على similarity وskill overlap.

---

### Member 3: TF-IDF + Feature Selection

### الجزء اللي يشرحه

Requirement 1 - الجزء الثاني:

- تحويل النصوص إلى `TF-IDF`
- Heuristic Feature Selection
- Genetic Algorithm Feature Selection
- مقارنة الأداء

### الكلام اللي يقوله

بعد تجهيز الداتا، حولنا النصوص إلى features رقمية باستخدام `TF-IDF`.

ده مهم لأن الموديلات ما بتفهمش النص الخام بشكل مباشر، فلازم النص يتحول إلى vector عددي.

بعد كده جرّبنا 3 configurations:

- `baseline`
- `heuristic`
- `ga`

الـ heuristic بيعتمد على اختيار أهم features إحصائيًا.

الـ Genetic Algorithm بيعتمد على optimization لاختيار subset من الـ features بطريقة iterative.

وفي النهاية قارنا الأداء بين الثلاثة.

### الملفات اللي يذاكرها

- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)
- [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py)
- [offline_ml/config.py](/d:/CVisonAI/project/offline_ml/config.py)
- [code/feature_selection_ga.py](/d:/CVisonAI/project/code/feature_selection_ga.py)
- [results/analysis/feature_selection_comparison.csv](/d:/CVisonAI/project/results/analysis/feature_selection_comparison.csv)

### أهم نقطة يقولها

الـ Genetic Algorithm تم دمجه رسميًا داخل الـ final training pipeline، وبقى variant أساسي بيتقارن مع baseline وheuristic.

### ملاحظة مهمة للمناقشة

ممكن تقولوا بصراحة:

الـ GA اتنفذت واتقارنت رسميًا، لكن على الداتا الحالية ما تفوقتْش على baseline.

وده عادي جدًا أكاديميًا، لأن المهم هنا إننا نفذنا المقارنة بشكل صحيح.

---

### Member 4: Machine Learning Models

### الجزء اللي يشرحه

Requirement 2 - الجزء الأول:

- الموديلات الفردية
- طريقة التدريب
- split: train / validation / test
- التقييم بالمقاييس

### الكلام اللي يقوله

بعد تجهيز الـ features، بدأنا مرحلة التدريب.

الموديلات اللي استخدمناها:

- Random Forest
- Gradient Boosting
- SVM

طريقة التدريب كانت:

1. تقسيم الداتا إلى `train / validation / test`
2. تدريب كل موديل
3. تقييمه على validation
4. اختيار الأفضل
5. إعادة التدريب على `train + validation`
6. اختبار نهائي على `test`

وده pattern صحيح في Machine Learning لأنه بيفصل بين اختيار الموديل والتقييم النهائي.

### الملفات اللي يذاكرها 
- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)
- [offline_ml/config.py](/d:/CVisonAI/project/offline_ml/config.py)
- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)
- [results/analysis/best_model_summary.json](/d:/CVisonAI/project/results/analysis/best_model_summary.json)

### أهم أرقام يقولها

- Best Single Model: `random_forest`
- Best Single Test Macro F1: `0.9121`

### أهم جملة يقولها

احنا ما اعتمدناش على موديل واحد من البداية، لكن دربنا أكثر من classifier وقارناهم بشكل منظم علشان نختار الأفضل.

---

### Member 5: Ensemble Learning + Evaluation Results

### الجزء اللي يشرحه

Requirement 2 - الجزء الثاني + Requirement 4 - جزء التقييم:

- Voting
- Stacking
- مقارنة single model vs ensemble
- Accuracy / F1-score
- النتيجة النهائية

### الكلام اللي يقوله

بعد ما دربنا الموديلات الفردية، استخدمنا Ensemble Learning لتحسين الأداء.

الـ ensemble methods المستخدمة:

- Soft Voting
- Stacking

فكرة الـ ensemble إننا بنجمع أكثر من موديل بدل الاعتماد على موديل واحد فقط، وده غالبًا بيخلي القرار أكثر ثباتًا ودقة.

بعد كده عملنا مقارنة بين:

- Single Models
- Ensemble Models

وبنستخدم مقاييس تقييم أهمها:

- Accuracy
- F1-score

### الملفات اللي يذاكرها

- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)
- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)
- [results/analysis/feature_selection_comparison.csv](/d:/CVisonAI/project/results/analysis/feature_selection_comparison.csv)
- [results/analysis/delivery_report.md](/d:/CVisonAI/project/results/analysis/delivery_report.md)

### أهم أرقام يقولها

- Best Ensemble Model: `soft_voting`
- Best Ensemble Test Macro F1: `0.9145`

### أهم جملة يقولها

الـ ensemble model حقق أداء أعلى بشكل بسيط من أفضل single model، وده يثبت إن دمج الموديلات كان خطوة صحيحة ومفيدة.

---

### Member 6: Explainability + API + Final Output

### الجزء اللي يشرحه

Requirement 3 + جزء من Requirement 4:

- LIME
- SHAP
- الـ API
- النتيجة النهائية
- XAI في الـ response

### الكلام اللي يقوله

واحدة من أهم نقاط قوة المشروع إنه مش بيطلع score فقط، لكنه كمان بيشرح القرار.

احنا استخدمنا:

- `LIME` لشرح حالة فردية
- `SHAP` لشرح أهم features بشكل عام

وكمان أضفنا Explainability داخل الـ API response نفسها.

الـ API بترجع:

- `Lexical Score`
- `Semantic Score`
- `Skills Score`
- `Experience Score`
- `Ensemble Score`
- `Final Score`
- `MATCH / NOT MATCH`
- `matched_skills`
- `missing_skills`
- `xai`

وده بيخلي النظام عملي وسهل التجربة.

### الملفات اللي يذاكرها

- [offline_ml/explain_models.py](/d:/CVisonAI/project/offline_ml/explain_models.py)
- [code/app.py](/d:/CVisonAI/project/code/app.py)
- [results/analysis/lime_positive.html](/d:/CVisonAI/project/results/analysis/lime_positive.html)
- [results/analysis/lime_negative.html](/d:/CVisonAI/project/results/analysis/lime_negative.html)
- [results/analysis/shap_summary.png](/d:/CVisonAI/project/results/analysis/shap_summary.png)
- [results/analysis/shap_top_features.json](/d:/CVisonAI/project/results/analysis/shap_top_features.json)

### أهم جملة يقولها

ميزة المشروع إنه explainable، يعني بيشرح ليه الـ CV اتصنف Match أو Not Match، وده مهم جدًا في الأنظمة اللي بتدعم اتخاذ القرار.

---

## الترتيب النهائي للكلام في المناقشة

1. Member 1
   فكرة المشروع والـ system architecture والـ inference flow
2. Member 2
   تجهيز الداتا وبناء الـ dataset
3. Member 3
   TF-IDF وFeature Selection
4. Member 4
   الموديلات الفردية وطريقة التدريب
5. Member 5
   Ensemble والتقييم والنتائج
6. Member 6
   Explainability والـ API والـ output النهائي

---

## توزيع المتطلبات على الفريق

- Requirement 1: Member 2 + Member 3
- Requirement 2: Member 4 + Member 5
- Requirement 3: Member 6
- Requirement 4: Member 5 + Member 6
- Introduction + System Architecture + Inference Flow: Member 1

---

## نصيحة مهمة جدًا

علشان المناقشة تبقى قوية:

- كل واحد يشرح الجزء بتاعه من أول ما هو بيعمل إيه لحد ليه عملناه
- مايبقاش الشرح حفظ أسماء ملفات فقط
- كل واحد يبقى عارف النتيجة النهائية للجزء بتاعه
- وكل الفريق يبقى عارف الـ flow العام للمشروع كله

---

## جملة قصيرة لكل واحد يقولها في البداية

### Member 1

أنا هبدأ بشرح فكرة المشروع بشكل سريع، وبعدها هشرح الـ system architecture والـ inference flow من أول الـ input لحد الـ final output.

### Member 2

أنا هشرح إزاي جهزنا الداتا وبنينا dataset تدريب مناسبة للمشروع.

### Member 3

أنا هشرح إزاي حولنا النصوص إلى TF-IDF features وإزاي قارنا بين Heuristic وGenetic Algorithm في feature selection.

### Member 4

أنا هشرح مرحلة تدريب الموديلات الفردية وطريقة التقييم واختيار أفضل موديل.

### Member 5

أنا هشرح Ensemble Learning والنتائج النهائية والمقارنة بين single models وensemble models.

### Member 6

أنا هشرح Explainable AI والـ API output وإزاي النظام بيرجع القرار بشكل مفهوم للمستخدم.
