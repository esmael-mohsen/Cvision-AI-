# Machine Learning Models Explanation

الملف ده معمول لشرح جزء:

- `Machine Learning Models`
- طريقة التدريب
- `train / validation / test`
- التقييم بالمقاييس

وده هو الجزء المناسب لـ `Member 4`.

الميزة هنا إن الملف **فيه الكود نفسه** داخل `code blocks`، وتحت كل جزء شرح واضح جدًا.

---

## 1. الفكرة العامة

بعد ما المشروع جهّز النصوص وحوّلها إلى features، بدأنا مرحلة تدريب موديلات Machine Learning.

الموديلات الفردية اللي استخدمناها:

- `Random Forest`
- `Gradient Boosting`
- `SVM`

الهدف من المرحلة دي:

- ما نعتمدش على موديل واحد من البداية
- نجرب أكثر من classifier
- نقارنهم بشكل منظم
- ونختار الأفضل بناءً على metric واضحة

---

## 2. تعريف الموديلات الفردية

### Code 1: build_model_catalog

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
def build_model_catalog() -> list[dict[str, Any]]:
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        class_weight="balanced_subsample",
        n_jobs=1,
    )
    gb = GradientBoostingClassifier(n_estimators=80, random_state=RANDOM_STATE)
    svm = SVC(
        C=1.0,
        kernel="linear",
        probability=True,
        class_weight="balanced",
        cache_size=1000,
        random_state=RANDOM_STATE,
    )

    return [
        {"model_name": "random_forest", "family": "single", "estimator": rf, "tree_based": True},
        {
            "model_name": "gradient_boosting",
            "family": "single",
            "estimator": gb,
            "tree_based": True,
        },
        {"model_name": "svm", "family": "single", "estimator": svm, "tree_based": False},
        {
            "model_name": "soft_voting",
            "family": "ensemble",
            "tree_based": False,
            "estimator": VotingClassifier(
                estimators=[
                    ("rf", deepcopy(rf)),
                    ("gb", deepcopy(gb)),
                    ("svm", deepcopy(svm)),
                ],
                voting="soft",
            ),
        },
        {
            "model_name": "stacking",
            "family": "ensemble",
            "tree_based": False,
            "estimator": StackingClassifier(
                estimators=[
                    ("rf", deepcopy(rf)),
                    ("gb", deepcopy(gb)),
                    ("svm", deepcopy(svm)),
                ],
                final_estimator=LogisticRegression(max_iter=1000, class_weight="balanced"),
                stack_method="predict_proba",
                cv=3,
                n_jobs=1,
            ),
        },
    ]
```

### الشرح

الجزء ده بيبني catalog فيه كل الموديلات اللي المشروع هيجربها.

بالنسبة لجزء `Member 4`، المهم هنا هو أول 3 موديلات:

### 1. Random Forest

موديل شجري مبني على عدد كبير من الأشجار.

المهم في الإعدادات:

- `n_estimators=100`
- `class_weight="balanced_subsample"`

وده يساعده يتعامل بشكل أفضل مع عدم توازن الفئات نسبيًا.

### 2. Gradient Boosting

موديل boosting مبني على تحسين الأخطاء تدريجيًا.

الإعداد الحالي:

- `n_estimators=80`

وده موديل قوي جدًا في مسائل التصنيف.

### 3. SVM

موديل `Support Vector Machine`:

- `kernel="linear"`
- `probability=True`
- `class_weight="balanced"`

واختيار `probability=True` مهم لأنه يسمح إن الموديل يطلع probabilities، وده لازم للتقييم وبعض الـ ensemble methods.

---

## 3. إعداد الـ TF-IDF والـ pipeline

### Code 2: build_vectorizer

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        stop_words="english",
        max_features=VECTOR_MAX_FEATURES,
        ngram_range=(1, 1),
        min_df=2,
    )
```

### الشرح

قبل ما أي موديل يتدرب، النصوص لازم تتحول إلى features رقمية.

وده بيحصل باستخدام:

- `TF-IDF`

الإعدادات دي بتحدد شكل الـ feature space اللي كل الموديلات هتشتغل عليه.

يعني المقارنة بين الموديلات بتحصل على نفس representation الأساسي للنص.

---

### Code 3: build_pipeline

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
def build_pipeline(
    estimator,
    feature_variant: str,
    *,
    vocabulary: dict[str, int] | None = None,
    selector_mask: np.ndarray | None = None,
) -> Pipeline:
    tfidf = build_vectorizer()
    if vocabulary is not None:
        tfidf.set_params(vocabulary=vocabulary)

    steps: list[tuple[str, Any]] = [("tfidf", tfidf)]
    if feature_variant in {"heuristic", "ga"}:
        if selector_mask is None:
            raise ValueError(
                f"selector_mask is required for feature_variant={feature_variant!r}"
            )
        steps.append(("selector", FixedFeatureSelector(selector_mask)))
    steps.append(("to_dense", DenseTransformer()))
    steps.append(("clf", estimator))
    return Pipeline(steps)
```

### الشرح

الـ pipeline بتتكوّن من:

1. `tfidf`
2. optional `selector`
3. `to_dense`
4. `classifier`

وده مهم لأن:

- كل موديل بيمر بنفس المراحل
- وده يخلي المقارنة عادلة
- والاختلاف الحقيقي يكون في:
  - نوع الموديل
  - أو نوع feature selection

يعني المشروع مش بيجرب موديلات بشكل عشوائي، لكنه بيجربها داخل pipeline موحدة.

---

## 4. تقسيم الداتا

### Code 4: split_dataset

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
def split_dataset(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = dataset[dataset["split"] == "train"].reset_index(drop=True)
    validation_df = dataset[dataset["split"] == "validation"].reset_index(drop=True)
    test_df = dataset[dataset["split"] == "test"].reset_index(drop=True)
    return train_df, validation_df, test_df
```

### الشرح

هنا الكود بيقسم الداتا إلى 3 أجزاء:

- `train`
- `validation`
- `test`

وده pattern مهم جدًا في Machine Learning.

### وظيفة كل split

### `train`

الجزء اللي الموديل يتعلم منه.

### `validation`

الجزء اللي نستخدمه للمقارنة بين الموديلات واختيار الأفضل.

### `test`

الجزء اللي نستخدمه في التقرير النهائي فقط.

يعني:

- `train` للتعلم
- `validation` للاختيار
- `test` للحكم النهائي

---

## 5. تجهيز قوائم التدريب والتقييم

### Code 5: استخراج X و y

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
dataset = load_dataset()
dataset_summary = json.loads(DATASET_SUMMARY_JSON.read_text(encoding="utf-8"))
train_df, validation_df, test_df = split_dataset(dataset)

X_train = train_df["pair_text"].tolist()
y_train = train_df["label"].astype(int).tolist()
X_val = validation_df["pair_text"].tolist()
y_val = validation_df["label"].astype(int).tolist()

X_train_val = pd.concat([train_df["pair_text"], validation_df["pair_text"]]).tolist()
y_train_val = pd.concat([train_df["label"], validation_df["label"]]).astype(int).tolist()
X_test = test_df["pair_text"].tolist()
y_test = test_df["label"].astype(int).tolist()
```

### الشرح

الجزء ده بيحوّل الـ DataFrames إلى القوائم اللي هتدخل للموديلات:

- `X_train`, `y_train`
- `X_val`, `y_val`
- `X_train_val`, `y_train_val`
- `X_test`, `y_test`

النقطة المهمة جدًا:

بعد اختيار أفضل موديل على validation، المشروع يعيد التدريب على:

- `train + validation`

وده منطقي لأننا وقتها خلاص اخترنا الموديل، فممكن نستفيد من داتا أكثر قبل الاختبار النهائي.

---

## 6. إزاي كل موديل بيتدرّب؟

### Code 6: loop التدريب

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
feature_variants = ("baseline", "heuristic", "ga")

for model_spec in build_model_catalog():
    for feature_variant in feature_variants:
        selector_mask_train = (
            train_resources.get(f"{feature_variant}_mask")
            if feature_variant != "baseline"
            else None
        )
        pipeline_val = build_pipeline(
            estimator=deepcopy(model_spec["estimator"]),
            feature_variant=feature_variant,
            vocabulary=train_resources["vocabulary"],
            selector_mask=selector_mask_train,
        )
        pipeline_val.fit(X_train, y_train)
        val_metrics, _, _ = evaluate_pipeline(pipeline_val, X_val, y_val)
```

### الشرح

الجزء ده معناه إن المشروع بيعمل training لكل:

- موديل
- مع كل feature variant

يعني مثلًا للموديلات الفردية:

- `random_forest + baseline`
- `random_forest + heuristic`
- `random_forest + ga`

- `gradient_boosting + baseline`
- `gradient_boosting + heuristic`
- `gradient_boosting + ga`

- `svm + baseline`
- `svm + heuristic`
- `svm + ga`

وده مهم لأنه:

- يمنع الانحياز لموديل واحد
- ويخلي المقارنة شاملة

---

## 7. التقييم بالمقاييس

### Code 7: evaluate_pipeline

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
def evaluate_pipeline(
    pipeline: Pipeline, X: list[str], y: list[int]
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    probabilities = pipeline.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = compute_metrics(y_true=y, y_pred=predictions.tolist())
    return metrics, predictions, probabilities
```

### الشرح

بعد تدريب أي موديل:

1. يطلع probabilities
2. يحولها إلى predictions باستخدام threshold = `0.5`
3. يحسب metrics

يعني المشروع ما بيكتفيش بالـ class النهائية، لكنه يحتفظ أيضًا بالـ probabilities.

وده مهم لاحقًا في:

- المقارنة
- حفظ النتائج
- explainability

---

### Code 8: compute_metrics

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
```

### الشرح

المقاييس اللي المشروع بيحسبها:

- `accuracy`
- `precision`
- `recall`
- `f1_macro`

لكن metric الاختيار الأساسية هي:

- `macro F1`

وده ظاهر بوضوح في summary النهائي.

### ليه Macro F1 مهمة؟

لأنها:

- لا تعتمد فقط على نسبة الصح الإجمالية
- وتهتم بجودة الأداء على الفئات المختلفة
- فتعطي صورة أقوى من الاعتماد على accuracy وحدها

---

## 8. التخزين المنظم لنتائج validation و test

### Code 9: تخزين metrics لكل split

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
        metric_rows.append(
            {
                "model_name": model_spec["model_name"],
                "model_family": model_spec["family"],
                "feature_variant": feature_variant,
                "split": "validation",
                **val_metrics,
            }
        )

        selector_mask_train_val = (
            train_val_resources.get(f"{feature_variant}_mask")
            if feature_variant != "baseline"
            else None
        )
        pipeline_test = build_pipeline(
            estimator=deepcopy(model_spec["estimator"]),
            feature_variant=feature_variant,
            vocabulary=train_val_resources["vocabulary"],
            selector_mask=selector_mask_train_val,
        )
        pipeline_test.fit(X_train_val, y_train_val)
        test_metrics, test_predictions, test_probabilities = evaluate_pipeline(
            pipeline_test, X_test, y_test
        )
        metric_rows.append(
            {
                "model_name": model_spec["model_name"],
                "model_family": model_spec["family"],
                "feature_variant": feature_variant,
                "split": "test",
                **test_metrics,
            }
        )
```

### الشرح

الجزء ده بيؤكد إن كل موديل بيتسجل له:

- نتيجة على `validation`
- ونتيجة على `test`

وده بيسمح للمشروع إنه:

- يختار بطريقة سليمة على validation
- ويرفع تقرير نهائي على test

---

## 9. حفظ النتائج في model_metrics.csv

### Code 10: حفظ النتائج

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
metrics_df = pd.DataFrame(metric_rows).sort_values(
    ["split", "f1_macro", "accuracy"], ascending=[True, False, False]
)
metrics_df.to_csv(MODEL_METRICS_CSV, index=False)
```

### الشرح

النتائج كلها بتتحفظ في:

- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)

وده من أهم الملفات للمناقشة، لأنه موثق فيه:

- اسم الموديل
- هل هو single أو ensemble
- feature variant
- split
- metrics

يعني ده هو الدليل العملي إن المقارنة تمت بشكل كامل.

---

## 10. اختيار أفضل Single Model

### Code 11: اختيار الأفضل

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
single_candidates = [c for c in candidates if c["family"] == "single"]
ensemble_candidates = [c for c in candidates if c["family"] == "ensemble"]
tree_candidates = [c for c in candidates if c["tree_based"]]

best_single = max(single_candidates, key=lambda item: item["validation_metrics"]["f1_macro"])
best_ensemble = max(ensemble_candidates, key=lambda item: item["validation_metrics"]["f1_macro"])
best_tree = max(tree_candidates, key=lambda item: item["validation_metrics"]["f1_macro"])
```

### الشرح

ده أهم جزء في شرح `Member 4`.

الكود بيختار:

- أفضل `single model`
- أفضل `ensemble model`
- أفضل `tree model`

لكن اختيار `best_single` يتم بناءً على:

- `validation f1_macro`

مش على test.

وده شيء أكاديمي صحيح جدًا.

---

## 11. حفظ أفضل Single Model

### Code 12: حفظ الموديلات الأفضل

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
joblib.dump(best_single["pipeline"], BEST_SINGLE_MODEL)
joblib.dump(best_ensemble["pipeline"], BEST_ENSEMBLE_MODEL)
joblib.dump(best_tree["pipeline"], BEST_TREE_MODEL)
```

### الشرح

بعد ما المشروع يختار أفضل single model، بيحفظها فعليًا على disk.

وده معناه إن الاختيار مش نظري فقط، لكنه يؤدي إلى artifact نهائية:

- `best_single_model.joblib`

يعني في الآخر عندنا موديل single رسمي محفوظ وجاهز للاستخدام.

---

## 12. summary النهائي

### Code 13: best_model_summary.json

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
"best_single": {
    "model_name": best_single["model_name"],
    "feature_variant": best_single["feature_variant"],
    "model_path": str(BEST_SINGLE_MODEL),
    "validation_metrics": best_single["validation_metrics"],
    "test_metrics": best_single["test_metrics"],
},
```

### الشرح

الجزء ده بيكتب summary رسمية فيها:

- اسم أفضل single model
- نوع الـ feature variant
- مكان الموديل على disk
- validation metrics
- test metrics

وده مصدر مهم جدًا للأرقام النهائية اللي تتقال في المناقشة.

---

## 13. النتائج الرسمية الحالية

### من [results/analysis/best_model_summary.json](/d:/CVisonAI/project/results/analysis/best_model_summary.json)

### أفضل Single Model رسميًا

- `random_forest`
- `baseline`
- Validation Macro F1 = `0.9381`
- Test Macro F1 = `0.9121`

### الجملة المهمة

إذن المشروع اختار `random_forest` كأفضل single model لأنها كانت الأفضل على validation.

---

## 14. نقطة مهمة جدًا للمناقشة: لماذا best_single = random_forest رغم أن gradient_boosting أعلى في بعض صفوف test؟

### من النتائج الحالية

في [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv):

- `gradient_boosting + heuristic` على test حققت تقريبًا `0.9168`
- `random_forest + baseline` على test حققت `0.9121`

لكن `best_single` الرسمية ما زالت:

- `random_forest`

### السبب

لأن الاختيار الرسمي لا يتم على test.

بل يتم على:

- `validation macro F1`

وفي validation:

- `random_forest baseline` = `0.9381`
- `gradient_boosting baseline` = `0.9236`
- `gradient_boosting heuristic` = `0.9189`

إذن:

- `random_forest` كانت الأفضل وقت الاختيار
- ولذلك هي التي تم اعتمادها رسميًا

### الجملة اللي تقولها لو حد سألك

إحنا ما بنختارش أفضل موديل من test، لأن test مخصصة للتقييم النهائي فقط. لذلك حتى لو gradient boosting حققت test score أعلى في صف معين، فالاختيار الرسمي ظل random forest لأنها كانت الأفضل على validation.

---

## 15. أهم الملفات اللي Member 4 يذاكرها

- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)
- [offline_ml/config.py](/d:/CVisonAI/project/offline_ml/config.py)
- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)
- [results/analysis/best_model_summary.json](/d:/CVisonAI/project/results/analysis/best_model_summary.json)

---

## 16. أهم الأرقام الحالية

- Best Single Model: `random_forest`
- Best Single Feature Variant: `baseline`
- Best Single Validation Macro F1: `0.9381`
- Best Single Test Macro F1: `0.9121`

---

## 17. أهم جمل تتقال في المناقشة

### الجملة الأساسية

احنا ما اعتمدناش على موديل واحد من البداية، لكن دربنا أكثر من classifier وقارناهم بشكل منظم علشان نختار الأفضل.

### جملة أقوى شوية

طريقة التدريب كانت مبنية على train وvalidation وtest، بحيث نستخدم validation لاختيار أفضل موديل، ثم نعيد التدريب على train + validation، وبعدها نقيّم على test فقط. وده pattern صحيح أكاديميًا لأنه بيفصل بين model selection وfinal evaluation.
