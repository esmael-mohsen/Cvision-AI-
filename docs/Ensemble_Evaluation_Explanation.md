# Ensemble Learning and Evaluation Explanation

الملف ده معمول لشرح الجزء الخاص بـ:

- `Voting`
- `Stacking`
- مقارنة `single models` مع `ensemble models`
- `Accuracy / F1-score`
- النتيجة النهائية

والميزة هنا إن الشرح **فيه الكود نفسه**، وتحت كل snippet شرح واضح جدًا.

---

## 1. الفكرة العامة

في المشروع إحنا دربنا الأول موديلات فردية:

- `Random Forest`
- `Gradient Boosting`
- `SVM`

وبعد كده استخدمنا `Ensemble Learning` علشان نجمع أكثر من موديل مع بعض، بهدف:

- تحسين الاستقرار
- تقليل اعتماد القرار على موديل واحد
- رفع الأداء النهائي

الـ ensemble methods المستخدمة في المشروع:

- `Soft Voting`
- `Stacking`

---

## 2. الموديلات الفردية والـ Ensemble موجودين مع بعض في نفس الكاتالوج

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

الجزء ده هو قلب مرحلة الـ modeling والـ ensemble.

الكود بيبني 5 موديلات:

### موديلات فردية `single`

- `random_forest`
- `gradient_boosting`
- `svm`

### موديلات مدمجة `ensemble`

- `soft_voting`
- `stacking`

وده مهم جدًا لأن المقارنة في المشروع ما بين:

- single models
- ensemble models

مبنية من نفس المصدر ونفس الإعدادات العامة.

---

## 3. Soft Voting

### Code 2: تعريف Soft Voting

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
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
```

### الشرح

`Soft Voting` معناه إننا بنشغّل أكثر من موديل:

- Random Forest
- Gradient Boosting
- SVM

وكل واحد منهم يطلع `probability` بدل class فقط.

بعد كده الـ `VotingClassifier` يجمع الـ probabilities دي، ويأخذ القرار النهائي بناءً على متوسطها أو دمجها.

### ليه اسمه Soft؟

لأن الدمج بيتم على:

- `predict_proba`

مش على votes صلبة فقط مثل:

- `0 / 1`

وده عادة أفضل لأنه يحتفظ بدرجة الثقة لكل موديل.

---

## 4. Stacking

### Code 3: تعريف Stacking

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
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
```

### الشرح

`Stacking` أكثر تعقيدًا من `Soft Voting`.

الفكرة هنا:

1. الموديلات الأساسية:
   - `rf`
   - `gb`
   - `svm`
2. كل موديل يطلع probability
3. probabilities دي تروح إلى موديل ثاني اسمه:
   - `final_estimator`
4. الموديل النهائي هنا هو:
   - `LogisticRegression`

يعني بدل مجرد averaging، الـ stacking بتتعلم:

`إمتى أثق في RF أكثر؟ وإمتى أثق في SVM أو GB أكثر؟`

وده أحيانًا يدي أداء أقوى، لكنه أيضًا أكثر تعقيدًا.

---

## 5. كل variants بتدخل على كل الموديلات

### Code 4: loop التدريب الرسمي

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

الجزء ده معناه إن:

- كل موديل فردي
- وكل موديل ensemble

بيتجرب مع:

- `baseline`
- `heuristic`
- `ga`

يعني مثلًا:

- `soft_voting + baseline`
- `soft_voting + heuristic`
- `soft_voting + ga`

وكذلك:

- `stacking + baseline`
- `stacking + heuristic`
- `stacking + ga`

وده يضمن إن المقارنة عادلة جدًا.

---

## 6. إزاي التقييم بيتحسب؟

### Code 5: evaluate_pipeline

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

الجزء ده مسؤول عن التقييم الفعلي.

الخطوات:

1. الموديل يطلع `predict_proba`
2. ناخد probability الخاصة بالكلاس `1`
3. لو probability أكبر أو تساوي `0.5`
   - prediction = `1`
4. غير كده
   - prediction = `0`
5. بعد كده نحسب metrics

يعني التقييم في الآخر مبني على:

- probabilities
- threshold ثابت = `0.5`

---

## 7. مقاييس التقييم نفسها

### Code 6: compute_metrics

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

المشروع بيحسب 4 metrics:

- `accuracy`
- `precision`
- `recall`
- `f1_macro`

لكن metric الاختيار الأساسية في المشروع هي:

- `f1_macro`

وده واضح كمان في summary النهائي.

### ليه `macro F1` مهمة؟

لأنها:

- تهتم بالتوازن بين classes
- أفضل من الاعتماد على accuracy فقط
- خصوصًا لو فيه اختلاف في توزيع الـ labels

---

## 8. تخزين نتائج validation و test

### Code 7: تسجيل النتائج لكل موديل

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
        pipeline_val.fit(X_train, y_train)
        val_metrics, _, _ = evaluate_pipeline(pipeline_val, X_val, y_val)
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

الكود هنا بيعمل مرحلتين:

### أولًا: validation

- يدرب على `train`
- يقيّم على `validation`

### ثانيًا: test

- يعيد التدريب على `train + validation`
- يقيّم على `test`

وده pattern صحيح جدًا في الـ ML، لأنه:

- يستخدم validation لاختيار الأفضل
- ويستخدم test فقط للتقرير النهائي

---

## 9. حفظ النتائج في CSV

### Code 8: model_metrics.csv

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
metrics_df = pd.DataFrame(metric_rows).sort_values(
    ["split", "f1_macro", "accuracy"], ascending=[True, False, False]
)
metrics_df.to_csv(MODEL_METRICS_CSV, index=False)
```

### الشرح

الجزء ده بيحفظ كل النتائج في:

- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)

وده ملف مهم جدًا للمناقشة، لأنه فيه:

- اسم الموديل
- هل هو single أم ensemble
- feature variant
- split
- accuracy
- precision
- recall
- f1_macro

يعني لو حد سألك:

`إيه الدليل إنكم قارنتم فعليًا؟`

الرد:

`المقارنة كلها موثقة row-by-row في model_metrics.csv`

---

## 10. استخراج أفضل Single وأفضل Ensemble

### Code 9: اختيار الأفضل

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

ده أهم جزء في مناقشة `Member 5`.

الكود بيقسم المرشحين إلى:

- `single_candidates`
- `ensemble_candidates`
- `tree_candidates`

وبعدها يختار الأفضل باستخدام:

- `validation_metrics["f1_macro"]`

يعني:

### أفضل موديل لا يتم اختياره من test

لكن يتم اختياره من:

- `validation macro F1`

وده هو المنطق الأكاديمي الصحيح.

---

## 11. حفظ أفضل موديل Ensemble

### Code 10: حفظ الموديل

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
joblib.dump(best_single["pipeline"], BEST_SINGLE_MODEL)
joblib.dump(best_ensemble["pipeline"], BEST_ENSEMBLE_MODEL)
joblib.dump(best_tree["pipeline"], BEST_TREE_MODEL)
```

### الشرح

بعد اختيار الأفضل:

- المشروع يحفظ أفضل single model
- ويحفظ أفضل ensemble model
- ويحفظ أفضل tree model

المهم هنا:

أفضل ensemble model المحفوظة فعليًا هي:

- `best_ensemble_model.joblib`

وده artifact رسمي ناتج عن المقارنة.

---

## 12. summary النهائي للموديلات

### Code 11: best_model_summary.json

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
summary = {
    "selection_metric": "macro_f1",
    "dataset": dataset_summary,
    "best_single": {
        "model_name": best_single["model_name"],
        "feature_variant": best_single["feature_variant"],
        "model_path": str(BEST_SINGLE_MODEL),
        "validation_metrics": best_single["validation_metrics"],
        "test_metrics": best_single["test_metrics"],
    },
    "best_ensemble": {
        "model_name": best_ensemble["model_name"],
        "feature_variant": best_ensemble["feature_variant"],
        "model_path": str(BEST_ENSEMBLE_MODEL),
        "validation_metrics": best_ensemble["validation_metrics"],
        "test_metrics": best_ensemble["test_metrics"],
    },
    "best_tree": {
        "model_name": best_tree["model_name"],
        "feature_variant": best_tree["feature_variant"],
        "model_path": str(BEST_TREE_MODEL),
        "validation_metrics": best_tree["validation_metrics"],
        "test_metrics": best_tree["test_metrics"],
    },
```

### الشرح

الجزء ده بيبني summary رسمي فيها:

- أفضل single model
- أفضل ensemble model
- أفضل tree model
- الـ validation metrics
- الـ test metrics

وده مصدر مهم جدًا للأرقام النهائية اللي تتقال في المناقشة.

---

## 13. النتائج الرسمية الحالية

### من [results/analysis/best_model_summary.json](/d:/CVisonAI/project/results/analysis/best_model_summary.json)

### أفضل Single Model

- `random_forest`
- `baseline`
- Test Macro F1 = `0.9121`

### أفضل Ensemble Model

- `soft_voting`
- `baseline`
- Test Macro F1 = `0.9145`

### أهم استنتاج

الـ `ensemble` كانت أفضل من أفضل `single model` بفارق بسيط لكنه حقيقي.

وده يثبت إن دمج الموديلات كان مفيد.

---

## 14. نقطة مهمة جدًا للمناقشة: لماذا best_ensemble = soft_voting رغم أن stacking أعلى في بعض صفوف test؟

### البيانات الحالية بتقول:

من [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv):

- `stacking baseline` على `test` وصلت تقريبًا إلى `0.9168`
- `soft_voting baseline` على `test` وصلت إلى `0.9145`

لكن من [results/analysis/best_model_summary.json](/d:/CVisonAI/project/results/analysis/best_model_summary.json):

- `best_ensemble = soft_voting`

### السبب

لأن المشروع لا يختار أفضل موديل من test.

هو يختار أفضل موديل من:

- `validation macro F1`

وفي validation:

- `soft_voting baseline` = `0.9261`
- `stacking baseline` = `0.9260`

فبالتالي:

- `soft_voting` فازت رسميًا في مرحلة الاختيار
- ثم تم حفظها كموديل الـ ensemble الرسمي

### الجملة اللي تقولها لو حد سألك

إحنا بنختار أفضل موديل بناءً على validation مش test، لأن test لازم تفضل للتقييم النهائي فقط. لذلك رغم إن stacking حققت test score أعلى في صف معين، فالاختيار الرسمي ظل soft_voting لأنها كانت الأفضل على validation.

---

## 15. ملف الـ delivery report

### Code 12: كتابة التقرير النهائي

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
lines = [
    "# CVisionAI Offline ML Delivery Report",
    "",
    "## Summary",
    f"- Best single model: `{summary['best_single']['model_name']}` with `{summary['best_single']['feature_variant']}` features.",
    f"- Best ensemble model: `{summary['best_ensemble']['model_name']}` with `{summary['best_ensemble']['feature_variant']}` features.",
    f"- Best tree model for SHAP: `{summary['best_tree']['model_name']}` with `{summary['best_tree']['feature_variant']}` features.",
    f"- Primary metric: macro F1 = `{summary['selection_metric']}`.",
    "",
    "## Dataset",
    f"- Jobs used: `{summary['dataset']['jobs_count']}`",
    f"- Resumes used: `{summary['dataset']['resumes_count']}`",
    f"- Weak-labeled pairs: `{summary['dataset']['pairs_count']}`",
    f"- Label balance: positives `{summary['dataset']['positive_pairs']}`, negatives `{summary['dataset']['negative_pairs']}`",
    "",
    "## Best Test Metrics",
    f"- Best single macro F1: `{summary['best_single']['test_metrics']['f1_macro']:.4f}`",
    f"- Best ensemble macro F1: `{summary['best_ensemble']['test_metrics']['f1_macro']:.4f}`",
]
```

### الشرح

الجزء ده هو اللي يكتب:

- [results/analysis/delivery_report.md](/d:/CVisonAI/project/results/analysis/delivery_report.md)

والتقرير ده مهم جدًا لأنه يقدم:

- أفضل single
- أفضل ensemble
- أفضل metrics
- dataset size

يعني لو عايز ورقة سريعة للمراجعة قبل المناقشة، ده من أهم الملفات.

---

## 16. أهم الملفات اللي Member 5 يذاكرها

- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)
- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)
- [results/analysis/feature_selection_comparison.csv](/d:/CVisonAI/project/results/analysis/feature_selection_comparison.csv)
- [results/analysis/delivery_report.md](/d:/CVisonAI/project/results/analysis/delivery_report.md)
- [results/analysis/best_model_summary.json](/d:/CVisonAI/project/results/analysis/best_model_summary.json)

---

## 17. أهم الأرقام الحالية

- Best Single Model: `random_forest`
- Best Single Test Macro F1: `0.9121`
- Best Ensemble Model: `soft_voting`
- Best Ensemble Test Macro F1: `0.9145`

---

## 18. أهم جمل تتقال في المناقشة

### الجملة الأساسية

بعد تدريب الموديلات الفردية، استخدمنا Ensemble Learning في صورتين: Soft Voting وStacking، ثم قارناهم مع single models باستخدام accuracy وmacro F1، واتضح إن أفضل ensemble model حققت أداء أعلى بشكل بسيط من أفضل single model.

### جملة أقوى شوية

الـ ensemble كانت مفيدة لأن كل موديل عنده نقاط قوة مختلفة، ودمجهم خلّى القرار أكثر ثباتًا. وفي مشروعنا الاختيار النهائي تم بناءً على validation macro F1، وده يخلّي التقييم منهجي وصحيح أكاديميًا.
