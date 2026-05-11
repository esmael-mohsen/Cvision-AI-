# Baseline / Heuristic / GA Explanation

الملف ده معمول علشان يشرح الثلاث variants الموجودين في الـ final training pipeline:

- `baseline`
- `heuristic`
- `ga`

والفرق هنا إن الملف **فيه الكود نفسه** داخل `code blocks`، وتحت كل جزء شرح واضح جدًا.

---

## 1. Baseline

## يعني إيه Baseline في المشروع؟

الـ `baseline` في مشروعنا معناها:

- نستخدم `TF-IDF` features
- من غير أي `feature selection`
- وبعدها ندخلها مباشرة للموديل

يعني الـ baseline هو أبسط وأوضح version، وبيكون هو **المرجع** اللي بنقارن عليه `heuristic` و`ga`.

---

### Baseline Code 1: TF-IDF Vectorizer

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

الجزء ده هو اللي بيبني الـ `TF-IDF vectorizer`.

وده مهم لأن:

- النصوص الخام ما ينفعش تدخل مباشرة للموديل
- فلازم تتحول إلى تمثيل رقمي
- والتمثيل الرقمي هنا هو `TF-IDF`

في حالة `baseline`، ده هو الجزء الأساسي كله تقريبًا من ناحية الـ features، لأننا ما بنعملش selection بعده.

إعدادات الـ vectorizer الحالية:

- `stop_words="english"`: حذف الكلمات الشائعة
- `max_features=VECTOR_MAX_FEATURES`: أقصى عدد features
- `ngram_range=(1, 1)`: unigram فقط
- `min_df=2`: الكلمة لازم تظهر على الأقل في عينتين

---

### Baseline Code 2: قيمة عدد الـ features

الكود ده من [offline_ml/config.py](/d:/CVisonAI/project/offline_ml/config.py):

```python
VECTOR_MAX_FEATURES = 1500
```

### الشرح

ده معناه إن الـ baseline TF-IDF space متحدد بحد أقصى `1500` feature.

يعني حتى الـ baseline مش مفتوح بلا حدود، لكنه:

- ما زال variant أساسي
- وما زال بدون selection إضافية
- لكنه constrained بعدد features معقول علشان السرعة والثبات

---

### Baseline Code 3: pipeline من غير selector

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

ده من أهم الأجزاء لفهم الفرق بين `baseline` و`heuristic` و`ga`.

اللي بيحصل:

- كل pipeline تبدأ بـ `tfidf`
- لو الـ variant هي `heuristic` أو `ga` فقط:
  - نضيف step اسمها `selector`
- بعد كده نحول الـ features إلى dense
- ثم ندخلها للموديل

إذن:

### شكل الـ baseline pipeline

```text
TF-IDF -> Dense -> Classifier
```

### شكل heuristic / ga pipeline

```text
TF-IDF -> Selector -> Dense -> Classifier
```

وده يثبت إن `baseline` هي النسخة الوحيدة اللي **مافيهاش feature selector**.

---

### Baseline Code 4: الـ baseline موجودة كـ variant رسمية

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
```

### الشرح

الجزء ده معناه إن المشروع بيجرب كل موديل مع 3 variants رسميًا:

- `baseline`
- `heuristic`
- `ga`

ولما تكون الـ variant = `baseline`:

- `selector_mask = None`
- وبالتالي `build_pipeline()` لا تضيف selector

إذن baseline هنا:

- مش مجرد فكرة
- لكنها variant فعلية
- بتدخل في التدريب
- والتقييم
- والمقارنة

---

### Baseline Code 5: baseline هي مرجع المقارنة

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
def summarize_feature_selection(metrics_df: pd.DataFrame) -> pd.DataFrame:
    val_df = metrics_df[metrics_df["split"] == "validation"]
    baseline_df = val_df[val_df["feature_variant"] == "baseline"][
        ["model_name", "f1_macro", "accuracy"]
    ].rename(columns={"f1_macro": "baseline_f1_macro", "accuracy": "baseline_accuracy"})
    comparison = baseline_df.copy()
```

### الشرح

هنا الكود بيبدأ المقارنة من baseline نفسها.

يعني:

- يجيب نتائج baseline
- يسميها `baseline_f1_macro`
- ويسميها `baseline_accuracy`
- وبعدها يقارن بها باقي الـ variants

وده يثبت إن baseline هي **المرجع القياسي** في المشروع كله.

---

## 2. Heuristic

## يعني إيه Heuristic Feature Selection؟

الـ `heuristic` في مشروعنا معناها:

- نبدأ بـ `TF-IDF`
- وبعدها نختار أهم features إحصائيًا
- باستخدام `SelectKBest + chi2`

يعني الاختيار هنا مباشر وبسيط نسبيًا، بدون search معقد.

---

### Heuristic Code 1: إعداد عدد الـ features المختارة

الكود ده من [offline_ml/config.py](/d:/CVisonAI/project/offline_ml/config.py):

```python
HEURISTIC_K = 400
```

### الشرح

ده معناه إن الـ heuristic selector هيختار أفضل `400` feature فقط.

يعني بدل ما ندخل كل features للموديل:

- نحتفظ بأفضل 400 فقط
- ونعتبر الباقي أقل فائدة

---

### Heuristic Code 2: بناء الـ heuristic selector

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
def prepare_feature_resources(X: list[str], y: list[int]) -> dict[str, Any]:
    vectorizer = build_vectorizer()
    X_tfidf = vectorizer.fit_transform(X)
    feature_count = X_tfidf.shape[1]

    heuristic_selector = SelectKBest(score_func=chi2, k=min(HEURISTIC_K, feature_count))
    heuristic_selector.fit(X_tfidf, y)
```

### الشرح

الخطوات هنا:

1. بناء TF-IDF matrix
2. حساب عدد الـ features
3. إنشاء `SelectKBest`
4. استخدام `chi2` كـ score function
5. عمل `fit` على الداتا والـ labels

يعني الـ heuristic selector بتسأل:

`أنهي features لها علاقة أقوى بالـ label؟`

ثم تختار أفضل `K`.

---

### Heuristic Code 3: حفظ الـ mask الخاصة بالـ heuristic

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
    return {
        "vocabulary": dict(vectorizer.vocabulary_),
        "feature_count": int(feature_count),
        "heuristic_mask": heuristic_selector.get_support(),
        "ga_mask": ga_selector.get_support(),
        "heuristic_selected_count": int(heuristic_selector.get_support().sum()),
        "ga_selected_count": int(ga_selector.get_support().sum()),
    }
```

### الشرح

بعد اختيار الـ heuristic features، الكود بيحفظ:

- `heuristic_mask`
- `heuristic_selected_count`

الـ mask دي boolean array:

- `True` معناها feature مختارة
- `False` معناها feature مستبعدة

وده بيسمح إننا نعيد استخدام نفس الاختيار داخل الـ pipelines بعد كده.

---

### Heuristic Code 4: تطبيق الـ mask داخل pipeline

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
class FixedFeatureSelector(BaseEstimator, TransformerMixin):
    """Apply a precomputed boolean feature mask inside sklearn pipelines."""

    def __init__(self, support_mask: np.ndarray):
        self.support_mask = np.asarray(support_mask, dtype=bool)

    def fit(self, X, y=None):
        if X.shape[1] != self.support_mask.shape[0]:
            raise ValueError(
                "Feature mask length does not match transformed feature count."
            )
        return self

    def transform(self, X):
        return X[:, self.support_mask]

    def get_support(self):
        return self.support_mask
```

### الشرح

الـ `FixedFeatureSelector` هنا مهم جدًا للـ heuristic والـ ga معًا.

وظيفته:

- يستقبل mask جاهزة
- يطبقها على الـ feature matrix
- ويرجع فقط الأعمدة المختارة

يعني بدل ما نحسب heuristic selection كل مرة داخل كل pipeline:

- نحسبها مرة واحدة
- ثم نستخدم `FixedFeatureSelector` لتطبيقها بشكل ثابت

---

### Heuristic Code 5: heuristic تدخل في الـ pipeline الرسمي

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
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

لما تكون الـ variant = `heuristic`:

- الكود يدخل `selector_mask`
- ثم يضيف `FixedFeatureSelector`
- ثم يكمل باقي الـ pipeline

إذن heuristic pipeline شكلها:

```text
TF-IDF -> Heuristic Selector -> Dense -> Classifier
```

---

### Heuristic Code 6: المقارنة مع baseline

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
for variant in ("heuristic", "ga"):
    variant_df = val_df[val_df["feature_variant"] == variant][
        ["model_name", "f1_macro", "accuracy"]
    ].rename(
        columns={
            "f1_macro": f"{variant}_f1_macro",
            "accuracy": f"{variant}_accuracy",
        }
    )
    comparison = comparison.merge(variant_df, on="model_name", how="left")
    comparison[f"{variant}_delta_f1_macro"] = (
        comparison[f"{variant}_f1_macro"] - comparison["baseline_f1_macro"]
    )
    comparison[f"{variant}_delta_accuracy"] = (
        comparison[f"{variant}_accuracy"] - comparison["baseline_accuracy"]
    )
```

### الشرح

هنا الكود بيحسب الفرق بين `heuristic` و`baseline`.

يعني:

- لو `heuristic_delta_f1_macro` موجب
  - يبقى heuristic أحسن
- لو سالب
  - يبقى baseline أفضل

وده هو الجزء المسؤول عن المقارنة الرسمية في النتائج.

---

## 3. GA

## يعني إيه GA في المشروع؟

الـ `ga` معناها:

- نبدأ برضه من `TF-IDF`
- لكن بدل الاختيار الإحصائي المباشر
- نستخدم `Genetic Algorithm`
- علشان نبحث عن أفضل subset من الـ features

وده بيخلي الـ selection أكثر ذكاء من مجرد اختيار أعلى `chi2` scores فقط.

---

### GA Code 1: إعدادات الـ GA

الكود ده من [offline_ml/config.py](/d:/CVisonAI/project/offline_ml/config.py):

```python
GA_K = 250
GA_POPULATION_SIZE = 12
GA_GENERATIONS = 8
GA_MUTATION_RATE = 0.08
GA_TOURNAMENT_SIZE = 3
GA_CANDIDATE_POOL_SIZE = 600
```

### الشرح

دي hyperparameters الخاصة بالـ GA:

- `GA_K`: عدد الـ features النهائي المطلوب
- `GA_POPULATION_SIZE`: عدد الحلول في كل جيل
- `GA_GENERATIONS`: عدد الأجيال
- `GA_MUTATION_RATE`: معدل الـ mutation
- `GA_TOURNAMENT_SIZE`: عدد الأفراد المتنافسين في الاختيار
- `GA_CANDIDATE_POOL_SIZE`: حجم الـ pool اللي الـ GA هتبحث داخله

---

### GA Code 2: Class الـ GeneticFeatureSelector

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
class GeneticFeatureSelector(BaseEstimator, TransformerMixin):
    """Feature selector that uses a small GA over a filtered TF-IDF pool.

    The GA is optimized for classification quality, not only raw keyword scores.
    It uses a fast internal validation split plus logistic regression macro-F1
    to score candidate subsets.
    """

    def __init__(
        self,
        num_features: int = GA_K,
        population_size: int = GA_POPULATION_SIZE,
        generations: int = GA_GENERATIONS,
        mutation_rate: float = GA_MUTATION_RATE,
        tournament_size: int = GA_TOURNAMENT_SIZE,
        candidate_pool_size: int = GA_CANDIDATE_POOL_SIZE,
        random_state: int = 42,
    ):
        self.num_features = num_features
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.candidate_pool_size = candidate_pool_size
        self.random_state = random_state
```

### الشرح

دي class الـ GA الرسمية اللي داخلة في الـ final pipeline.

المهم هنا:

- إنها مكتوبة كـ sklearn transformer
- وده يخليها قابلة للدمج مع training pipeline
- وكل parameters الخاصة بها جاية من `config.py`

يعني المشروع عامل GA منظمة وقابلة لإعادة الاستخدام، مش مجرد script عشوائية.

---

### GA Code 3: بداية fit للـ GA

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
    def fit(self, X, y=None):
        if y is None:
            raise ValueError("GeneticFeatureSelector requires labels during fit.")
        if sparse.issparse(X):
            X = X.tocsr()
        y_array = np.asarray(y)
        n_features = X.shape[1]
        if n_features == 0:
            raise ValueError("Cannot fit feature selector on empty feature matrix.")

        target_k = min(max(1, self.num_features), n_features)
        if target_k == n_features:
            self.support_mask_ = np.ones(n_features, dtype=bool)
            return self
```

### الشرح

الجزء ده بيعمل checks مهمة قبل تشغيل الـ GA:

- لازم يكون فيه labels
- لازم الـ matrix ما تكونش فاضية
- لازم `target_k` يكون valid

ولو `target_k` = كل الـ features:

- يختارهم كلهم مباشرة
- من غير ما يشغل GA فعلية

وده optimization صغير ومنطقي.

---

### GA Code 4: pre-filter باستخدام chi2

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
        chi2_scores, _ = chi2(X, y_array)
        chi2_scores = np.nan_to_num(chi2_scores, nan=0.0, posinf=0.0, neginf=0.0)

        pool_size = min(max(target_k, self.candidate_pool_size), n_features)
        candidate_indices = np.argsort(chi2_scores)[::-1][:pool_size]
        local_scores = chi2_scores[candidate_indices]
        local_dim = candidate_indices.shape[0]
```

### الشرح

قبل ما الـ GA تبدأ، الكود بيعمل مرحلة pre-filter:

- يحسب `chi2_scores`
- يختار أعلى features
- يقلل مساحة البحث إلى `candidate_pool_size`

ليه؟

لأن البحث بالـ GA على كل features مرة واحدة هيبقى أبطأ جدًا.

فالكود بيقول:

`خلينا الأول نفلتر أفضل features مبدئيًا، وبعدها الـ GA تدور جوه المجموعة الأقوى دي`

---

### GA Code 5: internal split لتقييم كل chromosome

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
        X_train, X_val, y_train, y_val = train_test_split(
            X[:, candidate_indices],
            y_array,
            test_size=0.20,
            random_state=self.random_state,
            stratify=y_array,
        )
```

### الشرح

الجزء ده مهم جدًا لأن الـ GA لازم تقيس جودة كل subset.

فالكود بيعمل:

- split داخلي
- train جزء
- validation جزء

وبعدها كل chromosome تتقيم على validation الداخلي.

يعني الـ GA هنا مبنية على أداء classification حقيقي، مش مجرد حساب نظري.

---

### GA Code 6: repair function

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
        def repair(chromosome: np.ndarray) -> np.ndarray:
            chromosome = chromosome.astype(np.int8, copy=True)
            selected = int(chromosome.sum())
            if selected == target_k:
                return chromosome
            if selected < target_k:
                zero_idx = np.where(chromosome == 0)[0]
                if zero_idx.size:
                    add_order = zero_idx[np.argsort(local_scores[zero_idx])[::-1]]
                    chromosome[add_order[: target_k - selected]] = 1
                return chromosome

            one_idx = np.where(chromosome == 1)[0]
            if one_idx.size:
                drop_order = one_idx[np.argsort(local_scores[one_idx])]
                chromosome[drop_order[: selected - target_k]] = 0
            return chromosome
```

### الشرح

وظيفة `repair()` إنها تضمن إن كل chromosome تحتوي **بالضبط** على عدد الـ features المطلوب.

لو اختارت features أقل من المطلوب:

- تضيف أقوى features المتبقية

لو اختارت أكثر من المطلوب:

- تحذف الأضعف

وده مهم لأننا عايزين كل الحلول تبقى قابلة للمقارنة بشكل عادل.

---

### GA Code 7: fitness function

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
        def fitness(chromosome: np.ndarray) -> float:
            key = tuple(int(value) for value in chromosome.tolist())
            if key in cache:
                return cache[key]

            selected = np.flatnonzero(chromosome)
            if selected.size == 0:
                cache[key] = 0.0
                return 0.0

            clf = LogisticRegression(
                max_iter=300,
                class_weight="balanced",
                solver="liblinear",
                random_state=self.random_state,
            )
            clf.fit(X_train[:, selected], y_train)
            predictions = clf.predict(X_val[:, selected])
            macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)
            chi2_bonus = float(local_scores[selected].mean()) * 1e-6
            cache[key] = float(macro_f1 + chi2_bonus)
            return cache[key]
```

### الشرح

ده قلب الـ GA.

كل chromosome بتمثل subset من الـ features.

الكود بيعمل:

1. يحدد الـ selected features
2. يدرب `LogisticRegression`
3. يختبر على validation الداخلي
4. يحسب `macro_f1`
5. يضيف bonus صغير جدًا من `chi2`

يعني الـ GA هنا مش بتعتمد على random choice فقط،  
لكن بتقيس:

`هل الـ subset دي فعلاً تخلي التصنيف أفضل؟`

---

### GA Code 8: selection / crossover / mutation

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
        def tournament_select(
            population: list[np.ndarray], scores: list[float]
        ) -> np.ndarray:
            bracket_size = min(max(2, self.tournament_size), len(population))
            bracket = rng.choice(len(population), size=bracket_size, replace=False)
            winner = max(bracket, key=lambda idx: scores[idx])
            return population[winner]

        def crossover(parent_a: np.ndarray, parent_b: np.ndarray) -> np.ndarray:
            point = int(rng.integers(1, local_dim))
            child = np.concatenate([parent_a[:point], parent_b[point:]])
            return repair(child)

        def mutate(chromosome: np.ndarray) -> np.ndarray:
            mutated = chromosome.copy()
            mutation_mask = rng.random(local_dim) < self.mutation_rate
            mutated[mutation_mask] = 1 - mutated[mutation_mask]
            return repair(mutated)
```

### الشرح

دي العمليات الأساسية في أي Genetic Algorithm:

- `tournament_select`: اختيار أفضل parent من مجموعة صغيرة
- `crossover`: خلط parent A مع parent B
- `mutate`: تغيير بعض الجينات عشوائيًا

وفي الآخر `repair()` تضبط chromosome.

وده هو الجزء اللي بيدي الـ GA طبيعتها التطورية.

---

### GA Code 9: تشغيل الأجيال واختيار أفضل chromosome

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
        seed = np.zeros(local_dim, dtype=np.int8)
        seed[:target_k] = 1
        population = [seed] + [random_chromosome() for _ in range(self.population_size - 1)]

        for _ in range(self.generations):
            scores = [fitness(chromosome) for chromosome in population]
            elite_order = np.argsort(scores)[::-1]
            elite_count = max(2, self.population_size // 4)
            next_population = [population[idx].copy() for idx in elite_order[:elite_count]]

            while len(next_population) < self.population_size:
                parent_a = tournament_select(population, scores)
                parent_b = tournament_select(population, scores)
                child = crossover(parent_a, parent_b)
                child = mutate(child)
                next_population.append(child)

            population = next_population

        final_scores = [fitness(chromosome) for chromosome in population]
        best = population[int(np.argmax(final_scores))]

        support_mask = np.zeros(n_features, dtype=bool)
        support_mask[candidate_indices[np.flatnonzero(best)]] = True
        self.support_mask_ = support_mask
        return self
```

### الشرح

هنا الكود:

- يبدأ population أولية
- يكرر التطور لعدد `generations`
- يحتفظ بالـ elite
- يولد children
- يطبق mutation
- وفي النهاية يختار أفضل chromosome

بعدها يحول النتيجة إلى `support_mask_` حقيقية، والـ mask دي هي اللي تستخدم لاحقًا في الـ pipeline.

---

### GA Code 10: استدعاء الـ GA داخل الـ final training pipeline

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
    ga_selector = GeneticFeatureSelector(
        num_features=min(GA_K, feature_count),
        population_size=GA_POPULATION_SIZE,
        generations=GA_GENERATIONS,
        mutation_rate=GA_MUTATION_RATE,
        tournament_size=GA_TOURNAMENT_SIZE,
        candidate_pool_size=min(GA_CANDIDATE_POOL_SIZE, feature_count),
        random_state=RANDOM_STATE,
    )
    ga_selector.fit(X_tfidf, y)
```

### الشرح

ده الجزء اللي بيوصل class الـ GA بالـ training pipeline الفعلية.

اللي بيحصل:

- إنشاء `GeneticFeatureSelector`
- تمرير الـ hyperparameters
- تشغيل `fit` على TF-IDF matrix والـ labels

وده يثبت إن الـ GA **مدمجة رسميًا** داخل pipeline.

---

### GA Code 11: حفظ نتائج الـ GA داخل resources

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
    return {
        "vocabulary": dict(vectorizer.vocabulary_),
        "feature_count": int(feature_count),
        "heuristic_mask": heuristic_selector.get_support(),
        "ga_mask": ga_selector.get_support(),
        "heuristic_selected_count": int(heuristic_selector.get_support().sum()),
        "ga_selected_count": int(ga_selector.get_support().sum()),
    }
```

### الشرح

بعد الـ fit:

- المشروع بيخزن `ga_mask`
- وبيخزن `ga_selected_count`

وده معناه إن الـ GA output بقت جاهزة للاستخدام في:

- validation pipeline
- test pipeline
- المقارنة النهائية

---

### GA Code 12: الـ GA تدخل في loop التدريب الرسمي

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
```

### الشرح

وجود `ga` هنا جوه `feature_variants` معناه:

- الـ GA مش تجربة خارجية
- ولا ملف مستقل فقط
- لكنها variant رسمية زي baseline وheuristic

يعني كل موديل في الكاتالوج بيتجرب مع:

- baseline
- heuristic
- ga

---

### GA Code 13: تسجيل نتائج الـ GA في الـ summary النهائي

الكود ده من [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py):

```python
        "feature_selection": {
            "heuristic_k": HEURISTIC_K,
            "ga_k": GA_K,
            "ga_population_size": GA_POPULATION_SIZE,
            "ga_generations": GA_GENERATIONS,
            "ga_mutation_rate": GA_MUTATION_RATE,
            "heuristic_selected_count": train_val_resources["heuristic_selected_count"],
            "ga_selected_count": train_val_resources["ga_selected_count"],
            "best_heuristic_delta_f1_macro": float(
                comparison_df["heuristic_delta_f1_macro"].max()
            ),
            "best_ga_delta_f1_macro": float(comparison_df["ga_delta_f1_macro"].max()),
        },
```

### الشرح

الجزء ده بيثبت إن نتائج الـ GA متسجلة رسميًا في `best_model_summary.json`.

وده يشمل:

- إعدادات GA
- عدد الـ features المختارة
- أفضل delta في الأداء مقارنة بالـ baseline

يعني الـ GA:

- اتنفذت
- واتقيمت
- واتسجلت في artifacts النهائية

---

## 4. فرق مهم: الـ GA الرسمية الحالية vs السكربت القديم

## السكربت القديم

الكود ده من [code/feature_selection_ga.py](/d:/CVisonAI/project/code/feature_selection_ga.py):

```python
def fitness(chromosome):
    idx = np.where(chromosome == 1)[0]

    if len(idx) == 0:
        return 0

    sims = cosine_similarity(job_features[:, idx], resume_features[:, idx])
    return np.mean(np.max(sims, axis=1))


def genetic_algorithm():
    num_features = job_features.shape[1]
    population_size = 10
    generations = 5

    population = [np.random.randint(2, size=num_features) for _ in range(population_size)]
```

### الشرح

ده سكربت GA قديم وتجريبي.

الفرق بينه وبين النسخة الرسمية الحالية:

- بيعتمد على `cosine similarity`
- ما كانش داخل في `train_models.py`
- ما كانش بيتقارن رسميًا بـ baseline وheuristic
- وما كانش بيقيس classification performance بشكل كامل

---

## الخلاصة النهائية

### Baseline

- `TF-IDF` فقط
- بدون selector
- هي مرجع المقارنة

### Heuristic

- `TF-IDF + SelectKBest + chi2`
- اختيار مباشر لأفضل features
- يدخل في الـ pipeline باستخدام `FixedFeatureSelector`

### GA

- `TF-IDF + Genetic Algorithm`
- اختيار features عن طريق population وfitness وmutation وcrossover
- مدمجة رسميًا في الـ final training pipeline
- تقارن رسميًا مع baseline وheuristic

---

## جملة قصيرة للمناقشة

احنا في المشروع جرّبنا 3 feature variants: baseline بدون feature selection، heuristic باستخدام `SelectKBest` و`chi2`، وGA باستخدام `GeneticFeatureSelector`. الثلاثة دخلوا رسميًا في training pipeline وتمت المقارنة بينهم على نفس الموديلات ونفس الـ metrics.
