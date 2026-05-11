# Data Engineering, Preprocessing, and Dataset Building Explanation

الملف ده معمول لشرح جزء:

- `Data Engineering`
- `Preprocessing`
- `Dataset Building`
- `pairs and labels`

وده هو الجزء المناسب لـ `Member 2`.

الميزة هنا إن الملف **فيه الكود نفسه** داخل `code blocks`، وتحت كل جزء شرح واضح جدًا.

---

## 1. الفكرة العامة

قبل ما ندرّب أي موديل، كان لازم نجهز الداتا.

اللي اتعمل في المرحلة دي:

- تنظيف النصوص
- تحميل الـ jobs
- تحميل الـ resumes
- استخراج skills
- تحديد profile family
- بناء pairs بين الـ jobs والـ resumes
- إعطاء label لكل pair

المهم جدًا إن المشروع **ماكانش عنده labeled dataset جاهزة**، فإحنا بنينا dataset تدريب باستخدام:

- `TF-IDF similarity`
- `skill overlap`
- `profile family`

يعني الـ labels هنا:

- `weak labels`

---

## 2. preprocessing البسيط للنصوص

### Code 1: preprocessing engine

الكود ده من [code/engine/preprocessing.py](/d:/CVisonAI/project/code/engine/preprocessing.py):

```python
import re


def preprocess_text(text: str):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
```

### الشرح

ده أبسط شكل للتنظيف موجود في الـ engine.

اللي بيحصل:

1. تحويل النص إلى lowercase
2. حذف العلامات والرموز
3. توحيد المسافات
4. حذف المسافات الزائدة من البداية والنهاية

وده مهم لأن النصوص لو دخلت للموديلات وهي غير نظيفة:

- هتطلع features noisy
- وهيأثر على similarity
- وهيضعف التقييم

---

## 3. preprocessing المعاد استخدامها في الـ offline pipeline

### Code 2: preprocess_text في common.py

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
```

### الشرح

دي النسخة اللي الـ offline ML pipeline بتعتمد عليها فعليًا.

وهي نفس المنطق تقريبًا:

- lowercase
- remove punctuation
- normalize spaces

وجودها في `common.py` مهم لأن:

- أكثر من script تحتاجها
- مثل:
  - `prepare_dataset.py`
  - `train_models.py`
  - loading functions

---

## 4. Skills aliases

### Code 3: SKILL_ALIASES

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
SKILL_ALIASES: dict[str, list[str]] = {
    "flutter": ["flutter", "flutter sdk"],
    "dart": ["dart"],
    "react": ["react", "reactjs", "react.js"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vuejs", "vue.js"],
    "react native": ["react native", "react-native"],
    "node.js": ["node", "nodejs", "node.js", "node js"],
    "express": ["express", "expressjs"],
    "python": ["python", "py"],
    "java": ["java"],
    "c#": ["c#", "c sharp", "csharp"],
    "go": ["go", "golang"],
    "sql": ["sql"],
    "mongodb": ["mongodb", "mongo"],
    "firebase": ["firebase", "firestore"],
    "postgresql": ["postgresql", "postgres"],
    "git": ["git", "github", "gitlab", "bitbucket"],
    "docker": ["docker", "containerization"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "machine learning": ["machine learning"],
    "deep learning": ["deep learning"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision"],
}
```

### الشرح

الجزء ده مهم جدًا في data engineering.

ليه؟

لأن skill واحدة ممكن تتكتب بأكثر من شكل، مثل:

- `react`
- `reactjs`
- `react.js`

فالكود بيعرّف:

- `canonical skill`
- ومعاها aliases مختلفة

وده يخلي استخراج المهارات أدق.

---

## 5. استخراج المهارات من النص

### Code 4: extract_skills

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
def _normalize_for_skills(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+\#\.]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_skills(text: str) -> set[str]:
    normalized = _normalize_for_skills(text)
    token_set = set(normalized.split())
    found: set[str] = set()

    for canonical, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            alias_norm = _normalize_for_skills(alias)
            if not alias_norm:
                continue
            if " " in alias_norm:
                if f" {alias_norm} " in f" {normalized} ":
                    found.add(canonical)
                    break
            elif alias_norm in token_set:
                found.add(canonical)
                break

    return found
```

### الشرح

الجزء ده مسؤول عن skill extraction.

المنطق:

1. نطبع النص بشكل مناسب للـ skills
2. نحوله إلى tokens
3. نمر على كل skill وaliases الخاصة بها
4. لو skill موجودة في النص:
   - نضيف الاسم الـ canonical

مثال:

لو النص فيه:

- `reactjs`

الكود يسجلها:

- `react`

وده مهم جدًا لأن project matching ما بيعتمدش على text similarity فقط، لكنه يعتمد كمان على:

- skill overlap

---

## 6. تحديد profile family

### Code 5: infer_profile_family

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
def infer_profile_family(text: str, name_or_title: str = "") -> str:
    haystack = f"{name_or_title} {text}".lower()
    if any(term in haystack for term in ["power bi", "powerbi", "tableau", "data analyst", "data reporting", "business intelligence"]):
        return "data_analyst"
    if any(term in haystack for term in ["business analyst", "business system analyst", "bsa", "ba "]):
        return "business_analyst"
    if any(term in haystack for term in ["project manager", "program manager", "pmp"]):
        return "project_manager"
    if any(term in haystack for term in ["scrum master", "agile coach"]):
        return "scrum_master"
    if any(term in haystack for term in ["hadoop", "spark", "big data", "kafka"]):
        return "big_data_engineer"
    if any(term in haystack for term in ["java developer", "j2ee", "java programmer", "spring", "hibernate"]):
        return "java_developer"
    if any(term in haystack for term in ["qa analyst", "quality analyst", "tester", "testing"]):
        return "qa_testing"
    return "unknown"
```

### الشرح

الجزء ده مسؤول عن تحديد الـ `profile family`.

مثال:

- لو النص فيه `power bi` أو `tableau`
  - غالبًا `data_analyst`
- لو فيه `project manager` أو `pmp`
  - غالبًا `project_manager`

وده مهم لأن الـ labels في المشروع مبنية جزئيًا على:

- family compatibility

يعني CV من عائلة `data_analyst` أقرب غالبًا لـ job من نفس العائلة.

---

## 7. تحميل الـ jobs

### Code 6: load_jobs

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
def load_jobs() -> list[JobRecord]:
    jobs_df = pd.read_csv(JOBS_CSV)
    jobs_df.columns = [str(col).replace("\ufeff", "").strip() for col in jobs_df.columns]

    title_col = "Job Title" if "Job Title" in jobs_df.columns else jobs_df.columns[0]
    desc_col = "Description" if "Description" in jobs_df.columns else jobs_df.columns[1]

    jobs: list[JobRecord] = []
    for idx, row in jobs_df.iterrows():
        title = str(row.get(title_col, "") or "").strip()
        description = str(row.get(desc_col, "") or "").strip()
        combined = f"{title}. {description}".strip()
        if not title and not description:
            continue
        cleaned = preprocess_text(combined)
        if not cleaned:
            continue
        jobs.append(
            JobRecord(
                job_id=idx,
                job_title=title or f"Job {idx}",
                job_text=combined,
                cleaned_text=cleaned,
                skills=extract_skills(combined),
                family=infer_profile_family(combined, title),
            )
        )
    return jobs
```

### الشرح

الجزء ده بيقرأ الـ job descriptions من:

- `data/job_descriptions/data.csv`

بعدها:

- يحدد اسم عمود الـ title
- يحدد عمود الـ description
- يجمعهم مع بعض
- ينظف النص
- يستخرج skills
- يحدد family

وفي الآخر كل job تتحول إلى `JobRecord` منظم.

يعني loading هنا مش مجرد قراءة CSV، لكنه:

- parsing
- cleaning
- skill extraction
- family inference

---

## 8. تحميل الـ resumes

### Code 7: load_resumes

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
def load_resumes() -> list[ResumeRecord]:
    resumes: list[ResumeRecord] = []
    for idx, path in enumerate(sorted(RESUMES_DIR.glob("*.txt"))):
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        lower_text = text.lower()
        if path.stem.lower() == "data" or lower_text.startswith("job title description"):
            continue
        cleaned = preprocess_text(text)
        if not cleaned:
            continue
        resumes.append(
            ResumeRecord(
                resume_id=idx,
                resume_name=path.stem,
                resume_text=text,
                cleaned_text=cleaned,
                skills=extract_skills(text),
                family=infer_profile_family(text, path.stem),
            )
        )
    return resumes
```

### الشرح

هنا الكود بيقرأ الـ resumes من:

- `results/processed_resumes/*.txt`

وبعدها:

- يقرأ النص
- يستبعد أي ملف غير مناسب
- ينظف النص
- يستخرج skills
- يحدد family

وفي الآخر كل resume تتحول إلى `ResumeRecord`.

يعني الـ resumes والـ jobs بيتحولوا لنفس الشكل المنظم تقريبًا، وده يسهل المقارنة بينهم.

---

## 9. حساب skill overlap

### Code 8: compute_skill_overlap

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
def compute_skill_overlap(left: set[str], right: set[str]) -> int:
    return len(left & right)
```

### الشرح

دي function بسيطة جدًا لكنها مهمة جدًا.

هي بتحسب:

- عدد المهارات المشتركة بين job وresume

وده بيدخل بعد كده في:

- اختيار positive pairs
- اختيار negative pairs
- weak labeling

---

## 10. تكوين pair_text

### Code 9: make_pair_text

الكود ده من [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py):

```python
def make_pair_text(job_title: str, job_text: str, resume_text: str) -> str:
    job_excerpt = job_text[:MAX_JOB_CHARS]
    resume_excerpt = resume_text[:MAX_RESUME_CHARS]
    return (
        f"job_title: {job_title} "
        f"job_description: {job_excerpt} "
        f"[SEP] resume: {resume_excerpt}"
    )
```

### الشرح

الـ model في التدريب ما بتاخدش job لوحدها أو resume لوحدها.

لكن بتاخد pair text موحد بالشكل:

```text
job_title: ...
job_description: ...
[SEP] resume: ...
```

وده مهم لأنه يدي الموديل نص واحد يمثل العلاقة بين الطرفين.

---

## 11. اختيار الـ positive pairs

### Code 10: select_positive_indices

الكود ده من [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py):

```python
def select_positive_indices(
    similarities: np.ndarray,
    overlap_counts: list[int],
    limit: int,
    job_family: str,
    resume_families: list[str],
) -> list[int]:
    ranked = list(np.argsort(similarities)[::-1])
    upper_threshold = float(np.quantile(similarities, 0.75))
    selected: list[int] = []
    compatible_families = {job_family}
    if job_family in {"data_analyst", "business_analyst"}:
        compatible_families.update({"data_analyst", "business_analyst"})

    for idx in ranked[:TOP_CANDIDATE_SCAN]:
        if (
            similarities[idx] >= upper_threshold
            and overlap_counts[idx] > 0
            and resume_families[idx] in compatible_families
        ):
            selected.append(int(idx))
        if len(selected) == limit:
            return selected

    for idx in ranked[:TOP_CANDIDATE_SCAN]:
        if (
            similarities[idx] >= upper_threshold
            and overlap_counts[idx] > 0
            and idx not in selected
        ):
            selected.append(int(idx))
        if len(selected) == limit:
            return selected

    if not selected and ranked:
        selected.append(int(ranked[0]))

    return selected[:limit]
```

### الشرح

الجزء ده مسؤول عن اختيار الـ positive pairs.

لكي تعتبر الـ pair positive غالبًا لازم:

- similarity تكون عالية
- skill overlap > 0
- resume family تكون متوافقة مع job family

يعني الإيجابي هنا مش عشوائي، لكنه مبني على 3 إشارات:

- `TF-IDF similarity`
- `skill overlap`
- `family compatibility`

وده هو أساس الـ weak labeling الإيجابي.

---

## 12. اختيار الـ negative pairs

### Code 11: select_negative_indices

الكود ده من [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py):

```python
def select_negative_indices(
    similarities: np.ndarray,
    overlap_counts: list[int],
    excluded: set[int],
    limit: int,
    job_family: str,
    resume_families: list[str],
) -> list[int]:
    ranked_desc = list(np.argsort(similarities)[::-1])
    ranked_asc = list(np.argsort(similarities))
    lower_threshold = float(np.quantile(similarities, 0.25))
    median_threshold = float(np.quantile(similarities, 0.50))
    selected: list[int] = []
    compatible_families = {job_family}
    if job_family in {"data_analyst", "business_analyst"}:
        compatible_families.update({"data_analyst", "business_analyst"})

    # Hard negatives: relatively similar resumes, but from the wrong family.
    for idx in ranked_desc[: max(TOP_CANDIDATE_SCAN * 2, limit * 4)]:
        if idx in excluded:
            continue
        if (
            similarities[idx] >= median_threshold
            and overlap_counts[idx] > 0
            and resume_families[idx] not in compatible_families
        ):
            selected.append(int(idx))
        if len(selected) == limit:
            return selected

    for idx in ranked_desc[: max(TOP_CANDIDATE_SCAN * 2, limit * 4)]:
        if idx in excluded:
            continue
        if (
            similarities[idx] >= median_threshold
            and resume_families[idx] not in compatible_families
        ):
            selected.append(int(idx))
        if len(selected) == limit:
            return selected

    # Easy negatives remain as fallback to keep label diversity.
    for idx in ranked_asc[:TOP_CANDIDATE_SCAN]:
        if idx in excluded:
            continue
        if similarities[idx] <= lower_threshold and overlap_counts[idx] == 0:
            selected.append(int(idx))
        if len(selected) == limit:
            return selected

    for idx in ranked_asc[:TOP_CANDIDATE_SCAN]:
        if idx in excluded:
            continue
        if similarities[idx] <= lower_threshold:
            selected.append(int(idx))
        if len(selected) == limit:
            return selected

    return selected[:limit]
```

### الشرح

الجزء ده مسؤول عن اختيار الـ negative pairs.

والفكرة هنا ذكية جدًا، لأنه لا يختار negatives من نوع واحد فقط.

### أول نوع: Hard Negatives

حالات:

- similarity معقولة أو عالية
- وربما skill overlap موجود
- لكن family مختلفة

وده مهم لأن الـ hard negatives أصعب، وتخلي الموديل يتعلم الفرق الحقيقي.

### ثاني نوع: Easy Negatives

حالات:

- similarity منخفضة
- overlap قليل أو صفر

وده fallback لضمان تنوع الـ labels.

إذن المشروع لا يبني negatives بشكل ساذج، لكنه يبني:

- hard negatives
- plus fallback easy negatives

---

## 13. بناء الـ dataset نفسها

### Code 12: build_dataset

الكود ده من [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py):

```python
def build_dataset() -> pd.DataFrame:
    jobs = load_jobs()
    resumes = load_resumes()

    if not jobs:
        raise RuntimeError("No jobs found in data/job_descriptions/data.csv")
    if not resumes:
        raise RuntimeError("No resumes found in results/processed_resumes/*.txt")

    vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
    corpus = [job.cleaned_text for job in jobs] + [resume.cleaned_text for resume in resumes]
    tfidf = vectorizer.fit_transform(corpus)
    job_matrix = tfidf[: len(jobs)]
    resume_matrix = tfidf[len(jobs) :]
    similarity_matrix = cosine_similarity(job_matrix, resume_matrix)
    resume_families = [resume.family for resume in resumes]
```

### الشرح

الجزء ده يبدأ ببناء الـ dataset فعلًا.

الخطوات:

1. تحميل jobs
2. تحميل resumes
3. بناء `TF-IDF` على corpus كامل
4. فصل matrix للوظائف ومصفوفة للسير الذاتية
5. حساب `cosine similarity`

يعني المشروع بيبني matrix similarity بين:

- كل job
- وكل resume

وده الأساس اللي عليه هيبدأ اختيار الـ pairs.

---

### Code 13: تكوين records

الكود ده من [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py):

```python
    records: list[dict[str, object]] = []
    pair_id = 0
    for job_index, job in enumerate(jobs):
        similarities = similarity_matrix[job_index]
        overlap_counts = [compute_skill_overlap(job.skills, resume.skills) for resume in resumes]

        positive_indices = select_positive_indices(
            similarities=similarities,
            overlap_counts=overlap_counts,
            limit=TOP_POSITIVES_PER_JOB,
            job_family=job.family,
            resume_families=resume_families,
        )
        negative_indices = select_negative_indices(
            similarities=similarities,
            overlap_counts=overlap_counts,
            excluded=set(positive_indices),
            limit=TOP_NEGATIVES_PER_JOB,
            job_family=job.family,
            resume_families=resume_families,
        )
```

### الشرح

هنا لكل job:

- الكود يجيب similarities مع كل resumes
- يحسب skill overlap مع كل resume
- يختار positives
- يختار negatives

يعني الـ dataset ما بتتبنيش pair-by-pair يدوي، لكن آليًا وبشكل systematic.

---

### Code 14: شكل كل record

الكود ده من [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py):

```python
        for label, indices in ((1, positive_indices), (0, negative_indices)):
            for resume_index in indices:
                resume = resumes[resume_index]
                records.append(
                    {
                        "pair_id": pair_id,
                        "job_id": job.job_id,
                        "job_title": job.job_title,
                        "resume_id": resume.resume_id,
                        "resume_name": resume.resume_name,
                        "job_family": job.family,
                        "resume_family": resume.family,
                        "pair_text": make_pair_text(
                            job.job_title,
                            job.cleaned_text,
                            resume.cleaned_text,
                        ),
                        "tfidf_similarity": float(similarities[resume_index]),
                        "skill_overlap_count": int(overlap_counts[resume_index]),
                        "labeling_strategy": (
                            "positive_top_match" if label == 1 else "negative_hard_or_fallback"
                        ),
                        "label": int(label),
                    }
                )
                pair_id += 1
```

### الشرح

ده شكل كل row في الـ dataset.

كل pair تحتوي على:

- IDs
- titles
- families
- pair_text
- tfidf similarity
- skill overlap count
- labeling strategy
- label

وده ممتاز لأن الـ dataset النهائية ليست فقط نصوص، لكنها تحتوي metadata تساعد في التتبع والتحليل.

---

## 14. تقسيم الـ dataset إلى train / validation / test

### Code 15: stratified_split

الكود ده من [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py):

```python
def stratified_split(dataset: pd.DataFrame) -> pd.DataFrame:
    train_df, holdout_df = train_test_split(
        dataset,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=dataset["label"],
    )
    validation_df, test_df = train_test_split(
        holdout_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=holdout_df["label"],
    )

    train_df = train_df.assign(split="train")
    validation_df = validation_df.assign(split="validation")
    test_df = test_df.assign(split="test")

    return pd.concat([train_df, validation_df, test_df], ignore_index=True)
```

### الشرح

بعد بناء dataset، الكود يقسمها إلى:

- `70% train`
- `15% validation`
- `15% test`

والأهم إنه يستخدم:

- `stratify=dataset["label"]`

يعني يحافظ على توازن الـ positive والـ negative بين splits.

وده شيء مهم جدًا في Machine Learning.

---

## 15. حفظ الـ dataset والـ summary

### Code 16: main

الكود ده من [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py):

```python
def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare weak-labeled CV/job pairs for offline ML.")
    parser.parse_args()

    ensure_output_dirs()

    dataset, jobs, resumes = build_dataset()
    dataset = stratified_split(dataset)
    dataset.to_csv(WEAK_LABEL_DATASET_CSV, index=False)

    summary = {
        "jobs_count": len(jobs),
        "resumes_count": len(resumes),
        "pairs_count": int(len(dataset)),
        "positive_pairs": int((dataset["label"] == 1).sum()),
        "negative_pairs": int((dataset["label"] == 0).sum()),
        "splits": {
            split: int(count)
            for split, count in dataset["split"].value_counts().sort_index().items()
        },
        "labeling_strategy": "hard_negatives_plus_skill_overlap",
    }
    dump_json(DATASET_SUMMARY_JSON, summary)
```

### الشرح

الجزء ده بيعمل 3 حاجات مهمة:

1. يبني الـ dataset
2. يقسمها
3. يحفظ:
   - dataset نفسها كـ CSV
   - summary كـ JSON

وده يخلي نتائج data engineering موثقة وواضحة.

---

## 16. النتائج الحالية الرسمية

### من [results/analysis/dataset_summary.json](/d:/CVisonAI/project/results/analysis/dataset_summary.json)

```json
{
  "jobs_count": 521,
  "resumes_count": 223,
  "pairs_count": 2811,
  "positive_pairs": 1248,
  "negative_pairs": 1563,
  "splits": {
    "test": 422,
    "train": 1967,
    "validation": 422
  },
  "labeling_strategy": "hard_negatives_plus_skill_overlap"
}
```

### الشرح

دي أهم الأرقام اللي `Member 2` يقولها:

- Jobs: `521`
- Resumes: `223`
- Total Pairs: `2811`
- Positive Pairs: `1248`
- Negative Pairs: `1563`
- Train: `1967`
- Validation: `422`
- Test: `422`

---

## 17. أهم الملفات اللي Member 2 يذاكرها

- [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py)
- [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py)
- [code/engine/preprocessing.py](/d:/CVisonAI/project/code/engine/preprocessing.py)
- [results/analysis/dataset_summary.json](/d:/CVisonAI/project/results/analysis/dataset_summary.json)

---

## 18. أهم جمل تتقال في المناقشة

### الجملة الأساسية

لأن ماكانش عندنا labeled dataset جاهزة، بنينا dataset تدريب باستخدام weak labeling مبني على TF-IDF similarity وskill overlap وprofile family.

### جملة أقوى شوية

مرحلة data engineering في المشروع لم تكن مجرد cleaning فقط، لكنها شملت تحميل الـ jobs والـ resumes، استخراج skills، تحديد profile family، حساب similarity، وبناء weak-labeled dataset متوازنة نسبيًا لاستخدامها في التدريب والتقييم.
