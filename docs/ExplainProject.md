# ExplainProject.md

## 1. Project Idea

### Project Name
CVisionAI

### Main Objective
Build an AI system that matches CVs with job descriptions using:

- text preprocessing
- TF-IDF features
- feature selection
- machine learning models
- ensemble learning
- explainable AI
- API-based usage

### One-line Explanation for Discussion
This project takes a CV and a job description, converts both into machine-readable text features, compares them using ML and scoring logic, then returns a final match score with an explanation of why the match is strong or weak.

## 2. Project Requirements vs What Was Implemented

### Requirement 1: Data Engineering & Feature Selection

#### المطلوب

- Clean and preprocess data
- Convert text to TF-IDF
- Feature selection:
  - Heuristic
  - Genetic Algorithm
- Compare performance before and after feature selection

#### what we implemented

Implemented well:

- text preprocessing
- loading resumes and jobs
- TF-IDF conversion
- heuristic feature selection
- before/after comparison using validation metrics

Also implemented:

- Genetic Algorithm is now integrated into the final offline ML training pipeline and is evaluated as an official feature-selection variant beside baseline and heuristic

#### files related to this requirement

- [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py)
- [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py)
- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)
- [code/engine/preprocessing.py](/d:/CVisonAI/project/code/engine/preprocessing.py)
- [code/feature_selection_ga.py](/d:/CVisonAI/project/code/feature_selection_ga.py)
- [code/feature_selection_heuristic.py](/d:/CVisonAI/project/code/feature_selection_heuristic.py)
- [results/analysis/feature_selection_comparison.csv](/d:/CVisonAI/project/results/analysis/feature_selection_comparison.csv)

#### detailed explanation

1. Text preprocessing happens in two places:
- a lightweight version in [code/engine/preprocessing.py](/d:/CVisonAI/project/code/engine/preprocessing.py)
- and a reusable offline version in [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py)

The preprocessing logic is:

- lowercase text
- remove punctuation and symbols
- normalize whitespace

This makes the resume text and job text cleaner before feature extraction.

2. Jobs and resumes are loaded in [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py).

The code:

- reads jobs from `data/job_descriptions/data.csv`
- reads processed resumes from `results/processed_resumes/*.txt`
- extracts skills from text
- infers a profile family such as `data_analyst`, `business_analyst`, `project_manager`

This is important because the project does not rely only on raw text similarity; it also uses profile family and skill overlap while building labels.

3. Weak-labeled dataset generation is done in [offline_ml/prepare_dataset.py](/d:/CVisonAI/project/offline_ml/prepare_dataset.py).

This is one of the most important files in the project.

What it does:

- vectorizes jobs and resumes using TF-IDF
- computes cosine similarity between every job and every resume
- computes skill overlap between each pair
- selects positive examples
- selects negative examples, including hard negatives
- creates a dataset of `(job, resume)` pairs with labels

Why this is important:

- There was no clean human-labeled dataset available in the repository
- So the project created a training dataset using heuristic labeling

Current dataset summary from [results/analysis/dataset_summary.json](/d:/CVisonAI/project/results/analysis/dataset_summary.json):

- Jobs: 521
- Resumes: 223
- Pairs: 2811
- Positive pairs: 1248
- Negative pairs: 1563

4. TF-IDF conversion in the training pipeline is implemented in [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py).

The vectorizer settings are:

- `stop_words="english"`
- `max_features=1500`
- `ngram_range=(1, 1)`
- `min_df=2`

These settings are controlled partly through [offline_ml/config.py](/d:/CVisonAI/project/offline_ml/config.py), especially:

- `VECTOR_MAX_FEATURES = 1500`

5. Heuristic feature selection is implemented in the final ML pipeline using:

- `SelectKBest`
- `chi2`
- `HEURISTIC_K = 400`

This means the system tests:

- baseline TF-IDF features
- heuristic selected top-k features

6. Feature selection comparison is stored in:

- [results/analysis/feature_selection_comparison.csv](/d:/CVisonAI/project/results/analysis/feature_selection_comparison.csv)

Important observation:

- heuristic feature selection did not improve the best model in the final comparison
- the best delta in macro F1 was negative

That means we can say in the discussion:

The project tested feature selection seriously, but the baseline features were stronger than the heuristic top-k reduced features on this dataset.

7. Genetic Algorithm

The original GA experiment exists in [code/feature_selection_ga.py](/d:/CVisonAI/project/code/feature_selection_ga.py), and the final integrated GA selector is now implemented inside the official training pipeline through:

- [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py)
- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)

What it does in the final pipeline:

- starts from TF-IDF features
- filters a candidate pool of strong features
- runs a small genetic algorithm
- scores chromosomes using classification quality
- produces a final selected feature mask
- evaluates that mask exactly like `baseline` and `heuristic`

Important honesty point for discussion:

- GA is now fully integrated into the final training pipeline
- but on the current dataset, it did not outperform the baseline or heuristic variant

### Requirement 2: Modeling & Ensemble

#### المطلوب

- Random Forest
- Gradient Boosting
- SVM
- Voting Ensemble
- Stacking Ensemble

#### what we implemented

Implemented clearly and strongly.

#### files related to this requirement

- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)
- [offline_ml/config.py](/d:/CVisonAI/project/offline_ml/config.py)
- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)
- [results/analysis/best_model_summary.json](/d:/CVisonAI/project/results/analysis/best_model_summary.json)
- [results/analysis/models/best_single_model.joblib](/d:/CVisonAI/project/results/analysis/models/best_single_model.joblib)
- [results/analysis/models/best_ensemble_model.joblib](/d:/CVisonAI/project/results/analysis/models/best_ensemble_model.joblib)
- [results/analysis/models/best_tree_model.joblib](/d:/CVisonAI/project/results/analysis/models/best_tree_model.joblib)

#### detailed explanation

The full model catalog is defined inside [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py).

The models used are:

- `RandomForestClassifier`
- `GradientBoostingClassifier`
- `SVC`
- `VotingClassifier` with soft voting
- `StackingClassifier` with logistic regression as the meta-model

The pipeline structure is:

1. TF-IDF
2. optional feature selector
3. dense transformer
4. classifier

This means every model is trained on the same feature pipeline, which makes comparison fair.

The training flow is:

1. load weak-labeled dataset
2. split into train, validation, test
3. train each model on train
4. evaluate on validation
5. retrain on train + validation
6. evaluate on test
7. save metrics and best models

Why validation is important:

- validation is used to choose the best model
- test is used only for final reporting

This is a correct ML evaluation pattern.

#### final model results

From [results/analysis/best_model_summary.json](/d:/CVisonAI/project/results/analysis/best_model_summary.json):

- Best single model: `random_forest`
- Best ensemble model: `soft_voting`
- Best tree model for SHAP: `random_forest`

Best test macro F1 scores:

- Best single: `0.9121`
- Best ensemble: `0.9145`

What this means in discussion:

- Ensemble slightly outperformed the best single model
- This satisfies the requirement that model combination should be tested and compared

### Requirement 3: Explainability

#### المطلوب

- LIME for local explanation
- SHAP for global explanation
- Explain why the system predicts `MATCH` or `NOT MATCH`
- show important words/features

#### what we implemented

Implemented in two layers:

1. offline explainability using LIME and SHAP
2. online lightweight XAI in API responses

#### files related to this requirement

- [offline_ml/explain_models.py](/d:/CVisonAI/project/offline_ml/explain_models.py)
- [code/app.py](/d:/CVisonAI/project/code/app.py)
- [results/analysis/lime_positive.html](/d:/CVisonAI/project/results/analysis/lime_positive.html)
- [results/analysis/lime_negative.html](/d:/CVisonAI/project/results/analysis/lime_negative.html)
- [results/analysis/shap_summary.png](/d:/CVisonAI/project/results/analysis/shap_summary.png)
- [results/analysis/shap_top_features.json](/d:/CVisonAI/project/results/analysis/shap_top_features.json)

#### detailed explanation

1. LIME

In [offline_ml/explain_models.py](/d:/CVisonAI/project/offline_ml/explain_models.py), the code:

- loads the best single model
- finds one strong positive test case
- finds one strong negative test case
- applies `LimeTextExplainer`
- saves two HTML files

This gives local explanation for individual examples.

What to say in discussion:

LIME answers the question:

Why did the model classify this specific CV-job pair as match or not match?

2. SHAP

In the same file, the code:

- loads the best tree model
- extracts TF-IDF features from test data
- applies `TreeExplainer`
- generates a SHAP summary plot
- saves top global features

This gives global explanation.

What to say in discussion:

SHAP answers the question:

Which features are most influential overall across many examples?

3. API XAI

Originally, LIME and SHAP existed only as offline artifacts.
We also added direct XAI into the API response in [code/app.py](/d:/CVisonAI/project/code/app.py).

The `xai` and `explainability` objects now include:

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

This makes explainability visible to the user in real time.

4. How the API explanation works

Inside [code/app.py](/d:/CVisonAI/project/code/app.py):

- `_compute_keyword_explanation` extracts important shared and missing keywords
- `_build_explainability` builds a human-readable explanation package
- `_analyze_legacy` and `_analyze` attach this explanation to the response

So the system now has:

- offline scientific XAI
- online practical XAI

### Requirement 4: Evaluation & Dashboard

#### المطلوب

- Accuracy
- F1-score
- Compare before/after feature selection
- Compare single model vs ensemble
- Dashboard

#### what we implemented

Implemented well:

- accuracy
- precision
- recall
- macro F1
- single vs ensemble comparison
- before/after heuristic feature selection comparison
- manual benchmark comparison

Not fully implemented:

- no Streamlit dashboard exists in the current codebase

#### files related to this requirement

- [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py)
- [offline_ml/train_models.py](/d:/CVisonAI/project/offline_ml/train_models.py)
- [offline_ml/run_manual_benchmark.py](/d:/CVisonAI/project/offline_ml/run_manual_benchmark.py)
- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)
- [results/analysis/feature_selection_comparison.csv](/d:/CVisonAI/project/results/analysis/feature_selection_comparison.csv)
- [results/analysis/benchmark_metrics.csv](/d:/CVisonAI/project/results/analysis/benchmark_metrics.csv)
- [results/analysis/benchmark_summary.json](/d:/CVisonAI/project/results/analysis/benchmark_summary.json)

#### detailed explanation

1. Metrics

Metrics are computed in [offline_ml/common.py](/d:/CVisonAI/project/offline_ml/common.py) using:

- accuracy
- precision
- recall
- macro F1

Why macro F1 matters:

- because it handles both classes fairly
- especially useful when positives and negatives are not exactly balanced

2. Single vs ensemble

This comparison is saved in:

- [results/analysis/model_metrics.csv](/d:/CVisonAI/project/results/analysis/model_metrics.csv)

We can say:

- We trained multiple single models
- We trained multiple ensemble models
- Then we selected the best based on validation macro F1

3. Feature selection comparison

This comparison is saved in:

- [results/analysis/feature_selection_comparison.csv](/d:/CVisonAI/project/results/analysis/feature_selection_comparison.csv)

The result showed:

- feature reduction did not improve the best model on this dataset

This is still a valid research result because comparison itself is the requirement.

4. Manual benchmark

We built an additional benchmark in [offline_ml/run_manual_benchmark.py](/d:/CVisonAI/project/offline_ml/run_manual_benchmark.py).

What it does:

- loads manually selected benchmark pairs
- runs old scoring
- runs new ensemble-based scoring
- compares both

Current benchmark result from [results/analysis/benchmark_summary.json](/d:/CVisonAI/project/results/analysis/benchmark_summary.json):

- Old macro F1: `0.3333`
- New macro F1: `0.5238`
- Improvement: `0.1905`

What this means:

- the newer scoring pipeline is substantially better than the old scoring approach on the benchmark set

5. Dashboard

This is the main missing point in the current repository.

What exists:

- FastAPI API
- test scripts
- explainability in JSON response

What does not exist:

- no `streamlit` app file
- no visual dashboard page for scores, SHAP, or feature importance

So this requirement is only partially satisfied through API output, not through a dashboard.

## 3. Full Project Flow from Start to End

This is the best section to memorize for the discussion.

### Step 1: Collect raw data

Raw data comes from:

- job descriptions in `data/job_descriptions/data.csv`
- resumes extracted into text files under `results/processed_resumes/`

### Step 2: Clean text

The project lowercases text, removes punctuation, and normalizes spaces.

Goal:

- reduce noise
- make vectorization and skill extraction more reliable

### Step 3: Extract skills and infer profile family

The project detects important skills such as:

- Python
- SQL
- Docker
- AWS
- Power BI
- Tableau
- NLP
- Machine Learning

Then it tries to infer a family label such as:

- data analyst
- business analyst
- java developer
- project manager

This improves dataset quality when generating positive and negative pairs.

### Step 4: Build weak-labeled pair dataset

For each job:

- compute TF-IDF similarity to all resumes
- compute skill overlap
- choose top likely resumes as positive matches
- choose hard negatives and easy negatives

This creates a labeled training dataset.

### Step 5: Split data

The dataset is split into:

- train
- validation
- test

This prevents reporting biased results.

### Step 6: Train multiple models

Each candidate model is trained on:

- baseline TF-IDF features
- heuristic selected features

Models are then compared on validation and test.

### Step 7: Save best models

Three important models are saved:

- best single model
- best ensemble model
- best tree model

The best tree model is mainly used for SHAP.

### Step 8: Build explainability artifacts

After training:

- LIME explains one positive case and one negative case
- SHAP explains overall feature importance

### Step 9: Expose the system as an API

The API accepts:

- raw text input
- or uploaded CV files

It extracts text, computes scores, and returns:

- lexical score
- semantic score
- skills score
- experience score
- final score
- recommendation
- XAI explanation

### Step 10: Compare old system vs new system

The benchmark script proves that the improved pipeline performs much better than the legacy scoring approach.

## 4. Detailed Code Explanation by Module

### A. `offline_ml/config.py`

Purpose:

- central configuration file
- defines paths and constants

Important variables:

- `VECTOR_MAX_FEATURES = 1500`
- `HEURISTIC_K = 400`
- `RANDOM_STATE = 42`
- output paths for metrics, models, benchmark, SHAP, and LIME

Why this file matters:

- it makes the pipeline configurable and modular

### B. `offline_ml/common.py`

Purpose:

- shared utilities

Important functions:

- `preprocess_text`
- `extract_skills`
- `infer_profile_family`
- `load_jobs`
- `load_resumes`
- `make_pair_text`
- `compute_metrics`
- `write_delivery_report`

Why this file matters:

- it is the backbone utility layer for the offline ML pipeline

### C. `offline_ml/prepare_dataset.py`

Purpose:

- generate the training dataset

Most important logic:

- `select_positive_indices`
- `select_negative_indices`
- `build_dataset`
- `stratified_split`

Why this file matters:

- without this file, there is no labeled training data

### D. `offline_ml/train_models.py`

Purpose:

- train and compare all machine learning models

Most important logic:

- `build_vectorizer`
- `build_model_catalog`
- `build_pipeline`
- `evaluate_pipeline`
- `summarize_feature_selection`

Why this file matters:

- this is the core ML experimentation file

### E. `offline_ml/explain_models.py`

Purpose:

- generate LIME and SHAP outputs

Why this file matters:

- it satisfies the explainable AI requirement scientifically

### F. `offline_ml/run_manual_benchmark.py`

Purpose:

- prove that the new scoring system is better than the old one

Why this file matters:

- it gives a stronger practical evaluation story in the discussion

### G. `code/app.py`

Purpose:

- production-style API layer

What it handles:

- JSON input
- file upload
- PDF and DOCX text extraction
- lexical score
- semantic score
- skills matching
- experience estimation
- final hybrid score
- explainability response

Why this file matters:

- this is the user-facing system
- if someone asks “where is the final usable system?”, the answer is this file

### H. `code/engine/preprocessing.py`

Purpose:

- simple preprocessing helper

Why it matters:

- keeps text normalization consistent for API-side scoring

### I. `code/engine/semantic.py`

Purpose:

- compute semantic similarity using `SentenceTransformer("all-MiniLM-L6-v2")`

Why it matters:

- lexical matching alone misses meaning
- semantic similarity helps detect concept-level similarity

## 5. What the API Does Internally

When the user sends a request to `/analyze`:

1. the API validates `cv_text` and `job_text`
2. it preprocesses the two texts
3. it computes lexical score using TF-IDF cosine similarity
4. it computes semantic score using sentence embeddings
5. it extracts matched and missing skills
6. it computes experience score
7. it builds a legacy human-readable score
8. it tries to use the trained ensemble model
9. it combines ensemble score and diagnostic scores into a hybrid final score
10. it returns the full response including XAI

When the user sends a request to `/analyze-upload`:

1. the API reads the uploaded file
2. if PDF, it extracts text with `pdfplumber`
3. if DOCX, it extracts text with `python-docx`
4. then it runs the same analysis pipeline as `/analyze`

## 6. Current Quantitative Results

### Dataset

- Jobs: 521
- Resumes: 223
- Weak-labeled pairs: 2811

### Best model results

- Best single model: Random Forest
- Best ensemble model: Soft Voting
- Best single test macro F1: `0.9121`
- Best ensemble test macro F1: `0.9145`

### Feature selection result

- Heuristic feature selection did not beat baseline on the best run

### Benchmark result

- Old scoring macro F1: `0.3333`
- New scoring macro F1: `0.5238`
- Improvement: `0.1905`

## 7. What Is Strong in This Project

These are strong points you should mention confidently:

- The project is modular
- It has a full offline ML pipeline
- It compares multiple classical ML models
- It uses ensemble learning
- It evaluates with real metrics
- It includes both local and global XAI
- It exposes a practical API for real use
- It has a benchmark that shows improvement over an older approach

## 8. Honest Gaps You Should Mention If Asked

Be honest here. This actually makes the discussion stronger.

### Gap 1
Genetic Algorithm is integrated, but it still did not beat the baseline on the current dataset.

### Gap 2
There is no Streamlit dashboard in the current repository.

### Gap 3
The training labels are weak labels, not fully human-annotated ground truth.

### Gap 4
Some old `code/engine/` scripts appear incomplete or mid-refactor, while the final usable system is concentrated in `offline_ml/` and `code/app.py`.

## 9. Best Way to Explain the Project Tomorrow

You can say it like this:

1. We started with the problem of matching CVs to job descriptions automatically.
2. First, we cleaned and normalized the text.
3. Then we converted job and CV text into TF-IDF features.
4. Because we did not have a perfect labeled dataset, we built a weak-labeled pair dataset using TF-IDF similarity, skill overlap, and profile family rules.
5. After that, we trained multiple models: Random Forest, Gradient Boosting, and SVM.
6. We also trained ensemble models using soft voting and stacking.
7. We compared baseline features against heuristic feature selection.
8. The best ensemble slightly outperformed the best single model.
9. For explainability, we used LIME for local explanations and SHAP for global feature importance.
10. Finally, we deployed the system through a FastAPI API that returns not only the score, but also explainability in the response.

## 10. Suggested Viva Questions and Answers

### Why did you use TF-IDF?

Because it converts text into numerical features while emphasizing important terms and reducing the effect of very common words.

### Why did you use multiple models?

To compare different learning behaviors and choose the best model empirically instead of assuming one algorithm is best.

### Why use ensemble learning?

Because combining multiple models can improve robustness and performance by reducing the weakness of any single model.

### Why use macro F1?

Because it balances evaluation across both classes and is more informative than accuracy alone, especially when class distribution is not perfectly balanced.

### Why is the dataset weak-labeled?

Because there was no fully labeled CV-job matching dataset in the repository, so we generated training labels using TF-IDF similarity, skill overlap, and family-based heuristics.

### What does SHAP give you?

SHAP gives global feature importance and helps explain which words or features influence the model most overall.

### What does LIME give you?

LIME explains individual predictions and shows why one specific CV-job pair was predicted as match or not match.

### Why is the API useful?

Because it turns the project from an offline experiment into a usable application that can accept text or files and return a score and explanation.

## 11. Final Requirement Coverage Summary

### Fully covered

- preprocessing and cleaning
- TF-IDF vectorization
- multiple ML models
- ensemble learning
- evaluation with metrics
- LIME and SHAP
- API usage
- response-level XAI

### Partially covered

- dashboard requirement

### Final honest assessment

The project strongly covers the ML pipeline, model comparison, ensemble learning, evaluation, and explainability requirements.
The main remaining partial area is:

- no Streamlit dashboard in the current repository

## 12. Commands Used in the Project

```bash
python offline_ml/prepare_dataset.py
python offline_ml/train_models.py
python offline_ml/run_manual_benchmark.py
python offline_ml/explain_models.py
```

To run the API:

```bash
python -m uvicorn app:app --app-dir code --host 127.0.0.1 --port 8002
```

## 13. Final Short Conclusion

CVisionAI is an end-to-end CV-job matching project that starts from raw text, builds a weak-labeled dataset, trains and compares multiple ML and ensemble models, evaluates them with proper metrics, explains predictions using LIME and SHAP, and exposes the final system through a FastAPI API with real-time explainability in the response.
