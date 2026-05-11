# CVisionAI

CVisionAI is a Python-based CV-to-job matching system that analyzes how well a resume fits a job description. It combines lexical similarity, semantic similarity, skill overlap, experience signals, offline machine-learning experiments, and explainability artifacts to support more transparent candidate-job matching.

The project includes a FastAPI service for real-time analysis, offline data preparation and model training scripts, benchmark outputs, and generated explainability reports.

## Highlights

- Analyze raw CV text against job descriptions through a FastAPI endpoint.
- Upload CV files in PDF, DOCX, or TXT format and receive a structured match report.
- Compute lexical, semantic, skills, experience, and final match scores.
- Return matched skills, missing skills, strengths, weaknesses, and recommendation labels.
- Train offline ML models using weak-labeled CV/job pairs.
- Compare baseline, heuristic feature selection, and genetic algorithm feature selection.
- Generate model artifacts, metrics, benchmark reports, LIME explanations, and SHAP summaries.

## Tech Stack

- Python
- FastAPI
- scikit-learn
- pandas
- NumPy
- joblib
- python-docx
- pdfplumber
- PyPDF2
- sentence-transformers
- requests

## Project Structure

```text
.
|-- code/
|   |-- app.py                      # FastAPI application
|   |-- data_extraction.py          # Converts raw CV/job files to text
|   |-- final_matching.py           # TF-IDF matching pipeline
|   |-- improve_results.py          # Cleans and filters matching outputs
|   |-- engine/                     # Reusable scoring and extraction utilities
|   `-- uploads/                    # Runtime upload staging directory
|-- offline_ml/
|   |-- prepare_dataset.py          # Builds weak-labeled training pairs
|   |-- train_models.py             # Trains single and ensemble models
|   |-- explain_models.py           # Generates explainability artifacts
|   `-- config.py                   # Central paths and ML settings
|-- data/
|   |-- job_descriptions/           # Source job data
|   `-- resumes/                    # Source resume data
|-- results/
|   |-- analysis/                   # Metrics, reports, model artifacts, XAI outputs
|   |-- processed_jobs/             # Extracted job text
|   `-- processed_resumes/          # Extracted resume text
|-- docs/                           # Extended documentation and sample text files
|   |-- API_GUIDE.md
|   |-- PROJECT.md
|   |-- sample_cv.txt
|   `-- sample_job.txt
|-- test_api.py
`-- test_new_api.py
```

## How It Works

CVisionAI supports two main workflows:

1. API workflow: send CV text or upload a CV file, then receive a match analysis against a job description.
2. Offline ML workflow: prepare weak-labeled CV/job pairs, train models, compare feature-selection strategies, and export evaluation artifacts.

The API currently combines interpretable scoring components with an optional trained ensemble model when the model artifact exists in `results/analysis/models/best_ensemble_model.joblib`.

## Current Experimental Results

The current generated artifacts report the following offline experiment summary:

| Metric Area | Value |
| --- | --- |
| Jobs | 521 |
| Resumes | 223 |
| Weak-labeled pairs | 2,811 |
| Train / validation / test split | 1,967 / 422 / 422 |
| Best single model | Random Forest |
| Best ensemble model | Soft Voting |
| Best single validation macro F1 | 0.9381 |
| Best single test macro F1 | 0.9121 |
| Best ensemble test macro F1 | 0.9145 |
| Manual benchmark macro F1 delta | +0.1905 |

These values are based on the existing artifacts under `results/analysis/`. They should be treated as experimental results, not production guarantees.

## Installation

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/<your-username>/CVisionAI.git
cd CVisionAI

python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn joblib fastapi uvicorn python-multipart requests python-docx pdfplumber PyPDF2 sentence-transformers
```

Optional dependency for experimental improvement scripts:

```bash
pip install gensim
```

## Running the API

From the project root:

```bash
fastapi run code/app.py --port 8002 --host 127.0.0.1
```

Open the interactive API documentation:

```text
http://127.0.0.1:8002/docs
```

Health check:

```bash
curl http://127.0.0.1:8002/
```

Expected response:

```json
{
  "message": "CVisionAI API is running",
  "status": "ok"
}
```

## API Usage

### Analyze CV Text

```bash
curl -X POST "http://127.0.0.1:8002/analyze" ^
  -H "Content-Type: application/json" ^
  -d "{\"cv_text\":\"Python developer with SQL and machine learning experience\",\"job_text\":\"Looking for a Python developer with SQL and ML skills\"}"
```

Example response fields:

```json
{
  "lexical_score": 42.86,
  "semantic_score": 57.14,
  "skills_score": 100.0,
  "experience_score": 0.0,
  "final_score": 59.29,
  "matched_skills": ["machine learning", "python", "sql"],
  "missing_skills": [],
  "level": "Junior",
  "recommendation": "Weak Match"
}
```

### Analyze Uploaded CV

```bash
curl -X POST "http://127.0.0.1:8002/analyze-upload?job_text=Python%20Developer%20with%20SQL" ^
  -F "cv_file=@docs/sample_cv.txt"
```

The endpoint supports `.pdf`, `.docx`, and `.txt` files.

## Running API Test Scripts

Start the API server first, then run one of the test clients:

```bash
python test_new_api.py
```

or:

```bash
python test_api.py
```

## Offline ML Workflow

Prepare the weak-labeled dataset:

```bash
python offline_ml/prepare_dataset.py
```

Train and evaluate models:

```bash
python offline_ml/train_models.py
```

Generate model explanations:

```bash
python offline_ml/explain_models.py
```

Important outputs:

```text
results/analysis/weak_labeled_dataset.csv
results/analysis/model_metrics.csv
results/analysis/feature_selection_comparison.csv
results/analysis/best_model_summary.json
results/analysis/models/best_single_model.joblib
results/analysis/models/best_ensemble_model.joblib
results/analysis/models/best_tree_model.joblib
results/analysis/lime_positive.html
results/analysis/lime_negative.html
results/analysis/shap_summary.png
```

## Offline Matching Workflow

Extract text from raw source files:

```bash
python code/data_extraction.py
```

Run matching scripts:

```bash
python code/final_matching.py
python code/improve_results.py
```

Depending on your local paths, some older scripts may need path cleanup before running because parts of the repository were originally developed as script-first experiments.

## Example Output

The API returns a structured result that can include:

- Component scores: lexical, semantic, skills, experience, final score.
- Skills analysis: matched and missing job skills.
- Candidate level: Junior, Mid, or Senior.
- Recommendation: Good Match or Weak Match.
- Explainability: matching keywords, missing keywords, strengths, and weaknesses.
- Compatibility payload for older clients through `top_candidates`.

## Privacy Notice

This repository may contain resume data, uploaded CVs, generated text extracts, model artifacts, and analysis outputs. Before publishing publicly, review and remove any private or personally identifiable information, especially:

```text
data/resumes/
code/uploads/
results/processed_resumes/
results/processed_jobs/
results/analysis/
```

If the project is intended to be public, consider publishing only anonymized sample data and keeping real CVs outside Git.

## Known Limitations

- Some legacy scripts still use hard-coded local paths and may need cleanup.
- The repository currently does not include a pinned `requirements.txt`.
- The scoring system is experimental and should not be used as the only basis for hiring decisions.
- Uploaded files are saved locally for traceability; production deployments should add stricter file validation, file size limits, authentication, and retention policies.
- Some generated artifacts depend on local datasets that may not be safe to publish publicly.

## Roadmap

- Add a pinned `requirements.txt` or `pyproject.toml`.
- Review `.gitignore` before publishing and decide which anonymized datasets or artifacts should be intentionally included.
- Replace hard-coded paths with configuration or CLI arguments.
- Add automated unit and API tests.
- Improve skill extraction with synonyms, normalization, and domain-specific taxonomies.
- Add Docker support for reproducible deployment.
- Add authentication and production-grade upload security.

## License

No license file is currently included. Add a license before publishing the repository publicly.
