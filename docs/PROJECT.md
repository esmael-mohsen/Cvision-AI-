# CVisionAI — Project Documentation (PROJECT.md)

> **Scope note (important):** This documentation is based strictly on what exists in this repository at `d:/CVisonAI/project` as of **May 2, 2026**.  
> If something is referenced by docs/tests but missing from the repo, it is explicitly marked as **“Not found in the current codebase.”**

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Purpose / Problem Statement](#2-purpose--problem-statement)
- [3. Main Features (As Implemented)](#3-main-features-as-implemented)
- [4. User Roles & Responsibilities](#4-user-roles--responsibilities)
- [5. Architecture](#5-architecture)
  - [5.1 High-Level Components](#51-high-level-components)
  - [5.2 Offline Batch Pipeline (Implemented)](#52-offline-batch-pipeline-implemented)
  - [5.3 “Engine” Scoring Utilities (Partially Implemented)](#53-engine-scoring-utilities-partially-implemented)
  - [5.4 API Layer (Implemented)](#54-api-layer-implemented)
- [6. Folder & File Structure (Explained)](#6-folder--file-structure-explained)
- [7. Detailed Code Map](#7-detailed-code-map)
  - [7.1 Root Files](#71-root-files)
  - [7.2 `code/` Scripts & Modules](#72-code-scripts--modules)
  - [7.3 `code/engine/` Modules](#73-codeengine-modules)
- [8. Data & Artifacts](#8-data--artifacts)
  - [8.1 Source Data (`data/`)](#81-source-data-data)
  - [8.2 Generated/Stored Outputs (`results/`)](#82-generatedstored-outputs-results)
  - [8.3 Upload Staging (`code/uploads/`)](#83-upload-staging-codeuploads)
- [9. Technologies & Libraries](#9-technologies--libraries)
- [10. Configuration & Environment Variables](#10-configuration--environment-variables)
- [11. Error Handling & Logging](#11-error-handling--logging)
- [12. Security Considerations](#12-security-considerations)
- [13. Performance Considerations](#13-performance-considerations)
- [14. Setup & Installation](#14-setup--installation)
- [15. How to Run](#15-how-to-run)
  - [15.1 Offline Batch Matching (End-to-End)](#151-offline-batch-matching-end-to-end)
  - [15.2 Model Training: Level Classifier](#152-model-training-level-classifier)
  - [15.3 API Server](#153-api-server)
- [16. Build / Packaging](#16-build--packaging)
- [17. Testing Strategy](#17-testing-strategy)
- [18. Known Limitations / Gaps](#18-known-limitations--gaps)
- [19. Suggested Future Improvements](#19-suggested-future-improvements)
- [20. Developer Notes (For Continuing Work)](#20-developer-notes-for-continuing-work)

---

## 1. Project Overview

CVisionAI is a Python-based prototype for **matching resumes/CVs to job descriptions** using text processing and similarity scoring.

The repository contains:

- An **offline/batch matching pipeline** implemented as scripts that:
  - Extract text from raw resume/job files (`.docx`, `.pdf`, `.txt`, `.csv`)
  - Merge extracted texts into corpora
  - Compute similarity using **TF‑IDF + cosine similarity**
  - Post-process/filter results

- A partially implemented **“engine” module** (`code/engine/`) that contains utilities for:
  - Text preprocessing
  - Sentence-transformer semantic similarity
  - Keyword skill extraction
  - Simple experience inference
  - Final score computation (formula-only)

- A working **FastAPI server** (`code/app.py`) that exposes:
  - `GET /` (health check)
  - `POST /analyze` (JSON: `cv_text`, `job_text`)
  - `POST /analyze-upload` (multipart upload; supports both old + new client conventions)

- **API client test scripts** (`test_api.py`, `test_new_api.py`) and an API guide (`API_GUIDE.md`) that exercise/document that server.

---

## 2. Purpose / Problem Statement

The core problem this project targets is:

- Given a **CV/resume text** and a **job description text**, compute how well they match.

In the offline/batch scripts, the “match” is primarily lexical (TF‑IDF term overlap) and is used to rank candidates for jobs (or jobs for candidates).

In the `code/engine/` utilities, there is an attempt to incorporate **semantic similarity** (via sentence embeddings) plus skills and experience signals.

---

## 3. Main Features (As Implemented)

### Offline / Batch (implemented)

- Bulk text extraction from:
  - `.docx` (via `python-docx`)
  - `.pdf` (via `PyPDF2`)
  - `.txt`
  - `.csv`
- Corpus generation:
  - Merging processed texts into `results/all_resumes.txt` and `results/all_jobs.txt`
- Matching / ranking:
  - TF‑IDF vectorization (`sklearn.feature_extraction.text.TfidfVectorizer`)
  - Cosine similarity (`sklearn.metrics.pairwise.cosine_similarity`)
  - Top‑N candidate extraction per job
- Result post-processing:
  - Filtering out weak/invalid matches
  - Writing cleaned summary outputs
- Experimental feature selection:
  - A small genetic algorithm selecting TF‑IDF features and exporting `.npy` arrays
- Experimental “level classifier”:
  - Logistic regression classifier trained from heuristically labeled resume text

### API server (implemented)

- FastAPI entrypoint: `code/app.py`
- Endpoints: `GET /`, `POST /analyze`, `POST /analyze-upload`
- Designed to be compatible with both client scripts:
  - `test_api.py` (“old” contract expectations)
  - `test_new_api.py` (“new” contract expectations)

---

## 4. User Roles & Responsibilities

No explicit user/role model exists in code (no auth, no user entities).

Based on repository artifacts, the implicit roles are:

- **Developer / Operator**
  - Runs scripts in `code/` to process data and produce outputs in `results/`.
  - Installs Python dependencies.

- **API Consumer (Client)**
  - Runs `test_api.py` / `test_new_api.py` to call an external/local server.
  - This repo includes both the client scripts and the server (`code/app.py`).

- **Data Curator**
  - Provides raw resumes and job descriptions under `data/`.

If a more formal roles model is intended (HR recruiter, admin, etc.), it is **Not found in the current codebase.**

---

## 5. Architecture

### 5.1 High-Level Components

Conceptually, the repo is split into:

1. **Offline batch processing scripts** (`code/*.py`)
2. **Reusable scoring utilities** (`code/engine/*.py`)
3. **API server** (`code/app.py`)
4. **API client/testing scripts** (`test_api.py`, `test_new_api.py`)
5. **Data + generated artifacts** (`data/`, `results/`, `code/uploads/`)

There is no single orchestrator module; most scripts run top-level code immediately when executed.

### 5.2 Offline Batch Pipeline (Implemented)

A typical end-to-end run (based on scripts and file dependencies) is:

1. **Extract text** from raw resume/job files into `results/processed_resumes/` and `results/processed_jobs/`
   - Implemented in `code/data_extraction.py`
2. **Merge processed files** into corpora `results/all_resumes.txt` and `results/all_jobs.txt`
   - Implemented in `code/merge_texts.py` (uses absolute paths)
3. **Compute similarity**
   - Option A: full matrix job↔resume and keep top 5 per job: `code/match_resumes_jobs.py`
   - Option B: TF-IDF matching for a single job index: `code/matching_engine.py`
   - Option C: vectorize both lists and compute matrix: `code/final_matching.py`
4. **Extract top matches**
   - Implemented in `code/extract_top_matches.py` (absolute paths; expects `match_results.csv`)
5. **Improve/clean results**
   - Implemented in `code/improve_results.py` (filters weak/duplicate matches)

**Data flow (offline)**

```mermaid
flowchart LR
  A[data/resumes/*] -->|extract| B[results/processed_resumes/*.txt]
  C[data/job_descriptions/*] -->|extract| D[results/processed_jobs/*.txt]
  B -->|merge| E[results/all_resumes.txt]
  D -->|merge| F[results/all_jobs.txt]
  E --> G[TF-IDF + cosine]
  F --> G
  G --> H[results/match_results.csv or results/top_matches.csv]
  H --> I[results/final_clean_results.csv]
```

### 5.3 “Engine” Scoring Utilities (Partially Implemented)

The `code/engine/` directory contains functions that look intended for a per-request matching engine (likely for an API). However:

- `code/engine/pipeline.py` references functions that are **not defined** in any `code/engine/*.py` file in this repo (`tfidf_score`, `semantic_score`, `match_skills`, `compute_experience_score`, `build_strengths`, `build_weaknesses`, `build_recommendation`).
- `code/final_engine.py` imports `engine.lexical.compute_lexical_score`, but `code/engine/lexical.py` is **Not found in the current codebase.**

So the “engine” appears to be **incomplete** and/or mid-refactor.

### 5.4 API Layer (Implemented)

The repository includes a working FastAPI service implemented in `code/app.py`.

- Startup command (as used by the repo): `fastapi run code/app.py --port 8002 --host 127.0.0.1`
- Endpoints:
  - `GET /` — health check
  - `POST /analyze` — analyze text vs text
  - `POST /analyze-upload` — upload CV file + `job_text`

Compatibility notes:

- `/analyze` returns the “new” detailed score payload and also includes `top_candidates` for older clients.
- `/analyze-upload` accepts both upload conventions:
  - New: multipart file field `cv_file` + query `job_text`
  - Old: multipart file field `file` + form field `job_text`

The implementation uses TF‑IDF + cosine similarity (lexical score) and can optionally use `code/engine/semantic.py` for semantic scoring when available (with a safe fallback otherwise).

---

## 6. Folder & File Structure (Explained)

Top-level structure (as observed):

- `API_GUIDE.md` — API contract guide (bilingual, describes “new API”).
- `README_TEST.md` — how to run API test scripts (Arabic).
- `test_api.py` — interactive client for an “old” API response shape.
- `test_new_api.py` — interactive client for a “new” API response shape.
- `IMPROVEMENTS.py` — suggested improvements / experimental snippets.
- `sample_cv.txt`, `sample_job.txt` — sample inputs for API testing.
- `code/` — core scripts and modules.
- `data/` — raw input data (resumes and job descriptions).
- `results/` — generated outputs and artifacts.
- `.mypy_cache/` — tooling cache (not part of runtime).

---

## 7. Detailed Code Map

### 7.1 Root Files

#### `API_GUIDE.md`

- **What it does:** Documents an updated API concept, scoring formula, response payload, and sample `curl` requests.
- **Why it exists:** Provides usage guidance for an intended FastAPI server.
- **How it connects:** The server entrypoint exists in `code/app.py`. Some `code/engine/*` utilities are incomplete/mismatched across files, so `code/app.py` implements a practical, compatible pipeline.

#### `README_TEST.md`

- **What it does:** Instructions (Arabic) for running an API server and then running `test_api.py`.
- **How it connects:** Matches the current server entrypoint (`code/app.py`) and the interactive client (`test_api.py`).

#### `test_api.py`

- **What it does:** Interactive CLI client using `requests`.
- **Endpoints it calls:**
  - `GET /` to test connectivity
  - `POST /analyze` with JSON body `{cv_text, job_text}`
  - `POST /analyze-upload` with `multipart/form-data` field name `file` and form field `job_text`
- **Expected response shape:** Expects a top-level `top_candidates` list with keys like `Resume Index`, `Match Score`, `Level`, `Skill Score`, `Final Score`, `Strengths`, `Weaknesses`.
- **How it connects:** Calls the local FastAPI server implemented in `code/app.py`.

#### `test_new_api.py`

- **What it does:** Interactive CLI client + sample runner.
- **Endpoints it calls:**
  - `GET /`
  - `POST /analyze` with JSON `{cv_text, job_text}`
  - `POST /analyze-upload` with multipart field `cv_file` and query param `job_text`
- **Expected response shape:** Expects the “new” shape with `lexical_score`, `semantic_score`, `skills_score`, `final_score`, `matched_skills`, `missing_skills`, `recommendation`.
- **How it connects:** Only as a client.

#### `IMPROVEMENTS.py`

- **What it does:** A set of proposed enhancements:
  - Expanded skill taxonomy (`ENHANCED_SKILLS`)
  - Alternate semantic scoring via `gensim.Word2Vec`
  - Dynamic weighting by job level
  - Detailed sentence-level overlap analysis
  - Recommendation generation
- **Why it exists:** Brainstorming / future work; not integrated into any pipeline.

### 7.2 `code/` Scripts & Modules

> Many of these files run immediately when executed; they are primarily “scripts” rather than importable libraries.

#### `code/app.py`

- **Purpose:** FastAPI server implementing the API used by `test_api.py`, `test_new_api.py`, `README_TEST.md`, and `API_GUIDE.md`.
- **Endpoints:** `GET /`, `POST /analyze`, `POST /analyze-upload`.
- **Upload support:** PDF/DOCX/TXT extraction; saves incoming uploads into `code/uploads/` with a UUID prefix.

#### `code/data_extraction.py`

- **Purpose:** Converts heterogeneous resume/job files under `data/` into normalized `.txt` files in `results/`.
- **Key functions:**
  - `read_txt`, `read_docx`, `read_pdf`, `read_csv`
  - `process_folder()` recursively (`rglob`) processes nested directories.
- **Outputs:**
  - `results/processed_resumes/*.txt`
  - `results/processed_jobs/*.txt`
- **Dependencies:** `docx` (python-docx), `PyPDF2`, `csv`, filesystem.

#### `code/merge_texts.py`

- **Purpose:** Merges processed `.txt` files into a single corpus file.
- **Behavior:** Writes each file separated by `\n\n`.
- **Outputs:**
  - `results/all_resumes.txt`
  - `results/all_jobs.txt`
- **Important limitation:** Uses hard-coded absolute paths (e.g., `C:\Users\20100\Downloads\project\...`).

#### `code/match_resumes_jobs.py`

- **Purpose:** Computes similarity between all jobs and all resumes.
- **Algorithm:** TF‑IDF + cosine similarity.
- **Parsing note:** Splits corpora using `"\n\n"` as a delimiter.
- **Outputs:** `results/match_results.csv` with columns:
  - `Job Index` (1-based)
  - `Resume Index` (1-based)
  - `Similarity Score`

#### `code/final_matching.py`

- **Purpose:** Builds a TF‑IDF model across all jobs and resumes, computes a similarity matrix, and stores top 5 per job.
- **Parsing note:** Reads corpora line-by-line (each non-empty line is one job/resume).
- **Outputs:** `results/top_matches.csv` with columns:
  - `Job Index` (0-based)
  - `Resume Index` (0-based)
  - `Similarity`

#### `code/matching_engine.py`

- **Purpose:** Demonstration script that selects `job_index = 0` and ranks resumes for that job.
- **Outputs:** `results/top_matches.csv` with columns:
  - `Resume Index`
  - `Similarity Score`

#### `code/extract_top_matches.py`

- **Purpose:** Post-process `results/match_results.csv` to keep top 5 per job.
- **Implementation:** `groupby("Job Index").apply(nlargest(5, "Similarity Score"))`
- **Outputs:** `results/top_matches.csv`
- **Important limitation:** Uses hard-coded absolute paths.

#### `code/improve_results.py`

- **Purpose:** Filters and cleans match results.
- **Rules implemented:**
  - Drop “perfect” matches (`score >= 0.99`)
  - Drop weak matches (`score < 0.4`)
  - Drop placeholder jobs containing `"job title description"`
  - Drop short jobs (`len(job_text) < 50`)
- **Outputs:** `results/final_clean_results.csv` with columns `Job`, `Best Candidate`, `Match Score` (texts truncated to 200 chars).
- **Indexing caveat:** Uses indices from CSV directly to index into lists loaded from corpora; CSVs in this repo use a mix of 0-based and 1-based indices depending on which generator script was used.

#### `code/feature_selection_ga.py`

- **Purpose:** Experimental genetic algorithm for selecting a subset of TF‑IDF features that maximizes average best-match similarity.
- **Outputs:**
  - `results/ga_jobs_features.npy`
  - `results/ga_resumes_features.npy`

#### `code/feature_selection_heuristic.py`

- **Purpose:** Prepares cleaned CSVs of job/resume texts (despite the filename, it does not select features).
- **Outputs:**
  - `results/processed_jobs/selected_jobs_features.csv`
  - `results/processed_resumes/selected_resumes_features.csv`

#### `code/level_classifier.py`

- **Purpose:** Trains a simple resume “level” classifier (Senior/Mid/Junior).
- **Labeling logic:** Heuristic keyword rules (`"senior"`, `"5+ years"`, etc.).
- **Model:** `sklearn.linear_model.LogisticRegression` on TF‑IDF features.
- **Outputs:**
  - `results/level_model.pkl`
  - `results/level_vectorizer.pkl`
- **Provides:** `predict_level(text)` which loads pickles each call.

#### `code/cv_extractor.py`

- **Purpose:** Extracts text from PDF CVs.
- **Overlap:** Duplicates part of `code/engine/text_extractor.py` (PDF extraction).

#### `code/final_engine.py`

- **Purpose (as written):** “General CV intelligence pipeline (NO job dependency)” — analyzes a CV alone.
- **Status:** Not runnable as-is, because it imports `engine.lexical.compute_lexical_score` and `engine/lexical.py` is **missing**.
- **Also note:** It mixes score scales (some appear 0–100, others 0–1) and then multiplies by 100 in the returned payload; exact correctness cannot be confirmed without the missing lexical module.

### 7.3 `code/engine/` Modules

These modules appear intended as reusable building blocks.

#### `code/engine/preprocessing.py`

- `preprocess_text(text: str) -> str`
  - Lowercases
  - Replaces any non `[a-zA-Z0-9\s]` with spaces
  - Collapses repeated whitespace

#### `code/engine/semantic.py`

- Loads a `SentenceTransformer("all-MiniLM-L6-v2")` model at import time.
- `compute_semantic_score(text1, text2) -> float`
  - Encodes both texts
  - Computes cosine similarity
  - Returns `score * 100`

#### `code/engine/skills.py`

- `extract_skills(text: str) -> list[str]`
  - Keyword-based matching against a fixed `skills_pool`:
    - `python`, `java`, `sql`, `machine learning`, `deep learning`, `nlp`, `computer vision`, plus several medical-domain terms (`radiology`, `surgery`, ...).
  - Returns unique matches.

#### `code/engine/level_classifier.py`

- `extract_experience_years(text: str) -> int`
  - Finds all years matching `19xx` or `20xx`
  - Returns `(max_year - min_year)` if at least two distinct years exist; else `0`.

#### `code/engine/text_extractor.py`

- `extract_text(file_path: str) -> str`
  - Supports `.pdf` via `pdfplumber`
  - Supports `.docx` via `python-docx`
  - Raises `ValueError("Unsupported file type")` otherwise

#### `code/engine/scoring.py`

- `compute_final_score(lexical, semantic, skills_score, experience_score) -> float`
  - Clamps each input to `[0, 100]`
  - Computes:

    ```text
    final_score = 0.20*lexical + 0.40*semantic + 0.30*skills_score + 0.10*experience_score
    ```

  - Returns rounded score.

#### `code/engine/pipeline.py`

- Defines `run_pipeline(cv_text: str, job_text: str)`.
- **But** it references undefined functions (`tfidf_score`, `semantic_score`, `match_skills`, etc.) and has no imports.
- As a result, it cannot be executed in its current form.

---

## 8. Data & Artifacts

### 8.1 Source Data (`data/`)

- `data/job_descriptions/data.csv` — job descriptions dataset.
- `data/resumes/Resumes/` — a large set of `.docx` resume files plus `data.csv`.

### 8.2 Generated/Stored Outputs (`results/`)

Observed files include:

- `all_jobs.txt`, `all_resumes.txt` — merged corpora.
- `match_results.csv` — full matching output (from `code/match_resumes_jobs.py`).
- `top_matches.csv` — top‑N matching output (from multiple scripts; column schema varies).
- `final_clean_results.csv` — filtered readable summary (from `code/improve_results.py`).
- `level_model.pkl`, `level_vectorizer.pkl` — trained classifier artifacts (from `code/level_classifier.py`).
- `ga_jobs_features.npy`, `ga_resumes_features.npy` — GA-selected TF‑IDF feature arrays.
- `final_ranking.csv`, `final_readable_results.csv` — present in repo, but the generator scripts are **Not found in the current codebase.**

### 8.3 Upload Staging (`code/uploads/`)

- Contains uploaded CV files saved by the API server.
- `code/app.py` saves each upload to `code/uploads/` with a UUID prefix for traceability.

---

## 9. Technologies & Libraries

There is no lockfile/requirements file in this repo; dependencies are inferred from imports.

### Core stack

- **Python** — primary runtime.
- **pandas** — CSV reading/writing and grouping operations.
- **scikit-learn** — TF‑IDF vectorization, cosine similarity, logistic regression.
- **numpy** — arrays and `.npy` serialization.

### NLP / semantic scoring

- **sentence-transformers** — semantic embeddings (`all-MiniLM-L6-v2`).
  - Used in `code/engine/semantic.py`.

### Document parsing

- **python-docx** (`docx`) — `.docx` resume parsing.
- **PyPDF2** — PDF parsing in `code/data_extraction.py`.
- **pdfplumber** — PDF parsing in `code/cv_extractor.py` and `code/engine/text_extractor.py`.

### API client/testing

- **requests** — used in `test_api.py` and `test_new_api.py`.

### Optional / proposed

- **gensim** — used only in `IMPROVEMENTS.py` (not part of runtime pipeline).

---

## 10. Configuration & Environment Variables

- Environment variables: **Not found in the current codebase.**
- Configuration files (`.env`, `yaml`, `json`, `toml`, `requirements.txt`, Dockerfiles): **Not found in the current codebase.**

Configuration is effectively embedded inside scripts:

- Many scripts assume `../results/*` relative paths.
- Some scripts hard-code absolute paths under `C:\Users\20100\Downloads\project\...`.

---

## 11. Error Handling & Logging

- Most scripts use `print()` for progress and do not handle errors robustly.
- `code/engine/pipeline.py` wraps its logic in `try/except` and returns an error payload:

  ```json
  {"error": "<exception message>", "final_score": 0, "recommendation": "Error"}
  ```

- No structured logging (`logging` module), correlation IDs, or log levels are implemented.

---

## 12. Security Considerations

- Authentication/authorization: **Not found in the current codebase.**
- Input validation: Minimal/implicit.

File upload handling exists in `code/app.py`, but production hardening is still needed. Review should include:

- File type validation (only `.pdf`/`.docx` supported by extractors)
- Upload path traversal protections
- Size limits and timeouts
- Sanitization of text inputs

---

## 13. Performance Considerations

- **TF‑IDF vectorization** over large corpora can be memory-intensive.
- **Cosine similarity matrix** between all jobs and all resumes scales as $O(J \times R)$; this can be large.
- **SentenceTransformer model** loads at import time in `code/engine/semantic.py`:
  - First run may download model weights.
  - Embedding computation is relatively expensive.

---

## 14. Setup & Installation

Because there is no `requirements.txt`, you must install dependencies manually.

Minimum set inferred from imports (offline pipeline):

```bash
pip install pandas numpy scikit-learn python-docx PyPDF2 pdfplumber fastapi uvicorn python-multipart
```

For semantic scoring utilities:

```bash
pip install sentence-transformers
```

For running client test scripts:

```bash
pip install requests
```

`IMPROVEMENTS.py` additionally references:

```bash
pip install gensim
```

> Versions could not be confirmed from the current codebase.

---

## 15. How to Run

### 15.1 Offline Batch Matching (End-to-End)

**0) From repo root** (`d:/CVisonAI/project`)

```bash
cd d:\CVisonAI\project
```

**1) Extract raw files into processed text**

```bash
cd code
python data_extraction.py
```

Expected outputs:

- `results/processed_resumes/*.txt`
- `results/processed_jobs/*.txt`

**2) Merge processed files into corpora**

- `code/merge_texts.py` currently uses absolute paths (hard-coded). You will likely need to adapt it to your environment.
- As-is, it may not work unless your folders match the hard-coded path.

**3) Compute matching**

Option A (matrix-based):

```bash
python match_resumes_jobs.py
```

Option B (vectorize + matrix, outputs `top_matches.csv`):

```bash
python final_matching.py
```

Option C (single job index demo):

```bash
python matching_engine.py
```

**4) Clean results**

```bash
python improve_results.py
```

Outputs:

- `results/final_clean_results.csv`

### 15.2 Model Training: Level Classifier

```bash
python level_classifier.py
```

Outputs:

- `results/level_model.pkl`
- `results/level_vectorizer.pkl`

### 15.3 API Server

Run the FastAPI server:

```bash
fastapi run code/app.py --port 8002 --host 127.0.0.1
```

Interactive docs are available at:

- `http://127.0.0.1:8002/docs`

---

## 16. Build / Packaging

- Build system: **Not found in the current codebase.**
- Packaging (`setup.py`, `pyproject.toml`): **Not found in the current codebase.**

This is a script-based prototype rather than an installable Python package.

---

## 17. Testing Strategy

- Unit tests: **Not found in the current codebase.**
- Integration tests: Not present.
- Manual/API client testing:
  - `test_api.py` and `test_new_api.py` act as manual interactive test clients for an external/local API service.

---

## 18. Known Limitations / Gaps

1. **Engine module inconsistencies / missing modules**
   - `code/engine/pipeline.py` calls undefined functions.
   - `code/final_engine.py` imports missing `engine.lexical`.

2. **Hard-coded absolute paths**
   - `code/merge_texts.py` and `code/extract_top_matches.py` depend on a specific local path.

3. **Indexing inconsistencies across scripts**
   - Some outputs use 0-based indices; others 1-based.

4. **No dependency pinning**
   - Without `requirements.txt`, reproducibility is limited.

5. **No authentication/security model**
   - Not implemented.

---

## 19. Suggested Future Improvements

These are recommendations derived from the current gaps and the existing `IMPROVEMENTS.py` ideas:

- Add `requirements.txt` (or `pyproject.toml`) with pinned versions.
- Complete and unify the “engine”:
  - Add the missing `code/engine/lexical.py` (or refactor callers).
  - Make `code/engine/pipeline.py` import and use the actual functions.
  - Centralize score scaling (ensure all components use a consistent 0–100 scale).
- Replace absolute paths with configuration (CLI args, env vars, or a config file).
- Add automated tests:
  - Unit tests for `preprocess_text`, `compute_semantic_score`, `extract_skills`, etc.
  - Contract tests for API endpoints once server exists.
- Improve skill extraction:
  - Expand taxonomy and support synonyms (as proposed in `IMPROVEMENTS.py`).
- Improve experience inference:
  - Current year-diff heuristic is fragile.

---

## 20. Developer Notes (For Continuing Work)

If you plan to continue this project, the highest-leverage next steps are:

1. **Decide the “single source of truth” pipeline**
   - Offline-only batch matching vs an API-first service.

2. **Unify the scoring model**
   - Pick one formula and one set of components.
   - Confirm the intended semantic model (transformers vs word overlap).

3. **Make the repository runnable from a clean machine**
   - Add dependency files.
   - Remove absolute paths.
   - Add a top-level entrypoint script (CLI) that orchestrates extraction → matching → reporting.

4. **If the goal is an API**
   - Re-create `code/app.py` and wire it to:
     - `code/engine/text_extractor.py`
     - `code/engine/preprocessing.py`
     - `code/engine/semantic.py`
     - `code/engine/skills.py`
     - `code/engine/scoring.py`
   - Then update `test_api.py` / `test_new_api.py` to match one consistent contract.

5. **Document and version artifacts**
   - Clearly separate generated files from source data.
   - Consider a `results/` substructure per run.
