# CVisionAI — API Documentation (API.md)

> **Implementation status (critical):** The repository contains **API client scripts** and an **API guide**, but the actual API server implementation is missing.
>
>- `code/app.py` (referenced as the FastAPI entrypoint) is **Not found in the current codebase.**
>- No Python files import `fastapi` or define routes.
>
> Therefore, this document describes the **API contract as referenced by repository files**, and explicitly marks what **could not be confirmed from running server code**.

## Table of Contents

- [1. API Overview](#1-api-overview)
- [2. Base URL & Environment Configuration](#2-base-url--environment-configuration)
- [3. Authentication & Authorization](#3-authentication--authorization)
- [4. Endpoints](#4-endpoints)
  - [GET /](#get-)
  - [POST /analyze](#post-analyze)
  - [POST /analyze-upload](#post-analyze-upload)
- [5. API Contract Mismatches (Old vs New)](#5-api-contract-mismatches-old-vs-new)
- [6. Internal Implementation Mapping](#6-internal-implementation-mapping)

---

## 1. API Overview

The repository suggests an HTTP API intended to:

- Accept **CV/resume text** and **job description text** and return a match analysis.
- Accept an uploaded CV file (`.pdf`/`.docx`) plus `job_text` and return a match analysis.

**Evidence in repo (client-side + documentation):**

- `API_GUIDE.md`
- `README_TEST.md`
- `test_api.py`
- `test_new_api.py`

**Server-side routes/controllers/services:** Not present.

---

## 2. Base URL & Environment Configuration

### Base URL

- The client scripts use:

```text
http://127.0.0.1:8002
```

### Server startup command (referenced)

Multiple files instruct running:

```bash
fastapi run code/app.py --port 8002 --host 127.0.0.1
```

But `code/app.py` is **Not found in the current codebase**, so actual host/port configuration cannot be verified from server code.

### Environment variables

- **Not found in the current codebase.**

---

## 3. Authentication & Authorization

### Authentication

- **Not found in the current codebase.**
- The client scripts send **no auth headers** (no API keys, no JWT bearer tokens).

### Authorization rules / roles

- **Not found in the current codebase.**

---

## 4. Endpoints

> All endpoint details below are derived from `API_GUIDE.md`, `test_api.py`, and `test_new_api.py`. Because server code is missing, validation rules and exact responses cannot be guaranteed.

### GET /

#### Purpose
Health check / server availability test.

#### Authentication
None (as used by clients).

#### Request Headers
- Optional: `Accept: application/json`

#### Path Parameters
None.

#### Query Parameters
None.

#### Request Body
None.

#### Success Response
**Status:** `200 OK`

`test_api.py` expects a JSON payload containing at least:

```json
{
  "message": "...",
  "status": "..."
}
```

#### Error Responses
- `ConnectionError` / timeout at the client level if server is not running.
- Server-side error payload: **Could not be confirmed from the current codebase.**

#### Internal Flow
Not found in the current codebase (route handler missing).

#### Notes
- `test_new_api.py` also references interactive docs at `http://127.0.0.1:8002/docs`, consistent with FastAPI defaults, but this cannot be verified without the missing server.

---

### POST /analyze

#### Purpose
Analyze matching between a CV/resume text and a job description text.

#### Authentication
None (as used by clients).

#### Request Headers
- Required: `Content-Type: application/json`
- Optional: `Accept: application/json`

#### Path Parameters
None.

#### Query Parameters
None.

#### Request Body
JSON body with:

```json
{
  "cv_text": "string",
  "job_text": "string"
}
```

#### Success Response
**Status:** `200 OK`

There are **two different response shapes** referenced in the repo:

##### A) “Old” response shape (expected by `test_api.py`)

Top-level `top_candidates` list (top 10 per README) with each item containing fields like:

```json
{
  "top_candidates": [
    {
      "Resume Index": 0,
      "Match Score": 85.5,
      "Level": "Senior",
      "Skill Score": 4,
      "Final Score": 77.35,
      "Strengths": ["Python", "SQL", "Machine Learning"],
      "Weaknesses": []
    }
  ]
}
```

This shape is documented in `README_TEST.md`.

##### B) “New” response shape (expected by `test_new_api.py` and `API_GUIDE.md`)

A single analysis object containing scores and skill lists:

```json
{
  "lexical_score": 45.32,
  "semantic_score": 85.62,
  "skills_score": 90.0,
  "final_score": 73.51,
  "matched_skills": ["Flutter", "Dart", "Firebase", "Git"],
  "missing_skills": ["Clean Architecture"],
  "recommendation": "Good Match"
}
```

`API_GUIDE.md` also shows a wrapper response for uploads (see `/analyze-upload`) with `filename` and nested `result`.

#### Error Responses
Because server code is missing, the authoritative list is unknown.

From the clients’ perspective:

- Non-200 responses are printed as raw text.
- Common expected cases:
  - `400 Bad Request` (invalid JSON / missing fields) — **Could not be confirmed from the current codebase.**
  - `500 Internal Server Error` — **Could not be confirmed from the current codebase.**

From the partial engine code:

- `code/engine/pipeline.py` (not wired to an API here) returns on exception:

```json
{
  "error": "<message>",
  "final_score": 0,
  "recommendation": "Error"
}
```

This error payload is **present in code**, but it is **not confirmable** that the API uses it.

#### Internal Flow
Not found in the current codebase (no FastAPI route handler).

Possible (but unconfirmed) modules that appear intended to support this endpoint:

- `code/engine/preprocessing.py` — `preprocess_text()`
- `code/engine/semantic.py` — `compute_semantic_score()`
- `code/engine/skills.py` — `extract_skills()`
- `code/engine/level_classifier.py` — `extract_experience_years()`
- `code/engine/scoring.py` — `compute_final_score()`
- `code/engine/pipeline.py` — `run_pipeline(cv_text, job_text)` (currently calls undefined functions)

#### Notes
- There is a version/contract mismatch between `test_api.py` and `test_new_api.py`.
- Scoring formulas differ across files:
  - `README_TEST.md` documents: `Final Score = (0.5×Match) + (0.3×LevelScore) + (0.2×SkillScore×10)`.
  - `API_GUIDE.md` documents: `Final Score = 0.35×Lexical + 0.35×Semantic + 0.30×Skills`.
  - `code/engine/scoring.py` implements: `0.20×lexical + 0.40×semantic + 0.30×skills + 0.10×experience`.
  - `code/engine/pipeline.py` hardcodes another set of weights and level thresholds.

---

### POST /analyze-upload

#### Purpose
Upload a CV file (PDF/DOCX) and analyze it against a job description text.

#### Authentication
None (as used by clients).

#### Request Headers
- Required: `Content-Type: multipart/form-data`

#### Path Parameters
None.

#### Query Parameters
There are two variants referenced:

- Variant 1 (used by `test_new_api.py` and `API_GUIDE.md`):
  - `job_text` (string)

- Variant 2 (used by `test_api.py`):
  - None (sends `job_text` as form field)

#### Request Body
**Multipart form-data**.

Two incompatible variants are referenced:

##### Variant A (new)

- File field name: `cv_file`
- Query param: `job_text`

Example (from `API_GUIDE.md`):

```bash
curl -X POST "http://127.0.0.1:8002/analyze-upload?job_text=Python%20Developer" \
  -F "cv_file=@Ismael_Mohsen_CV.pdf"
```

`test_new_api.py` also uses `files = {'cv_file': f}` and `params = {'job_text': job}`.

##### Variant B (old)

- File field name: `file`
- Form field: `job_text`

`test_api.py` uses:

- `files = {'file': f}`
- `data = {'job_text': job_text}`

#### Success Response
**Status:** `200 OK`

Response shapes referenced:

##### A) Wrapper response (documented in `API_GUIDE.md`)

```json
{
  "filename": "CV_John_Doe.pdf",
  "result": {
    "lexical_score": 45.32,
    "semantic_score": 85.62,
    "skills_score": 90.0,
    "final_score": 73.51,
    "matched_skills": ["Flutter", "Dart"],
    "missing_skills": ["Clean Architecture"],
    "recommendation": "Good Match"
  }
}
```

##### B) Old response shape (implied)

`test_api.py` assumes the upload endpoint returns the same structure as `/analyze` (with `top_candidates`).

#### Error Responses
Could not be confirmed from the current codebase. Likely cases (not confirmed):

- `400 Bad Request` — missing file/job_text
- `415 Unsupported Media Type` — unsupported file type
- `500 Internal Server Error` — extraction/scoring failures

From code-level extractors:

- `code/engine/text_extractor.py` raises `ValueError("Unsupported file type")` for non-PDF/DOCX.

#### Internal Flow
Not found in the current codebase.

Possible (unconfirmed) internal flow based on existing utilities:

1. Save uploaded file (evidence: many PDFs exist under `code/uploads/`)
2. Extract text:
   - `code/engine/text_extractor.py` (PDF via `pdfplumber`, DOCX via `python-docx`)
3. Preprocess:
   - `code/engine/preprocessing.py`
4. Score:
   - `code/engine/semantic.py`
   - lexical scoring module is unclear (`engine/lexical.py` is missing)
5. Skill extraction:
   - `code/engine/skills.py`

#### Notes
- The file field name is inconsistent across the two clients (`cv_file` vs `file`).
- The location and naming of saved uploads suggests the server renamed files with UUID prefixes, but the saving logic is **Not found**.

---

## 5. API Contract Mismatches (Old vs New)

The repository contains two distinct client contracts:

| Aspect | “Old” (`test_api.py`, `README_TEST.md`) | “New” (`test_new_api.py`, `API_GUIDE.md`) |
|---|---|---|
| `/analyze` response | `{"top_candidates": [...]}` | Flat score fields (lexical/semantic/skills/final) |
| Upload file field | `file` | `cv_file` |
| Upload `job_text` transport | form field (`data={job_text}`) | query param (`?job_text=...`) |
| Output cardinality | Top 10 candidates | One detailed result |

Because server code is missing, it’s not possible to confirm which contract is actually implemented.

---

## 6. Internal Implementation Mapping

### Controllers / routers / services / repositories

- **Not found in the current codebase.**

### Candidate engine modules (present)

While not wired to an API here, the following modules likely form the intended “service layer”:

- `code/engine/text_extractor.py` — file → text
- `code/engine/preprocessing.py` — normalize text
- `code/engine/semantic.py` — semantic similarity via SentenceTransformer
- `code/engine/skills.py` — keyword skills
- `code/engine/level_classifier.py` — infer experience years from year ranges
- `code/engine/scoring.py` — compute final score from components

### Gaps blocking full API traceability

- Missing API entrypoint file: `code/app.py`.
- Missing lexical scorer module referenced elsewhere: `code/engine/lexical.py`.
- `code/engine/pipeline.py` references undefined functions.

Until these gaps are resolved, endpoint-to-handler tracing and accurate validation/status-code enumeration cannot be performed from this repo alone.
