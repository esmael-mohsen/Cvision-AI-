"""CVisionAI FastAPI server.

This repo originally contained API clients/docs referencing `code/app.py`, but the server file was missing.
This implementation provides:
- GET /
- POST /analyze
- POST /analyze-upload

Compatibility goals (based on existing repo files):
- Works with `test_api.py` ("old" response expects `top_candidates`)
- Works with `test_new_api.py` and `API_GUIDE.md` ("new" response with component scores)

No authentication is implemented because none exists in the current codebase.
"""

from __future__ import annotations

import io
import re
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field


app = FastAPI(title="CVisionAI API", version="1.0")

_XAI_GENERIC_TERMS = {
    "and",
    "candidate",
    "cv",
    "description",
    "engineer",
    "experience",
    "job",
    "required",
    "requirements",
    "resume",
    "role",
    "senior",
    "skill",
    "skills",
    "team",
    "work",
}


# ----------------------------
# Models
# ----------------------------


class AnalyzeRequest(BaseModel):
    cv_text: str = Field(..., min_length=1)
    job_text: str = Field(..., min_length=1)


# ----------------------------
# Utilities
# ----------------------------


def _preprocess_text(text: str) -> str:
    """Use existing preprocessing if available; fall back to a simple implementation."""

    try:
        from engine.preprocessing import preprocess_text  # type: ignore

        return preprocess_text(text)
    except Exception:
        text = text.lower()
        text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()


def _tokenize(text: str) -> set[str]:
    text = _preprocess_text(text)
    return set(t for t in text.split() if t)


def _derive_job_title(job_text: str) -> str:
    lines = [line.strip() for line in job_text.splitlines() if line.strip()]
    if lines:
        first_line = lines[0]
        if len(first_line) <= 120:
            return first_line

    tokens = _preprocess_text(job_text).split()
    if not tokens:
        return "Unknown Role"
    return " ".join(tokens[:12])


def _build_pair_text(cv_text: str, job_text: str) -> str:
    try:
        from offline_ml.config import MAX_JOB_CHARS, MAX_RESUME_CHARS  # type: ignore
    except Exception:
        MAX_JOB_CHARS = 2000
        MAX_RESUME_CHARS = 2000

    job_title = _derive_job_title(job_text)
    job_excerpt = _preprocess_text(job_text)[:MAX_JOB_CHARS]
    cv_excerpt = _preprocess_text(cv_text)[:MAX_RESUME_CHARS]
    return f"job_title: {job_title} job_description: {job_excerpt} [SEP] resume: {cv_excerpt}"


@lru_cache(maxsize=1)
def _load_best_ensemble_model():
    from offline_ml.config import BEST_ENSEMBLE_MODEL  # type: ignore

    import joblib

    model_path = Path(BEST_ENSEMBLE_MODEL)
    if not model_path.exists():
        raise FileNotFoundError(f"Ensemble model not found: {model_path}")
    return joblib.load(model_path)


def _predict_ensemble_score(cv_text: str, job_text: str) -> float:
    model = _load_best_ensemble_model()
    pair_text = _build_pair_text(cv_text, job_text)
    probability = float(model.predict_proba([pair_text])[0][1])
    return float(max(0.0, min(probability * 100.0, 100.0)))


def _compute_lexical_score(cv_text: str, job_text: str) -> float:
    """TF-IDF cosine similarity, scaled to 0-100."""

    cv_clean = _preprocess_text(cv_text)
    job_clean = _preprocess_text(job_text)

    if not cv_clean or not job_clean:
        return 0.0

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform([cv_clean, job_clean])
        score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        return float(max(0.0, min(score * 100.0, 100.0)))
    except Exception:
        # Safe fallback: token overlap ratio
        cv_tokens = _tokenize(cv_text)
        job_tokens = _tokenize(job_text)
        if not job_tokens:
            return 0.0
        return float(max(0.0, min((len(cv_tokens & job_tokens) / len(job_tokens)) * 100.0, 100.0)))


def _compute_semantic_score(cv_text: str, job_text: str) -> float:
    """Semantic similarity score (0-100).

    Tries to use `engine.semantic.compute_semantic_score` (SentenceTransformers).
    Falls back to token overlap ratio if dependencies are missing.
    """

    try:
        from engine.semantic import compute_semantic_score  # type: ignore

        score = float(compute_semantic_score(_preprocess_text(cv_text), _preprocess_text(job_text)))
        return float(max(0.0, min(score, 100.0)))
    except Exception:
        cv_tokens = _tokenize(cv_text)
        job_tokens = _tokenize(job_text)
        if not job_tokens:
            return 0.0
        return float(max(0.0, min((len(cv_tokens & job_tokens) / len(job_tokens)) * 100.0, 100.0)))


def _normalize_for_skills(text: str) -> str:
    """Normalization for skill detection.

    Keep `+` and `#` because skills like C++ / C# appear in real CVs.
    """

    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+\#\.]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


_SKILL_ALIASES: dict[str, list[str]] = {
    # From API_GUIDE.md (and common variants)
    "flutter": ["flutter", "flutter sdk"],
    "dart": ["dart"],
    "react": ["react", "reactjs", "react.js"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vuejs", "vue.js"],
    "react native": ["react native", "react-native"],
    "node.js": ["node", "nodejs", "node.js", "node js"],
    "express": ["express", "expressjs"],
    "python": ["python"],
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
    "mvvm": ["mvvm", "model view view model"],
    "bloc": ["bloc", "b.l.o.c"],
    "mvc": ["mvc", "model view controller"],
    "clean architecture": ["clean architecture", "clean code"],
    # From existing engine/skills.py pool (keep for backwards compatibility)
    "machine learning": ["machine learning"],
    "deep learning": ["deep learning"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision"],
}


def _extract_skills(text: str) -> list[str]:
    normalized = _normalize_for_skills(text)
    tokens = [t for t in normalized.split() if t]
    token_set = set(tokens)

    def has_alias(alias: str) -> bool:
        alias_norm = _normalize_for_skills(alias)
        if not alias_norm:
            return False
        if " " not in alias_norm:
            return alias_norm in token_set
        # Phrase match with whitespace boundaries
        hay = f" {normalized} "
        needle = f" {alias_norm} "
        return needle in hay

    found: set[str] = set()
    for canonical, aliases in _SKILL_ALIASES.items():
        for alias in aliases:
            if has_alias(alias):
                found.add(canonical)
                break

    # Fallback to existing extractor (if it exists / differs)
    try:
        from engine.skills import extract_skills  # type: ignore

        for skill in extract_skills(normalized):
            found.add(str(skill).lower())
    except Exception:
        pass

    return sorted(found)


def _compute_skills_match(cv_text: str, job_text: str) -> dict[str, Any]:
    cv_skills = set(_extract_skills(cv_text))
    job_skills = set(_extract_skills(job_text))

    matched = sorted(cv_skills & job_skills)
    missing = sorted(job_skills - cv_skills)

    if not job_skills:
        skills_score = 0.0
    else:
        skills_score = (len(matched) / len(job_skills)) * 100.0

    return {
        "skills_score": round(float(max(0.0, min(skills_score, 100.0))), 2),
        "matched_skills": matched,
        "missing_skills": missing,
        "job_skills": sorted(job_skills),
        "cv_skills": sorted(cv_skills),
    }


def _compute_keyword_explanation(cv_text: str, job_text: str, top_n: int = 8) -> dict[str, list[str]]:
    """Build lightweight per-request keyword explanations.

    This stays cheap enough for API usage while giving the user concrete
    matching and missing terms behind the score.
    """

    cv_clean = _preprocess_text(cv_text)
    job_clean = _preprocess_text(job_text)
    if not cv_clean or not job_clean:
        return {"top_matching_keywords": [], "top_missing_keywords": []}

    def is_informative_term(term: str) -> bool:
        term_tokens = term.split()
        return bool(term_tokens) and all(token not in _XAI_GENERIC_TERMS for token in term_tokens)

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=300)
        matrix = vectorizer.fit_transform([cv_clean, job_clean])
        feature_names = vectorizer.get_feature_names_out()

        cv_vector = matrix[0].toarray().ravel()
        job_vector = matrix[1].toarray().ravel()
        shared_weight = cv_vector * job_vector

        matching_indices = np.argsort(shared_weight)[::-1]
        matching_keywords = [
            str(feature_names[idx])
            for idx in matching_indices
            if shared_weight[idx] > 0 and is_informative_term(str(feature_names[idx]))
        ][:top_n]

        cv_tokens = set(cv_clean.split())
        missing_weight = []
        for idx, term in enumerate(feature_names):
            if job_vector[idx] <= 0:
                continue
            if not is_informative_term(str(term)):
                continue
            term_tokens = term.split()
            if all(token in cv_tokens for token in term_tokens):
                continue
            missing_weight.append((job_vector[idx], str(term)))

        missing_weight.sort(key=lambda item: item[0], reverse=True)
        missing_keywords = [term for _, term in missing_weight[:top_n]]
        return {
            "top_matching_keywords": matching_keywords,
            "top_missing_keywords": missing_keywords,
        }
    except Exception:
        cv_tokens = set(_tokenize(cv_text))
        job_tokens = set(_tokenize(job_text))
        overlap = [
            token for token in sorted(cv_tokens & job_tokens)
            if token not in _XAI_GENERIC_TERMS
        ][:top_n]
        missing = [
            token for token in sorted(job_tokens - cv_tokens)
            if token not in _XAI_GENERIC_TERMS
        ][:top_n]
        return {
            "top_matching_keywords": overlap,
            "top_missing_keywords": missing,
        }


def _compute_experience_score(cv_text: str) -> float:
    """Experience score normalized to 0-100.

    Uses existing `engine.level_classifier.extract_experience_years` if available.
    """

    try:
        from engine.level_classifier import extract_experience_years  # type: ignore

        years = int(extract_experience_years(cv_text))
    except Exception:
        years = 0

    # Normalize: 10+ years => 100
    score = min(max(years, 0), 10) / 10.0 * 100.0
    return round(float(score), 2)


def _recommendation(final_score: float) -> str:
    return "Good Match" if final_score >= 60.0 else "Weak Match"


def _level_from_score(final_score: float) -> str:
    if final_score >= 80.0:
        return "Senior"
    if final_score >= 60.0:
        return "Mid"
    return "Junior"


def _strengths_and_weaknesses(
    lexical_score: float,
    semantic_score: float,
    skills_score: float,
    missing_skills: list[str],
) -> tuple[list[str], list[str]]:
    strengths: list[str] = []
    weaknesses: list[str] = []

    if semantic_score >= 70.0:
        strengths.append("Strong semantic alignment")
    if lexical_score >= 60.0:
        strengths.append("Good keyword/term overlap")
    if skills_score >= 60.0:
        strengths.append("Many required skills matched")

    if lexical_score < 30.0:
        weaknesses.append("Low lexical overlap")
    if semantic_score < 30.0:
        weaknesses.append("Low semantic similarity")
    if skills_score < 40.0:
        weaknesses.append("Low skills match")

    # Add missing skills as weaknesses (bounded)
    for skill in missing_skills[:10]:
        weaknesses.append(skill)

    return strengths, weaknesses


def _build_explainability(
    *,
    cv_text: str,
    job_text: str,
    lexical_score: float,
    semantic_score: float,
    skills_score: float,
    experience_score: float,
    final_score: float,
    matched_skills: list[str],
    missing_skills: list[str],
    recommendation: str,
    strengths: list[str],
    weaknesses: list[str],
    ensemble_score: float | None = None,
) -> dict[str, Any]:
    keyword_explanation = _compute_keyword_explanation(cv_text, job_text)
    decision = "MATCH" if final_score >= 60.0 else "NOT MATCH"

    why = []
    if matched_skills:
        why.append(f"Matched {len(matched_skills)} required skills")
    if keyword_explanation["top_matching_keywords"]:
        why.append("Strong overlap in important CV/job terms")
    if semantic_score >= 60.0:
        why.append("Semantic meaning between CV and job description is strong")
    elif semantic_score < 30.0:
        why.append("Semantic similarity is weak")

    if missing_skills:
        why.append(f"Missing {len(missing_skills)} job skills")
    if keyword_explanation["top_missing_keywords"]:
        why.append("Some important job terms are absent from the CV")

    score_breakdown = {
        "lexical_score": round(float(lexical_score), 2),
        "semantic_score": round(float(semantic_score), 2),
        "skills_score": round(float(skills_score), 2),
        "experience_score": round(float(experience_score), 2),
        "final_score": round(float(final_score), 2),
    }
    if ensemble_score is not None:
        score_breakdown["ensemble_score"] = round(float(ensemble_score), 2)

    return {
        "decision": decision,
        "recommendation": recommendation,
        "score_breakdown": score_breakdown,
        "why": why,
        "top_matching_keywords": keyword_explanation["top_matching_keywords"],
        "top_missing_keywords": keyword_explanation["top_missing_keywords"],
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "strengths": strengths,
        "weaknesses": weaknesses,
    }


def _compute_hybrid_final_score(
    ensemble_score: float,
    lexical_score: float,
    semantic_score: float,
    skills_score: float,
    experience_score: float,
    missing_skills: list[str],
) -> float:
    """Blend model confidence with human-readable scoring.

    The ensemble remains useful for tricky cases, but the final decision should
    lean more heavily on the strongest human-readable signals: skills and
    experience. Lexical overlap remains part of the score with a lighter weight.
    """

    diagnostic_score = (
        0.10 * lexical_score
        + 0.55 * skills_score
        + 0.35 * experience_score
    )
    hybrid_score = 0.10 * ensemble_score + 0.90 * diagnostic_score

    if (
        skills_score >= 85.0
        and semantic_score >= 60.0
        and lexical_score >= 55.0
        and len(missing_skills) <= 2
    ):
        hybrid_score = max(hybrid_score, diagnostic_score)

    if (
        skills_score >= 95.0
        and semantic_score >= 65.0
        and lexical_score >= 60.0
        and not missing_skills
    ):
        hybrid_score = max(hybrid_score, diagnostic_score + 5.0)

    if (
        skills_score >= 95.0
        and semantic_score >= 45.0
        and lexical_score >= 30.0
        and not missing_skills
    ):
        strong_fit_floor = 80.0
        if semantic_score >= 50.0:
            strong_fit_floor += 2.0
        if lexical_score >= 35.0:
            strong_fit_floor += 2.0
        if experience_score >= 10.0:
            strong_fit_floor += 1.0
        hybrid_score = max(hybrid_score, strong_fit_floor)

    if (
        skills_score >= 85.0
        and semantic_score >= 40.0
        and lexical_score >= 25.0
        and len(missing_skills) <= 1
    ):
        hybrid_score = max(hybrid_score, 72.0)

    return float(max(0.0, min(hybrid_score, 100.0)))


def _analyze_legacy(cv_text: str, job_text: str) -> dict[str, Any]:
    lexical_score = _compute_lexical_score(cv_text, job_text)
    semantic_score = _compute_semantic_score(cv_text, job_text)
    skills_data = _compute_skills_match(cv_text, job_text)
    experience_score = _compute_experience_score(cv_text)

    # Final score prioritizes skills and experience, with lexical overlap kept
    # as a lighter supporting signal.
    final_score = (
        0.10 * lexical_score
        + 0.55 * float(skills_data["skills_score"])
        + 0.35 * experience_score
    )
    final_score = float(max(0.0, min(final_score, 100.0)))

    level = _level_from_score(final_score)
    recommendation = _recommendation(final_score)

    strengths, weaknesses = _strengths_and_weaknesses(
        lexical_score,
        semantic_score,
        float(skills_data["skills_score"]),
        skills_data["missing_skills"],
    )

    # New response shape
    payload: dict[str, Any] = {
        "lexical_score": round(lexical_score, 2),
        "semantic_score": round(semantic_score, 2),
        "skills_score": skills_data["skills_score"],
        "experience_score": experience_score,
        "final_score": round(final_score, 2),
        "matched_skills": skills_data["matched_skills"],
        "missing_skills": skills_data["missing_skills"],
        "level": level,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "recommendation": recommendation,
    }
    explanation = _build_explainability(
        cv_text=cv_text,
        job_text=job_text,
        lexical_score=lexical_score,
        semantic_score=semantic_score,
        skills_score=float(skills_data["skills_score"]),
        experience_score=experience_score,
        final_score=final_score,
        matched_skills=list(payload["matched_skills"]),
        missing_skills=list(payload["missing_skills"]),
        recommendation=recommendation,
        strengths=strengths,
        weaknesses=weaknesses,
    )
    payload["xai"] = explanation
    payload["explainability"] = explanation

    # Old response compatibility (test_api.py expects `top_candidates`)
    payload["top_candidates"] = [
        {
            "Resume Index": 0,
            "Match Score": payload["lexical_score"],
            "Level": level,
            "Skill Score": int(len(payload["matched_skills"])),
            "Final Score": payload["final_score"],
            "Strengths": payload["matched_skills"],
            "Weaknesses": payload["missing_skills"],
        }
    ]

    return payload


def _analyze(cv_text: str, job_text: str) -> dict[str, Any]:
    payload = _analyze_legacy(cv_text, job_text)

    try:
        ensemble_score = _predict_ensemble_score(cv_text, job_text)
    except Exception:
        return payload

    final_score = _compute_hybrid_final_score(
        ensemble_score=ensemble_score,
        lexical_score=float(payload["lexical_score"]),
        semantic_score=float(payload["semantic_score"]),
        skills_score=float(payload["skills_score"]),
        experience_score=float(payload["experience_score"]),
        missing_skills=list(payload["missing_skills"]),
    )

    payload["final_score"] = round(final_score, 2)
    payload["recommendation"] = _recommendation(payload["final_score"])
    payload["level"] = _level_from_score(payload["final_score"])
    explanation = _build_explainability(
        cv_text=cv_text,
        job_text=job_text,
        lexical_score=float(payload["lexical_score"]),
        semantic_score=float(payload["semantic_score"]),
        skills_score=float(payload["skills_score"]),
        experience_score=float(payload["experience_score"]),
        final_score=float(payload["final_score"]),
        matched_skills=list(payload["matched_skills"]),
        missing_skills=list(payload["missing_skills"]),
        recommendation=str(payload["recommendation"]),
        strengths=list(payload["strengths"]),
        weaknesses=list(payload["weaknesses"]),
        ensemble_score=ensemble_score,
    )
    payload["xai"] = explanation
    payload["explainability"] = explanation
    if payload.get("top_candidates"):
        payload["top_candidates"][0]["Match Score"] = payload["final_score"]
        payload["top_candidates"][0]["Final Score"] = payload["final_score"]
        payload["top_candidates"][0]["Level"] = payload["level"]

    return payload


def _ensure_uploads_dir() -> Path:
    uploads_dir = Path(__file__).resolve().parent / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return uploads_dir


def _safe_filename(name: str) -> str:
    name = name.strip().replace("\\", "/")
    name = name.split("/")[-1]
    name = re.sub(r"[^a-zA-Z0-9._\- ()]", "_", name)
    return name or "upload.bin"


def _extract_docx_text(data: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts: list[str] = []

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                cell_text = "\n".join(
                    paragraph.text.strip() for paragraph in cell.paragraphs if paragraph.text.strip()
                ).strip()
                if cell_text:
                    parts.append(cell_text)

    # Preserve order while removing duplicate blocks commonly repeated across cells.
    unique_parts: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if part not in seen:
            unique_parts.append(part)
            seen.add(part)

    return "\n".join(unique_parts).strip()


def _extract_text_from_upload(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()

    if suffix == ".txt":
        return data.decode("utf-8", errors="ignore")

    if suffix == ".pdf":
        try:
            import pdfplumber

            text_parts: list[str] = []
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                for page in pdf.pages:
                    text_parts.append(page.extract_text() or "")
            return "\n".join(text_parts).strip()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to extract PDF text: {e}")

    if suffix == ".docx":
        try:
            return _extract_docx_text(data)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to extract DOCX text: {e}")

    raise HTTPException(status_code=415, detail="Unsupported file type. Use PDF/DOCX/TXT.")


# ----------------------------
# Routes
# ----------------------------


@app.get("/")
def root():
    return {"message": "CVisionAI API is running", "status": "ok"}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    cv_text = (req.cv_text or "").strip()
    job_text = (req.job_text or "").strip()

    if not cv_text or not job_text:
        raise HTTPException(status_code=400, detail="cv_text and job_text are required")

    return _analyze(cv_text, job_text)


@app.post("/analyze-upload")
async def analyze_upload(
    request: Request,
    cv_file: Optional[UploadFile] = File(default=None),
    file: Optional[UploadFile] = File(default=None),
    job_text_form: Optional[str] = Form(default=None, alias="job_text"),
):
    """Analyze by uploading a CV file.

    Supports both client variants:
    - New: file field `cv_file` + query param `job_text`
    - Old: file field `file` + form field `job_text`
    """

    # job_text can come from query or form.
    job_text = (request.query_params.get("job_text") or job_text_form or "").strip()
    if not job_text:
        raise HTTPException(status_code=400, detail="job_text is required")

    upload = cv_file or file
    if upload is None:
        raise HTTPException(status_code=400, detail="cv_file (or file) is required")

    original_name = _safe_filename(upload.filename or "upload.bin")
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    # Save to uploads/ for traceability (matches existing repo evidence)
    uploads_dir = _ensure_uploads_dir()
    saved_name = f"{uuid.uuid4()}_{original_name}"
    saved_path = uploads_dir / saved_name
    saved_path.write_bytes(data)

    cv_text = _extract_text_from_upload(original_name, data)
    if not cv_text.strip():
        raise HTTPException(status_code=400, detail="Could not extract any text from the uploaded file")

    result = _analyze(cv_text, job_text)

    # API_GUIDE.md wrapper shape
    return {"filename": original_name, "result": result}
