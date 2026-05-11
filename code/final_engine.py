from engine.level_classifier import extract_experience_years
from engine.lexical import compute_lexical_score
from engine.preprocessing import preprocess_text
from engine.semantic import compute_semantic_score
from engine.skills import extract_skills


def run_pipeline(cv_text: str):
    """
    General CV Intelligence Pipeline (NO job dependency)
    """

    # 1) preprocessing
    cv_clean = preprocess_text(cv_text)

    # 2) semantic + lexical (self-analysis instead of job comparison)
    lexical_score = compute_lexical_score(cv_clean, cv_clean)
    semantic_score = compute_semantic_score(cv_clean, cv_clean)

    # 3) dynamic skill extraction (NOT word overlap anymore)
    matched_skills = extract_skills(cv_clean)

    # 4) experience estimation (real logic instead of keywords)
    experience_years = extract_experience_years(cv_clean)

    # 5) skill richness score (based on diversity, not job match)
    skills_score = min(len(set(matched_skills)) / 20, 1.0)

    # 6) experience score normalization
    experience_score = min(experience_years / 10, 1.0)

    # 7) final score (CV quality score not job match)
    final_score = (
        0.40 * semantic_score + 0.25 * lexical_score + 0.20 * skills_score + 0.15 * experience_score
    )

    # 8) level classification
    if experience_years >= 7:
        level = "Senior"
    elif experience_years >= 3:
        level = "Mid"
    else:
        level = "Junior"

    # 9) explainability (VERY IMPORTANT)
    strengths = []
    weaknesses = []

    if semantic_score > 70:
        strengths.append("Strong semantic clarity in CV content")

    if len(matched_skills) > 10:
        strengths.append("Rich technical skill set detected")

    if experience_years < 2:
        weaknesses.append("Limited professional experience detected")

    if len(matched_skills) < 5:
        weaknesses.append("Skill diversity is low")

    # 10) explanation layer (WHY result happened)
    explanation = {
        "why_this_score": [
            "Score based on semantic understanding of CV",
            "Skill extraction from full text analysis",
            "Experience inferred from timeline patterns",
        ],
        "top_skills_detected": matched_skills[:10],
        "experience_years": experience_years,
    }

    return {
        "lexical_score": round(lexical_score, 2),
        "semantic_score": round(semantic_score, 2),
        "skills_score": round(skills_score * 100, 2),
        "experience_score": round(experience_score * 100, 2),
        "final_score": round(final_score * 100, 2),
        "matched_skills": matched_skills,
        "level": level,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "explainability": explanation,
    }
