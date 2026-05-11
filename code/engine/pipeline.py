def run_pipeline(cv_text: str, job_text: str):
    try:
        # =========================
        # PREPROCESSING
        # =========================
        cv_clean = preprocess_text(cv_text)
        job_clean = preprocess_text(job_text)

        # =========================
        # SCORES
        # =========================
        lexical_score = tfidf_score(cv_clean, job_clean)

        semantic = semantic_score(cv_clean, job_clean)

        skills_data = match_skills(cv_clean, job_clean)

        experience_score = compute_experience_score(cv_clean)

        # =========================
        # NORMALIZATION (IMPORTANT FIX)
        # =========================
        lexical_score = min(max(lexical_score, 0), 100)
        semantic = min(max(semantic, 0), 100)

        # =========================
        # FINAL SCORE (BALANCED)
        # =========================
        final_score = (
            0.30 * lexical_score
            + 0.40 * semantic
            + 0.20 * skills_data["skills_score"]
            + 0.10 * experience_score
        )

        # =========================
        # LEVEL (FIXED)
        # =========================
        if final_score >= 80:
            level = "Senior"
        elif final_score >= 60:
            level = "Mid"
        else:
            level = "Junior"

        # =========================
        # RESPONSE
        # =========================
        return {
            "lexical_score": round(lexical_score, 2),
            "semantic_score": round(semantic, 2),
            "skills_score": skills_data["skills_score"],
            "experience_score": experience_score,
            "final_score": round(final_score, 2),
            "matched_skills": skills_data["matched_skills"],
            "missing_skills": skills_data["missing_skills"],
            "level": level,
            "strengths": build_strengths(skills_data["skills_score"], semantic),
            "weaknesses": build_weaknesses(
                skills_data["skills_score"], skills_data["missing_skills"], lexical_score
            ),
            "recommendation": build_recommendation(final_score),
        }

    except Exception as e:
        return {"error": str(e), "final_score": 0, "recommendation": "Error"}
