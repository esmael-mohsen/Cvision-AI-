def extract_skills(text: str):
    """
    Smart keyword-based extraction (reliable + simple)
    """

    text = text.lower()

    skills_pool = [
        "python",
        "java",
        "sql",
        "machine learning",
        "deep learning",
        "nlp",
        "computer vision",
        "radiology",
        "surgery",
        "diagnosis",
        "medical",
        "doctor",
        "patient",
        "clinical",
        "treatment",
    ]

    found_skills = []

    for skill in skills_pool:
        if skill in text:
            found_skills.append(skill)

    return list(set(found_skills))
