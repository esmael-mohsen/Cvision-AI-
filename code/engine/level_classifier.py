import re


def extract_experience_years(text: str):
    years = re.findall(r"(20\d{2}|19\d{2})", text)
    years = sorted(list(set(map(int, years))))

    if len(years) >= 2:
        return max(years) - min(years)

    return 0
