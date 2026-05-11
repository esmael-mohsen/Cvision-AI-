from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from offline_ml.common import (
    compute_skill_overlap,
    dump_json,
    ensure_output_dirs,
    load_jobs,
    load_resumes,
    make_pair_text,
)
from offline_ml.config import (
    DATASET_SUMMARY_JSON,
    RANDOM_STATE,
    TOP_CANDIDATE_SCAN,
    TOP_NEGATIVES_PER_JOB,
    TOP_POSITIVES_PER_JOB,
    WEAK_LABEL_DATASET_CSV,
)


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

    dataset = pd.DataFrame.from_records(records)
    return dataset, jobs, resumes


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

    print(f"Weak-labeled dataset saved to: {WEAK_LABEL_DATASET_CSV}")
    print(f"Dataset summary saved to: {DATASET_SUMMARY_JSON}")
    print(summary)


if __name__ == "__main__":
    main()
