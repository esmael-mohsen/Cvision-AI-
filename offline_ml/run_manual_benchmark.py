from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from offline_ml.common import compute_metrics, dump_json, ensure_output_dirs, load_jobs, load_resumes, write_delivery_report
from offline_ml.config import (
    BENCHMARK_DATASET_CSV,
    BENCHMARK_EXAMPLES_CSV,
    BENCHMARK_METRICS_CSV,
    BENCHMARK_PREDICTIONS_CSV,
    BENCHMARK_SEED_CSV,
    BENCHMARK_SUMMARY_JSON,
    BEST_MODEL_SUMMARY_JSON,
)


def load_app_module():
    app_path = Path("code") / "app.py"
    spec = importlib.util.spec_from_file_location("cvision_api_app", app_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load app module from {app_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_benchmark_dataset() -> pd.DataFrame:
    jobs = {job.job_id: job for job in load_jobs()}
    resumes = {resume.resume_name: resume for resume in load_resumes()}
    seed_df = pd.read_csv(BENCHMARK_SEED_CSV)

    rows: list[dict[str, object]] = []
    for row in seed_df.to_dict(orient="records"):
        job = jobs.get(int(row["job_id"]))
        resume = resumes.get(str(row["resume_name"]))
        if job is None:
            raise RuntimeError(f"Benchmark job_id not found: {row['job_id']}")
        if resume is None:
            raise RuntimeError(f"Benchmark resume not found: {row['resume_name']}")
        rows.append(
            {
                "benchmark_id": int(row["benchmark_id"]),
                "job_id": job.job_id,
                "job_title": job.job_title,
                "resume_name": resume.resume_name,
                "label": int(row["label"]),
                "rationale": str(row["rationale"]),
                "job_text": job.job_text,
                "resume_text": resume.resume_text,
            }
        )

    benchmark_df = pd.DataFrame(rows).sort_values("benchmark_id").reset_index(drop=True)
    benchmark_df.to_csv(BENCHMARK_DATASET_CSV, index=False)
    return benchmark_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run manual benchmark comparing legacy scoring vs ensemble scoring.")
    parser.parse_args()

    ensure_output_dirs()
    benchmark_df = build_benchmark_dataset()
    app_module = load_app_module()

    prediction_rows: list[dict[str, object]] = []
    for row in benchmark_df.to_dict(orient="records"):
        legacy_result = app_module._analyze_legacy(str(row["resume_text"]), str(row["job_text"]))
        ensemble_result = app_module._analyze(str(row["resume_text"]), str(row["job_text"]))

        legacy_score = float(legacy_result["final_score"])
        ensemble_score = float(ensemble_result["final_score"])
        legacy_pred = 1 if legacy_score >= 60.0 else 0
        ensemble_pred = 1 if ensemble_score >= 60.0 else 0

        prediction_rows.append(
            {
                "benchmark_id": int(row["benchmark_id"]),
                "job_title": row["job_title"],
                "resume_name": row["resume_name"],
                "label": int(row["label"]),
                "old_final_score": legacy_score,
                "old_prediction": legacy_pred,
                "new_final_score": ensemble_score,
                "new_prediction": ensemble_pred,
                "rationale": row["rationale"],
            }
        )

    predictions_df = pd.DataFrame(prediction_rows)
    predictions_df.to_csv(BENCHMARK_PREDICTIONS_CSV, index=False)

    y_true = predictions_df["label"].astype(int).tolist()
    old_metrics = compute_metrics(y_true, predictions_df["old_prediction"].astype(int).tolist())
    new_metrics = compute_metrics(y_true, predictions_df["new_prediction"].astype(int).tolist())

    metrics_df = pd.DataFrame(
        [
            {"scoring_mode": "old", **old_metrics},
            {"scoring_mode": "new_ensemble", **new_metrics},
        ]
    )
    metrics_df.to_csv(BENCHMARK_METRICS_CSV, index=False)

    improvement_df = predictions_df[
        (predictions_df["old_prediction"] != predictions_df["label"])
        & (predictions_df["new_prediction"] == predictions_df["label"])
    ].copy()
    improvement_df.to_csv(BENCHMARK_EXAMPLES_CSV, index=False)

    summary = json.loads(BEST_MODEL_SUMMARY_JSON.read_text(encoding="utf-8"))
    summary["benchmark"] = {
        "pairs_count": int(len(predictions_df)),
        "old": old_metrics,
        "new": new_metrics,
        "delta_f1_macro": float(new_metrics["f1_macro"] - old_metrics["f1_macro"]),
        "improved_examples": int(len(improvement_df)),
    }
    dump_json(BENCHMARK_SUMMARY_JSON, summary["benchmark"])
    dump_json(BEST_MODEL_SUMMARY_JSON, summary)

    write_delivery_report(
        summary=summary,
        artifacts={
            "Metrics CSV": summary["artifacts"]["metrics_csv"],
            "Feature comparison CSV": summary["artifacts"]["feature_comparison_csv"],
            "Best model summary JSON": str(BEST_MODEL_SUMMARY_JSON),
            "Benchmark dataset": str(BENCHMARK_DATASET_CSV),
            "Benchmark predictions": str(BENCHMARK_PREDICTIONS_CSV),
            "Benchmark metrics": str(BENCHMARK_METRICS_CSV),
            "Improved benchmark examples": str(BENCHMARK_EXAMPLES_CSV),
            "LIME positive explanation": summary["artifacts"].get("lime_positive_html", ""),
            "LIME negative explanation": summary["artifacts"].get("lime_negative_html", ""),
            "SHAP summary plot": summary["artifacts"].get("shap_summary_png", ""),
        },
    )

    print(f"Benchmark dataset saved to: {BENCHMARK_DATASET_CSV}")
    print(f"Benchmark predictions saved to: {BENCHMARK_PREDICTIONS_CSV}")
    print(f"Benchmark metrics saved to: {BENCHMARK_METRICS_CSV}")


if __name__ == "__main__":
    main()
