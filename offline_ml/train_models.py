from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from offline_ml.common import (
    DenseTransformer,
    FixedFeatureSelector,
    GeneticFeatureSelector,
    compute_metrics,
    dump_json,
    ensure_output_dirs,
    write_delivery_report,
)
from offline_ml.config import (
    BEST_ENSEMBLE_MODEL,
    BEST_MODEL_SUMMARY_JSON,
    BEST_SINGLE_MODEL,
    BEST_TREE_MODEL,
    DATASET_SUMMARY_JSON,
    FEATURE_COMPARISON_CSV,
    GA_CANDIDATE_POOL_SIZE,
    GA_GENERATIONS,
    GA_K,
    GA_MUTATION_RATE,
    GA_POPULATION_SIZE,
    GA_TOURNAMENT_SIZE,
    HEURISTIC_K,
    MODEL_METRICS_CSV,
    RANDOM_STATE,
    TEST_PREDICTIONS_CSV,
    TMP_DIR,
    VECTOR_MAX_FEATURES,
    WEAK_LABEL_DATASET_CSV,
)


def load_dataset() -> pd.DataFrame:
    if not WEAK_LABEL_DATASET_CSV.exists():
        raise RuntimeError(
            f"Dataset not found at {WEAK_LABEL_DATASET_CSV}. Run python offline_ml/prepare_dataset.py first."
        )
    return pd.read_csv(WEAK_LABEL_DATASET_CSV)


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        stop_words="english",
        max_features=VECTOR_MAX_FEATURES,
        ngram_range=(1, 1),
        min_df=2,
    )


def build_model_catalog() -> list[dict[str, Any]]:
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        class_weight="balanced_subsample",
        n_jobs=1,
    )
    gb = GradientBoostingClassifier(n_estimators=80, random_state=RANDOM_STATE)
    svm = SVC(
        C=1.0,
        kernel="linear",
        probability=True,
        class_weight="balanced",
        cache_size=1000,
        random_state=RANDOM_STATE,
    )

    return [
        {"model_name": "random_forest", "family": "single", "estimator": rf, "tree_based": True},
        {
            "model_name": "gradient_boosting",
            "family": "single",
            "estimator": gb,
            "tree_based": True,
        },
        {"model_name": "svm", "family": "single", "estimator": svm, "tree_based": False},
        {
            "model_name": "soft_voting",
            "family": "ensemble",
            "tree_based": False,
            "estimator": VotingClassifier(
                estimators=[
                    ("rf", deepcopy(rf)),
                    ("gb", deepcopy(gb)),
                    ("svm", deepcopy(svm)),
                ],
                voting="soft",
            ),
        },
        {
            "model_name": "stacking",
            "family": "ensemble",
            "tree_based": False,
            "estimator": StackingClassifier(
                estimators=[
                    ("rf", deepcopy(rf)),
                    ("gb", deepcopy(gb)),
                    ("svm", deepcopy(svm)),
                ],
                final_estimator=LogisticRegression(max_iter=1000, class_weight="balanced"),
                stack_method="predict_proba",
                cv=3,
                n_jobs=1,
            ),
        },
    ]


def build_pipeline(
    estimator,
    feature_variant: str,
    *,
    vocabulary: dict[str, int] | None = None,
    selector_mask: np.ndarray | None = None,
) -> Pipeline:
    tfidf = build_vectorizer()
    if vocabulary is not None:
        tfidf.set_params(vocabulary=vocabulary)

    steps: list[tuple[str, Any]] = [("tfidf", tfidf)]
    if feature_variant in {"heuristic", "ga"}:
        if selector_mask is None:
            raise ValueError(
                f"selector_mask is required for feature_variant={feature_variant!r}"
            )
        steps.append(("selector", FixedFeatureSelector(selector_mask)))
    steps.append(("to_dense", DenseTransformer()))
    steps.append(("clf", estimator))
    return Pipeline(steps)


def prepare_feature_resources(X: list[str], y: list[int]) -> dict[str, Any]:
    vectorizer = build_vectorizer()
    X_tfidf = vectorizer.fit_transform(X)
    feature_count = X_tfidf.shape[1]

    heuristic_selector = SelectKBest(score_func=chi2, k=min(HEURISTIC_K, feature_count))
    heuristic_selector.fit(X_tfidf, y)

    ga_selector = GeneticFeatureSelector(
        num_features=min(GA_K, feature_count),
        population_size=GA_POPULATION_SIZE,
        generations=GA_GENERATIONS,
        mutation_rate=GA_MUTATION_RATE,
        tournament_size=GA_TOURNAMENT_SIZE,
        candidate_pool_size=min(GA_CANDIDATE_POOL_SIZE, feature_count),
        random_state=RANDOM_STATE,
    )
    ga_selector.fit(X_tfidf, y)

    return {
        "vocabulary": dict(vectorizer.vocabulary_),
        "feature_count": int(feature_count),
        "heuristic_mask": heuristic_selector.get_support(),
        "ga_mask": ga_selector.get_support(),
        "heuristic_selected_count": int(heuristic_selector.get_support().sum()),
        "ga_selected_count": int(ga_selector.get_support().sum()),
    }


def split_dataset(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = dataset[dataset["split"] == "train"].reset_index(drop=True)
    validation_df = dataset[dataset["split"] == "validation"].reset_index(drop=True)
    test_df = dataset[dataset["split"] == "test"].reset_index(drop=True)
    return train_df, validation_df, test_df


def evaluate_pipeline(
    pipeline: Pipeline, X: list[str], y: list[int]
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    probabilities = pipeline.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = compute_metrics(y_true=y, y_pred=predictions.tolist())
    return metrics, predictions, probabilities


def summarize_feature_selection(metrics_df: pd.DataFrame) -> pd.DataFrame:
    val_df = metrics_df[metrics_df["split"] == "validation"]
    baseline_df = val_df[val_df["feature_variant"] == "baseline"][
        ["model_name", "f1_macro", "accuracy"]
    ].rename(columns={"f1_macro": "baseline_f1_macro", "accuracy": "baseline_accuracy"})
    comparison = baseline_df.copy()

    for variant in ("heuristic", "ga"):
        variant_df = val_df[val_df["feature_variant"] == variant][
            ["model_name", "f1_macro", "accuracy"]
        ].rename(
            columns={
                "f1_macro": f"{variant}_f1_macro",
                "accuracy": f"{variant}_accuracy",
            }
        )
        comparison = comparison.merge(variant_df, on="model_name", how="left")
        comparison[f"{variant}_delta_f1_macro"] = (
            comparison[f"{variant}_f1_macro"] - comparison["baseline_f1_macro"]
        )
        comparison[f"{variant}_delta_accuracy"] = (
            comparison[f"{variant}_accuracy"] - comparison["baseline_accuracy"]
        )

    comparison["best_selector_delta_f1_macro"] = comparison[
        ["heuristic_delta_f1_macro", "ga_delta_f1_macro"]
    ].max(axis=1)
    return comparison.sort_values("best_selector_delta_f1_macro", ascending=False).reset_index(
        drop=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate offline CV/job matching models.")
    parser.parse_args()

    ensure_output_dirs()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(TMP_DIR))
    os.environ.setdefault("TMP", str(TMP_DIR))
    os.environ.setdefault("TEMP", str(TMP_DIR))
    dataset = load_dataset()
    dataset_summary = json.loads(DATASET_SUMMARY_JSON.read_text(encoding="utf-8"))
    train_df, validation_df, test_df = split_dataset(dataset)

    X_train = train_df["pair_text"].tolist()
    y_train = train_df["label"].astype(int).tolist()
    X_val = validation_df["pair_text"].tolist()
    y_val = validation_df["label"].astype(int).tolist()

    X_train_val = pd.concat([train_df["pair_text"], validation_df["pair_text"]]).tolist()
    y_train_val = pd.concat([train_df["label"], validation_df["label"]]).astype(int).tolist()
    X_test = test_df["pair_text"].tolist()
    y_test = test_df["label"].astype(int).tolist()
    train_resources = prepare_feature_resources(X_train, y_train)
    train_val_resources = prepare_feature_resources(X_train_val, y_train_val)

    metric_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    feature_variants = ("baseline", "heuristic", "ga")

    for model_spec in build_model_catalog():
        for feature_variant in feature_variants:
            selector_mask_train = (
                train_resources.get(f"{feature_variant}_mask")
                if feature_variant != "baseline"
                else None
            )
            pipeline_val = build_pipeline(
                estimator=deepcopy(model_spec["estimator"]),
                feature_variant=feature_variant,
                vocabulary=train_resources["vocabulary"],
                selector_mask=selector_mask_train,
            )
            pipeline_val.fit(X_train, y_train)
            val_metrics, _, _ = evaluate_pipeline(pipeline_val, X_val, y_val)
            metric_rows.append(
                {
                    "model_name": model_spec["model_name"],
                    "model_family": model_spec["family"],
                    "feature_variant": feature_variant,
                    "split": "validation",
                    **val_metrics,
                }
            )

            selector_mask_train_val = (
                train_val_resources.get(f"{feature_variant}_mask")
                if feature_variant != "baseline"
                else None
            )
            pipeline_test = build_pipeline(
                estimator=deepcopy(model_spec["estimator"]),
                feature_variant=feature_variant,
                vocabulary=train_val_resources["vocabulary"],
                selector_mask=selector_mask_train_val,
            )
            pipeline_test.fit(X_train_val, y_train_val)
            test_metrics, test_predictions, test_probabilities = evaluate_pipeline(
                pipeline_test, X_test, y_test
            )
            metric_rows.append(
                {
                    "model_name": model_spec["model_name"],
                    "model_family": model_spec["family"],
                    "feature_variant": feature_variant,
                    "split": "test",
                    **test_metrics,
                }
            )

            candidates.append(
                {
                    "model_name": model_spec["model_name"],
                    "family": model_spec["family"],
                    "feature_variant": feature_variant,
                    "tree_based": model_spec["tree_based"],
                    "validation_metrics": val_metrics,
                    "test_metrics": test_metrics,
                    "pipeline": pipeline_test,
                    "test_predictions": test_predictions,
                    "test_probabilities": test_probabilities,
                }
            )

    metrics_df = pd.DataFrame(metric_rows).sort_values(
        ["split", "f1_macro", "accuracy"], ascending=[True, False, False]
    )
    metrics_df.to_csv(MODEL_METRICS_CSV, index=False)

    comparison_df = summarize_feature_selection(metrics_df)
    comparison_df.to_csv(FEATURE_COMPARISON_CSV, index=False)

    single_candidates = [c for c in candidates if c["family"] == "single"]
    ensemble_candidates = [c for c in candidates if c["family"] == "ensemble"]
    tree_candidates = [c for c in candidates if c["tree_based"]]

    best_single = max(single_candidates, key=lambda item: item["validation_metrics"]["f1_macro"])
    best_ensemble = max(ensemble_candidates, key=lambda item: item["validation_metrics"]["f1_macro"])
    best_tree = max(tree_candidates, key=lambda item: item["validation_metrics"]["f1_macro"])

    joblib.dump(best_single["pipeline"], BEST_SINGLE_MODEL)
    joblib.dump(best_ensemble["pipeline"], BEST_ENSEMBLE_MODEL)
    joblib.dump(best_tree["pipeline"], BEST_TREE_MODEL)

    best_single_predictions = pd.DataFrame(
        {
            "pair_id": test_df["pair_id"],
            "label": y_test,
            "prediction": best_single["test_predictions"],
            "match_probability": best_single["test_probabilities"],
            "job_title": test_df["job_title"],
            "resume_name": test_df["resume_name"],
            "pair_text": test_df["pair_text"],
        }
    )
    best_single_predictions.to_csv(TEST_PREDICTIONS_CSV, index=False)

    summary = {
        "selection_metric": "macro_f1",
        "dataset": dataset_summary,
        "best_single": {
            "model_name": best_single["model_name"],
            "feature_variant": best_single["feature_variant"],
            "model_path": str(BEST_SINGLE_MODEL),
            "validation_metrics": best_single["validation_metrics"],
            "test_metrics": best_single["test_metrics"],
        },
        "best_ensemble": {
            "model_name": best_ensemble["model_name"],
            "feature_variant": best_ensemble["feature_variant"],
            "model_path": str(BEST_ENSEMBLE_MODEL),
            "validation_metrics": best_ensemble["validation_metrics"],
            "test_metrics": best_ensemble["test_metrics"],
        },
        "best_tree": {
            "model_name": best_tree["model_name"],
            "feature_variant": best_tree["feature_variant"],
            "model_path": str(BEST_TREE_MODEL),
            "validation_metrics": best_tree["validation_metrics"],
            "test_metrics": best_tree["test_metrics"],
        },
        "feature_selection": {
            "heuristic_k": HEURISTIC_K,
            "ga_k": GA_K,
            "ga_population_size": GA_POPULATION_SIZE,
            "ga_generations": GA_GENERATIONS,
            "ga_mutation_rate": GA_MUTATION_RATE,
            "heuristic_selected_count": train_val_resources["heuristic_selected_count"],
            "ga_selected_count": train_val_resources["ga_selected_count"],
            "best_heuristic_delta_f1_macro": float(
                comparison_df["heuristic_delta_f1_macro"].max()
            ),
            "best_ga_delta_f1_macro": float(comparison_df["ga_delta_f1_macro"].max()),
        },
        "artifacts": {
            "metrics_csv": str(MODEL_METRICS_CSV),
            "feature_comparison_csv": str(FEATURE_COMPARISON_CSV),
            "test_predictions_csv": str(TEST_PREDICTIONS_CSV),
        },
    }
    dump_json(BEST_MODEL_SUMMARY_JSON, summary)

    write_delivery_report(
        summary=summary,
        artifacts={
            "Metrics CSV": str(MODEL_METRICS_CSV),
            "Feature comparison CSV": str(FEATURE_COMPARISON_CSV),
            "Best model summary JSON": str(BEST_MODEL_SUMMARY_JSON),
            "Best single model": str(BEST_SINGLE_MODEL),
            "Best ensemble model": str(BEST_ENSEMBLE_MODEL),
            "Best tree model": str(BEST_TREE_MODEL),
            "Test predictions": str(TEST_PREDICTIONS_CSV),
        },
    )

    print(f"Model metrics saved to: {MODEL_METRICS_CSV}")
    print(f"Feature comparison saved to: {FEATURE_COMPARISON_CSV}")
    print(f"Best model summary saved to: {BEST_MODEL_SUMMARY_JSON}")


if __name__ == "__main__":
    main()
