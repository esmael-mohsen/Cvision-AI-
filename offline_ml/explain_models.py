from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_text import LimeTextExplainer
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from offline_ml.common import dump_json, ensure_output_dirs, write_delivery_report
from offline_ml.config import (
    BEST_MODEL_SUMMARY_JSON,
    BEST_SINGLE_MODEL,
    BEST_TREE_MODEL,
    LIME_NEGATIVE_HTML,
    LIME_POSITIVE_HTML,
    SHAP_SUMMARY_PNG,
    SHAP_TOP_FEATURES_JSON,
    TEST_PREDICTIONS_CSV,
    WEAK_LABEL_DATASET_CSV,
)


matplotlib.use("Agg")


class DenseTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if sparse.issparse(X):
            return X.toarray()
        return np.asarray(X)


def load_inputs():
    if not BEST_MODEL_SUMMARY_JSON.exists():
        raise RuntimeError(
            f"Model summary not found at {BEST_MODEL_SUMMARY_JSON}. Run python offline_ml/train_models.py first."
        )
    summary = json.loads(BEST_MODEL_SUMMARY_JSON.read_text(encoding="utf-8"))
    predictions = pd.read_csv(TEST_PREDICTIONS_CSV)
    dataset = pd.read_csv(WEAK_LABEL_DATASET_CSV)
    return summary, predictions, dataset


def write_lime_explanations(model, predictions_df: pd.DataFrame) -> None:
    explainer = LimeTextExplainer(class_names=["NOT MATCH", "MATCH"])

    positive_row = predictions_df[predictions_df["label"] == 1].sort_values(
        "match_probability", ascending=False
    ).iloc[0]
    negative_row = predictions_df[predictions_df["label"] == 0].sort_values(
        "match_probability", ascending=True
    ).iloc[0]

    positive_exp = explainer.explain_instance(
        positive_row["pair_text"], model.predict_proba, num_features=10
    )
    negative_exp = explainer.explain_instance(
        negative_row["pair_text"], model.predict_proba, num_features=10
    )

    LIME_POSITIVE_HTML.write_text(positive_exp.as_html(), encoding="utf-8")
    LIME_NEGATIVE_HTML.write_text(negative_exp.as_html(), encoding="utf-8")


def extract_tree_features(model, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    tfidf = model.named_steps["tfidf"]
    selector = model.named_steps.get("selector")
    classifier_input = tfidf.transform(texts)
    feature_names = tfidf.get_feature_names_out()

    if selector is not None:
        classifier_input = selector.transform(classifier_input)
        feature_names = feature_names[selector.get_support()]

    dense = classifier_input.toarray()
    return dense, feature_names


def write_shap_outputs(tree_model, dataset: pd.DataFrame) -> None:
    test_rows = dataset[dataset["split"] == "test"].reset_index(drop=True)
    sample_texts = test_rows["pair_text"].tolist()[:200]
    dense_matrix, feature_names = extract_tree_features(tree_model, sample_texts)

    classifier = tree_model.named_steps["clf"]
    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(dense_matrix)

    if isinstance(shap_values, list):
        shap_for_plot = shap_values[1]
    elif getattr(shap_values, "ndim", 0) == 3:
        shap_for_plot = shap_values[:, :, 1]
    else:
        shap_for_plot = shap_values

    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_for_plot,
        dense_matrix,
        feature_names=feature_names,
        show=False,
        max_display=15,
    )
    plt.tight_layout()
    plt.savefig(SHAP_SUMMARY_PNG, dpi=200, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_for_plot).mean(axis=0)
    top_indices = np.argsort(mean_abs)[::-1][:15]
    top_features = [
        {"feature": str(feature_names[idx]), "importance": float(mean_abs[idx])}
        for idx in top_indices
    ]
    dump_json(SHAP_TOP_FEATURES_JSON, {"top_features": top_features})


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LIME and SHAP artifacts for offline CVisionAI models.")
    parser.parse_args()

    ensure_output_dirs()
    summary, predictions_df, dataset_df = load_inputs()

    best_single_model = joblib.load(BEST_SINGLE_MODEL)
    best_tree_model = joblib.load(BEST_TREE_MODEL)

    write_lime_explanations(best_single_model, predictions_df)
    write_shap_outputs(best_tree_model, dataset_df)

    summary["artifacts"].update(
        {
            "lime_positive_html": str(LIME_POSITIVE_HTML),
            "lime_negative_html": str(LIME_NEGATIVE_HTML),
            "shap_summary_png": str(SHAP_SUMMARY_PNG),
            "shap_top_features_json": str(SHAP_TOP_FEATURES_JSON),
        }
    )
    dump_json(BEST_MODEL_SUMMARY_JSON, summary)

    write_delivery_report(
        summary=summary,
        artifacts={
            "Metrics CSV": summary["artifacts"]["metrics_csv"],
            "Feature comparison CSV": summary["artifacts"]["feature_comparison_csv"],
            "Best model summary JSON": str(BEST_MODEL_SUMMARY_JSON),
            "LIME positive explanation": str(LIME_POSITIVE_HTML),
            "LIME negative explanation": str(LIME_NEGATIVE_HTML),
            "SHAP summary plot": str(SHAP_SUMMARY_PNG),
            "SHAP top features JSON": str(SHAP_TOP_FEATURES_JSON),
        },
    )

    print(f"LIME positive explanation saved to: {LIME_POSITIVE_HTML}")
    print(f"LIME negative explanation saved to: {LIME_NEGATIVE_HTML}")
    print(f"SHAP summary saved to: {SHAP_SUMMARY_PNG}")


if __name__ == "__main__":
    main()
