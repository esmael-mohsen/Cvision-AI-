from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = PROJECT_ROOT / "results" / "analysis"
MODELS_DIR = ANALYSIS_DIR / "models"

JOBS_CSV = PROJECT_ROOT / "data" / "job_descriptions" / "data.csv"
RESUMES_DIR = PROJECT_ROOT / "results" / "processed_resumes"

WEAK_LABEL_DATASET_CSV = ANALYSIS_DIR / "weak_labeled_dataset.csv"
DATASET_SUMMARY_JSON = ANALYSIS_DIR / "dataset_summary.json"
MODEL_METRICS_CSV = ANALYSIS_DIR / "model_metrics.csv"
FEATURE_COMPARISON_CSV = ANALYSIS_DIR / "feature_selection_comparison.csv"
BEST_MODEL_SUMMARY_JSON = ANALYSIS_DIR / "best_model_summary.json"
TEST_PREDICTIONS_CSV = ANALYSIS_DIR / "test_predictions.csv"
BENCHMARK_SEED_CSV = PROJECT_ROOT / "offline_ml" / "manual_benchmark_seed.csv"
BENCHMARK_DATASET_CSV = ANALYSIS_DIR / "manual_benchmark_dataset.csv"
BENCHMARK_PREDICTIONS_CSV = ANALYSIS_DIR / "benchmark_predictions.csv"
BENCHMARK_METRICS_CSV = ANALYSIS_DIR / "benchmark_metrics.csv"
BENCHMARK_SUMMARY_JSON = ANALYSIS_DIR / "benchmark_summary.json"
BENCHMARK_EXAMPLES_CSV = ANALYSIS_DIR / "benchmark_improvement_examples.csv"
TMP_DIR = ANALYSIS_DIR / "tmp"

BEST_SINGLE_MODEL = MODELS_DIR / "best_single_model.joblib"
BEST_ENSEMBLE_MODEL = MODELS_DIR / "best_ensemble_model.joblib"
BEST_TREE_MODEL = MODELS_DIR / "best_tree_model.joblib"

LIME_POSITIVE_HTML = ANALYSIS_DIR / "lime_positive.html"
LIME_NEGATIVE_HTML = ANALYSIS_DIR / "lime_negative.html"
SHAP_SUMMARY_PNG = ANALYSIS_DIR / "shap_summary.png"
SHAP_TOP_FEATURES_JSON = ANALYSIS_DIR / "shap_top_features.json"
DELIVERY_REPORT_MD = ANALYSIS_DIR / "delivery_report.md"

RANDOM_STATE = 42
VECTOR_MAX_FEATURES = 1500
HEURISTIC_K = 400
GA_K = 250
GA_POPULATION_SIZE = 12
GA_GENERATIONS = 8
GA_MUTATION_RATE = 0.08
GA_TOURNAMENT_SIZE = 3
GA_CANDIDATE_POOL_SIZE = 600
TOP_POSITIVES_PER_JOB = 3
TOP_NEGATIVES_PER_JOB = 3
TOP_CANDIDATE_SCAN = 15
MAX_JOB_CHARS = 2000
MAX_RESUME_CHARS = 2000
