from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from offline_ml.config import (
    ANALYSIS_DIR,
    BENCHMARK_METRICS_CSV,
    DELIVERY_REPORT_MD,
    GA_CANDIDATE_POOL_SIZE,
    GA_GENERATIONS,
    GA_K,
    GA_MUTATION_RATE,
    GA_POPULATION_SIZE,
    GA_TOURNAMENT_SIZE,
    JOBS_CSV,
    MAX_JOB_CHARS,
    MAX_RESUME_CHARS,
    MODELS_DIR,
    RESUMES_DIR,
)


SKILL_ALIASES: dict[str, list[str]] = {
    "flutter": ["flutter", "flutter sdk"],
    "dart": ["dart"],
    "react": ["react", "reactjs", "react.js"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vuejs", "vue.js"],
    "react native": ["react native", "react-native"],
    "node.js": ["node", "nodejs", "node.js", "node js"],
    "express": ["express", "expressjs"],
    "python": ["python", "py"],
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
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "machine learning": ["machine learning"],
    "deep learning": ["deep learning"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision"],
}


@dataclass(frozen=True)
class ResumeRecord:
    resume_id: int
    resume_name: str
    resume_text: str
    cleaned_text: str
    skills: set[str]
    family: str


@dataclass(frozen=True)
class JobRecord:
    job_id: int
    job_title: str
    job_text: str
    cleaned_text: str
    skills: set[str]
    family: str


class DenseTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if sparse.issparse(X):
            return X.toarray()
        return np.asarray(X)


class FixedFeatureSelector(BaseEstimator, TransformerMixin):
    """Apply a precomputed boolean feature mask inside sklearn pipelines."""

    def __init__(self, support_mask: np.ndarray):
        self.support_mask = np.asarray(support_mask, dtype=bool)

    def fit(self, X, y=None):
        if X.shape[1] != self.support_mask.shape[0]:
            raise ValueError(
                "Feature mask length does not match transformed feature count."
            )
        return self

    def transform(self, X):
        return X[:, self.support_mask]

    def get_support(self):
        return self.support_mask


class GeneticFeatureSelector(BaseEstimator, TransformerMixin):
    """Feature selector that uses a small GA over a filtered TF-IDF pool.

    The GA is optimized for classification quality, not only raw keyword scores.
    It uses a fast internal validation split plus logistic regression macro-F1
    to score candidate subsets.
    """

    def __init__(
        self,
        num_features: int = GA_K,
        population_size: int = GA_POPULATION_SIZE,
        generations: int = GA_GENERATIONS,
        mutation_rate: float = GA_MUTATION_RATE,
        tournament_size: int = GA_TOURNAMENT_SIZE,
        candidate_pool_size: int = GA_CANDIDATE_POOL_SIZE,
        random_state: int = 42,
    ):
        self.num_features = num_features
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.candidate_pool_size = candidate_pool_size
        self.random_state = random_state

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("GeneticFeatureSelector requires labels during fit.")
        if sparse.issparse(X):
            X = X.tocsr()
        y_array = np.asarray(y)
        n_features = X.shape[1]
        if n_features == 0:
            raise ValueError("Cannot fit feature selector on empty feature matrix.")

        target_k = min(max(1, self.num_features), n_features)
        if target_k == n_features:
            self.support_mask_ = np.ones(n_features, dtype=bool)
            return self

        chi2_scores, _ = chi2(X, y_array)
        chi2_scores = np.nan_to_num(chi2_scores, nan=0.0, posinf=0.0, neginf=0.0)

        pool_size = min(max(target_k, self.candidate_pool_size), n_features)
        candidate_indices = np.argsort(chi2_scores)[::-1][:pool_size]
        local_scores = chi2_scores[candidate_indices]
        local_dim = candidate_indices.shape[0]

        if local_dim <= target_k:
            support_mask = np.zeros(n_features, dtype=bool)
            support_mask[candidate_indices] = True
            self.support_mask_ = support_mask
            return self

        X_train, X_val, y_train, y_val = train_test_split(
            X[:, candidate_indices],
            y_array,
            test_size=0.20,
            random_state=self.random_state,
            stratify=y_array,
        )

        rng = np.random.default_rng(self.random_state)
        cache: dict[tuple[int, ...], float] = {}

        def repair(chromosome: np.ndarray) -> np.ndarray:
            chromosome = chromosome.astype(np.int8, copy=True)
            selected = int(chromosome.sum())
            if selected == target_k:
                return chromosome
            if selected < target_k:
                zero_idx = np.where(chromosome == 0)[0]
                if zero_idx.size:
                    add_order = zero_idx[np.argsort(local_scores[zero_idx])[::-1]]
                    chromosome[add_order[: target_k - selected]] = 1
                return chromosome

            one_idx = np.where(chromosome == 1)[0]
            if one_idx.size:
                drop_order = one_idx[np.argsort(local_scores[one_idx])]
                chromosome[drop_order[: selected - target_k]] = 0
            return chromosome

        def random_chromosome() -> np.ndarray:
            chromosome = np.zeros(local_dim, dtype=np.int8)
            selected_idx = rng.choice(local_dim, size=target_k, replace=False)
            chromosome[selected_idx] = 1
            return chromosome

        def fitness(chromosome: np.ndarray) -> float:
            key = tuple(int(value) for value in chromosome.tolist())
            if key in cache:
                return cache[key]

            selected = np.flatnonzero(chromosome)
            if selected.size == 0:
                cache[key] = 0.0
                return 0.0

            clf = LogisticRegression(
                max_iter=300,
                class_weight="balanced",
                solver="liblinear",
                random_state=self.random_state,
            )
            clf.fit(X_train[:, selected], y_train)
            predictions = clf.predict(X_val[:, selected])
            macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)
            chi2_bonus = float(local_scores[selected].mean()) * 1e-6
            cache[key] = float(macro_f1 + chi2_bonus)
            return cache[key]

        def tournament_select(
            population: list[np.ndarray], scores: list[float]
        ) -> np.ndarray:
            bracket_size = min(max(2, self.tournament_size), len(population))
            bracket = rng.choice(len(population), size=bracket_size, replace=False)
            winner = max(bracket, key=lambda idx: scores[idx])
            return population[winner]

        def crossover(parent_a: np.ndarray, parent_b: np.ndarray) -> np.ndarray:
            point = int(rng.integers(1, local_dim))
            child = np.concatenate([parent_a[:point], parent_b[point:]])
            return repair(child)

        def mutate(chromosome: np.ndarray) -> np.ndarray:
            mutated = chromosome.copy()
            mutation_mask = rng.random(local_dim) < self.mutation_rate
            mutated[mutation_mask] = 1 - mutated[mutation_mask]
            return repair(mutated)

        seed = np.zeros(local_dim, dtype=np.int8)
        seed[:target_k] = 1
        population = [seed] + [random_chromosome() for _ in range(self.population_size - 1)]

        for _ in range(self.generations):
            scores = [fitness(chromosome) for chromosome in population]
            elite_order = np.argsort(scores)[::-1]
            elite_count = max(2, self.population_size // 4)
            next_population = [population[idx].copy() for idx in elite_order[:elite_count]]

            while len(next_population) < self.population_size:
                parent_a = tournament_select(population, scores)
                parent_b = tournament_select(population, scores)
                child = crossover(parent_a, parent_b)
                child = mutate(child)
                next_population.append(child)

            population = next_population

        final_scores = [fitness(chromosome) for chromosome in population]
        best = population[int(np.argmax(final_scores))]

        support_mask = np.zeros(n_features, dtype=bool)
        support_mask[candidate_indices[np.flatnonzero(best)]] = True
        self.support_mask_ = support_mask
        return self

    def transform(self, X):
        return X[:, self.support_mask_]

    def get_support(self):
        return self.support_mask_


def ensure_output_dirs() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _normalize_for_skills(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+\#\.]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_skills(text: str) -> set[str]:
    normalized = _normalize_for_skills(text)
    token_set = set(normalized.split())
    found: set[str] = set()

    for canonical, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            alias_norm = _normalize_for_skills(alias)
            if not alias_norm:
                continue
            if " " in alias_norm:
                if f" {alias_norm} " in f" {normalized} ":
                    found.add(canonical)
                    break
            elif alias_norm in token_set:
                found.add(canonical)
                break

    return found


def infer_profile_family(text: str, name_or_title: str = "") -> str:
    haystack = f"{name_or_title} {text}".lower()
    if any(term in haystack for term in ["power bi", "powerbi", "tableau", "data analyst", "data reporting", "business intelligence"]):
        return "data_analyst"
    if any(term in haystack for term in ["business analyst", "business system analyst", "bsa", "ba "]):
        return "business_analyst"
    if any(term in haystack for term in ["project manager", "program manager", "pmp"]):
        return "project_manager"
    if any(term in haystack for term in ["scrum master", "agile coach"]):
        return "scrum_master"
    if any(term in haystack for term in ["hadoop", "spark", "big data", "kafka"]):
        return "big_data_engineer"
    if any(term in haystack for term in ["java developer", "j2ee", "java programmer", "spring", "hibernate"]):
        return "java_developer"
    if any(term in haystack for term in ["qa analyst", "quality analyst", "tester", "testing"]):
        return "qa_testing"
    return "unknown"


def load_jobs() -> list[JobRecord]:
    jobs_df = pd.read_csv(JOBS_CSV)
    jobs_df.columns = [str(col).replace("\ufeff", "").strip() for col in jobs_df.columns]

    title_col = "Job Title" if "Job Title" in jobs_df.columns else jobs_df.columns[0]
    desc_col = "Description" if "Description" in jobs_df.columns else jobs_df.columns[1]

    jobs: list[JobRecord] = []
    for idx, row in jobs_df.iterrows():
        title = str(row.get(title_col, "") or "").strip()
        description = str(row.get(desc_col, "") or "").strip()
        combined = f"{title}. {description}".strip()
        if not title and not description:
            continue
        cleaned = preprocess_text(combined)
        if not cleaned:
            continue
        jobs.append(
            JobRecord(
                job_id=idx,
                job_title=title or f"Job {idx}",
                job_text=combined,
                cleaned_text=cleaned,
                skills=extract_skills(combined),
                family=infer_profile_family(combined, title),
            )
        )
    return jobs


def load_resumes() -> list[ResumeRecord]:
    resumes: list[ResumeRecord] = []
    for idx, path in enumerate(sorted(RESUMES_DIR.glob("*.txt"))):
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        lower_text = text.lower()
        if path.stem.lower() == "data" or lower_text.startswith("job title description"):
            continue
        cleaned = preprocess_text(text)
        if not cleaned:
            continue
        resumes.append(
            ResumeRecord(
                resume_id=idx,
                resume_name=path.stem,
                resume_text=text,
                cleaned_text=cleaned,
                skills=extract_skills(text),
                family=infer_profile_family(text, path.stem),
            )
        )
    return resumes


def compute_skill_overlap(left: set[str], right: set[str]) -> int:
    return len(left & right)


def make_pair_text(job_title: str, job_text: str, resume_text: str) -> str:
    job_excerpt = job_text[:MAX_JOB_CHARS]
    resume_excerpt = resume_text[:MAX_RESUME_CHARS]
    return (
        f"job_title: {job_title} "
        f"job_description: {job_excerpt} "
        f"[SEP] resume: {resume_excerpt}"
    )


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_delivery_report(summary: dict[str, Any], artifacts: dict[str, str]) -> None:
    lines = [
        "# CVisionAI Offline ML Delivery Report",
        "",
        "## Summary",
        f"- Best single model: `{summary['best_single']['model_name']}` with `{summary['best_single']['feature_variant']}` features.",
        f"- Best ensemble model: `{summary['best_ensemble']['model_name']}` with `{summary['best_ensemble']['feature_variant']}` features.",
        f"- Best tree model for SHAP: `{summary['best_tree']['model_name']}` with `{summary['best_tree']['feature_variant']}` features.",
        f"- Primary metric: macro F1 = `{summary['selection_metric']}`.",
        "",
        "## Dataset",
        f"- Jobs used: `{summary['dataset']['jobs_count']}`",
        f"- Resumes used: `{summary['dataset']['resumes_count']}`",
        f"- Weak-labeled pairs: `{summary['dataset']['pairs_count']}`",
        f"- Label balance: positives `{summary['dataset']['positive_pairs']}`, negatives `{summary['dataset']['negative_pairs']}`",
        "",
        "## Best Test Metrics",
        f"- Best single macro F1: `{summary['best_single']['test_metrics']['f1_macro']:.4f}`",
        f"- Best ensemble macro F1: `{summary['best_ensemble']['test_metrics']['f1_macro']:.4f}`",
    ]

    feature_selection = summary.get("feature_selection", {})
    if "best_heuristic_delta_f1_macro" in feature_selection:
        lines.append(
            f"- Heuristic feature selection delta: `{feature_selection['best_heuristic_delta_f1_macro']:.4f}`",
        )
    if "best_ga_delta_f1_macro" in feature_selection:
        lines.append(
            f"- GA feature selection delta: `{feature_selection['best_ga_delta_f1_macro']:.4f}`",
        )

    lines.extend(
        [
            "",
            "## Artifacts",
        ]
    )

    for name, path in artifacts.items():
        lines.append(f"- {name}: `{path}`")

    lines.extend(
        [
            "",
            "## Notes",
            "- This pipeline is offline only and does not modify the production API.",
            "- Labels are weak labels generated from TF-IDF similarity plus skill overlap rules.",
            "- Metrics should be interpreted as delivery-time validation, not final ground-truth benchmark.",
        ]
    )

    benchmark = summary.get("benchmark")
    if benchmark:
        lines.extend(
            [
                "",
                "## Manual Benchmark",
                f"- Old scoring macro F1: `{benchmark['old']['f1_macro']:.4f}`",
                f"- New ensemble macro F1: `{benchmark['new']['f1_macro']:.4f}`",
                f"- Improvement delta: `{benchmark['delta_f1_macro']:.4f}`",
                f"- Benchmark pairs: `{benchmark['pairs_count']}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Commands",
            "- `python offline_ml/prepare_dataset.py`",
            "- `python offline_ml/train_models.py`",
            "- `python offline_ml/run_manual_benchmark.py`",
            "- `python offline_ml/explain_models.py`",
        ]
    )

    DELIVERY_REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
