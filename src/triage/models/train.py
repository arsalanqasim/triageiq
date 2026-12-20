"""
Training pipelines for TriageIQ's three classifiers:

  train_category() — Multi-label, 13 classes (GitHub Issues)
  train_priority() — 3-class single-label (critical / high / low)
  train_intent()   — 27-class single-label (Bitext customer support)

All pipelines use TF-IDF + LogisticRegression as the baseline.
Domain-specific stop words are applied on top of sklearn's English list.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from triage.config import (
    CATEGORY_MODEL_PATH,
    INTENT_MODEL_PATH,
    MLFLOW_TRACKING_URI,
    PRIORITY_MODEL_PATH,
)
from triage.data.loaders import (
    load_category_training_data,
    load_intent_training_data,
    load_priority_training_data,
)
from triage.data.splits import split_rows  # noqa: E402
from triage.models.artifacts import save_model, write_metadata


# ── Domain-specific stop words ────────────────────────────────────────────────
# These are common in GitHub issues / support tickets but carry no signal for
# classification. They supplement sklearn's built-in English stop words.
_DOMAIN_STOP_WORDS = [
    # Generic issue language
    "issue", "problem", "error", "bug", "fix", "fixed", "working", "work",
    "help", "please", "need", "trying", "tried", "using", "used", "use",
    "want", "would", "could", "should", "getting", "got", "seems", "like",
    "also", "still", "currently", "expected", "actual", "found", "make",
    # Greetings / sign-offs (support tickets)
    "hi", "hello", "hey", "dear", "thanks", "thank", "regards", "sincerely",
    "cheers", "best",
    # GitHub template boilerplate
    "describe", "steps", "reproduce", "expected", "behavior", "environment",
    "version", "os", "operating", "system", "additional", "context",
    "feature", "request", "related", "possible", "solution",
    # Leftover after deep_clean_text
    "br", "nbsp", "div", "span", "lt", "gt", "amp",
]


@dataclass(frozen=True)
class TrainingResult:
    target: str
    path: Path
    rows: int
    labels: list[str]
    metrics: dict[str, float]


def _vectorizer() -> TfidfVectorizer:
    """
    Shared TF-IDF vectorizer with domain stop words.
    lowercase=True because deep_clean_text() already lower-cases text,
    but we set it explicitly for safety.
    """
    return TfidfVectorizer(
        lowercase=True,
        stop_words=list(TfidfVectorizer(stop_words="english").get_stop_words())
                   + _DOMAIN_STOP_WORDS,
        ngram_range=(1, 2),
        min_df=2,
        max_features=50_000,
        sublinear_tf=True,
    )


def tune_multilabel_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    labels: list[str],
    grid: np.ndarray | None = None,
) -> dict[str, float]:
    """Tune per-label decision thresholds strictly on validation probabilities."""
    if grid is None:
        grid = np.arange(0.15, 0.86, 0.05)
    thresholds: dict[str, float] = {}
    for idx, label in enumerate(labels):
        best_t = 0.50
        best_f1 = -1.0
        col_true = y_true[:, idx]
        col_prob = probs[:, idx]
        for t in grid:
            t_val = round(float(t), 2)
            preds = (col_prob >= t_val).astype(int)
            score = float(f1_score(col_true, preds, zero_division=0))
            if score > best_f1 + 1e-12 or (
                abs(score - best_f1) <= 1e-12 and abs(t_val - 0.50) < abs(best_t - 0.50)
            ):
                best_f1 = score
                best_t = t_val
        thresholds[str(label)] = best_t
    return thresholds


def _maybe_log_mlflow(
    target: str,
    model_type: str,
    metrics: dict[str, float],
    params: dict[str, object],
    artifact_path: Path,
    provenance: dict[str, object],
) -> None:
    if os.environ.get("TRIAGEIQ_MLFLOW_TRAIN") != "1":
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("triageiq_v2_benchmark")
        with mlflow.start_run(run_name=f"tfidf_{target}"):
            mlflow.log_params(
                {
                    "family": "tfidf",
                    "target": target,
                    "model_type": model_type,
                    "dataset": provenance.get("dataset", ""),
                    "split_sha256": (provenance.get("split") or {}).get("sha256", ""),
                    **params,
                }
            )
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            if artifact_path.exists():
                mlflow.log_param("artifact_path", str(artifact_path))
    except Exception as exc:  # pragma: no cover - optional tracking
        print(f"[WARN] MLflow logging skipped for {target}: {exc}")


def train_category(limit: int | None = None, path: Path = CATEGORY_MODEL_PATH) -> TrainingResult:
    """
    Train multi-label category classifier on GitHub Issues dataset.
    Labels: bug, feature_request, ui_ux, compatibility, build_ci_cd,
            question, performance, integration_api, testing, documentation,
            maintenance_data, setup_config, security_access
    """
    df = load_category_training_data(limit=limit)
    train, validation, test, provenance = split_rows(df, "category")
    mlb = MultiLabelBinarizer()
    x_train, x_val, x_test = train["text"], validation["text"], test["text"]
    y_train = mlb.fit_transform(train["labels"])
    y_val = mlb.transform(validation["labels"])
    y_test = mlb.transform(test["labels"])
    labels = list(mlb.classes_)

    pipe = Pipeline(
        [
            ("tfidf", _vectorizer()),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(max_iter=1_000, class_weight="balanced")
                ),
            ),
        ]
    )
    pipe.fit(x_train, y_train)

    val_probs = pipe.predict_proba(x_val)
    thresholds = tune_multilabel_thresholds(y_val, val_probs, labels)

    test_probs = pipe.predict_proba(x_test)
    y_pred_default = (test_probs >= 0.5).astype(int)
    thresh_vec = np.array([thresholds[lbl] for lbl in labels], dtype=float)
    y_pred_tuned = (test_probs >= thresh_vec).astype(int)

    per_label_default = {
        str(lbl): float(score)
        for lbl, score in zip(labels, f1_score(y_test, y_pred_default, average=None, zero_division=0))
    }
    per_label_tuned = {
        str(lbl): float(score)
        for lbl, score in zip(labels, f1_score(y_test, y_pred_tuned, average=None, zero_division=0))
    }

    artifact = {
        "pipeline": pipe,
        "label_binarizer": mlb,
        "target": "category",
        "thresholds": thresholds,
    }
    save_model(artifact, path)

    metrics = {
        "micro_f1": float(f1_score(y_test, y_pred_default, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred_default, average="macro", zero_division=0)),
        "tuned_micro_f1": float(f1_score(y_test, y_pred_tuned, average="micro", zero_division=0)),
        "tuned_macro_f1": float(f1_score(y_test, y_pred_tuned, average="macro", zero_division=0)),
    }
    result = TrainingResult("category", path, len(df), labels, metrics)
    write_metadata(
        {
            "category": {
                "model_type": "TF-IDF + OneVsRest LogisticRegression",
                "artifact": str(path),
                "rows": result.rows,
                "labels": result.labels,
                "metrics": metrics,
                "per_label_f1": per_label_tuned,
                "per_label_f1_default": per_label_default,
                "thresholds": thresholds,
                **provenance,
            }
        }
    )
    _maybe_log_mlflow(
        "category",
        "TF-IDF + OneVsRest LogisticRegression",
        metrics,
        {"max_features": 50_000, "ngram_range": "(1,2)", "class_weight": "balanced"},
        path,
        provenance,
    )
    return result


# ── Priority / Intent (single-label) ─────────────────────────────────────────

def train_single_label(
    target: str,
    loader,
    path: Path,
    limit: int | None = None,
) -> TrainingResult:
    df = loader(limit=limit)
    train, _, test, provenance = split_rows(df, target)
    x_train, x_test = train["text"], test["text"]
    y_train, y_test = train["label"], test["label"]
    labels = sorted(y_train.unique())
    pipe = Pipeline(
        [
            ("tfidf", _vectorizer()),
            ("clf", LogisticRegression(max_iter=1_000, class_weight="balanced")),
        ]
    )
    pipe.fit(x_train, y_train)
    y_pred = pipe.predict(x_test)
    save_model({"pipeline": pipe, "labels": labels, "target": target}, path)

    per_label = {
        str(lbl): float(score)
        for lbl, score in zip(
            labels,
            f1_score(y_test, y_pred, labels=labels, average=None, zero_division=0),
        )
    }
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
    }
    result = TrainingResult(target, path, len(df), labels, metrics)
    write_metadata(
        {
            target: {
                "model_type": "TF-IDF + LogisticRegression",
                "artifact": str(path),
                "rows": result.rows,
                "labels": result.labels,
                "metrics": metrics,
                "per_label_f1": per_label,
                **provenance,
            }
        }
    )
    _maybe_log_mlflow(
        target,
        "TF-IDF + LogisticRegression",
        metrics,
        {"max_features": 50_000, "ngram_range": "(1,2)", "class_weight": "balanced"},
        path,
        provenance,
    )
    return result


def train_priority(limit: int | None = None, path: Path = PRIORITY_MODEL_PATH) -> TrainingResult:
    return train_single_label(
        "priority",
        load_priority_training_data,
        path,
        limit=limit,
    )


def train_intent(limit: int | None = None, path: Path = INTENT_MODEL_PATH) -> TrainingResult:
    return train_single_label(
        "intent",
        load_intent_training_data,
        path,
        limit=limit,
    )


def train_all(limit: int | None = None) -> list[TrainingResult]:
    return [
        train_category(limit=limit),
        train_priority(limit=limit),
        train_intent(limit=limit),
    ]


# ── Inference helpers ─────────────────────────────────────────────────────────

def predict_single_label_with_confidence(pipeline: Pipeline, texts: list[str]) -> list[dict]:
    labels = pipeline.classes_
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(texts)
    else:
        decision = pipeline.decision_function(texts)
        if decision.ndim == 1:
            decision = np.column_stack([-decision, decision])
        exp = np.exp(decision - decision.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
    output = []
    for row in probs:
        index = int(np.argmax(row))
        output.append({"label": str(labels[index]), "confidence": float(row[index])})
    return output
