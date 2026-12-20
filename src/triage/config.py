from __future__ import annotations

import os
from pathlib import Path

# ── Version ──────────────────────────────────────────────────────────────────
__version__ = "2.0.0"
APP_NAME = "TriageIQ"

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# MODEL_DIR can be overridden via environment variable for Docker / cloud deploys
MODEL_DIR = os.environ.get("MODEL_DIR", None)
ARTIFACT_DIR = Path(MODEL_DIR) if MODEL_DIR else PROJECT_ROOT / "models"

DATASET_DIR = PROJECT_ROOT / "dataset"

# Dataset paths
# Category: GitHub Issues (multi-label, 13 classes, ~107K rows)
CATEGORY_DATASET = DATASET_DIR / "dataset_13_labels.csv"

# Priority: GitHub Issues severity labels mapped to critical/high/low (~107K rows)
# Source: dataset_clean.csv → extracted during dataset acquisition
PRIORITY_DATASET = DATASET_DIR / "priority_dataset.csv"

# Intent: Bitext Customer Support dataset (27 fine-grained intent classes, ~27K rows)
# Source: bitext/Bitext-customer-support-llm-chatbot-training-dataset on HuggingFace
INTENT_DATASET = DATASET_DIR / "intent_dataset.csv"

# Deprecated — kept for backward compatibility only; do not use in new code
CUSTOMER_SUPPORT_DATASET = INTENT_DATASET

# Model artifact paths
CATEGORY_MODEL_PATH = ARTIFACT_DIR / "category_model.joblib"
PRIORITY_MODEL_PATH = ARTIFACT_DIR / "priority_model.joblib"
INTENT_MODEL_PATH = ARTIFACT_DIR / "intent_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"
REGISTRY_PATH = Path(
    os.environ.get("TRIAGEIQ_REGISTRY_PATH", str(ARTIFACT_DIR / "serving-registry.json"))
)
REFERENCE_PROFILE_PATH = Path(
    os.environ.get(
        "TRIAGEIQ_REFERENCE_PROFILE", str(ARTIFACT_DIR / "reference_profile.json")
    )
)
SIMILARITY_INDEX_PATH = Path(
    os.environ.get(
        "TRIAGEIQ_SIMILARITY_INDEX", str(ARTIFACT_DIR / "similarity_index.joblib")
    )
)

# ── Runtime / MLOps Settings ──────────────────────────────────────────────────
MODEL_BACKEND = os.environ.get("TRIAGEIQ_MODEL_BACKEND", "tfidf").lower()
QUEUE_DB_PATH = Path(
    os.environ.get("TRIAGEIQ_QUEUE_DB", str(PROJECT_ROOT / "triage_queue.db"))
)
REVIEW_PRIORITY_THRESHOLD = float(
    os.environ.get("TRIAGEIQ_REVIEW_PRIORITY_THRESHOLD", "0.65")
)
REVIEW_INTENT_THRESHOLD = float(
    os.environ.get("TRIAGEIQ_REVIEW_INTENT_THRESHOLD", "0.70")
)
REVIEW_CATEGORY_THRESHOLD = float(
    os.environ.get("TRIAGEIQ_REVIEW_CATEGORY_THRESHOLD", "0.50")
)

# ── API Settings ──────────────────────────────────────────────────────────────
API_HOST = os.environ.get("API_HOST", "0.0.0.0")
API_PORT = int(os.environ.get("API_PORT", "8000"))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

# API key — required for all POST endpoints
TRIAGEIQ_API_KEY = os.environ.get("TRIAGEIQ_API_KEY", "dev-insecure-key")

# ── MLflow ────────────────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
)
MLFLOW_EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "triageiq_inference")
MLFLOW_LOG_INFERENCE = os.environ.get("TRIAGEIQ_MLFLOW_LOG_INFERENCE", "0") == "1"

# ── Streamlit ─────────────────────────────────────────────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", f"http://localhost:{API_PORT}")
