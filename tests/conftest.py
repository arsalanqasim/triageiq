"""
Shared pytest fixtures for TriageIQ test suite.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient


# ── Environment setup ────────────────────────────────────────────────────────
# Ensure tests always have a valid API key set and don't spam MLflow
os.environ.setdefault("TRIAGEIQ_API_KEY", "test-key-pytest")
os.environ.setdefault("TRIAGEIQ_MLFLOW_LOG_INFERENCE", "0")


# ── Sample data fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def sample_ticket() -> dict[str, str]:
    """A standard test ticket with title and body."""
    return {
        "title": "Login page returns 500 error after latest deploy",
        "body": (
            "Since the deployment at 14:00 UTC, users are unable to log in. "
            "The login form submits and immediately returns a 500 Internal Server Error. "
            "Rollback to the previous version resolved the issue temporarily."
        ),
    }


@pytest.fixture
def sample_batch() -> list[dict[str, str]]:
    """A batch of 5 diverse test tickets."""
    return [
        {
            "title": "Payment not processed",
            "body": "My credit card was charged but the order shows as pending.",
        },
        {
            "title": "Feature request: dark mode",
            "body": "Please add a dark mode option to the dashboard.",
        },
        {
            "title": "App crashes on startup",
            "body": "After the latest update the mobile app crashes immediately on launch.",
        },
        {
            "title": "Cancel my subscription",
            "body": "I would like to cancel my subscription effective immediately.",
        },
        {
            "title": "How do I export my data?",
            "body": "I need to export all my project data to CSV. Where is this option?",
        },
    ]


@pytest.fixture
def valid_priority_labels() -> set[str]:
    return {"critical", "high", "low"}


@pytest.fixture
def valid_intent_labels() -> set[str]:
    return {
        "cancel_order",
        "change_order",
        "change_shipping_address",
        "check_cancellation_fee",
        "check_invoice",
        "check_payment_methods",
        "check_refund_policy",
        "complaint",
        "contact_customer_service",
        "contact_human_agent",
        "create_account",
        "delete_account",
        "delivery_options",
        "delivery_period",
        "edit_account",
        "get_invoice",
        "get_refund",
        "newsletter_subscription",
        "payment_issue",
        "place_order",
        "recover_password",
        "registration_problems",
        "review",
        "set_up_shipping_address",
        "switch_account",
        "track_order",
        "track_refund",
    }


# ── FastAPI test client ───────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Async HTTP test client for the FastAPI app.

    Injects a pre-loaded TriagePredictor and an isolated tmp_path-backed
    TriageQueueStore so tests never rely on lifespan or pollute the repo root.
    """
    import triage.api.app as api_module
    from triage import config
    from triage.api.app import app
    from triage.inference.predictor import TriagePredictor
    from triage.mlops.triage_queue import TriageQueueStore

    monkeypatch.setattr(config, "MLFLOW_LOG_INFERENCE", False)
    monkeypatch.setattr(config, "QUEUE_DB_PATH", tmp_path / "triage_queue.db")
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.json")
    monkeypatch.setattr(config, "REFERENCE_PROFILE_PATH", tmp_path / "reference_profile.json")
    monkeypatch.setattr(config, "SIMILARITY_INDEX_PATH", tmp_path / "similarity_index.joblib")

    api_module._predictor = TriagePredictor()
    api_module._models_loaded = True
    api_module._queue_store = TriageQueueStore(tmp_path / "triage_queue.db")
    api_module._similarity_index = None
    api_module._metrics.reset()

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        yield client

    api_module._predictor = None
    api_module._models_loaded = False
    api_module._queue_store = None
    api_module._similarity_index = None
    api_module._metrics.reset()


@pytest.fixture
def api_key() -> str:
    """The API key configured for tests via environment variable."""
    return os.environ.get("TRIAGEIQ_API_KEY", "test-key-pytest")


@pytest.fixture
def api_headers(api_key: str) -> dict[str, str]:
    """Authorization headers for API requests."""
    return {"X-API-Key": api_key}
