"""Offline unit tests for TriageIQ MLOps modules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from triage.mlops import (
    ModelRegistry,
    TicketSimilarityIndex,
    TriageQueueStore,
    build_reference_profile,
    detect_drift,
    load_reference_profile,
    route_prediction,
    save_reference_profile,
    validate_inference_batch,
    validate_training_frame,
)


def _make_pred(
    priority_label: str = "high",
    priority_conf: float = 0.88,
    intent_label: str = "technical_issue",
    intent_conf: float = 0.91,
    categories: list[dict] | None = None,
) -> dict:
    return {
        "category": categories
        if categories is not None
        else [{"label": "backend", "confidence": 0.85}],
        "priority": {"label": priority_label, "confidence": priority_conf},
        "intent": {"label": intent_label, "confidence": intent_conf},
    }


# ── validation.py ─────────────────────────────────────────────────────────────


def test_validate_training_frame_valid_all_targets() -> None:
    texts = [f"Support ticket number {i} about login errors" for i in range(44)]
    cat_df = pd.DataFrame({"text": texts, "labels": [["auth", "bug"] if i % 2 == 0 else ["billing"] for i in range(44)]})
    prio_df = pd.DataFrame({"text": texts, "label": ["high" if i % 2 == 0 else "low" for i in range(44)]})
    intent_df = pd.DataFrame(
        {"text": texts, "label": ["technical_issue" if i % 2 == 0 else "billing_inquiry" for i in range(44)]}
    )

    for df, target in [(cat_df, "category"), (prio_df, "priority"), (intent_df, "intent")]:
        res = validate_training_frame(df, target)
        assert res["passed"] is True
        assert res["errors"] == []
        assert res["warnings"] == []
        assert res["stats"]["row_count"] == 44


def test_validate_training_frame_missing_cols_and_blank_text() -> None:
    missing = validate_training_frame(pd.DataFrame({"text": ["hello"]}), "priority")
    assert missing["passed"] is False
    assert any("Missing required column" in e for e in missing["errors"])

    blank = validate_training_frame(
        pd.DataFrame(
            {
                "text": ["valid ticket one", "   ", None, "valid ticket two"],
                "label": ["high", "high", "low", "low"],
            }
        ),
        "priority",
    )
    assert blank["passed"] is False
    assert blank["stats"]["null_or_blank_text_count"] == 2
    assert any("blank" in e.lower() for e in blank["errors"])


def test_validate_training_frame_duplicates_and_imbalance() -> None:
    texts = ["Login fails with 500 error"] * 50 + [f"Billing question {i}" for i in range(5)]
    labels = ["high"] * 50 + ["low"] * 5
    res = validate_training_frame(pd.DataFrame({"text": texts, "label": labels}), "priority")

    assert res["passed"] is True
    assert res["stats"]["duplicate_rate"] > 0.5
    assert res["stats"]["imbalance_ratio"] == 10.0
    assert any("duplicate" in w.lower() for w in res["warnings"])
    assert any("imbalance" in w.lower() for w in res["warnings"])
    assert any("recommended support" in w.lower() for w in res["warnings"])


def test_validate_training_frame_invalid_target_and_rare_class() -> None:
    bad_target = validate_training_frame(pd.DataFrame({"text": ["a"], "label": ["x"]}), "unknown")
    assert bad_target["passed"] is False

    rare = validate_training_frame(
        pd.DataFrame(
            {
                "text": ["t1", "t2", "t3"],
                "label": ["high", "high", "critical"],
            }
        ),
        "priority",
    )
    assert rare["passed"] is False
    assert any("minimum support" in e.lower() for e in rare["errors"])


def test_validate_inference_batch() -> None:
    valid = validate_inference_batch(
        pd.DataFrame({"title": ["Login error", "Invoice question"], "body": ["500", ""]})
    )
    assert valid["passed"] is True
    assert valid["stats"]["blank_title_count"] == 0
    assert valid["stats"]["max_title_length"] == len("Invoice question")

    bad_cols = validate_inference_batch(pd.DataFrame({"title": ["Only title"]}))
    assert bad_cols["passed"] is False

    empty = validate_inference_batch(pd.DataFrame({"title": [], "body": []}))
    assert empty["passed"] is False

    blank_title = validate_inference_batch(
        pd.DataFrame({"title": ["ok", "  "], "body": ["desc", "desc"]})
    )
    assert blank_title["passed"] is False
    assert blank_title["stats"]["blank_title_count"] == 1


# ── drift.py ──────────────────────────────────────────────────────────────────


def _reference_data() -> tuple[list[str], list[dict]]:
    base_texts = [
        f"user cannot login dashboard error code {i} after password reset"
        if i % 2 == 0
        else f"billing invoice payment failed card declined reference {i}"
        for i in range(60)
    ]
    preds = [
        _make_pred(
            priority_label="high" if i % 3 == 0 else "medium" if i % 3 == 1 else "low",
            priority_conf=0.70 + (i % 6) * 0.05,
            intent_label="technical_issue" if i % 2 == 0 else "billing_inquiry",
            intent_conf=0.80 + (i % 4) * 0.04,
        )
        for i in range(60)
    ]
    return base_texts, preds


def test_drift_identical_ok_and_roundtrip(tmp_path: Path) -> None:
    texts, preds = _reference_data()
    profile = build_reference_profile(texts, preds, target_labels={"priority": ["low", "medium", "high"]})

    path = tmp_path / "drift_ref.json"
    save_reference_profile(profile, path)
    loaded = load_reference_profile(path)

    report = detect_drift(loaded, texts, preds)
    assert report["status"] == "ok"
    assert report["alerts"] == []
    assert report["metrics"]["text_length_psi"] == pytest.approx(0.0, abs=1e-4)
    assert report["metrics"]["priority_conf_psi"] == pytest.approx(0.0, abs=1e-4)
    assert report["metrics"]["priority_label_jsd"] == pytest.approx(0.0, abs=1e-4)
    assert report["metrics"]["oov_rate"] == pytest.approx(0.0, abs=1e-6)
    assert report["sample_size"] == len(texts)


def test_drift_moderate_shift_warns() -> None:
    texts, preds = _reference_data()
    profile = build_reference_profile(texts, preds)

    # Introduce moderate shift in priority label distribution without breaking vocab/length.
    shifted_preds = [
        _make_pred(
            priority_label="high" if i < 42 else "medium" if i < 54 else "low",
            priority_conf=0.70 + (i % 6) * 0.05,
            intent_label="technical_issue" if i % 2 == 0 else "billing_inquiry",
            intent_conf=0.85,
        )
        for i in range(len(texts))
    ]
    report = detect_drift(profile, texts, shifted_preds)
    assert report["status"] == "warn"
    assert len(report["alerts"]) >= 1
    assert report["metrics"]["priority_label_jsd"] >= 0.08


def test_drift_severe_shift_alerts() -> None:
    texts, preds = _reference_data()
    profile = build_reference_profile(texts, preds)

    gibberish = ["xzqv plokm njibh uvygt fcrdx " * 20 for _ in range(40)]
    skewed_preds = [
        _make_pred(
            priority_label="critical",
            priority_conf=0.22,
            intent_label="unknown_intent",
            intent_conf=0.30,
        )
        for _ in range(40)
    ]
    report = detect_drift(profile, gibberish, skewed_preds)
    assert report["status"] == "alert"
    assert report["metrics"]["oov_rate"] >= 0.55
    assert report["metrics"]["text_length_psi"] >= 0.25
    assert report["metrics"]["priority_conf_psi"] >= 0.25
    assert report["metrics"]["priority_label_jsd"] >= 0.15
    assert report["metrics"]["low_confidence_rate"] == 1.0
    assert len(report["alerts"]) >= 3


# ── registry.py ───────────────────────────────────────────────────────────────


def test_registry_register_promote_gate_and_rollback(tmp_path: Path) -> None:
    manifest = tmp_path / "registry.json"
    reg = ModelRegistry(manifest_path=manifest)

    reg.register_model(
        name="priority",
        version="v1",
        backend="tfidf",
        metrics={"macro_f1": 0.72},
        split_sha256="abc123",
        artifact_path="models/priority_v1.joblib",
        alias="champion",
    )
    assert reg.get_active("priority")["version"] == "v1"

    no_prev = reg.rollback("priority")
    assert no_prev["rolled_back"] is False
    assert reg.get_active("priority")["version"] == "v1"

    reg.register_model(
        name="priority",
        version="v2",
        backend="tfidf",
        metrics={"macro_f1": 0.70},
        split_sha256="abc123",
        artifact_path="models/priority_v2.joblib",
        alias="challenger",
    )
    rejected_metric = reg.promote_challenger("priority", "v2", metric_key="macro_f1", min_delta=0.01)
    assert rejected_metric["promoted"] is False
    assert reg.get_active("priority")["version"] == "v1"

    reg.register_model(
        name="priority",
        version="v3",
        backend="transformer",
        metrics={"macro_f1": 0.78},
        split_sha256="abc123",
        artifact_path="models/priority_v3",
        alias="challenger",
    )
    rejected_smoke = reg.promote_challenger(
        "priority",
        "v3",
        metric_key="macro_f1",
        min_delta=0.01,
        smoke_check=lambda: False,
    )
    assert rejected_smoke["promoted"] is False
    assert reg.get_active("priority")["version"] == "v1"

    promoted = reg.promote_challenger(
        "priority",
        "v3",
        metric_key="macro_f1",
        min_delta=0.01,
        smoke_check=lambda: True,
    )
    assert promoted["promoted"] is True
    assert promoted["champion"]["version"] == "v3"
    assert reg.get_active("priority")["version"] == "v3"

    # Reload from disk to confirm atomic persistence.
    reloaded = ModelRegistry(manifest_path=manifest)
    assert reloaded.get_active("priority")["version"] == "v3"
    assert "priority" in reloaded.list_models()["models"]

    rolled = reloaded.rollback("priority")
    assert rolled["rolled_back"] is True
    assert rolled["champion"]["version"] == "v1"
    assert reloaded.get_active("priority")["version"] == "v1"


# ── triage_queue.py ───────────────────────────────────────────────────────────


def test_route_prediction_and_queue_lifecycle(tmp_path: Path) -> None:
    high_pred = _make_pred(
        priority_conf=0.90,
        intent_conf=0.92,
        categories=[{"label": "backend", "confidence": 0.80}],
    )
    needs_review, reasons = route_prediction(high_pred)
    assert needs_review is False
    assert reasons == []

    low_pred = _make_pred(
        priority_conf=0.42,
        intent_conf=0.55,
        categories=[{"label": "backend", "confidence": 0.35}],
    )
    needs_review, reasons = route_prediction(low_pred)
    assert needs_review is True
    assert any("low_priority_confidence:0.42<0.65" == r for r in reasons)
    assert any("low_intent_confidence:0.55<0.70" == r for r in reasons)
    assert any("low_category_confidence:0.35<0.50" == r for r in reasons)

    store = TriageQueueStore(tmp_path / "queue.db")
    t1 = store.enqueue("API timeout", "504 on checkout", low_pred, True, reasons)
    t2 = store.enqueue("Typo in docs", "Small typo on page 2", high_pred, False, [])

    pending = store.list_items(status="pending_review")
    assert [item["id"] for item in pending] == [t1]
    assert len(store.list_items()) == 2

    fb1 = store.submit_feedback(
        ticket_id=t1,
        corrected_category=["payments", "backend"],
        corrected_priority="critical",
        corrected_intent="outage",
        reviewer="alice",
        notes="Confirmed checkout outage",
    )
    assert fb1["agreed"] is False
    assert fb1["status"] == "reviewed"

    fb2 = store.submit_feedback(
        ticket_id=t2,
        corrected_category=None,
        corrected_priority=None,
        corrected_intent=None,
        reviewer="bob",
    )
    assert fb2["agreed"] is True

    summary = store.metrics_summary()
    assert summary == {
        "total": 2,
        "pending_review": 0,
        "reviewed": 2,
        "auto_triaged": 0,
        "agreement_rate": 0.5,
        "correction_rate": 0.5,
    }

    exported = store.export_feedback_rows()
    assert len(exported) == 2
    assert exported[0]["priority"] == "critical"
    assert exported[0]["category"] == ["backend", "payments"]
    assert exported[1]["agreed"] is True

    with pytest.raises(KeyError):
        store.submit_feedback(9999, None, "low", None)


# ── similarity.py ─────────────────────────────────────────────────────────────


def test_similarity_index_duplicate_unrelated_empty_and_roundtrip(tmp_path: Path) -> None:
    empty_idx = TicketSimilarityIndex().fit([])
    empty_res = empty_idx.query("Login issue", "Cannot sign in")
    assert empty_res == {
        "is_potential_duplicate": False,
        "max_similarity": 0.0,
        "matches": [],
    }

    records = [
        {
            "id": "T-101",
            "title": "SSO login returns 500 error after deploy",
            "body": "Users cannot sign into dashboard via Okta SSO since morning release.",
            "labels": ["auth", "outage"],
        },
        {
            "id": "T-102",
            "title": "Monthly invoice PDF download broken",
            "body": "Clicking download invoice button returns blank screen in billing portal.",
            "labels": ["billing"],
        },
        {
            "id": "T-103",
            "title": "Add CSV export for analytics report",
            "body": "Feature request to export weekly usage chart data as CSV file.",
            "labels": ["feature"],
        },
    ]

    idx = TicketSimilarityIndex().fit(records)
    path = tmp_path / "sim.joblib"
    idx.save(path)
    loaded = TicketSimilarityIndex.load(path)

    dup = loaded.query(
        title="SSO login returns 500 error after deploy",
        body="Users cannot sign into dashboard via Okta SSO since morning release.",
        top_k=2,
        duplicate_threshold=0.80,
    )
    assert dup["is_potential_duplicate"] is True
    assert dup["max_similarity"] >= 0.99
    assert dup["matches"][0]["id"] == "T-101"
    assert dup["matches"][0]["labels"] == ["auth", "outage"]
    assert len(dup["matches"]) == 2

    unrelated = loaded.query(
        title="Quantum refrigerator warranty claim",
        body="Condenser coil vibrates during defrost cycle on garage unit.",
        top_k=3,
        duplicate_threshold=0.80,
    )
    assert unrelated["is_potential_duplicate"] is False
    assert unrelated["max_similarity"] < 0.80
