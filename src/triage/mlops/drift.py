"""Statistical drift monitoring for TriageIQ inputs and predictions."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

EPS = 1e-6
MAX_VOCAB_SIZE = 5000
LOW_PRIORITY_CONF = 0.65
LOW_INTENT_CONF = 0.70

PSI_WARN = 0.10
PSI_ALERT = 0.25
JSD_WARN = 0.08
JSD_ALERT = 0.15
OOV_WARN = 0.35
OOV_ALERT = 0.55

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _quantile_edges(values: np.ndarray, num_bins: int = 10) -> np.ndarray:
    edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, num_bins + 1)))
    if len(edges) < 2:
        val = float(edges[0]) if len(edges) == 1 else 0.0
        return np.array([val - 0.5, val + 0.5], dtype=float)
    return edges.astype(float)


def _bin_proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    num_bins = len(edges) - 1
    interior = edges[1:-1]
    indices = np.digitize(values, interior, right=False)
    counts = np.bincount(indices, minlength=num_bins).astype(float)
    total = counts.sum()
    if total <= 0:
        return np.full(num_bins, 1.0 / num_bins, dtype=float)
    return counts / total


def _psi(expected: np.ndarray, actual: np.ndarray, eps: float = EPS) -> float:
    e = np.asarray(expected, dtype=float) + eps
    a = np.asarray(actual, dtype=float) + eps
    e = e / e.sum()
    a = a / a.sum()
    return max(0.0, float(np.sum((a - e) * np.log(a / e))))


def _jsd(dist_p: dict[str, float], dist_q: dict[str, float], eps: float = EPS) -> float:
    keys = sorted(set(dist_p.keys()) | set(dist_q.keys()))
    if not keys:
        return 0.0
    p = np.array([float(dist_p.get(k, 0.0)) for k in keys], dtype=float) + eps
    q = np.array([float(dist_q.get(k, 0.0)) for k in keys], dtype=float) + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    jsd = 0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m))
    return float(np.clip(jsd, 0.0, 1.0))


def _label_distribution(labels: list[str]) -> dict[str, float]:
    total = len(labels)
    if total == 0:
        return {}
    counts = Counter(labels)
    return {k: round(v / total, 6) for k, v in sorted(counts.items())}


def _extract_prediction_stats(
    predictions: list[dict[str, Any]],
) -> tuple[np.ndarray, list[str], list[str], float]:
    priority_confs: list[float] = []
    priority_labels: list[str] = []
    intent_labels: list[str] = []
    low_conf_count = 0

    for pred in predictions:
        prio = pred["priority"]
        intent = pred["intent"]
        p_conf = float(prio["confidence"])
        i_conf = float(intent["confidence"])
        priority_confs.append(p_conf)
        priority_labels.append(str(prio["label"]))
        intent_labels.append(str(intent["label"]))
        if p_conf < LOW_PRIORITY_CONF or i_conf < LOW_INTENT_CONF:
            low_conf_count += 1

    low_conf_rate = low_conf_count / len(predictions) if predictions else 0.0
    return (
        np.array(priority_confs, dtype=float),
        priority_labels,
        intent_labels,
        low_conf_rate,
    )


def _compute_oov_rate(texts: list[str], vocab: set[str]) -> float:
    total_tokens = 0
    oov_tokens = 0
    for text in texts:
        tokens = _tokenize(text)
        total_tokens += len(tokens)
        for token in tokens:
            if token not in vocab:
                oov_tokens += 1
    if total_tokens == 0:
        return 0.0
    return oov_tokens / total_tokens


def build_reference_profile(
    texts: list[str],
    predictions: list[dict[str, Any]],
    target_labels: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable statistical reference profile for drift monitoring."""
    if not texts:
        raise ValueError("Cannot build reference profile from empty texts.")
    if len(texts) != len(predictions):
        raise ValueError(
            f"texts ({len(texts)}) and predictions ({len(predictions)}) must have equal length."
        )

    lengths = np.array([len(t) for t in texts], dtype=float)
    length_edges = _quantile_edges(lengths)
    length_props = _bin_proportions(lengths, length_edges)

    token_counts: Counter[str] = Counter()
    for text in texts:
        token_counts.update(_tokenize(text))
    vocab = [token for token, _ in token_counts.most_common(MAX_VOCAB_SIZE)]
    vocab_set = set(vocab)
    baseline_oov_rate = _compute_oov_rate(texts, vocab_set)

    prio_confs, prio_labels, intent_labels, low_conf_rate = _extract_prediction_stats(predictions)
    conf_edges = _quantile_edges(prio_confs)
    conf_props = _bin_proportions(prio_confs, conf_edges)

    profile: dict[str, Any] = {
        "sample_size": len(texts),
        "text_length_bins": [float(x) for x in length_edges.tolist()],
        "text_length_proportions": [float(x) for x in length_props.tolist()],
        "vocabulary": vocab,
        "vocab_size": len(vocab),
        "baseline_oov_rate": round(float(baseline_oov_rate), 6),
        "priority_conf_bins": [float(x) for x in conf_edges.tolist()],
        "priority_conf_proportions": [float(x) for x in conf_props.tolist()],
        "priority_label_distribution": _label_distribution(prio_labels),
        "intent_label_distribution": _label_distribution(intent_labels),
        "baseline_low_confidence_rate": round(float(low_conf_rate), 6),
    }
    if target_labels is not None:
        profile["target_labels"] = {
            str(k): [str(label) for label in v] for k, v in target_labels.items()
        }
    return profile


def save_reference_profile(profile: dict[str, Any], path: Path) -> None:
    """Persist a reference profile atomically as UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(profile, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_reference_profile(path: Path) -> dict[str, Any]:
    """Load a reference profile from JSON."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def detect_drift(
    reference: dict[str, Any],
    texts: list[str],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare a batch of texts and predictions against a reference profile."""
    if not texts:
        raise ValueError("Cannot detect drift on empty texts.")
    if len(texts) != len(predictions):
        raise ValueError(
            f"texts ({len(texts)}) and predictions ({len(predictions)}) must have equal length."
        )

    length_edges = np.array(reference["text_length_bins"], dtype=float)
    ref_length_props = np.array(reference["text_length_proportions"], dtype=float)
    curr_lengths = np.array([len(t) for t in texts], dtype=float)
    curr_length_props = _bin_proportions(curr_lengths, length_edges)
    text_length_psi = _psi(ref_length_props, curr_length_props)

    vocab_set = set(reference["vocabulary"])
    oov_rate = _compute_oov_rate(texts, vocab_set)

    conf_edges = np.array(reference["priority_conf_bins"], dtype=float)
    ref_conf_props = np.array(reference["priority_conf_proportions"], dtype=float)
    prio_confs, prio_labels, _intent_labels, low_conf_rate = _extract_prediction_stats(predictions)
    curr_conf_props = _bin_proportions(prio_confs, conf_edges)
    priority_conf_psi = _psi(ref_conf_props, curr_conf_props)

    ref_prio_dist = reference["priority_label_distribution"]
    curr_prio_dist = _label_distribution(prio_labels)
    priority_label_jsd = _jsd(ref_prio_dist, curr_prio_dist)

    alerts: list[str] = []
    severity = 0  # 0=ok, 1=warn, 2=alert

    def _check(name: str, value: float, warn: float, alert: float) -> None:
        nonlocal severity
        if value >= alert:
            severity = max(severity, 2)
            alerts.append(f"ALERT: {name}={value:.4f} >= {alert:.2f}")
        elif value >= warn:
            severity = max(severity, 1)
            alerts.append(f"WARN: {name}={value:.4f} >= {warn:.2f}")

    _check("text_length_psi", text_length_psi, PSI_WARN, PSI_ALERT)
    _check("priority_conf_psi", priority_conf_psi, PSI_WARN, PSI_ALERT)
    _check("priority_label_jsd", priority_label_jsd, JSD_WARN, JSD_ALERT)
    _check("oov_rate", oov_rate, OOV_WARN, OOV_ALERT)

    status = "alert" if severity == 2 else "warn" if severity == 1 else "ok"

    return {
        "status": status,
        "metrics": {
            "text_length_psi": round(float(text_length_psi), 6),
            "oov_rate": round(float(oov_rate), 6),
            "priority_conf_psi": round(float(priority_conf_psi), 6),
            "priority_label_jsd": round(float(priority_label_jsd), 6),
            "low_confidence_rate": round(float(low_conf_rate), 6),
        },
        "alerts": alerts,
        "sample_size": len(texts),
    }
