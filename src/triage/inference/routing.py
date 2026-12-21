"""Priority shadow routing. The default keeps the baseline response."""

import numpy as np
from sklearn.metrics import f1_score


def route(primary, confidence, challenger, *, threshold=0.8, mode="shadow"):
    if mode not in {"baseline", "shadow", "cascade"} or not 0 <= threshold <= 1:
        raise ValueError("Invalid routing policy")
    if not 0 <= confidence <= 1:
        raise ValueError("Invalid confidence")
    if mode == "baseline" or (mode == "cascade" and confidence >= threshold):
        return primary, None
    candidate = challenger()
    return (candidate if mode == "cascade" else primary), candidate


def evaluate_replay(truth, primary, confidence, challenger, labels):
    routed, windows = [], []
    for base, score, alt in zip(primary, confidence, challenger, strict=True):
        chosen, _ = route(base, score, lambda: alt, mode="cascade")
        routed.append(chosen)

    def measure(y, pred):
        return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))

    if len(truth) != len(primary) or len(truth) < 4:
        raise ValueError("Replay requires four or more labeled rows")
    for idx in np.array_split(np.arange(len(truth)), 4):
        windows.append(
            {
                "rows": len(idx),
                "cascade_f1": measure(np.asarray(truth)[idx], np.asarray(routed)[idx]),
                "disagreement": float(
                    np.mean(np.asarray(primary)[idx] != np.asarray(challenger)[idx])
                ),
            }
        )
    return {
        "baseline_f1": measure(truth, primary),
        "cascade_f1": measure(truth, routed),
        "threshold": 0.8,
        "escalations": int(np.sum(np.asarray(confidence) < 0.8)),
        "windows": windows,
    }
