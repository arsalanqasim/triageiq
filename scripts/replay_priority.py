"""Paired truncation stress test on a deterministic historical issue replay."""

import json
from pathlib import Path

from sklearn.metrics import f1_score

from triage.data.loaders import load_priority_training_data
from triage.data.splits import split_rows
from triage.inference.predictor import TriagePredictor
from triage.mlops.drift import build_reference_profile, detect_drift


def main():
    train, _, test, info = split_rows(load_priority_training_data(), "priority")
    model = TriagePredictor()
    if info["split"] != model.metadata["priority"]["split"]:
        raise ValueError("Priority split mismatch")
    ref = train.text.sample(2048, random_state=42).tolist()
    profile = build_reference_profile(ref, model._predict_texts(ref))
    replay = test.sample(1024, random_state=42)
    result = {"split": info["split"], "reference_rows": len(ref), "seed": 42}
    for name, texts in (
        ("original", replay.text.tolist()),
        ("first_80_chars", replay.text.str.slice(stop=80).tolist()),
    ):
        predictions = model._predict_texts(texts)
        result[name] = detect_drift(profile, texts, predictions)
        result[name]["priority_macro_f1"] = float(
            f1_score(replay.label, [p["priority"]["label"] for p in predictions], average="macro")
        )
    out = Path(__file__).resolve().parents[1] / "reports" / "priority_stress.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
