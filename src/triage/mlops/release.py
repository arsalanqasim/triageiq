"""Install immutable inference bundles using validation only. Single-writer CLI."""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from statistics import mean

from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from triage import config
from triage.data.loaders import (
    load_category_training_data,
    load_priority_training_data,
    load_intent_training_data,
)
from triage.data.splits import split_rows
from triage.inference.predictor import TriagePredictor
from triage.mlops.registry import ModelRegistry

NAME = "triageiq-bundle"
METRIC = "validation_macro_f1"
LOADERS = dict(category=load_category_training_data, priority=load_priority_training_data,
               intent=load_intent_training_data)


def _digest(folder):
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(folder).as_posix().encode())
            with path.open("rb") as src:
                for block in iter(lambda: src.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def _load(folder, backend):
    if backend == "tfidf":
        return TriagePredictor(*(folder / f"{key}_model.joblib" for key in LOADERS))
    if backend == "transformer":
        from triage.inference.predictor_transformer import TransformerPredictor

        return TransformerPredictor(folder)
    raise ValueError("Unsupported serving family")


def load_active(path):
    entry = ModelRegistry(path).get_active(NAME)
    if not entry:
        raise ValueError("Promote a bundle before starting registry mode")
    folder = Path(entry["artifact_path"])
    if _digest(folder) != entry["metrics"]["artifact_sha256"]:
        raise ValueError("Bundle digest mismatch")
    predictor = _load(folder, entry["backend"])
    predictor.backend_name += " / " + entry["version"]
    return predictor


def validate(predictor, metadata, backend):
    scores = {}
    fingerprints = {}
    for target, loader in LOADERS.items():
        train, val, _, provenance = split_rows(loader(), target)
        sha = provenance["split"]["sha256"]
        key = target if backend == "tfidf" else f"transformer_{target}"
        if sha != metadata[key]["split"]["sha256"]:
            raise ValueError(f"Split mismatch for {target}")
        fingerprints[target] = sha
        results = []
        for i in range(0, len(val), 64):
            frame = val.iloc[i:i+64]
            preds = predictor.predict_batch(frame.assign(title=frame["text"], body=""))
            results.extend(p[target] for p in preds)
        if target == "category":
            encoder = MultiLabelBinarizer().fit(train["labels"])
            actual = encoder.transform(val["labels"])
            predicted = encoder.transform([[r["label"] for r in group] for group in results])
        else:
            actual, predicted = val["label"], [r["label"] for r in results]
        scores[target] = float(f1_score(actual, predicted, average="macro", zero_division=0))
    return scores, hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()


def install(registry, version, backend, mlflow_version=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", version):
        raise ValueError("Use a unique alphanumeric release ID")
    folder = (registry.manifest_path.parent / "releases" / version).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    for target in LOADERS:
        if backend == "tfidf":
            shutil.copy(config.ARTIFACT_DIR / f"{target}_model.joblib", folder)
        else:
            source = config.PROJECT_ROOT / "models/transformer" / f"{target}_final"
            shutil.copytree(source, folder / source.name)
    metadata = json.loads(config.METADATA_PATH.read_text(encoding="utf8"))
    candidate = _load(folder, backend)
    scores, sha = validate(candidate, metadata, backend)
    metrics = {METRIC: mean(scores.values()), "scores": scores, "artifact_sha256": _digest(folder)}
    registry.register_model(NAME, version, backend, metrics, sha, str(folder),
                            mlflow_version=mlflow_version)
    return registry.promote_challenger(NAME, version, METRIC)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "rollback"))
    parser.add_argument("--version")
    parser.add_argument("--backend", choices=("tfidf", "transformer"), default="tfidf")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--mlflow-version")
    args = parser.parse_args()
    registry = ModelRegistry(config.REGISTRY_PATH, config.MLFLOW_TRACKING_URI if args.sync else None)
    if args.action == "install":
        if not args.version or args.sync != bool(args.mlflow_version):
            parser.error("Provide --version. Pair --sync with --mlflow-version for remote aliases.")
        result = install(registry, args.version, args.backend, args.mlflow_version)
    else:
        result = registry.rollback(NAME)
    print(json.dumps(result, indent=2))
    if not (result.get("promoted") or result.get("rolled_back")):
        raise SystemExit(1)
    if args.sync and registry.get_active(NAME)["sync_status"] != "verified":
        raise SystemExit("Local state changed but MLflow champion alias was not verified")


if __name__ == "__main__":
    main()
