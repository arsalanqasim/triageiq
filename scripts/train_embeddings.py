"""
Train TriageIQ v2 frozen-embedding classifiers (3rd model family).

Encoder : sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
          (loaded via transformers AutoTokenizer + AutoModel; mean pooling + L2 norm)
Heads   : LogisticRegression(max_iter=1000, class_weight="balanced")
          OneVsRestClassifier(...) with validation-tuned per-label thresholds for category.

Saves artifacts to models/embeddings/{category,priority,intent}_embed_model.joblib
and merges provenance + metrics into models/metadata.json.

Usage:
    python scripts/train_embeddings.py --target all
    python scripts/train_embeddings.py --target intent
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1] / "src"))  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.multiclass import OneVsRestClassifier  # noqa: E402
from sklearn.preprocessing import MultiLabelBinarizer  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from triage.data.loaders import (  # noqa: E402
    load_category_training_data,
    load_intent_training_data,
    load_priority_training_data,
)
from triage.data.splits import split_rows  # noqa: E402
from triage.models.artifacts import write_metadata  # noqa: E402
from triage.models.train import tune_multilabel_thresholds  # noqa: E402

EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBED_DIR = _HERE.parents[1] / "models" / "embeddings"


def _clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _texts_digest(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()


class MiniLMEncoder:
    def __init__(self, model_name: str = EMBED_MODEL_NAME, max_length: int = 256, batch_size: int = 128) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.use_fp16 = self.device.type == "cuda" and not self.use_bf16
        self.precision = "bf16" if self.use_bf16 else "fp16" if self.use_fp16 else "fp32"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True)
        self.model.eval()
        self.model.to(self.device)
        if self.use_bf16:
            self.model.to(dtype=torch.bfloat16)
        elif self.use_fp16:
            self.model.to(dtype=torch.float16)

    @torch.inference_mode()
    def encode(self, texts: list[str], label: str = "") -> np.ndarray:
        t0 = time.perf_counter()
        n = len(texts)
        if n == 0:
            return np.zeros((0, int(self.model.config.hidden_size)), dtype=np.float32)

        # Length-bucket sorting dramatically reduces padding overhead on variable GitHub issues.
        order = np.argsort([len(t) for t in texts])
        sorted_texts = [texts[i] for i in order]
        out = np.empty((n, int(self.model.config.hidden_size)), dtype=np.float32)

        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            batch = sorted_texts[start:end]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**enc)
            token_embs = outputs.last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).expand(token_embs.size()).float()
            summed = (token_embs * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = summed / counts
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            out[order[start:end]] = pooled.cpu().numpy()

            if (start // self.batch_size) % 200 == 0 and start > 0:
                elapsed = time.perf_counter() - t0
                rate = end / max(elapsed, 1e-6)
                print(f"   [{label}] encoded {end}/{n} ({rate:.0f} texts/s)")

        elapsed = time.perf_counter() - t0
        print(f"   [{label}] encoded {n} texts in {elapsed:.1f}s ({n / max(elapsed, 1e-6):.0f} texts/s, {self.precision})")
        return out


def _get_or_encode(
    encoder: MiniLMEncoder,
    cache: dict[str, np.ndarray],
    texts: list[str],
    cache_label: str,
) -> np.ndarray:
    digest = _texts_digest(texts)
    if digest in cache:
        print(f"   [{cache_label}] reusing cached embeddings ({len(texts)} texts, sha={digest[:12]})")
        return cache[digest]
    embs = encoder.encode(texts, label=cache_label)
    cache[digest] = embs
    return embs


def train_target(
    target: str,
    encoder: MiniLMEncoder,
    cache: dict[str, np.ndarray],
    output_dir: Path,
    limit: int | None = None,
) -> None:
    t0 = time.perf_counter()
    print(f"\n{'='*60}")
    print(f" Training embeddings model: {target.upper()}")
    print(f" Encoder : {encoder.model_name} ({encoder.precision}, {encoder.device})")
    print(f"{'='*60}")

    if target == "category":
        df = load_category_training_data(limit=limit)
    elif target == "priority":
        df = load_priority_training_data(limit=limit)
    else:
        df = load_intent_training_data(limit=limit)

    train, validation, test, provenance = split_rows(df, target)
    print(f" Train: {len(train)} | Val: {len(validation)} | Test: {len(test)}")

    # Compute embeddings per split cleanly (reusing only when exact text list SHA-256 matches).
    all_texts = df["text"].tolist()
    full_digest = _texts_digest(all_texts)
    if full_digest in cache:
        print(f"   [{target}] reusing full-dataset embeddings (sha={full_digest[:12]})")
        all_embs = cache[full_digest]
    else:
        all_embs = encoder.encode(all_texts, label=target)
        cache[full_digest] = all_embs

    x_train = all_embs[train.index.to_numpy()]
    x_val = all_embs[validation.index.to_numpy()]
    x_test = all_embs[test.index.to_numpy()]

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / f"{target}_embed_model.joblib"

    if target == "category":
        mlb = MultiLabelBinarizer().fit(train["labels"])
        labels = list(mlb.classes_)
        y_train = mlb.transform(train["labels"])
        y_val = mlb.transform(validation["labels"])
        y_test = mlb.transform(test["labels"])

        clf = OneVsRestClassifier(
            LogisticRegression(max_iter=1_000, class_weight="balanced")
        )
        clf.fit(x_train, y_train)

        val_probs = clf.predict_proba(x_val)
        thresholds = tune_multilabel_thresholds(y_val, val_probs, labels)

        test_probs = clf.predict_proba(x_test)
        y_pred_default = (test_probs >= 0.5).astype(int)
        thresh_vec = np.array([thresholds[lbl] for lbl in labels], dtype=float)
        y_pred_tuned = (test_probs >= thresh_vec).astype(int)

        per_label_default = {
            str(lbl): float(s)
            for lbl, s in zip(labels, f1_score(y_test, y_pred_default, average=None, zero_division=0))
        }
        per_label_tuned = {
            str(lbl): float(s)
            for lbl, s in zip(labels, f1_score(y_test, y_pred_tuned, average=None, zero_division=0))
        }
        metrics = {
            "micro_f1": float(f1_score(y_test, y_pred_default, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(y_test, y_pred_default, average="macro", zero_division=0)),
            "tuned_micro_f1": float(f1_score(y_test, y_pred_tuned, average="micro", zero_division=0)),
            "tuned_macro_f1": float(f1_score(y_test, y_pred_tuned, average="macro", zero_division=0)),
        }
        joblib.dump(
            {
                "classifier": clf,
                "label_binarizer": mlb,
                "labels": labels,
                "thresholds": thresholds,
                "encoder_name": encoder.model_name,
                "max_length": encoder.max_length,
                "target": target,
            },
            artifact_path,
        )
        extra_meta = {
            "per_label_f1": per_label_tuned,
            "per_label_f1_default": per_label_default,
            "thresholds": thresholds,
        }
    else:
        y_train = train["label"].to_numpy()
        y_test = test["label"].to_numpy()
        labels = sorted(train["label"].unique())

        clf = LogisticRegression(max_iter=1_000, class_weight="balanced")
        clf.fit(x_train, y_train)
        y_pred = clf.predict(x_test)

        per_label = {
            str(lbl): float(s)
            for lbl, s in zip(
                labels,
                f1_score(y_test, y_pred, labels=labels, average=None, zero_division=0),
            )
        }
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        }
        joblib.dump(
            {
                "classifier": clf,
                "labels": list(clf.classes_),
                "encoder_name": encoder.model_name,
                "max_length": encoder.max_length,
                "target": target,
            },
            artifact_path,
        )
        extra_meta = {"per_label_f1": per_label}

    runtime_sec = round(time.perf_counter() - t0, 2)
    meta = {
        "model_type": f"Frozen MiniLM ({encoder.model_name}) + LogisticRegression",
        "artifact": str(artifact_path),
        "rows": len(df),
        "precision": encoder.precision,
        "max_length": encoder.max_length,
        "training_seconds": runtime_sec,
        "labels": labels,
        "metrics": metrics,
        **extra_meta,
        **provenance,
    }
    write_metadata({f"embeddings_{target}": meta})
    print(f"\n[OK] Saved embeddings {target} model -> {artifact_path} ({runtime_sec:.1f}s)")
    print(f"   Metrics: {json.dumps(metrics)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train frozen MiniLM embedding classifiers for TriageIQ v2.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--target",
        choices=["category", "priority", "intent", "all"],
        default="all",
    )
    parser.add_argument("--model", default=EMBED_MODEL_NAME)
    parser.add_argument("--output_dir", default=str(EMBED_DIR))
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out = Path(args.output_dir)
    targets = ["category", "priority", "intent"] if args.target == "all" else [args.target]

    encoder = MiniLMEncoder(
        model_name=args.model,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    cache: dict[str, np.ndarray] = {}
    try:
        for t in targets:
            train_target(t, encoder, cache, out, limit=args.limit)
    finally:
        cache.clear()
        del encoder
        _clear_cuda_cache()

    print("\n[OK] All embedding models trained and saved.")


if __name__ == "__main__":
    main()
