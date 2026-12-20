"""
Fine-tune a Transformer model (DistilBERT/RoBERTa) for ticket triage.
Saves models to models/transformer/ — does NOT touch existing scikit-learn artifacts.

Usage:
    python scripts/train_transformer.py --target all
    python scripts/train_transformer.py --target priority --model distilbert-base-uncased
    python scripts/train_transformer.py --target category --model distilbert-base-uncased
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

# ── Resolve project src so 'triage' package can be imported ─────────────────
_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1] / "src"))  # noqa: E402
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.manual_seed(42)

from datasets import Dataset  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.preprocessing import MultiLabelBinarizer  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from triage.data.loaders import (  # noqa: E402
    load_category_training_data,
    load_intent_training_data,
    load_priority_training_data,
)
from triage.data.splits import split_rows  # noqa: E402
from triage.models.artifacts import write_metadata  # noqa: E402

TRANSFORMER_DIR = _HERE.parents[1] / "models" / "transformer"


# ── Precision & threshold helpers ────────────────────────────────────────────

def _detect_precision() -> tuple[bool, bool, str]:
    cuda_ok = bool(torch.cuda.is_available())
    if not cuda_ok:
        return False, False, "fp32"
    try:
        bf16_ok = bool(torch.cuda.is_bf16_supported())
    except Exception:
        bf16_ok = False
    if bf16_ok:
        return True, False, "bf16"
    return False, True, "fp16"


def _tune_multilabel_thresholds(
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


def _sigmoid_np(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ── Metrics helpers ──────────────────────────────────────────────────────────

def _metrics_single(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
    }


def _metrics_multi(eval_pred):
    logits, labels = eval_pred
    probs = _sigmoid_np(np.asarray(logits, dtype=np.float64))
    preds = (probs >= 0.5).astype(int)
    return {
        "micro_f1": float(f1_score(labels, preds, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


# ── Default training args ────────────────────────────────────────────────────

def _training_args(
    output_dir: Path,
    train_batch_size: int = 32,
    eval_batch_size: int = 64,
    grad_accum: int = 1,
    epochs: int = 3,
    learning_rate: float = 3e-5,
) -> TrainingArguments:
    use_bf16, use_fp16, _ = _detect_precision()
    cuda_ok = bool(torch.cuda.is_available())
    extra_gpu_kwargs: dict[str, object] = {}
    if cuda_ok:
        extra_gpu_kwargs["optim"] = "adamw_torch_fused"
        extra_gpu_kwargs["dataloader_pin_memory"] = True
        extra_gpu_kwargs["tf32"] = use_bf16
    return TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=learning_rate,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        weight_decay=0.01,
        warmup_steps=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        bf16=use_bf16,
        fp16=use_fp16,
        dataloader_num_workers=0,
        report_to="none",
        **extra_gpu_kwargs,
    )


def _cleanup_checkpoints(ckpt_dir: Path) -> None:
    if ckpt_dir.exists():
        try:
            shutil.rmtree(ckpt_dir)
            print(f"   Cleaned checkpoints -> {ckpt_dir}")
        except Exception as exc:
            print(f"   [WARN] Failed to clean checkpoints {ckpt_dir}: {exc}")


# ── Single-label fine-tuning ─────────────────────────────────────────────────

def train_single_label(
    target: str,
    model_name: str,
    output_dir: Path,
    limit: int | None = None,
    epochs: int = 3,
    train_batch_size: int = 32,
    eval_batch_size: int = 64,
    grad_accum: int = 1,
    learning_rate: float = 3e-5,
) -> None:
    t0 = time.perf_counter()
    _, _, precision = _detect_precision()
    print(f"\n{'='*60}")
    print(f" Training single-label model: {target.upper()}")
    print(f" Base model : {model_name}")
    print(f" Precision  : {precision} | batch={train_batch_size}x{grad_accum} | epochs={epochs}")
    print(f"{'='*60}")

    loader = load_intent_training_data if target == "intent" else load_priority_training_data
    df = loader(limit=limit)

    train, validation, test, provenance = split_rows(df, target)
    labels = sorted(train["label"].unique())
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for i, lbl in enumerate(labels)}

    def dataset(rows):
        return Dataset.from_dict({
            "text": rows["text"].tolist(),
            "label": rows["label"].map(label2id).tolist(),
        })

    train_ds, validation_ds, test_ds = map(dataset, (train, validation, test))

    print(f" Train: {len(train_ds)} | Val: {len(validation_ds)} | Test: {len(test_ds)} | Classes: {len(labels)}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    validation_ds = validation_ds.map(tokenize, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tokenize, batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        problem_type="single_label_classification",
    )

    last_eval: dict[str, np.ndarray] = {}

    def compute_metrics_capture(eval_pred):
        logits, gold = eval_pred
        last_eval["logits"] = np.asarray(logits)
        last_eval["labels"] = np.asarray(gold)
        return _metrics_single(eval_pred)

    ckpt_dir = output_dir / f"{target}_checkpoints"
    trainer = Trainer(
        model=model,
        args=_training_args(
            ckpt_dir,
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            grad_accum=grad_accum,
            epochs=epochs,
            learning_rate=learning_rate,
        ),
        train_dataset=train_ds,
        eval_dataset=validation_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics_capture,
    )

    trainer.train()

    final_path = output_dir / f"{target}_final"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))

    # Single evaluation on the locked test split.
    last_eval.clear()
    metrics = trainer.evaluate(test_ds)
    eval_metrics = {
        k.replace("eval_", ""): float(v)
        for k, v in metrics.items()
        if k.startswith("eval_") and isinstance(v, (int, float))
    }

    per_label_f1: dict[str, float] = {}
    if "logits" in last_eval and "labels" in last_eval:
        preds = np.argmax(last_eval["logits"], axis=-1)
        gold = last_eval["labels"]
        per_label_scores = f1_score(
            gold,
            preds,
            labels=list(range(len(labels))),
            average=None,
            zero_division=0,
        )
        per_label_f1 = {str(lbl): float(s) for lbl, s in zip(labels, per_label_scores)}
        eval_metrics.setdefault(
            "accuracy", float(accuracy_score(gold, preds))
        )
        eval_metrics.setdefault(
            "macro_f1", float(f1_score(gold, preds, average="macro", zero_division=0))
        )
        eval_metrics.setdefault(
            "weighted_f1", float(f1_score(gold, preds, average="weighted", zero_division=0))
        )

    runtime_sec = round(time.perf_counter() - t0, 2)
    meta_file = final_path / "metadata.json"
    meta = {
        "model_type": model_name,
        "target": target,
        "precision": precision,
        "epochs": epochs,
        "batch_size": train_batch_size * grad_accum,
        "learning_rate": learning_rate,
        "training_seconds": runtime_sec,
        "labels": labels,
        "metrics": eval_metrics,
        **({"per_label_f1": per_label_f1} if per_label_f1 else {}),
        **provenance,
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    write_metadata(
        {
            f"transformer_{target}": {
                "model_type": f"Transformer fine-tuned ({model_name})",
                "artifact": str(final_path),
                "rows": len(df),
                "precision": precision,
                "training_seconds": runtime_sec,
                "labels": labels,
                "metrics": {k: round(v, 4) for k, v in eval_metrics.items() if isinstance(v, float)},
                **({"per_label_f1": {k: round(v, 4) for k, v in per_label_f1.items()}} if per_label_f1 else {}),
                **provenance,
            }
        }
    )

    _cleanup_checkpoints(ckpt_dir)
    print(f"\n[OK] Saved {target} model -> {final_path} ({runtime_sec:.1f}s)")
    print(f"   Metrics: {eval_metrics}")


# ── Multi-label fine-tuning (category) ──────────────────────────────────────

def train_multi_label(
    target: str,
    model_name: str,
    output_dir: Path,
    limit: int | None = None,
    epochs: int = 3,
    train_batch_size: int = 32,
    eval_batch_size: int = 64,
    grad_accum: int = 1,
    learning_rate: float = 3e-5,
) -> None:
    t0 = time.perf_counter()
    _, _, precision = _detect_precision()
    print(f"\n{'='*60}")
    print(f" Training multi-label model: {target.upper()}")
    print(f" Base model : {model_name}")
    print(f" Precision  : {precision} | batch={train_batch_size}x{grad_accum} | epochs={epochs}")
    print(f"{'='*60}")

    df = load_category_training_data(limit=limit)

    train, validation, test, provenance = split_rows(df, target)
    mlb = MultiLabelBinarizer().fit(train["labels"])
    labels = list(mlb.classes_)
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for i, lbl in enumerate(labels)}

    def dataset(rows):
        return Dataset.from_dict({
            "text": rows["text"].tolist(),
            "labels": mlb.transform(rows["labels"]).astype(np.float32).tolist(),
        })

    train_ds, validation_ds, test_ds = map(dataset, (train, validation, test))

    print(f" Train: {len(train_ds)} | Val: {len(validation_ds)} | Test: {len(test_ds)} | Classes: {len(labels)}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    validation_ds = validation_ds.map(tokenize, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tokenize, batched=True, remove_columns=["text"])
    train_ds.set_format("torch")
    validation_ds.set_format("torch")
    test_ds.set_format("torch")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        problem_type="multi_label_classification",
    )

    last_eval: dict[str, np.ndarray] = {}

    def compute_metrics_capture(eval_pred):
        logits, gold = eval_pred
        last_eval["logits"] = np.asarray(logits)
        last_eval["labels"] = np.asarray(gold)
        return _metrics_multi(eval_pred)

    ckpt_dir = output_dir / f"{target}_checkpoints"
    trainer = Trainer(
        model=model,
        args=_training_args(
            ckpt_dir,
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            grad_accum=grad_accum,
            epochs=epochs,
            learning_rate=learning_rate,
        ),
        train_dataset=train_ds,
        eval_dataset=validation_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics_capture,
    )

    trainer.train()

    # Tune per-label thresholds strictly on validation_ds (gracefully skips for mock Trainer).
    thresholds: dict[str, float] | None = None
    try:
        val_out = trainer.predict(validation_ds)
        val_preds = getattr(val_out, "predictions", None)
        val_labels = getattr(val_out, "label_ids", None)
        if isinstance(val_preds, tuple):
            val_preds = val_preds[0]
        if isinstance(val_preds, np.ndarray) and isinstance(val_labels, np.ndarray):
            val_probs = _sigmoid_np(val_preds.astype(np.float64))
            thresholds = _tune_multilabel_thresholds(val_labels.astype(int), val_probs, labels)
            print(f"   Validation-tuned thresholds: {thresholds}")
    except Exception as exc:
        print(f"   [WARN] Skipping validation threshold tuning: {exc}")

    final_path = output_dir / f"{target}_final"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))
    if thresholds is not None:
        (final_path / "thresholds.json").write_text(
            json.dumps(thresholds, indent=2), encoding="utf-8"
        )

    # Single evaluation on the locked test split.
    last_eval.clear()
    metrics = trainer.evaluate(test_ds)
    eval_metrics = {
        k.replace("eval_", ""): float(v)
        for k, v in metrics.items()
        if k.startswith("eval_") and isinstance(v, (int, float))
    }

    per_label_f1: dict[str, float] = {}
    per_label_f1_default: dict[str, float] = {}
    if "logits" in last_eval and "labels" in last_eval:
        test_probs = _sigmoid_np(last_eval["logits"].astype(np.float64))
        test_gold = last_eval["labels"].astype(int)
        preds_default = (test_probs >= 0.5).astype(int)
        per_label_f1_default = {
            str(lbl): float(s)
            for lbl, s in zip(labels, f1_score(test_gold, preds_default, average=None, zero_division=0))
        }
        if thresholds is not None:
            thresh_vec = np.array([thresholds[str(lbl)] for lbl in labels], dtype=float)
            preds_tuned = (test_probs >= thresh_vec).astype(int)
            eval_metrics["tuned_micro_f1"] = float(
                f1_score(test_gold, preds_tuned, average="micro", zero_division=0)
            )
            eval_metrics["tuned_macro_f1"] = float(
                f1_score(test_gold, preds_tuned, average="macro", zero_division=0)
            )
            per_label_f1 = {
                str(lbl): float(s)
                for lbl, s in zip(labels, f1_score(test_gold, preds_tuned, average=None, zero_division=0))
            }
        else:
            per_label_f1 = per_label_f1_default

    runtime_sec = round(time.perf_counter() - t0, 2)
    meta_file = final_path / "metadata.json"
    meta = {
        "model_type": model_name,
        "target": target,
        "precision": precision,
        "epochs": epochs,
        "batch_size": train_batch_size * grad_accum,
        "learning_rate": learning_rate,
        "training_seconds": runtime_sec,
        "labels": labels,
        "metrics": eval_metrics,
        **({"thresholds": thresholds} if thresholds is not None else {}),
        **({"per_label_f1": per_label_f1} if per_label_f1 else {}),
        **({"per_label_f1_default": per_label_f1_default} if per_label_f1_default else {}),
        **provenance,
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    write_metadata(
        {
            f"transformer_{target}": {
                "model_type": f"Transformer fine-tuned ({model_name})",
                "artifact": str(final_path),
                "rows": len(df),
                "precision": precision,
                "training_seconds": runtime_sec,
                "labels": labels,
                "metrics": {k: round(v, 4) for k, v in eval_metrics.items() if isinstance(v, float)},
                **({"thresholds": thresholds} if thresholds is not None else {}),
                **({"per_label_f1": {k: round(v, 4) for k, v in per_label_f1.items()}} if per_label_f1 else {}),
                **({"per_label_f1_default": {k: round(v, 4) for k, v in per_label_f1_default.items()}} if per_label_f1_default else {}),
                **provenance,
            }
        }
    )

    _cleanup_checkpoints(ckpt_dir)
    print(f"\n[OK] Saved {target} model -> {final_path} ({runtime_sec:.1f}s)")
    print(f"   Metrics: {eval_metrics}")


# ── CLI entry point ──────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a HuggingFace Transformer for ticket triage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--target",
        choices=["priority", "intent", "category", "all"],
        default="all",
    )
    parser.add_argument(
        "--model",
        default="distilbert-base-uncased",
        help="HuggingFace model hub ID, e.g. 'distilbert-base-uncased' or 'roberta-base'",
    )
    parser.add_argument(
        "--output_dir",
        default=str(TRANSFORMER_DIR),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Row limit per dataset (useful for quick smoke-tests)",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    targets = ["priority", "intent", "category"] if args.target == "all" else [args.target]

    for t in targets:
        if t == "category":
            train_multi_label(
                t,
                args.model,
                out,
                limit=args.limit,
                epochs=args.epochs,
                train_batch_size=args.batch_size,
                eval_batch_size=args.eval_batch_size,
                grad_accum=args.grad_accum,
                learning_rate=args.learning_rate,
            )
        else:
            train_single_label(
                t,
                args.model,
                out,
                limit=args.limit,
                epochs=args.epochs,
                train_batch_size=args.batch_size,
                eval_batch_size=args.eval_batch_size,
                grad_accum=args.grad_accum,
                learning_rate=args.learning_rate,
            )
        _clear_cuda_cache()

    print("\n[OK] All transformer models trained and saved.")


if __name__ == "__main__":
    main()
