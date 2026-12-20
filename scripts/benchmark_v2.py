"""
TriageIQ v2 comprehensive benchmark, statistical evaluation, and MLOps artifact builder.

Evaluates all 3 model families (tfidf, embeddings, transformer) on identical
locked test partitions across all 3 tasks (category, priority, intent):
  - Exact metrics + per-class F1 breakdown (13 categories, 3 priorities, 27 intents)
  - Paired 95% bootstrap CIs (5,000 resamples, seed=42) for macro F1 deltas
  - Single-ticket p50/p95 latency (ms) and batch-32 throughput (tickets/s) on CPU & GPU
  - Subprocess RSS memory delta/peak (MB) and artifact disk size (MB)
  - Writes reports/v2-benchmark/benchmark_results.json and split_manifest.json
  - Optionally builds models/reference_profile.json, models/similarity_index.joblib,
    logs to MLflow (sqlite:///mlflow.db, experiment triageiq_v2_benchmark),
    and registers/promotes models in models/registry.json.

Usage:
    python scripts/benchmark_v2.py
    python scripts/benchmark_v2.py --skip-mlops
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import gc
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
PROJECT_ROOT = _HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.preprocessing import MultiLabelBinarizer  # noqa: E402
from transformers import (  # noqa: E402
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from triage.config import (  # noqa: E402
    ARTIFACT_DIR,
    CATEGORY_DATASET,
    CATEGORY_MODEL_PATH,
    INTENT_MODEL_PATH,
    MLFLOW_TRACKING_URI,
    PRIORITY_MODEL_PATH,
)
from triage.data.loaders import (  # noqa: E402
    load_category_training_data,
    load_intent_training_data,
    load_priority_training_data,
    parse_label_list,
)
from triage.data.splits import split_rows  # noqa: E402
from triage.models.artifacts import read_metadata  # noqa: E402

REPORT_DIR = PROJECT_ROOT / "reports" / "v2-benchmark"
EMBED_DIR = ARTIFACT_DIR / "embeddings"
TRANSFORMER_DIR = ARTIFACT_DIR / "transformer"
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

TARGETS = ("category", "priority", "intent")
FAMILIES = ("tfidf", "embeddings", "transformer")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _sigmoid_np(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits.astype(np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def _get_process_rss_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) cross-platform without requiring psutil."""
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        mem = proc.memory_info()
        rss = mem.rss / (1024 * 1024)
        peak = getattr(mem, "peak_wset", mem.rss) / (1024 * 1024)
        return float(rss), float(peak)
    except Exception:
        pass

    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return (
                counters.WorkingSetSize / (1024 * 1024),
                counters.PeakWorkingSetSize / (1024 * 1024),
            )
    return 0.0, 0.0


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_target_data(target: str) -> pd.DataFrame:
    if target == "category":
        return load_category_training_data()
    if target == "priority":
        return load_priority_training_data()
    return load_intent_training_data()


# ── Vectorized exact paired bootstrap ────────────────────────────────────────

def _to_binary_matrix(y: np.ndarray, num_classes: int, is_multilabel: bool) -> np.ndarray:
    if is_multilabel:
        return y.astype(np.float32)
    mat = np.zeros((len(y), num_classes), dtype=np.float32)
    mat[np.arange(len(y)), y.astype(int)] = 1.0
    return mat


def paired_bootstrap_macro_f1_deltas(
    y_true_bin: np.ndarray,
    preds_by_family: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
    n_resamples: int = 5000,
    seed: int = 42,
    chunk_size: int = 250,
) -> dict[str, dict[str, float]]:
    """
    Exact paired bootstrap 95% CIs for macro F1 deltas using identical resample
    count vectors across all compared model families.
    """
    n, c = y_true_bin.shape
    stats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    point_macro: dict[str, float] = {}
    for fam, pred_bin in preds_by_family.items():
        tp = (y_true_bin * pred_bin).astype(np.float32)
        fp = ((1.0 - y_true_bin) * pred_bin).astype(np.float32)
        fn = (y_true_bin * (1.0 - pred_bin)).astype(np.float32)
        stats[fam] = (tp, fp, fn)
        denom = 2.0 * tp.sum(axis=0) + fp.sum(axis=0) + fn.sum(axis=0)
        f1_per_class = np.where(denom > 0, (2.0 * tp.sum(axis=0)) / np.maximum(denom, 1e-12), 0.0)
        point_macro[fam] = float(f1_per_class.mean())

    rng = np.random.default_rng(seed)
    boot_scores: dict[str, list[np.ndarray]] = {fam: [] for fam in preds_by_family}

    remaining = n_resamples
    while remaining > 0:
        b = min(chunk_size, remaining)
        # Draw multinomial weights -> exact bootstrap with replacement, paired across families.
        weights = np.empty((b, n), dtype=np.float32)
        pvals = np.full(n, 1.0 / n, dtype=np.float64)
        for i in range(b):
            weights[i] = rng.multinomial(n, pvals)

        for fam, (tp, fp, fn) in stats.items():
            tp_s = weights @ tp
            fp_s = weights @ fp
            fn_s = weights @ fn
            denom = 2.0 * tp_s + fp_s + fn_s
            f1_mat = np.where(denom > 0, (2.0 * tp_s) / np.maximum(denom, 1e-12), 0.0)
            boot_scores[fam].append(f1_mat.mean(axis=1))
        remaining -= b

    boot_arr = {fam: np.concatenate(chunks) for fam, chunks in boot_scores.items()}

    results: dict[str, dict[str, float]] = {}
    for fam_a, fam_b in pairs:
        delta_obs = point_macro[fam_a] - point_macro[fam_b]
        delta_boot = boot_arr[fam_a] - boot_arr[fam_b]
        lo, hi = np.percentile(delta_boot, [2.5, 97.5])
        results[f"{fam_a}_minus_{fam_b}"] = {
            "delta": round(float(delta_obs), 6),
            "ci_95_low": round(float(lo), 6),
            "ci_95_high": round(float(hi), 6),
            "p_two_sided": round(
                float(2.0 * min((delta_boot <= 0).mean(), (delta_boot >= 0).mean())),
                6,
            ),
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "significant_95": bool(lo > 0.0 or hi < 0.0),
        }
    return results


# ── MiniLM encoder helper ────────────────────────────────────────────────────

@torch.inference_mode()
def encode_minilm(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    batch_size: int = 128,
    max_length: int = 256,
) -> np.ndarray:
    n = len(texts)
    if n == 0:
        return np.zeros((0, int(model.config.hidden_size)), dtype=np.float32)
    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]
    out = np.empty((n, int(model.config.hidden_size)), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        enc = tokenizer(
            sorted_texts[start:end],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        outputs = model(**enc)
        token_embs = outputs.last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).expand(token_embs.size()).float()
        pooled = (token_embs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        out[order[start:end]] = pooled.cpu().numpy()
    return out


@torch.inference_mode()
def predict_transformer_logits(
    model_dir: Path,
    texts: list[str],
    device: torch.device,
    batch_size: int = 128,
    max_length: int = 256,
) -> tuple[np.ndarray, dict[int, str]]:
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True
    )
    model.eval()
    model.to(device)
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model.to(dtype=dtype)

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    n = len(texts)
    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]
    logits_out: np.ndarray | None = None

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        enc = tok(
            sorted_texts[start:end],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits.float().cpu().numpy()
        if logits_out is None:
            logits_out = np.empty((n, logits.shape[1]), dtype=np.float32)
        logits_out[order[start:end]] = logits

    del model, tok
    _clear_cuda()
    assert logits_out is not None
    return logits_out, id2label


# ── Single-family RSS probe (isolated subprocess) ────────────────────────────

def _run_rss_probe_worker(family: str) -> dict[str, float]:
    before_rss, _ = _get_process_rss_mb()
    if family == "tfidf":
        _ = joblib.load(CATEGORY_MODEL_PATH)
        _ = joblib.load(PRIORITY_MODEL_PATH)
        _ = joblib.load(INTENT_MODEL_PATH)
    elif family == "embeddings":
        _tok = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME, local_files_only=True)
        _enc = AutoModel.from_pretrained(EMBED_MODEL_NAME, local_files_only=True)
        _enc.eval()
        _ = joblib.load(EMBED_DIR / "category_embed_model.joblib")
        _ = joblib.load(EMBED_DIR / "priority_embed_model.joblib")
        _ = joblib.load(EMBED_DIR / "intent_embed_model.joblib")
    elif family == "transformer":
        for t in TARGETS:
            p = TRANSFORMER_DIR / f"{t}_final"
            _tok = AutoTokenizer.from_pretrained(str(p), local_files_only=True)
            _m = AutoModelForSequenceClassification.from_pretrained(str(p), local_files_only=True)
            _m.eval()
    after_rss, peak_rss = _get_process_rss_mb()
    return {
        "rss_before_mb": round(before_rss, 2),
        "rss_after_mb": round(after_rss, 2),
        "rss_delta_mb": round(max(0.0, after_rss - before_rss), 2),
        "rss_peak_mb": round(peak_rss, 2),
    }


def measure_rss_subprocess(family: str) -> dict[str, float]:
    cmd = [sys.executable, str(_HERE), "--rss-worker", family]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"RSS probe failed for {family}: {proc.stdout}\n{proc.stderr}")


# ── Latency & throughput benchmarks ──────────────────────────────────────────

def _percentile_stats(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
    }


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_efficiency(sample_texts: list[str]) -> dict[str, Any]:
    single_text = sample_texts[0]
    batch_texts = sample_texts[:32]
    results: dict[str, Any] = {}

    # 1. TF-IDF (CPU only)
    print("\n[BENCH] Measuring TF-IDF latency/throughput (CPU)...")
    cat_art = joblib.load(CATEGORY_MODEL_PATH)
    pri_art = joblib.load(PRIORITY_MODEL_PATH)
    int_art = joblib.load(INTENT_MODEL_PATH)
    pipes = {
        "category": cat_art["pipeline"],
        "priority": pri_art["pipeline"],
        "intent": int_art["pipeline"],
    }
    for _ in range(5):
        for p in pipes.values():
            _ = p.predict_proba([single_text])
    single_e2e_ms: list[float] = []
    single_per_target: dict[str, list[float]] = {t: [] for t in TARGETS}
    for i in range(50):
        txt = sample_texts[i % len(sample_texts)]
        t_all = time.perf_counter()
        for t in TARGETS:
            t0 = time.perf_counter()
            _ = pipes[t].predict_proba([txt])
            single_per_target[t].append((time.perf_counter() - t0) * 1000.0)
        single_e2e_ms.append((time.perf_counter() - t_all) * 1000.0)

    for _ in range(2):
        for p in pipes.values():
            _ = p.predict_proba(batch_texts)
    batch_times = []
    for _ in range(15):
        t0 = time.perf_counter()
        for t in TARGETS:
            _ = pipes[t].predict_proba(batch_texts)
        batch_times.append(time.perf_counter() - t0)
    results["tfidf"] = {
        "artifact_disk_mb": round(
            (
                _dir_size_bytes(CATEGORY_MODEL_PATH)
                + _dir_size_bytes(PRIORITY_MODEL_PATH)
                + _dir_size_bytes(INTENT_MODEL_PATH)
            )
            / (1024 * 1024),
            2,
        ),
        "memory": measure_rss_subprocess("tfidf"),
        "cpu": {
            "single_ticket_e2e": _percentile_stats(single_e2e_ms),
            "single_ticket_per_target": {
                t: _percentile_stats(v) for t, v in single_per_target.items()
            },
            "batch32_e2e_throughput_tps": round(32.0 / float(np.mean(batch_times)), 2),
        },
    }
    del cat_art, pri_art, int_art, pipes
    gc.collect()

    # 2. MiniLM embeddings (CPU & GPU)
    emb_heads = {
        t: joblib.load(EMBED_DIR / f"{t}_embed_model.joblib")["classifier"]
        for t in TARGETS
    }
    emb_disk_heads = sum(
        _dir_size_bytes(EMBED_DIR / f"{t}_embed_model.joblib") for t in TARGETS
    )
    emb_mem = measure_rss_subprocess("embeddings")
    emb_res: dict[str, Any] = {
        "artifact_disk_mb": round(emb_disk_heads / (1024 * 1024), 2),
        "encoder_note": f"Uses cached HuggingFace encoder {EMBED_MODEL_NAME} (~471 MB shared weights).",
        "memory": emb_mem,
    }
    devices_to_test = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices_to_test.append(torch.device("cuda"))

    for dev in devices_to_test:
        dev_name = dev.type
        print(f"[BENCH] Measuring MiniLM embeddings latency/throughput ({dev_name})...")
        tok = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME, local_files_only=True)
        enc = AutoModel.from_pretrained(EMBED_MODEL_NAME, local_files_only=True).eval().to(dev)
        if dev.type == "cuda":
            enc.to(dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)

        n_single = 40 if dev.type == "cuda" else 20
        n_batch = 10 if dev.type == "cuda" else 5

        def _run_emb(
            texts_in: list[str],
            _tok=tok,
            _enc=enc,
            _heads=emb_heads,
            _dev=dev,
        ) -> float:
            _sync_if_cuda(_dev)
            t0 = time.perf_counter()
            with torch.inference_mode():
                inp = _tok(
                    texts_in, padding=True, truncation=True, max_length=256, return_tensors="pt"
                ).to(_dev)
                out = _enc(**inp).last_hidden_state.float()
                mask = inp["attention_mask"].unsqueeze(-1).expand(out.size()).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                vec = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
            for t in TARGETS:
                _ = _heads[t].predict_proba(vec)
            _sync_if_cuda(_dev)
            return time.perf_counter() - t0

        for _ in range(3):
            _ = _run_emb([single_text])
        s_ms = [_run_emb([sample_texts[i % len(sample_texts)]]) * 1000.0 for i in range(n_single)]
        for _ in range(2):
            _ = _run_emb(batch_texts)
        b_s = [_run_emb(batch_texts) for _ in range(n_batch)]
        emb_res[dev_name] = {
            "single_ticket_e2e": _percentile_stats(s_ms),
            "batch32_e2e_throughput_tps": round(32.0 / float(np.mean(b_s)), 2),
        }
        del enc, tok
        _clear_cuda()
    results["embeddings"] = emb_res
    del emb_heads
    gc.collect()

    # 3. DistilBERT transformer (CPU & GPU)
    tr_disk = sum(_dir_size_bytes(TRANSFORMER_DIR / f"{t}_final") for t in TARGETS)
    tr_res: dict[str, Any] = {
        "artifact_disk_mb": round(tr_disk / (1024 * 1024), 2),
        "memory": measure_rss_subprocess("transformer"),
    }
    for dev in devices_to_test:
        dev_name = dev.type
        print(f"[BENCH] Measuring DistilBERT latency/throughput ({dev_name})...")
        toks = {}
        models = {}
        for t in TARGETS:
            p = TRANSFORMER_DIR / f"{t}_final"
            toks[t] = AutoTokenizer.from_pretrained(str(p), local_files_only=True)
            m = AutoModelForSequenceClassification.from_pretrained(str(p), local_files_only=True)
            m.eval().to(dev)
            if dev.type == "cuda":
                m.to(dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            models[t] = m

        n_single = 40 if dev.type == "cuda" else 15
        n_batch = 10 if dev.type == "cuda" else 3

        def _run_tr(
            texts_in: list[str],
            _toks=toks,
            _models=models,
            _dev=dev,
        ) -> tuple[float, dict[str, float]]:
            _sync_if_cuda(_dev)
            t_all = time.perf_counter()
            per_t: dict[str, float] = {}
            with torch.inference_mode():
                for t in TARGETS:
                    t0 = time.perf_counter()
                    inp = _toks[t](
                        texts_in, padding=True, truncation=True, max_length=256, return_tensors="pt"
                    ).to(_dev)
                    _ = _models[t](**inp).logits
                    _sync_if_cuda(_dev)
                    per_t[t] = (time.perf_counter() - t0) * 1000.0
            _sync_if_cuda(_dev)
            return time.perf_counter() - t_all, per_t

        for _ in range(3):
            _ = _run_tr([single_text])
        s_e2e_ms: list[float] = []
        s_per_t: dict[str, list[float]] = {t: [] for t in TARGETS}
        for i in range(n_single):
            tot, per_t = _run_tr([sample_texts[i % len(sample_texts)]])
            s_e2e_ms.append(tot * 1000.0)
            for t in TARGETS:
                s_per_t[t].append(per_t[t])
        for _ in range(2):
            _ = _run_tr(batch_texts)
        b_s = [_run_tr(batch_texts)[0] for _ in range(n_batch)]
        tr_res[dev_name] = {
            "single_ticket_e2e": _percentile_stats(s_e2e_ms),
            "single_ticket_per_target": {t: _percentile_stats(v) for t, v in s_per_t.items()},
            "batch32_e2e_throughput_tps": round(32.0 / float(np.mean(b_s)), 2),
        }
        del models, toks
        _clear_cuda()
    results["transformer"] = tr_res
    return results


# ── MLOps artifact generation & MLflow/Registry sync ─────────────────────────

def _build_mlops_artifacts(benchmark_data: dict[str, Any]) -> dict[str, Any]:
    try:
        from triage.mlops.drift import build_reference_profile, save_reference_profile
        from triage.mlops.registry import ModelRegistry
        from triage.mlops.similarity import TicketSimilarityIndex
    except ImportError as exc:
        print(f"[SKIP] triage.mlops not importable ({exc}); skipping MLOps artifacts.")
        return {"generated": False, "reason": str(exc)}

    status: dict[str, Any] = {"generated": True}

    # Load category dataset once for both reference profile & similarity index (v2 train split only).
    raw_cat = pd.read_csv(CATEGORY_DATASET)
    cat_df = load_category_training_data()
    train_cat, _, _, cat_prov = split_rows(cat_df, "category")
    train_indices = train_cat.index.to_numpy()
    rng = np.random.default_rng(42)

    # 1. Reference drift profile (2,000-row sample from v2 train, scored by TF-IDF predictor).
    ref_n = min(2000, len(train_indices))
    ref_pos = rng.choice(train_indices, size=ref_n, replace=False)
    ref_texts = cat_df.iloc[ref_pos]["text"].tolist()

    cat_art = joblib.load(CATEGORY_MODEL_PATH)
    pri_art = joblib.load(PRIORITY_MODEL_PATH)
    int_art = joblib.load(INTENT_MODEL_PATH)

    cat_probs = cat_art["pipeline"].predict_proba(ref_texts)
    cat_labels = list(cat_art["label_binarizer"].classes_)
    cat_thresholds = cat_art.get("thresholds", {})
    pri_probs = pri_art["pipeline"].predict_proba(ref_texts)
    pri_classes = list(pri_art["pipeline"].classes_)
    int_probs = int_art["pipeline"].predict_proba(ref_texts)
    int_classes = list(int_art["pipeline"].classes_)

    ref_preds: list[dict[str, Any]] = []
    for i in range(ref_n):
        c_row = cat_probs[i]
        selected = [
            {"label": str(lbl), "confidence": round(float(score), 4)}
            for lbl, score in sorted(
                zip(cat_labels, c_row), key=lambda x: float(x[1]), reverse=True
            )
            if float(score) >= float(cat_thresholds.get(str(lbl), 0.5))
        ]
        if not selected:
            top_i = int(np.argmax(c_row))
            selected = [{"label": str(cat_labels[top_i]), "confidence": round(float(c_row[top_i]), 4)}]
        p_i = int(np.argmax(pri_probs[i]))
        in_i = int(np.argmax(int_probs[i]))
        ref_preds.append(
            {
                "category": selected[:3],
                "priority": {"label": str(pri_classes[p_i]), "confidence": round(float(pri_probs[i][p_i]), 4)},
                "intent": {"label": str(int_classes[in_i]), "confidence": round(float(int_probs[i][in_i]), 4)},
            }
        )

    profile = build_reference_profile(
        ref_texts,
        ref_preds,
        target_labels={
            "category": cat_labels,
            "priority": pri_classes,
            "intent": int_classes,
        },
    )
    ref_path = ARTIFACT_DIR / "reference_profile.json"
    save_reference_profile(profile, ref_path)
    status["reference_profile"] = str(ref_path)
    print(f"[MLOPS] Saved reference profile ({ref_n} train rows) -> {ref_path}")

    # 2. Similarity index (5,000-row sample from v2 train).
    sim_n = min(5000, len(train_indices))
    sim_pos = rng.choice(train_indices, size=sim_n, replace=False)
    records = []
    for idx in sim_pos:
        row = raw_cat.iloc[int(idx)]
        records.append(
            {
                "id": int(idx),
                "title": "" if pd.isna(row["title"]) else str(row["title"]),
                "body": "" if pd.isna(row["body"]) else str(row["body"]),
                "labels": parse_label_list(row["labels-mapped"]),
            }
        )
    sim_index = TicketSimilarityIndex().fit(records)
    sim_path = ARTIFACT_DIR / "similarity_index.joblib"
    sim_index.save(sim_path)
    status["similarity_index"] = str(sim_path)
    status["similarity_index_rows"] = sim_n
    print(f"[MLOPS] Saved similarity index ({sim_n} train rows) -> {sim_path}")

    # 3. MLflow logging (all 3 families x 3 targets).
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("triageiq_v2_benchmark")
        logged = 0
        for target in TARGETS:
            t_data = benchmark_data["targets"][target]
            split_sha = t_data["split"]["sha256"]
            for fam in FAMILIES:
                f_metrics = t_data["families"][fam]["metrics"]
                with mlflow.start_run(run_name=f"{fam}_{target}"):
                    mlflow.log_params(
                        {
                            "family": fam,
                            "target": target,
                            "dataset": t_data["dataset"],
                            "split_sha256": split_sha,
                            "protocol": t_data["split"]["protocol"],
                        }
                    )
                    mlflow.log_metrics({k: float(v) for k, v in f_metrics.items()})
                    logged += 1
        status["mlflow_runs_logged"] = logged
        status["mlflow_experiment"] = "triageiq_v2_benchmark"
        print(f"[MLOPS] Logged {logged} runs to MLflow ({MLFLOW_TRACKING_URI})")
    except Exception as exc:
        status["mlflow_error"] = str(exc)
        print(f"[WARN] MLflow logging failed: {exc}")

    # 4. ModelRegistry manifest (register all 3 families per target, promote best macro F1).
    registry_path = ARTIFACT_DIR / "registry.json"
    if registry_path.exists():
        registry_path.unlink()
    registry = ModelRegistry(manifest_path=registry_path, tracking_uri=MLFLOW_TRACKING_URI)
    promotions: dict[str, Any] = {}
    for target in TARGETS:
        t_data = benchmark_data["targets"][target]
        split_sha = t_data["split"]["sha256"]
        metric_key = "tuned_macro_f1" if target == "category" else "macro_f1"

        artifact_map = {
            "tfidf": str(
                CATEGORY_MODEL_PATH
                if target == "category"
                else PRIORITY_MODEL_PATH
                if target == "priority"
                else INTENT_MODEL_PATH
            ),
            "embeddings": str(EMBED_DIR / f"{target}_embed_model.joblib"),
            "transformer": str(TRANSFORMER_DIR / f"{target}_final"),
        }
        for fam in FAMILIES:
            f_metrics = t_data["families"][fam]["metrics"]
            registry.register_model(
                name=target,
                version=f"v2-{fam}",
                backend=fam,
                metrics=f_metrics,
                split_sha256=split_sha,
                artifact_path=artifact_map[fam],
                alias="challenger",
            )
        ranked = sorted(
            FAMILIES,
            key=lambda fam: float(t_data["families"][fam]["metrics"][metric_key]),
            reverse=True,
        )
        best_fam = ranked[0]
        promo = registry.promote_challenger(
            name=target,
            version=f"v2-{best_fam}",
            metric_key=metric_key,
        )
        promotions[target] = {
            "champion_version": f"v2-{best_fam}",
            "champion_backend": best_fam,
            "metric_key": metric_key,
            "score": t_data["families"][best_fam]["metrics"][metric_key],
            "note": (
                "Promoted strictly by measured macro F1 on locked v2 test split. "
                "See efficiency metrics in benchmark_results.json for CPU/GPU latency trade-offs."
            ),
            "promoted": promo["promoted"],
        }
    status["registry_path"] = str(registry_path)
    status["promotions"] = promotions
    print(f"[MLOPS] Wrote registry manifest -> {registry_path}")
    return status


# ── Main benchmark pipeline ──────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark all 3 TriageIQ v2 model families.")
    parser.add_argument("--skip-mlops", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rss-worker", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.rss_worker:
        print(json.dumps(_run_rss_probe_worker(args.rss_worker)))
        return

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = read_metadata()
    eval_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmark device: {eval_device}")

    # Load MiniLM once for test-split embedding evaluation.
    print("\n[EVAL] Loading MiniLM encoder for locked test-set evaluation...")
    emb_tok = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME, local_files_only=True)
    emb_model = AutoModel.from_pretrained(EMBED_MODEL_NAME, local_files_only=True).eval().to(eval_device)
    if eval_device.type == "cuda":
        emb_model.to(dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)

    split_manifest: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "triageiq-v2-sha256-text-70-10-20",
        "targets": {},
    }
    targets_out: dict[str, Any] = {}
    sample_texts_for_bench: list[str] = []

    for target in TARGETS:
        print(f"\n{'='*60}\n Evaluating target: {target.upper()}\n{'='*60}")
        df = _load_target_data(target)
        train, validation, test, provenance = split_rows(df, target)
        test_texts = test["text"].tolist()
        if target == "category":
            sample_texts_for_bench = test_texts[:64]

        # Verify split SHA-256 matches metadata across all 3 families.
        live_sha = provenance["split"]["sha256"]
        meta_keys = {
            "tfidf": target,
            "embeddings": f"embeddings_{target}",
            "transformer": f"transformer_{target}",
        }
        family_shas = {
            fam: (metadata.get(mk, {}).get("split") or {}).get("sha256")
            for fam, mk in meta_keys.items()
        }
        sha_match = all(s == live_sha for s in family_shas.values())
        print(f"   Split SHA-256 live={live_sha[:12]}... | all_match={sha_match}")
        if not sha_match:
            print(f"   [WARN] Split SHA mismatch: {family_shas}")

        split_manifest["targets"][target] = {
            "dataset": provenance["dataset"],
            "dataset_source": provenance["dataset_source"],
            "rows_total": len(df),
            "split": provenance["split"],
            "family_metadata_sha256": family_shas,
            "all_families_match_live": sha_match,
        }

        family_results: dict[str, Any] = {}
        preds_bin_primary: dict[str, np.ndarray] = {}
        preds_bin_default: dict[str, np.ndarray] = {}

        if target == "category":
            mlb = MultiLabelBinarizer().fit(train["labels"])
            labels = [str(lbl) for lbl in mlb.classes_]
            y_test_bin = mlb.transform(test["labels"]).astype(np.float32)

            # 1. TF-IDF
            art = joblib.load(CATEGORY_MODEL_PATH)
            t_probs = art["pipeline"].predict_proba(test_texts)
            t_lbls = [str(lbl) for lbl in art["label_binarizer"].classes_]
            assert t_lbls == labels, "TF-IDF category label mismatch"
            t_thresh = art.get("thresholds") or {lbl: 0.5 for lbl in labels}
            t_pred_def = (t_probs >= 0.5).astype(int)
            t_pred_tun = (t_probs >= np.array([t_thresh[lbl] for lbl in labels])).astype(int)
            family_results["tfidf"] = _summarize_multilabel(labels, y_test_bin, t_pred_def, t_pred_tun, t_thresh)
            preds_bin_primary["tfidf"] = t_pred_tun.astype(np.float32)
            preds_bin_default["tfidf"] = t_pred_def.astype(np.float32)

            # 2. MiniLM embeddings
            emb_art = joblib.load(EMBED_DIR / "category_embed_model.joblib")
            test_embs = encode_minilm(emb_model, emb_tok, test_texts, eval_device, batch_size=128)
            e_probs = emb_art["classifier"].predict_proba(test_embs)
            e_lbls = [str(lbl) for lbl in emb_art["label_binarizer"].classes_]
            assert e_lbls == labels, "Embeddings category label mismatch"
            e_thresh = emb_art.get("thresholds") or {lbl: 0.5 for lbl in labels}
            e_pred_def = (e_probs >= 0.5).astype(int)
            e_pred_tun = (e_probs >= np.array([e_thresh[lbl] for lbl in labels])).astype(int)
            family_results["embeddings"] = _summarize_multilabel(labels, y_test_bin, e_pred_def, e_pred_tun, e_thresh)
            preds_bin_primary["embeddings"] = e_pred_tun.astype(np.float32)
            preds_bin_default["embeddings"] = e_pred_def.astype(np.float32)

            # 3. DistilBERT transformer
            tr_dir = TRANSFORMER_DIR / "category_final"
            tr_logits, tr_id2label = predict_transformer_logits(tr_dir, test_texts, eval_device, batch_size=128)
            tr_lbls = [tr_id2label[i] for i in range(len(tr_id2label))]
            assert tr_lbls == labels, "Transformer category label mismatch"
            tr_probs = _sigmoid_np(tr_logits)
            th_path = tr_dir / "thresholds.json"
            tr_thresh = json.loads(th_path.read_text(encoding="utf-8")) if th_path.exists() else {lbl: 0.5 for lbl in labels}
            tr_pred_def = (tr_probs >= 0.5).astype(int)
            tr_pred_tun = (tr_probs >= np.array([tr_thresh[lbl] for lbl in labels])).astype(int)
            family_results["transformer"] = _summarize_multilabel(labels, y_test_bin, tr_pred_def, tr_pred_tun, tr_thresh)
            preds_bin_primary["transformer"] = tr_pred_tun.astype(np.float32)
            preds_bin_default["transformer"] = tr_pred_def.astype(np.float32)

            pairs = [
                ("transformer", "tfidf"),
                ("embeddings", "tfidf"),
                ("transformer", "embeddings"),
            ]
            bootstrap = {
                "tuned_macro_f1": paired_bootstrap_macro_f1_deltas(
                    y_test_bin, preds_bin_primary, pairs, n_resamples=args.n_bootstrap, seed=args.seed
                ),
                "default_macro_f1": paired_bootstrap_macro_f1_deltas(
                    y_test_bin, preds_bin_default, pairs, n_resamples=args.n_bootstrap, seed=args.seed
                ),
            }
        else:
            labels = sorted(str(lbl) for lbl in train["label"].unique())
            lbl2id = {lbl: i for i, lbl in enumerate(labels)}
            y_test_idx = np.array([lbl2id[str(lbl)] for lbl in test["label"]], dtype=int)
            y_test_bin = _to_binary_matrix(y_test_idx, len(labels), is_multilabel=False)

            # 1. TF-IDF
            art_path = PRIORITY_MODEL_PATH if target == "priority" else INTENT_MODEL_PATH
            art = joblib.load(art_path)
            t_pred_str = [str(x) for x in art["pipeline"].predict(test_texts)]
            t_pred_idx = np.array([lbl2id[x] for x in t_pred_str], dtype=int)
            family_results["tfidf"] = _summarize_single(labels, y_test_idx, t_pred_idx)
            preds_bin_primary["tfidf"] = _to_binary_matrix(t_pred_idx, len(labels), False)

            # 2. MiniLM embeddings
            emb_art = joblib.load(EMBED_DIR / f"{target}_embed_model.joblib")
            test_embs = encode_minilm(emb_model, emb_tok, test_texts, eval_device, batch_size=128)
            e_pred_str = [str(x) for x in emb_art["classifier"].predict(test_embs)]
            e_pred_idx = np.array([lbl2id[x] for x in e_pred_str], dtype=int)
            family_results["embeddings"] = _summarize_single(labels, y_test_idx, e_pred_idx)
            preds_bin_primary["embeddings"] = _to_binary_matrix(e_pred_idx, len(labels), False)

            # 3. DistilBERT transformer
            tr_dir = TRANSFORMER_DIR / f"{target}_final"
            tr_logits, tr_id2label = predict_transformer_logits(tr_dir, test_texts, eval_device, batch_size=128)
            tr_pred_str = [tr_id2label[int(i)] for i in np.argmax(tr_logits, axis=-1)]
            tr_pred_idx = np.array([lbl2id[x] for x in tr_pred_str], dtype=int)
            family_results["transformer"] = _summarize_single(labels, y_test_idx, tr_pred_idx)
            preds_bin_primary["transformer"] = _to_binary_matrix(tr_pred_idx, len(labels), False)

            pairs = [
                ("transformer", "tfidf"),
                ("embeddings", "tfidf"),
                ("transformer", "embeddings"),
            ]
            bootstrap = {
                "macro_f1": paired_bootstrap_macro_f1_deltas(
                    y_test_bin, preds_bin_primary, pairs, n_resamples=args.n_bootstrap, seed=args.seed
                )
            }

        for fam in FAMILIES:
            m = family_results[fam]["metrics"]
            print(f"   {fam:12s}: {json.dumps(m)}")
        print(f"   Bootstrap CIs: {json.dumps(bootstrap)}")

        targets_out[target] = {
            "dataset": provenance["dataset"],
            "split": provenance["split"],
            "num_classes": len(labels),
            "labels": labels,
            "families": family_results,
            "paired_bootstrap_95": bootstrap,
        }

    del emb_model, emb_tok
    _clear_cuda()

    efficiency = benchmark_efficiency(sample_texts_for_bench)

    gpu_info = {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
        "torch_version": torch.__version__,
    }

    benchmark_data: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "triageiq-v2-sha256-text-70-10-20",
        "hardware": gpu_info,
        "training_seconds": {
            target: {
                "embeddings": metadata.get(f"embeddings_{target}", {}).get("training_seconds"),
                "transformer": metadata.get(f"transformer_{target}", {}).get("training_seconds"),
            }
            for target in TARGETS
        },
        "targets": targets_out,
        "efficiency": efficiency,
    }

    if not args.skip_mlops:
        benchmark_data["mlops"] = _build_mlops_artifacts(benchmark_data)
    else:
        benchmark_data["mlops"] = {"generated": False, "reason": "--skip-mlops"}

    split_path = REPORT_DIR / "split_manifest.json"
    bench_path = REPORT_DIR / "benchmark_results.json"
    split_path.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    bench_path.write_text(json.dumps(benchmark_data, indent=2), encoding="utf-8")
    print(f"\n[OK] Wrote {split_path}")
    print(f"[OK] Wrote {bench_path}")


def _summarize_single(labels: list[str], y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    per_label = {
        lbl: round(float(score), 6)
        for lbl, score in zip(
            labels,
            f1_score(y_true, y_pred, labels=list(range(len(labels))), average=None, zero_division=0),
        )
    }
    return {
        "metrics": {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
            "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        },
        "per_label_f1": per_label,
    }


def _summarize_multilabel(
    labels: list[str],
    y_true: np.ndarray,
    y_pred_default: np.ndarray,
    y_pred_tuned: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    per_def = {
        lbl: round(float(score), 6)
        for lbl, score in zip(labels, f1_score(y_true, y_pred_default, average=None, zero_division=0))
    }
    per_tun = {
        lbl: round(float(score), 6)
        for lbl, score in zip(labels, f1_score(y_true, y_pred_tuned, average=None, zero_division=0))
    }
    return {
        "metrics": {
            "micro_f1": round(float(f1_score(y_true, y_pred_default, average="micro", zero_division=0)), 6),
            "macro_f1": round(float(f1_score(y_true, y_pred_default, average="macro", zero_division=0)), 6),
            "tuned_micro_f1": round(float(f1_score(y_true, y_pred_tuned, average="micro", zero_division=0)), 6),
            "tuned_macro_f1": round(float(f1_score(y_true, y_pred_tuned, average="macro", zero_division=0)), 6),
        },
        "thresholds": {k: round(float(v), 2) for k, v in thresholds.items()},
        "per_label_f1": per_tun,
        "per_label_f1_default": per_def,
    }


if __name__ == "__main__":
    main()
