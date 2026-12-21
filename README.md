<div align="center">

# 🎯 TriageIQ v2

### Grouped-Holdout NLP Ticket Classification & MLOps Platform

*Classify support tickets by **Category**, **Priority**, and **Intent** — with 3-way model benchmarking, drift monitoring, gated model registry & rollback, human-in-the-loop review, and Prometheus observability.*

[![CI](https://github.com/arsalanqasim/triageiq/actions/workflows/ci.yml/badge.svg)](https://github.com/arsalanqasim/triageiq/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.13-blue?logo=python)](https://www.python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-2.0.0-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36-FF4B4B?logo=streamlit)](https://streamlit.io)
[![MLflow](https://img.shields.io/badge/MLflow-3.13-0194E2?logo=mlflow)](https://mlflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

**[Interactive Benchmark Dashboard](reports/v2-benchmark/dashboard.html)** ([raw HTML download](https://raw.githubusercontent.com/arsalanqasim/triageiq/main/reports/v2-benchmark/dashboard.html)) · [Model Card](docs/MODEL_CARD.md) · [v1 → v2 Upgrade Log](docs/V2_UPGRADE.md) · [Benchmark JSON](reports/v2-benchmark/benchmark_results.json)

</div>

---

## Priority inference and reliability experiments

[ONNX results](reports/priority_onnx.json) · [Drift replay](reports/priority_stress.json)

On 256 sampled held-out GitHub issues, dynamic INT8 quantization reduced the priority classifier's disk footprint by **74.9%**. Both variants agreed on 245 of 256 labels. Eleven decisions changed, so the smaller model remains an offline challenger.

| ONNX Runtime CPU | Size (MB) | p50 | p95 | Sequential rows/s | Priority macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DistilBERT FP32 | 267.9 | 154.4 ms | 210.9 ms | 6.9 | 0.605 |
| DistilBERT INT8 | 67.3 | 58.5 ms | 88.2 ms | 17.7 | 0.629 |

This local run timed only session execution with two CPU threads, one issue at a time, alternating execution order. Five warmups checked FP32 logits against PyTorch. Tokenization and HTTP were excluded. Machine load affects timings. The small sample cannot establish an accuracy gain or replace the full-split benchmark below.

**Routing.** The offline replay evaluated both models for every issue. A cascade would call INT8 for the 165 cases where TF-IDF confidence fell below 0.80. Macro F1 was 0.626 for the cascade versus 0.609 for TF-IDF. The [routing helper](src/triage/inference/routing.py) defaults to shadow mode and preserves the baseline prediction. Baseline mode skips the challenger entirely. The API remains unchanged. Single-ticket TF-IDF now skips DataFrame construction.

**Drift.** Truncating 1,024 held-out issues to 80 characters simulated a broken input pipeline. TF-IDF macro F1 fell from 0.638 to 0.356. Priority confidence PSI rose from 0.016 to 0.419 against 2,048 training examples, triggering the 0.25 alert. This controlled corruption tests detection without implying a historical incident.

### Reproduce locally

Use the original priority dataset and trusted artifacts from training, including models/transformer/priority_final. Both scripts reject mismatched split metadata. The original checkpoint predates the validation-only selection fix, so treat the replay as a serving comparison. Seed 42 fixes the sample. Use a fresh output directory outside the repository.

~~~bash
python -m pip install -e ".[dev,transformers]" torch==2.6.0 transformers==5.5.4 onnx==1.23.2 onnxruntime==1.32.0
python scripts/benchmark_onnx.py ../priority-export --rows 256
python scripts/replay_priority.py
pytest tests/test_routing.py tests/test_release.py
~~~

The first script writes two models and metrics.json to the private output directory. The second refreshes reports/priority_stress.json. CI runs routing and rollback tests using fixtures. ONNX export requires the trained checkpoint.

## ✨ What Is TriageIQ v2?

**TriageIQ** takes raw support tickets and predicts:

| Output | Task | Dataset |
|--------|------|---------|
| 🏷️ **Category** | Multi-label (13 classes: `bug`, `build_ci_cd`, `security_access`, …) | GitHub Issues (`106,909` rows) |
| ⚡ **Priority** | Single-label (3 classes: `critical` / `high` / `low`) | GitHub Issues severity (`106,909` rows) |
| 🎯 **Intent** | Single-label (27 customer support classes) | Bitext Customer Support (`26,872` rows) |

**Key v2 engineering highlights:**
- ✅ **Grouped shared holdout** (`triageiq-v2-sha256-text-70-10-20`): repaired v1 test-set checkpoint selection leakage and grouped 2,598 exact normalized duplicates in Bitext intent so all 3 model families compete on identical locked SHA-256 test splits.
- ✅ **3-way benchmark with 95% bootstrap CIs**: TF-IDF + LogReg vs. frozen `paraphrase-multilingual-MiniLM-L12-v2` embeddings vs. fine-tuned `DistilBERT` (`bf16` on RTX 4060).
- ✅ **Validation-only threshold tuning**: per-label category cutoffs tuned strictly on `validation`, boosting rare labels (`security_access` `0.425 → 0.532`, `setup_config` `0.393 → 0.468`, `maintenance_data` `0.344 → 0.405`).
- ✅ **Dual-backend serving (`TRIAGEIQ_MODEL_BACKEND=tfidf|transformer|registry`)**: honest accuracy-vs-latency engineering — DistilBERT wins significantly on quality, while TF-IDF is **47× faster on CPU** and **66× smaller on disk**.
- ✅ **Full MLOps platform (`src/triage/mlops/`)**: data validation, PSI/JSD drift monitoring, gated model registry with rollback + MLflow sync, confidence-based SQLite human-review queue, and sparse cosine duplicate detection.
- ✅ **Observability & CI**: Prometheus `GET /metrics`, deterministic CI fixtures (`scripts/generate_ci_fixtures.py`), `ruff` lint (`0` errors), and `83/83` passing tests.

---

## 📊 v2 Model Performance (Locked Test Splits)

Historical comparison. The test scores below were used in the original retrospective champion designation. They do not establish a prospective winner.

All three families share identical SHA-256 grouped splits (`reports/v2-benchmark/split_manifest.json`, `all_families_match_live: true`). Checkpoint selection and per-label category thresholds used **train/validation only**.

| Target | TF-IDF + LogReg | Frozen MiniLM-L12-v2 | Fine-tuned DistilBERT (`bf16`) | DistilBERT − TF-IDF (95% CI) |
|--------|----------------:|---------------------:|-------------------------------:|------------------------------|
| **Category** (13 multi-label, **tuned Macro F1**) | `0.6308` | `0.4873` | **`0.6541`** | `+0.0232 [+0.0177, +0.0288]` |
| **Category** (13 multi-label, tuned Micro F1) | `0.7046` | `0.5877` | **`0.7349`** | — |
| **Priority** (3-class, **Macro F1**) | `0.6153` | `0.5841` | **`0.6769`** | `+0.0616 [+0.0536, +0.0694]` |
| **Priority** (3-class, Accuracy) | `68.88%` | `65.84%` | **`77.77%`** | — |
| **Intent** (27-class, **Macro F1**) | `0.9724` | `0.9913` | **`0.9964`** | `+0.0240 [+0.0198, +0.0283]` |
| **Intent** (27-class, Accuracy) | `97.29%` | `99.12%` | **`99.63%`** | — |

> *Historical note:* Original v1 random-split scores (`0.598` category, `0.615` priority, `0.979` intent TF-IDF; broken `0.000 / 0.120 / 0.069` transformer artifacts) predate the grouped split and are documented honestly in [`docs/V2_UPGRADE.md`](docs/V2_UPGRADE.md).

### Deployment Efficiency & Trade-Off (End-to-End, All 3 Targets)

| Family | Device | Single p50 / p95 | Batch-32 Throughput | Disk Size |
|--------|--------|-----------------:|--------------------:|----------:|
| **TF-IDF + LogReg** | CPU | **`2.13 / 2.70 ms`** | **`4,289.4 tickets/s`** | **`11.61 MB`** |
| MiniLM-L12-v2 | CPU | `30.16 / 61.44 ms` | `31.9 tickets/s` | `0.14 MB`* |
| MiniLM-L12-v2 | CUDA (`bf16`) | `6.79 / 8.14 ms` | `1,023.7 tickets/s` | `0.14 MB`* |
| **DistilBERT v2** | CPU | `99.65 / 188.08 ms` | `5.9 tickets/s` | `768.44 MB` |
| **DistilBERT v2** | CUDA (`bf16`) | `9.71 / 14.59 ms` | `264.5 tickets/s` | `768.44 MB` |

*\*Classification heads only; shares cached `paraphrase-multilingual-MiniLM-L12-v2` (~471 MB).*

---

## 🏗️ Architecture

```
┌───────────────────────────────────────────────────────────────────┐
│                          TriageIQ v2                              │
│                                                                   │
│  ┌──────────────┐    ┌────────────────────────────────────────┐   │
│  │  Streamlit   │    │          FastAPI REST API v2           │   │
│  │  UI (5 tabs) │    │  POST /predict       POST /similar     │   │
│  │  • Single    │    │  POST /predict/batch POST /monitoring/ │   │
│  │  • CSV Batch │    │  GET  /triage/queue        drift       │   │
│  │  • Analytics │    │  POST /triage/feedback                 │   │
│  │  • REST API  │    │  GET  /models/registry  GET /metrics   │   │
│  │  • MLOps/QA  │    │  GET  /health           Swagger /docs  │   │
│  └──────┬───────┘    └──────────────────┬─────────────────────┘   │
│         │                               │                         │
│         └───────────────┬───────────────┘                         │
│                         ▼                                         │
│     ┌────────────────────────────────────────┐                    │
│     │ Dual-Backend Predictors                │                    │
│     │ • TF-IDF + LogReg (v2, tuned cutoffs)  │                    │
│     │ • DistilBERT fine-tuned (bf16, tuned)  │                    │
│     └───────────────────┬────────────────────┘                    │
│                         ▼                                         │
│     ┌────────────────────────────────────────────────────────┐    │
│     │ MLOps Platform (src/triage/mlops/)                     │    │
│     │ • validation.py   — schema, dupes, imbalance checks    │    │
│     │ • drift.py        — PSI & JSD vs reference profile     │    │
│     │ • registry.py     — gated promotion + rollback + MLflow│    │
│     │ • triage_queue.py — confidence routing + SQLite FB     │    │
│     │ • similarity.py   — sparse TF-IDF duplicate detection  │    │
│     └────────────────────────────────────────────────────────┘    │
└───────────────────────────────────────────────────────────────────┘
```

---

## Quick start — offline synthetic demo

Use a fresh checkout. Training replaces local model files and metadata. Fixtures are for testing only and cannot reproduce the published scores.

~~~powershell
git clone https://github.com/arsalanqasim/triageiq.git
cd triageiq
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
# Set a private TRIAGEIQ_API_KEY in .env
python scripts/generate_ci_fixtures.py
python scripts/train_all.py
python -m pytest tests -q
python scripts/run_api.py
~~~

Open http://localhost:8000/docs. To try the separate UI run `streamlit run src/triage/web/app.py` in another activated shell. The UI and explicit TF-IDF/transformer modes do not follow registry changes.

### Validation, serving and rollback

[Reproduction and serving guide](docs/RELEASES.md) · [Historical scores](reports/v2-benchmark/benchmark_results.json)

The original benchmark selected its registry labels using test scores. Those labels are historical, and no longer control serving. New runs rank each family on validation before scoring that task’s holdout. A split mismatch stops the benchmark. Registry mode serves a separately validated bundle at API startup. Deployments require a worker restart and health verification after promotion or rollback.

---

## 🌐 REST API Endpoints

All `POST` routes and `/triage/queue`, `/models/registry` require `X-API-Key: <TRIAGEIQ_API_KEY>`.

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/`, `/health` | Readiness probe + active backend name |
| `GET` | `/metrics` | Prometheus text exposition (`predictions_total`, `errors_total`, `review_routed_total`, `prediction_latency_ms`) |
| `POST` | `/predict` | Single-ticket prediction + `needs_review`, `review_reasons`, `queue_ticket_id` |
| `POST` | `/predict/batch` | Batch classification (up to 500 tickets) with review routing flags |
| `GET` | `/triage/queue` | List queued tickets (`pending_review`, `auto_triaged`, `reviewed`) + agreement metrics |
| `POST` | `/triage/feedback` | Submit human label correction for a queued ticket |
| `POST` | `/similar` | Find top-k similar tickets and flag potential duplicates |
| `POST` | `/monitoring/drift` | Run PSI/JSD/OOV drift report against `models/reference_profile.json` |
| `GET` | `/models/registry` | Inspect active champion/challenger versions and split fingerprints |

---

## 🧪 Testing & CI

```powershell
# Full test suite (80 tests: API, MLOps, holdout leakage checks, inference, preprocessing, smoke)
pytest tests/ -v --cov=src/triage --cov-report=term-missing

# Lint
ruff check .

# Clean-checkout CI fixture check
python scripts/generate_ci_fixtures.py
```

---

## 📁 Project Structure

```
triageiq/
├── src/triage/
│   ├── api/              # FastAPI v2 app, Prometheus /metrics & Pydantic schemas
│   ├── data/             # Loaders, preprocessing & SHA-256 grouped splits.py
│   ├── inference/        # Dual predictors (TF-IDF & DistilBERT, per-label thresholds)
│   ├── mlops/            # validation, drift, registry, triage_queue, similarity
│   ├── models/           # Sklearn training pipelines & artifact metadata
│   ├── web/              # Streamlit UI (5 tabs incl. Review Queue & MLOps)
│   └── config.py         # Env-aware v2 settings
├── scripts/
│   ├── train_all.py              # TF-IDF v2 trainer
│   ├── train_embeddings.py       # Frozen MiniLM-L12-v2 trainer
│   ├── train_transformer.py      # Fine-tuned DistilBERT trainer (bf16/fp16)
│   ├── benchmark_v2.py           # 3-way evaluation, bootstrap CIs, latency & MLOps build
│   ├── build_v2_dashboard.py     # Offline self-contained HTML dashboard builder
│   ├── generate_ci_fixtures.py   # Deterministic synthetic fixtures for CI
│   └── run_api.py                # Uvicorn launcher
├── reports/v2-benchmark/
│   ├── benchmark_results.json    # Complete measured v2 metrics & efficiency
│   ├── split_manifest.json       # Verified split SHA-256 fingerprints
│   └── dashboard.html            # Interactive offline report
├── docs/
│   ├── MODEL_CARD.md             # Limitations, rare-label errors, intended use
│   └── V2_UPGRADE.md             # Honest v1 → v2 changelog
├── tests/                        # automated tests (api, holdout, mlops, inference, etc.)
└── .github/workflows/ci.yml      # Ruff lint + fixture-backed pytest matrix
```

---

## 🛣️ Roadmap

- [x] Grouped SHA-256 grouped split & 3-way model comparison
- [x] Human feedback loop (confidence routing, SQLite queue & label corrections)
- [x] Prometheus metrics endpoint (`/metrics`)
- [x] Model versioning & rollback with MLflow Model Registry sync
- [x] PSI/JSD drift monitoring & duplicate ticket detection
- [ ] Repository-disjoint and chronological evaluation splits
- [ ] GitHub App webhook integration (auto-triage live issues)
- [ ] Redis caching & async batch workers
- [ ] Publish fine-tuned DistilBERT weights to Hugging Face Hub

---

## 📄 License

[MIT](LICENSE) © 2024–2026 Arsalan Qasim
