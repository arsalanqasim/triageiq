# TriageIQ v2 — Model Card

**Version:** 2.0.0  
**Last updated:** 2026-12-20  
**Owner:** Arsalan Qasim

## 1. Intended Use & Out-of-Scope Uses

**Intended use:** Automatic triage of English software-engineering and customer-support tickets across three tasks:
1. **Category** (multi-label, 13 GitHub issue categories).
2. **Priority** (single-label, 3 severity levels: `critical`, `high`, `low`).
3. **Intent** (single-label, 27 Bitext customer-support intents).

Designed as a human-in-the-loop assistant: predictions below confidence thresholds (`priority < 0.65`, `intent < 0.70`, or `top category < 0.50`) are flagged `needs_review=True` and routed to a SQLite review queue for operator verification.

**Out-of-scope uses:**
- Fully autonomous SLA escalation, security incident suppression, or billing/refund execution without human oversight.
- Non-English or code-switched tickets (DistilBERT base is English-only; MiniLM is multilingual but was trained only on English data here).
- Cross-domain transfer without re-evaluation on target-domain tickets.

## 2. Datasets & Split Protocol

| Target | Dataset | Total Rows | Train / Val / Test | Normalized Exact Duplicates | Split SHA-256 |
|---|---|---:|---:|---:|---|
| Category | GitHub Issues (`sharjeelyunus/github-issues-dataset`, 13 labels) | 106,909 | 74,788 / 10,743 / 21,378 | 167 | `627a591567bf3af08ac7273f88f625d45fa3beedf9fefcd55b0b42290cb9802f` |
| Priority | GitHub Issues severity (`priority_dataset.csv`, 3 labels) | 106,909 | 74,880 / 10,729 / 21,300 | 165 | `68c16726c5e77e5d723b1b53fe7b35d423c93304ceec7bb9d7466df85a00a7d7` |
| Intent | Bitext Customer Support (27 intents) | 26,872 | 18,831 / 2,687 / 5,354 | 2,598 | `f03e5cff65b9d97d982778beecd57d25eb46ab55e7e6f8f223080fc3b041cbbf` |

- **Protocol:** `triageiq-v2-sha256-text-70-10-20` (`src/triage/data/splits.py`).
- Identical normalized texts (`" ".join(text.casefold().split())`) always hash into the same split partition, eliminating exact-duplicate leakage across train/validation/test.
- **Limitation:** The split does *not* group by near-duplicates, repository ID, or creation timestamp. Time-ordered or repo-held-out evaluation would likely produce lower scores.
- All three model families verify identical SHA-256 fingerprints (`all_families_match_live: true` in `reports/v2-benchmark/split_manifest.json`).

## 3. Model Comparison (Locked Test Splits)

Trained on `NVIDIA GeForce RTX 4060 Laptop GPU` (8 GB VRAM, PyTorch `2.6.0+cu124`, `bf16`), Transformers `5.5.4`, scikit-learn `1.8.0`. Checkpoint selection (`load_best_model_at_end=True`, `metric_for_best_model="macro_f1"`) and per-label category threshold tuning (`np.arange(0.15, 0.86, 0.05)`) used `validation` only.

### Category (13-class multi-label)
| Family | Default Micro F1 | Default Macro F1 | Tuned Micro F1 | Tuned Macro F1 |
|---|---:|---:|---:|---:|
| TF-IDF + OvR LogReg | 0.6726 | 0.5940 | 0.7046 | 0.6308 |
| Frozen MiniLM-L12-v2 + OvR LogReg | 0.5033 | 0.4289 | 0.5877 | 0.4873 |
| **DistilBERT v2 (`bf16`)** | **0.7252** | **0.6279** | **0.7349** | **0.6541** |

Paired 95% bootstrap CI (5,000 resamples, seed 42, `tuned_macro_f1`):
- DistilBERT − TF-IDF: **+0.0232** `[+0.0177, +0.0288]` (significant)
- MiniLM − TF-IDF: **−0.1435** `[−0.1492, −0.1376]` (significant)
- DistilBERT − MiniLM: **+0.1667** `[+0.1607, +0.1728]` (significant)

### Priority (3-class single-label)
| Family | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| TF-IDF + LogReg | 0.6888 | 0.6153 | 0.7052 |
| Frozen MiniLM-L12-v2 + LogReg | 0.6584 | 0.5841 | 0.6763 |
| **DistilBERT v2 (`bf16`)** | **0.7777** | **0.6769** | **0.7752** |

Paired 95% bootstrap CI (`macro_f1`):
- DistilBERT − TF-IDF: **+0.0616** `[+0.0536, +0.0694]` (significant)
- MiniLM − TF-IDF: **−0.0312** `[−0.0391, −0.0233]` (significant)

### Intent (27-class single-label)
| Family | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| TF-IDF + LogReg | 0.9729 | 0.9724 | 0.9729 |
| Frozen MiniLM-L12-v2 + LogReg | 0.9912 | 0.9913 | 0.9912 |
| **DistilBERT v2 (`bf16`)** | **0.9963** | **0.9964** | **0.9963** |

Paired 95% bootstrap CI (`macro_f1`):
- DistilBERT − TF-IDF: **+0.0240** `[+0.0198, +0.0283]` (significant)
- MiniLM − TF-IDF: **+0.0188** `[+0.0148, +0.0233]` (significant)

## 4. Rare-Label & Error Analysis

- **Priority class imbalance:** `high` (11,998 train rows, 16.0%) lags sharply behind `critical` (43,827 rows, 58.5%) and `low` (19,055 rows, 25.4%): DistilBERT achieves **0.905 F1** on `critical`, **0.688** on `low`, and **0.437** on `high`. Ambiguous middle-severity tickets should be routed to human review.
- **Rare categories:** Validation-only threshold tuning raised DistilBERT rare-label F1 substantially:
  - `security_access` (1,150 train rows): `0.425` → **`0.532`** (threshold `0.25`)
  - `setup_config` (1,923 train rows): `0.393` → **`0.468`** (threshold `0.20`)
  - `maintenance_data` (3,607 train rows): `0.344` → **`0.405`** (threshold `0.30`)
  - Notably, TF-IDF slightly edges DistilBERT on `maintenance_data` (`0.442` vs `0.405`) and `setup_config` (`0.474` vs `0.468`), showing lexical keyword signals remain strong for niche infrastructure tickets.
- **Bitext intent caveat:** 27-class intent scores are very high across all families (`0.972–0.996`) because Bitext utterances are cleaner and more template-regular than noisy production emails.

## 5. Efficiency & Serving Trade-Offs (End-to-End, All 3 Targets)

| Family | Device | Single p50 / p95 | Batch-32 Throughput | Disk Size |
|---|---|---:|---:|---:|
| TF-IDF + LogReg | CPU | **2.13 / 2.70 ms** | **4,289.4 tickets/s** | **11.61 MB** |
| MiniLM-L12-v2 | CPU | 30.16 / 61.44 ms | 31.9 tickets/s | 0.14 MB* |
| MiniLM-L12-v2 | CUDA (`bf16`) | 6.79 / 8.14 ms | 1,023.7 tickets/s | 0.14 MB* |
| DistilBERT v2 | CPU | 99.65 / 188.08 ms | 5.9 tickets/s | 768.44 MB |
| DistilBERT v2 | CUDA (`bf16`) | 9.71 / 14.59 ms | 264.5 tickets/s | 768.44 MB |

*\*Head classifiers only; requires shared cached encoder (~471 MB).*

**Deployment recommendation:** Use `TRIAGEIQ_MODEL_BACKEND=transformer` when GPU is available and accuracy on priority/category is paramount. Use `TRIAGEIQ_MODEL_BACKEND=tfidf` on CPU-constrained containers where sub-3 ms latency and 11.6 MB footprint outweigh +0.02–0.06 Macro F1.

## 6. Monitoring & Safety Mitigations

- **Data validation:** `triage.mlops.validation` flags missing schemas, blank texts, exact duplicates, rare classes, and imbalance ratios before training.
- **Drift monitoring:** `triage.mlops.drift` tracks text-length PSI, OOV token rate, priority-confidence PSI, and priority-label JSD against `models/reference_profile.json` (`POST /monitoring/drift`).
- **Model registry & rollback:** `triage.mlops.registry` enforces metric-delta promotion gates and optional smoke checks with deterministic rollback (`models/serving-registry.json`, `GET /models/registry`).
- **Human-in-the-loop feedback:** Low-confidence tickets enter a SQLite review queue (`GET /triage/queue`, `POST /triage/feedback`) for operator correction and retraining export.

## 7. Reproduction Commands

First follow the full-data prerequisites in [RELEASES.md](RELEASES.md). The checked-in scores and old champion labels are archival. Selection in new runs uses validation only.

```powershell
# 1. Train all 3 families on identical locked splits
python scripts/train_all.py
python scripts/train_embeddings.py --target all
python scripts/train_transformer.py --target intent
python scripts/train_transformer.py --target priority
python scripts/train_transformer.py --target category

# 2. Run 3-way evaluation, bootstrap CIs, efficiency benchmarks & MLOps artifacts
python scripts/benchmark_v2.py

# 3. Rebuild offline interactive HTML dashboard
python scripts/build_v2_dashboard.py
```
