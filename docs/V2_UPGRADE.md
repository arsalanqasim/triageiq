# TriageIQ v1 → v2 Engineering Upgrade Log

**Date:** 2026-12-20  
**Scope:** Evaluation integrity, 3-way model benchmarking, MLOps platform, serving & CI.  
**Provenance:** Original v1 commit history is preserved intact on `main`; no dates or historical metrics were rewritten.

## What Was Wrong in v1

1. **Test-set checkpoint selection leakage (`scripts/train_transformer.py`):** The HuggingFace `Trainer` received `eval_dataset=test_ds` while `load_best_model_at_end=True`, selecting checkpoints on the same split used to report final metrics.
2. **Duplicate leakage across random splits:** Bitext `intent_dataset.csv` contained **2,598 exact normalized duplicate rows** (24,274 unique of 26,872). GitHub category and priority datasets contained **167** and **165** duplicates respectively. Random `train_test_split` placed identical texts in both train and test.
3. **Broken local transformer artifacts & metadata mismatch:** Older local checkpoints had been trained on mismatched schemas (`5` intents / `4` priorities instead of `27` / `3`) and a `500`-row category slice, recording Macro F1 of **`0.000`** (category), **`0.120`** (priority), and **`0.069`** (intent).
4. **Hard-coded CI & test drift:** Tests still asserted the old 5-intent schema, `ruff` flagged 3 unused imports, and GitHub Actions lacked deterministic fixtures for `split_rows()`.

## What Changed in v2

### 1. Shared Grouped-Holdout Holdout (`src/triage/data/splits.py`)
- Replaced random splits with deterministic SHA-256 grouped hashing (`triageiq-v2-sha256-text-70-10-20`): identical normalized text always maps to the same partition (`train` ~70%, `validation` ~10%, `test` ~20%).
- Added `tests/test_holdout.py` verifying order independence, duplicate grouping, and identical split usage across TF-IDF and transformer trainers.
- Logged exact split SHA-256 fingerprints across all three families (`all_families_match_live: true`).

### 2. Full 3-Way Model Training & Validation-Only Threshold Tuning
- **TF-IDF + LogisticRegression (`src/triage/models/train.py`):** Retrained on v2 splits; added validation-only per-label threshold tuning (`0.15–0.85` step `0.05`) for 13-label category, lifting test Macro F1 from `0.5940` → **`0.6308`** (`+0.0369`).
- **Frozen MiniLM-L12-v2 (`scripts/train_embeddings.py`):** Added dense embedding baseline using cached `paraphrase-multilingual-MiniLM-L12-v2` (mean pooling + L2 norm on RTX 4060 `bf16`), reaching `0.9913` intent Macro F1, `0.5841` priority, and `0.4873` tuned category.
- **Fine-tuned DistilBERT (`scripts/train_transformer.py`):** Retrained all 3 full targets on RTX 4060 (`bf16`, `tf32`, `adamw_torch_fused`, `warmup_steps=0.1`, `metric_for_best_model="macro_f1"`). Validation-only threshold tuning saved to `category_final/thresholds.json`.

| Target | v1 DistilBERT (broken) | v2 TF-IDF | v2 MiniLM | v2 DistilBERT | DistilBERT − TF-IDF (95% CI) |
|---|---:|---:|---:|---:|---|
| Category (tuned Macro F1) | 0.0000 | 0.6308 | 0.4873 | **0.6541** | `+0.0232 [+0.0177, +0.0288]` |
| Priority (Macro F1) | 0.1195 | 0.6153 | 0.5841 | **0.6769** | `+0.0616 [+0.0536, +0.0694]` |
| Intent (Macro F1) | 0.0687 | 0.9724 | 0.9913 | **0.9964** | `+0.0240 [+0.0198, +0.0283]` |

### 3. MLOps Platform (`src/triage/mlops/`)
- `validation.py`: Training/inference schema, duplicate, rare-class, and imbalance checks.
- `drift.py`: Pure NumPy PSI (text length, priority confidence), OOV rate, and base-2 JSD (priority label distribution) drift detection against `models/reference_profile.json`.
- `registry.py`: Atomic JSON manifest + MLflow alias sync with metric-delta promotion gate, smoke-check callback, and deterministic rollback (`models/registry.json`).
- `triage_queue.py`: Confidence-based human review routing + thread-safe SQLite feedback store with retraining export.
- `similarity.py`: Sparse TF-IDF cosine similarity index (`models/similarity_index.joblib`) for duplicate ticket flagging.

### 4. API v2.0.0, UI, Dashboard & CI
- FastAPI (`src/triage/api/app.py`): Dual-backend loading (`TRIAGEIQ_MODEL_BACKEND=tfidf|transformer|registry`), Prometheus `GET /metrics`, review routing flags on `/predict`, and authenticated routes `GET /triage/queue`, `POST /triage/feedback`, `POST /similar`, `POST /monitoring/drift`, `GET /models/registry`.
- Streamlit UI (`src/triage/web/app.py`): 3-class priority config, 27 intent icons, review status banners, and a 5th **Review Queue & MLOps** tab.
- Offline HTML dashboard (`reports/v2-benchmark/dashboard.html`) built by `scripts/build_v2_dashboard.py`.
- Deterministic CI fixture generator (`scripts/generate_ci_fixtures.py`) + updated `.github/workflows/ci.yml` verified in a clean temporary checkout (`80 passed`, `ruff` 0 errors).

### 5. Known Remaining Limitations
- Splits group exact normalized text only; repository-disjoint and chronological holdouts remain future work.
- Priority `high` remains hard (`0.437` F1) compared with `critical` (`0.905`).
- Serving DistilBERT on CPU is 47× slower than TF-IDF (`99.6 ms` vs `2.1 ms` p50) and 66× larger on disk (`768.4 MB` vs `11.6 MB`).
