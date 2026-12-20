# Changelog

All notable changes to **TriageIQ** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [2.0.0] — 2026-12-20

### Added
- **Leakage-free shared holdout** (`src/triage/data/splits.py`): deterministic SHA-256 grouped 70/10/20 split (`triageiq-v2-sha256-text-70-10-20`) isolating 2,598 exact normalized Bitext duplicates and 165–167 GitHub duplicates across identical splits for all model families.
- **3-way model benchmark** (`scripts/train_embeddings.py`, `scripts/benchmark_v2.py`): compared TF-IDF + LogisticRegression, frozen `paraphrase-multilingual-MiniLM-L12-v2` embeddings, and fine-tuned `DistilBERT` (`bf16` on RTX 4060) across all 3 targets with paired 95% bootstrap CIs (5,000 resamples, seed 42), per-class F1 breakdown, CPU/GPU p50/p95 latency, batch-32 throughput, disk size, and RSS memory.
- **Validation-only per-label threshold tuning** for 13-class multi-label category classification (lifting DistilBERT rare classes: `security_access` `0.425 → 0.532`, `setup_config` `0.393 → 0.468`, `maintenance_data` `0.344 → 0.405`).
- **MLOps platform** (`src/triage/mlops/`):
  - `validation.py` — schema, null/blank, duplicate, rare-class, and imbalance checks.
  - `drift.py` — pure NumPy PSI (text length, priority confidence), OOV rate, and base-2 JSD (priority distribution) monitoring against `models/reference_profile.json`.
  - `registry.py` — atomic JSON manifest + MLflow alias sync with metric-delta promotion gate, optional smoke check, and deterministic rollback (`models/registry.json`).
  - `triage_queue.py` — confidence-based review routing + thread-safe SQLite feedback store with retraining export.
  - `similarity.py` — sparse TF-IDF cosine similarity index for duplicate ticket detection.
- **FastAPI v2 endpoints**: dual-backend serving (`TRIAGEIQ_MODEL_BACKEND=tfidf|transformer`), Prometheus `GET /metrics`, review routing fields (`needs_review`, `review_reasons`, `queue_ticket_id`), and authenticated `GET /triage/queue`, `POST /triage/feedback`, `POST /similar`, `POST /monitoring/drift`, `GET /models/registry`.
- **Streamlit UI 5th tab**: **Review Queue & MLOps** tab plus review badges, split SHA-256 display, and 27-intent icons.
- **Reporting & docs**: offline self-contained dashboard (`scripts/build_v2_dashboard.py` → `reports/v2-benchmark/dashboard.html`), `docs/MODEL_CARD.md`, `docs/V2_UPGRADE.md`, `reports/v2-benchmark/benchmark_results.json`, and `reports/v2-benchmark/split_manifest.json`.
- **Deterministic CI fixtures** (`scripts/generate_ci_fixtures.py`) and updated `.github/workflows/ci.yml` so clean checkouts pass `train_all.py` + pytest without bundled 400 MB datasets.
- **New test suites**: `tests/test_holdout.py` and `tests/test_mlops.py` (80 total tests passing).

### Fixed
- Eliminated v1 test-set checkpoint selection leakage in `scripts/train_transformer.py` (checkpoints now select strictly on validation `macro_f1`).
- Retrained all 3 DistilBERT targets on full datasets and matching schemas (replacing broken v1 artifacts that recorded `0.000` / `0.120` / `0.069` macro F1).
- Updated `tests/conftest.py` from legacy 5-intent schema to the real 27 Bitext intents and 3 priority levels; removed 3 unused imports flagged by `ruff`.

---

## [1.0.0] — 2024-06-07

### Added
- **FastAPI REST API** (`src/triage/api/`) with endpoints:
  - `GET /` — root ping
  - `GET /health` — liveness/readiness probe
  - `POST /predict` — single ticket classification
  - `POST /predict/batch` — batch ticket classification (up to 500)
- **API Key authentication** via `X-API-Key` header on all POST endpoints
- **MLflow inference logging** — every API prediction call logged to the configured experiment
- **Pydantic v2 schemas** (`schemas.py`) for full request/response validation
- **Docker support** — multi-stage `Dockerfile` + `docker-compose.yml` for API + UI
- **GitHub Actions CI** (`.github/workflows/ci.yml`) — lint (ruff) + pytest matrix on Python 3.10/3.11
- **Analytics dashboard tab** in Streamlit UI — session prediction history, priority/intent distribution charts, model performance table
- **REST API guide tab** in Streamlit UI — curl and Python SDK examples
- **`tests/conftest.py`** — shared pytest fixtures (sample tickets, async API client, label sets)
- **`tests/test_api.py`** — 18 API endpoint tests covering health, auth, validation, single + batch predict
- **`tests/test_inference.py`** — expanded with parametrized tests, batch tests, edge cases
- **`.env.example`** — environment variable template for all configurable settings
- **`scripts/run_api.py`** — convenience API launcher with `--host`, `--port`, `--reload` flags
- **`LICENSE`** — MIT license
- **Environment-aware config** (`config.py`) — reads `MODEL_DIR`, `API_PORT`, `TRIAGEIQ_API_KEY`, `MLFLOW_*` from env

### Changed
- Project rebranded from "Support Ticket Triage System" → **TriageIQ**
- `pyproject.toml` — updated name, version, description, classifiers, URLs, and dev/transformer extras
- `src/triage/config.py` — added `__version__`, `APP_NAME`, env var overrides for all settings
- `src/triage/web/app.py` — TriageIQ branding, 4-tab layout, session analytics, API panel in sidebar
- `.gitignore` — added proper ML project patterns (model artifacts, datasets, MLflow DB, logs)

### Removed
- `generate_report.py` — one-off docx report script (not production code)
- `NOTES.md` — personal development notes
- `claude-mapping.json` — AI tool artifact
- `mlflow.db` (root) — binary database files are now gitignored
- `models/streamlit*.log` — log files committed in wrong location
- `models/triage_*.csv` — temporary test run artifacts

---

## [0.1.0] — 2024-05-01

### Added
- Initial project structure with `src/triage/` package layout
- TF-IDF + Logistic Regression baseline models (category, priority, intent)
- `OneVsRestClassifier` for multi-label category classification
- Streamlit web UI with glassmorphism dark theme
- Single ticket prediction + CSV batch upload/download
- MLflow experiment tracking in notebooks
- DistilBERT transformer predictor (notebook + scripts)
- Basic unit tests for preprocessing and inference validation
- `pyproject.toml` package configuration
