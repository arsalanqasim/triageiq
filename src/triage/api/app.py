"""
TriageIQ — FastAPI REST API (v2)

Endpoints:
  GET  /                  Health ping
  GET  /health            Detailed health + model status
  GET  /metrics           Prometheus text-format metrics
  POST /predict           Single ticket classification (requires X-API-Key)
  POST /predict/batch     Batch classification (requires X-API-Key)
  GET  /triage/queue      List human-review queue items + summary (requires X-API-Key)
  POST /triage/feedback   Submit human feedback for a queued ticket (requires X-API-Key)
  POST /similar           Nearest-neighbor / duplicate ticket search (requires X-API-Key)
  POST /monitoring/drift  Drift detection against training profile (requires X-API-Key)
  GET  /models/registry   Model registry manifest snapshot (requires X-API-Key)

Authentication:
  All protected endpoints require the header:
    X-API-Key: <TRIAGEIQ_API_KEY from .env>

MLflow:
  Inference logging is gated behind TRIAGEIQ_MLFLOW_LOG_INFERENCE=1.
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated, Any

import mlflow
import pandas as pd
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from triage import config
from triage.api.schemas import (
    BatchTicketRequest,
    BatchTicketResponse,
    DriftRequest,
    DriftResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictionLabel,
    QueueItem,
    QueueSummaryResponse,
    RegistryResponse,
    SimilarityRequest,
    SimilarityResponse,
    TicketPrediction,
    TicketRequest,
)
from triage.data.preprocessing import combine_title_body
from triage.inference.predictor import TriagePredictor
from triage.mlops.drift import detect_drift, load_reference_profile
from triage.mlops.registry import ModelRegistry
from triage.mlops.similarity import TicketSimilarityIndex
from triage.mlops.triage_queue import TriageQueueStore, route_prediction

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("triageiq.api")


# ── Lightweight thread-safe Prometheus metrics ────────────────────────────────
_LATENCY_BUCKETS_MS = (5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0)


def _escape_prom_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


class _MetricsCollector:
    """Thread-safe in-memory Prometheus exposition collector (zero extra deps)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._predictions: dict[tuple[str, str, str], int] = {}
            self._errors: dict[tuple[str, str], int] = {}
            self._review_routed: int = 0
            self._latency_buckets: list[int] = [0] * (len(_LATENCY_BUCKETS_MS) + 1)
            self._latency_sum: float = 0.0
            self._latency_count: int = 0

    def record_prediction(
        self,
        endpoint: str,
        priority: str,
        needs_review: bool,
        latency_ms: float,
    ) -> None:
        key = (endpoint, priority, "true" if needs_review else "false")
        with self._lock:
            self._predictions[key] = self._predictions.get(key, 0) + 1
            if needs_review:
                self._review_routed += 1
            self._latency_sum += max(0.0, float(latency_ms))
            self._latency_count += 1
            for idx, bound in enumerate(_LATENCY_BUCKETS_MS):
                if latency_ms <= bound:
                    self._latency_buckets[idx] += 1
            self._latency_buckets[-1] += 1

    def record_error(self, endpoint: str, status_code: int) -> None:
        key = (endpoint, str(status_code))
        with self._lock:
            self._errors[key] = self._errors.get(key, 0) + 1

    def render(self) -> str:
        with self._lock:
            predictions = dict(self._predictions)
            errors = dict(self._errors)
            review_routed = self._review_routed
            buckets = list(self._latency_buckets)
            latency_sum = self._latency_sum
            latency_count = self._latency_count

        lines = [
            "# HELP triageiq_predictions_total Total ticket predictions served.",
            "# TYPE triageiq_predictions_total counter",
        ]
        for (endpoint, priority, needs_review), count in sorted(predictions.items()):
            lines.append(
                "triageiq_predictions_total{"
                f'endpoint="{_escape_prom_label(endpoint)}",'
                f'priority="{_escape_prom_label(priority)}",'
                f'needs_review="{_escape_prom_label(needs_review)}"'
                f"}} {count}"
            )

        lines.extend(
            [
                "# HELP triageiq_errors_total Total API errors by endpoint and status.",
                "# TYPE triageiq_errors_total counter",
            ]
        )
        for (endpoint, status_code), count in sorted(errors.items()):
            lines.append(
                "triageiq_errors_total{"
                f'endpoint="{_escape_prom_label(endpoint)}",'
                f'status="{_escape_prom_label(status_code)}"'
                f"}} {count}"
            )

        lines.extend(
            [
                "# HELP triageiq_review_routed_total Total predictions routed to human review.",
                "# TYPE triageiq_review_routed_total counter",
                f"triageiq_review_routed_total {review_routed}",
                "# HELP triageiq_prediction_latency_ms Prediction latency in milliseconds.",
                "# TYPE triageiq_prediction_latency_ms histogram",
            ]
        )
        for bound, count in zip(_LATENCY_BUCKETS_MS, buckets[:-1]):
            lines.append(
                f'triageiq_prediction_latency_ms_bucket{{le="{bound:g}"}} {count}'
            )
        lines.append(
            f'triageiq_prediction_latency_ms_bucket{{le="+Inf"}} {buckets[-1]}'
        )
        lines.append(f"triageiq_prediction_latency_ms_sum {latency_sum:.4f}")
        lines.append(f"triageiq_prediction_latency_ms_count {latency_count}")
        return "\n".join(lines) + "\n"


# ── State ─────────────────────────────────────────────────────────────────────
_predictor: Any = None
_models_loaded: bool = False
_queue_store: TriageQueueStore | None = None
_similarity_index: TicketSimilarityIndex | None = None
_metrics = _MetricsCollector()


def _get_backend_name() -> str:
    if _predictor is not None:
        return getattr(_predictor, "backend_name", "TF-IDF + LogisticRegression (v2)")
    if config.MODEL_BACKEND == "registry":
        return "registry (not loaded)"
    if config.MODEL_BACKEND == "transformer":
        return "DistilBERT fine-tuned (v2)"
    return "TF-IDF + LogisticRegression (v2)"


def _get_review_thresholds() -> dict[str, float]:
    return {
        "priority": config.REVIEW_PRIORITY_THRESHOLD,
        "intent": config.REVIEW_INTENT_THRESHOLD,
        "category": config.REVIEW_CATEGORY_THRESHOLD,
    }


def _get_queue_store() -> TriageQueueStore:
    global _queue_store
    if _queue_store is None:
        _queue_store = TriageQueueStore(config.QUEUE_DB_PATH)
    return _queue_store


def _load_similarity_index() -> TicketSimilarityIndex:
    global _similarity_index
    if _similarity_index is not None:
        return _similarity_index
    index_path = config.SIMILARITY_INDEX_PATH
    if not index_path.exists():
        _metrics.record_error("/similar", status.HTTP_503_SERVICE_UNAVAILABLE)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Similarity index not found at {index_path}. Build it first.",
        )
    index = TicketSimilarityIndex()
    loaded = index.load(index_path)
    _similarity_index = loaded if loaded is not None else index
    return _similarity_index


def _load_predictor() -> Any:
    """Load configured predictor backend with safe fallback to TF-IDF baseline."""
    if config.MODEL_BACKEND == "registry":
        from triage.mlops.release import load_active

        return load_active(config.REGISTRY_PATH)
    if config.MODEL_BACKEND == "transformer":
        try:
            from triage.inference.predictor_transformer import TransformerPredictor

            predictor = TransformerPredictor()
            logger.info("✅ Loaded transformer backend: %s", predictor.backend_name)
            return predictor
        except (ImportError, FileNotFoundError, RuntimeError) as exc:
            logger.warning(
                "Transformer backend unavailable (%s); falling back to TF-IDF baseline.",
                exc,
            )
    predictor = TriagePredictor()
    logger.info("✅ Loaded TF-IDF backend: %s", predictor.backend_name)
    return predictor


# ── Lifespan (startup / shutdown) ────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models, initialize review queue, and configure MLflow at startup."""
    global _predictor, _models_loaded, _queue_store

    logger.info("🚀 TriageIQ API v%s starting up — loading models…", config.__version__)
    try:
        _predictor = _load_predictor()
        _models_loaded = True
    except FileNotFoundError as exc:
        logger.error("❌ Model artifacts not found: %s", exc)
        logger.error("   Run: python scripts/train_all.py  to train the models first.")
        _models_loaded = False

    try:
        _queue_store = TriageQueueStore(config.QUEUE_DB_PATH)
        logger.info("🗂️  Review queue initialized: %s", config.QUEUE_DB_PATH)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Review queue initialization failed: %s", exc)

    if config.MLFLOW_LOG_INFERENCE:
        try:
            mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
            logger.info(
                "📊 MLflow tracking: %s | experiment: %s",
                config.MLFLOW_TRACKING_URI,
                config.MLFLOW_EXPERIMENT_NAME,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("MLflow setup failed (inference logging disabled): %s", exc)
    else:
        logger.info("📊 MLflow inference logging disabled (TRIAGEIQ_MLFLOW_LOG_INFERENCE=0).")

    yield

    logger.info("🛑 TriageIQ API shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title=f"{config.APP_NAME} — AI Ticket Classifier",
    description=(
        "**TriageIQ** automatically classifies support tickets by **Category**, **Priority**, "
        "and **Intent**, with human-review routing, similarity search, drift monitoring, "
        "and Prometheus metrics.\n\n"
        "## Authentication\n"
        "Protected endpoints require an `X-API-Key` header matching `TRIAGEIQ_API_KEY`.\n"
    ),
    version=config.__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    contact={"name": "TriageIQ", "url": "https://github.com/arsalanqasim/triageiq"},
    license_info={"name": "MIT", "url": "https://opensource.org/licenses/MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Security dependency ───────────────────────────────────────────────────────

async def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> str:
    """Dependency that validates the X-API-Key header."""
    if x_api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header. Set it to your TRIAGEIQ_API_KEY value.",
        )
    if x_api_key != config.TRIAGEIQ_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key.",
        )
    return x_api_key


# ── Helper ────────────────────────────────────────────────────────────────────

def _raw_to_schema(
    raw: dict[str, Any],
    latency_ms: float,
    *,
    needs_review: bool = False,
    review_reasons: list[str] | None = None,
    queue_ticket_id: int | None = None,
) -> TicketPrediction:
    """Convert raw predictor output dict → TicketPrediction schema."""
    return TicketPrediction(
        category=[PredictionLabel(**c) for c in raw["category"]],
        priority=PredictionLabel(**raw["priority"]),
        intent=PredictionLabel(**raw["intent"]),
        model_backend=_get_backend_name(),
        latency_ms=round(latency_ms, 2),
        needs_review=needs_review,
        review_reasons=list(review_reasons or []),
        queue_ticket_id=queue_ticket_id,
    )


def _log_to_mlflow(
    request_data: dict[str, Any],
    prediction: TicketPrediction,
    latency_ms: float,
) -> None:
    """Log a single inference call to MLflow (best-effort, opt-in via env)."""
    if not config.MLFLOW_LOG_INFERENCE:
        return
    try:
        with mlflow.start_run(run_name="api_inference", nested=True):
            mlflow.log_param("title_length", len(request_data.get("title", "")))
            mlflow.log_param("body_length", len(request_data.get("body", "")))
            mlflow.log_param("backend", prediction.model_backend)
            mlflow.log_metric("latency_ms", latency_ms)
            mlflow.log_metric("priority_confidence", prediction.priority.confidence)
            mlflow.log_metric("intent_confidence", prediction.intent.confidence)
            mlflow.log_metric(
                "top_category_confidence",
                prediction.category[0].confidence if prediction.category else 0.0,
            )
            mlflow.log_param("predicted_priority", prediction.priority.label)
            mlflow.log_param("predicted_intent", prediction.intent.label)
            mlflow.log_param("needs_review", str(prediction.needs_review))
    except Exception as exc:  # noqa: BLE001
        logger.debug("MLflow logging skipped: %s", exc)


# ── Health & Metrics Routes ───────────────────────────────────────────────────

@app.get("/", summary="Root / ping", tags=["Health"])
async def root() -> dict[str, str]:
    """Quick ping endpoint — returns app name and version."""
    return {
        "app": config.APP_NAME,
        "version": config.__version__,
        "status": "ok" if _models_loaded else "degraded",
        "docs": "/docs",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health & readiness probe",
    tags=["Health"],
)
async def health() -> HealthResponse:
    """Returns the health and readiness status of the API."""
    return HealthResponse(
        status="ok" if _models_loaded else "degraded",
        models_loaded=_models_loaded,
        backend=_get_backend_name(),
        version=config.__version__,
        app_name=config.APP_NAME,
    )


@app.get(
    "/metrics",
    summary="Prometheus metrics",
    tags=["Monitoring"],
    response_class=PlainTextResponse,
)
async def metrics() -> PlainTextResponse:
    """Expose Prometheus text-format metrics for scraping."""
    return PlainTextResponse(
        content=_metrics.render(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


# ── Inference Routes ──────────────────────────────────────────────────────────

@app.post(
    "/predict",
    response_model=TicketPrediction,
    summary="Classify a single support ticket",
    tags=["Inference"],
    status_code=status.HTTP_200_OK,
)
async def predict(
    ticket: TicketRequest,
    _key: str = Depends(require_api_key),
) -> TicketPrediction:
    """Classify a single support ticket with confidence-based review routing."""
    if not _models_loaded or _predictor is None:
        _metrics.record_error("/predict", status.HTTP_503_SERVICE_UNAVAILABLE)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded. Run `python scripts/train_all.py` first.",
        )

    t0 = time.perf_counter()
    raw = _predictor.predict_ticket(ticket.title, ticket.body)
    latency_ms = (time.perf_counter() - t0) * 1000

    needs_review, review_reasons = route_prediction(raw, _get_review_thresholds())
    queue_ticket_id: int | None = None
    try:
        store = _get_queue_store()
        queue_ticket_id = store.enqueue(
            title=ticket.title,
            body=ticket.body,
            prediction=raw,
            needs_review=needs_review,
            review_reasons=review_reasons,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to enqueue ticket for review tracking: %s", exc)

    result = _raw_to_schema(
        raw,
        latency_ms,
        needs_review=needs_review,
        review_reasons=review_reasons,
        queue_ticket_id=queue_ticket_id,
    )
    _metrics.record_prediction(
        endpoint="/predict",
        priority=result.priority.label,
        needs_review=needs_review,
        latency_ms=latency_ms,
    )
    logger.info(
        "predict | priority=%s(%.2f) intent=%s(%.2f) needs_review=%s latency=%.1fms",
        result.priority.label,
        result.priority.confidence,
        result.intent.label,
        result.intent.confidence,
        needs_review,
        latency_ms,
    )

    _log_to_mlflow({"title": ticket.title, "body": ticket.body}, result, latency_ms)
    return result


@app.post(
    "/predict/batch",
    response_model=BatchTicketResponse,
    summary="Classify a batch of support tickets",
    tags=["Inference"],
    status_code=status.HTTP_200_OK,
)
async def predict_batch(
    payload: BatchTicketRequest,
    _key: str = Depends(require_api_key),
) -> BatchTicketResponse:
    """Classify up to **500** support tickets in a single request."""
    if not _models_loaded or _predictor is None:
        _metrics.record_error("/predict/batch", status.HTTP_503_SERVICE_UNAVAILABLE)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded. Run `python scripts/train_all.py` first.",
        )

    df = pd.DataFrame([t.model_dump() for t in payload.tickets])
    thresholds = _get_review_thresholds()

    t0 = time.perf_counter()
    raw_preds = _predictor.predict_batch(df)
    latency_ms = (time.perf_counter() - t0) * 1000
    per_ticket_ms = latency_ms / len(payload.tickets)

    predictions: list[TicketPrediction] = []
    for raw in raw_preds:
        needs_review, review_reasons = route_prediction(raw, thresholds)
        pred = _raw_to_schema(
            raw,
            per_ticket_ms,
            needs_review=needs_review,
            review_reasons=review_reasons,
        )
        predictions.append(pred)
        _metrics.record_prediction(
            endpoint="/predict/batch",
            priority=pred.priority.label,
            needs_review=needs_review,
            latency_ms=per_ticket_ms,
        )

    backend = _get_backend_name()
    logger.info(
        "predict_batch | tickets=%d total_latency=%.1fms",
        len(payload.tickets),
        latency_ms,
    )

    if config.MLFLOW_LOG_INFERENCE:
        try:
            with mlflow.start_run(run_name="api_batch_inference", nested=True):
                mlflow.log_metric("batch_size", len(payload.tickets))
                mlflow.log_metric("total_latency_ms", latency_ms)
                mlflow.log_metric("avg_latency_ms_per_ticket", per_ticket_ms)
                mlflow.log_param("backend", backend)
        except Exception as exc:  # noqa: BLE001
            logger.debug("MLflow batch logging skipped: %s", exc)

    return BatchTicketResponse(
        predictions=predictions,
        total=len(predictions),
        processed_at=datetime.now(timezone.utc),
        model_backend=backend,
    )


# ── MLOps Routes ──────────────────────────────────────────────────────────────

@app.get(
    "/triage/queue",
    response_model=QueueSummaryResponse,
    summary="List review queue items and metrics summary",
    tags=["MLOps"],
)
async def list_triage_queue(
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=500),
    _key: str = Depends(require_api_key),
) -> QueueSummaryResponse:
    """Return tickets stored in the human-review queue alongside summary stats."""
    store = _get_queue_store()
    raw_items = store.list_items(status=status_filter, limit=limit)
    items = [QueueItem(**item) for item in raw_items]
    summary = store.metrics_summary()
    return QueueSummaryResponse(items=items, summary=summary)


@app.post(
    "/triage/feedback",
    response_model=FeedbackResponse,
    summary="Submit human review feedback for a queued ticket",
    tags=["MLOps"],
)
async def submit_triage_feedback(
    payload: FeedbackRequest,
    _key: str = Depends(require_api_key),
) -> FeedbackResponse:
    """Record corrected labels from a human reviewer for a queued ticket."""
    store = _get_queue_store()
    try:
        updated = store.submit_feedback(
            ticket_id=payload.ticket_id,
            corrected_category=payload.corrected_category,
            corrected_priority=payload.corrected_priority,
            corrected_intent=payload.corrected_intent,
            reviewer=payload.reviewer,
            notes=payload.notes,
        )
    except (KeyError, LookupError, ValueError) as exc:
        _metrics.record_error("/triage/feedback", status.HTTP_404_NOT_FOUND)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Queue ticket {payload.ticket_id} not found: {exc}",
        ) from exc

    if updated is None:
        _metrics.record_error("/triage/feedback", status.HTTP_404_NOT_FOUND)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Queue ticket {payload.ticket_id} not found.",
        )
    return FeedbackResponse(
        ticket_id=payload.ticket_id,
        status=str(updated.get("status", "reviewed")),
        item=updated,
    )


@app.post(
    "/similar",
    response_model=SimilarityResponse,
    summary="Find similar or duplicate historical tickets",
    tags=["MLOps"],
)
async def find_similar_tickets(
    payload: SimilarityRequest,
    _key: str = Depends(require_api_key),
) -> SimilarityResponse:
    """Query the ticket similarity index for near-duplicate tickets."""
    index = _load_similarity_index()
    result = index.query(
        title=payload.title,
        body=payload.body,
        top_k=payload.top_k,
        duplicate_threshold=payload.duplicate_threshold,
    )
    return SimilarityResponse(**result)


@app.post(
    "/monitoring/drift",
    response_model=DriftResponse,
    summary="Detect input and prediction drift against training reference",
    tags=["MLOps"],
)
async def check_drift(
    payload: DriftRequest,
    _key: str = Depends(require_api_key),
) -> DriftResponse:
    """Evaluate a batch of incoming tickets for drift relative to the reference profile."""
    if not _models_loaded or _predictor is None:
        _metrics.record_error("/monitoring/drift", status.HTTP_503_SERVICE_UNAVAILABLE)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded. Run `python scripts/train_all.py` first.",
        )

    profile_path = config.REFERENCE_PROFILE_PATH
    if not profile_path.exists():
        _metrics.record_error("/monitoring/drift", status.HTTP_503_SERVICE_UNAVAILABLE)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Reference profile not found at {profile_path}. Build it first.",
        )

    reference = load_reference_profile(profile_path)
    df = pd.DataFrame([t.model_dump() for t in payload.tickets])
    texts = [combine_title_body(t.title, t.body) for t in payload.tickets]
    raw_preds = _predictor.predict_batch(df)
    report = detect_drift(reference, texts, raw_preds)
    return DriftResponse(**report)


@app.get(
    "/models/registry",
    response_model=RegistryResponse,
    summary="Inspect registered model versions and active deployments",
    tags=["MLOps"],
)
async def get_model_registry(
    _key: str = Depends(require_api_key),
) -> RegistryResponse:
    """Return the model registry manifest snapshot (empty if not initialized yet)."""
    registry_path = config.REGISTRY_PATH
    if not registry_path.exists():
        return RegistryResponse(
            models={},
            active_backend=_get_backend_name(),
            registry_path=str(registry_path),
        )

    registry = ModelRegistry(registry_path, tracking_uri=config.MLFLOW_TRACKING_URI)
    listed = registry.list_models()
    if isinstance(listed, dict) and isinstance(listed.get("models"), dict):
        models_dict: dict[str, Any] = dict(listed["models"])
    elif isinstance(listed, list):
        models_dict = {
            str(entry.get("name", idx)): entry for idx, entry in enumerate(listed)
        }
    else:
        models_dict = dict(listed)
    return RegistryResponse(
        models=models_dict,
        active_backend=_get_backend_name(),
        registry_path=str(registry_path),
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    """Start the TriageIQ API server with uvicorn."""
    uvicorn.run(
        "triage.api.app:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=False,
        log_level=config.LOG_LEVEL.lower(),
    )


if __name__ == "__main__":
    main()
