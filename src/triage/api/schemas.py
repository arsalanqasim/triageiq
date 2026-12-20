"""
Pydantic request/response schemas for the TriageIQ REST API.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ── Request schemas ───────────────────────────────────────────────────────────

class TicketRequest(BaseModel):
    """A single support ticket to classify."""

    title: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Short summary / subject line of the ticket.",
        examples=["Login page returns 500 after deploy"],
    )
    body: str = Field(
        default="",
        max_length=10_000,
        description="Full description of the ticket.",
        examples=["Users are unable to log in. The login form returns a 500 Internal Server Error."],
    )

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("title must not be blank or whitespace-only")
        return v


class BatchTicketRequest(BaseModel):
    """A batch of support tickets to classify in a single call."""

    tickets: list[TicketRequest] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="List of tickets to classify. Maximum 500 per request.",
    )


# ── Prediction schemas ────────────────────────────────────────────────────────

class PredictionLabel(BaseModel):
    """A predicted label with its confidence score."""

    label: str = Field(..., description="Predicted class label.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0–1).")


class TicketPrediction(BaseModel):
    """Full prediction output for a single ticket."""

    category: list[PredictionLabel] = Field(
        ...,
        description="Up to 3 predicted categories with confidence scores.",
    )
    priority: PredictionLabel = Field(
        ...,
        description="Predicted priority level: critical | high | medium | low.",
    )
    intent: PredictionLabel = Field(
        ...,
        description="Predicted intent type (e.g. technical_issue, billing_inquiry).",
    )
    model_backend: str = Field(
        ...,
        description="Which ML backend produced this prediction.",
    )
    latency_ms: float = Field(
        ...,
        description="Time taken to produce the prediction in milliseconds.",
    )
    needs_review: bool = Field(
        default=False,
        description="Whether this prediction was routed to human review.",
    )
    review_reasons: list[str] = Field(
        default_factory=list,
        description="Reasons this ticket was flagged for human review.",
    )
    queue_ticket_id: int | None = Field(
        default=None,
        description="SQLite triage queue ticket ID if enqueued.",
    )


# ── Batch response ────────────────────────────────────────────────────────────

class BatchTicketResponse(BaseModel):
    """Response for a batch prediction request."""

    predictions: list[TicketPrediction]
    total: int = Field(..., description="Number of tickets processed.")
    processed_at: datetime = Field(..., description="UTC timestamp of processing.")
    model_backend: str


# ── Health check ──────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """API health / readiness probe."""

    status: str = Field(..., description="ok | degraded | down")
    models_loaded: bool
    backend: str
    version: str
    app_name: str


# ── Error ─────────────────────────────────────────────────────────────────────

class ErrorDetail(BaseModel):
    """Standard error response body."""

    detail: str
    code: str | None = None


# ── MLOps: Review Queue & Feedback ────────────────────────────────────────────

class QueueItem(BaseModel):
    """A ticket entry stored in the human-review triage queue."""

    model_config = ConfigDict(extra="allow")

    id: int
    title: str
    body: str = ""
    status: str = "pending"
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    prediction: dict[str, Any] = Field(default_factory=dict)


class QueueSummaryResponse(BaseModel):
    """Queue items plus aggregate triage queue metrics."""

    items: list[QueueItem] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    """Human reviewer correction payload for a queued ticket."""

    ticket_id: int = Field(..., ge=1)
    corrected_category: list[str] | None = None
    corrected_priority: str | None = None
    corrected_intent: str | None = None
    reviewer: str = Field(default="operator", min_length=1, max_length=128)
    notes: str = Field(default="", max_length=2000)


class FeedbackResponse(BaseModel):
    """Updated queue item returned after feedback submission."""

    model_config = ConfigDict(extra="allow")

    ticket_id: int
    status: str = "reviewed"
    item: dict[str, Any] = Field(default_factory=dict)


# ── MLOps: Duplicate / Similarity Search ──────────────────────────────────────

class SimilarityRequest(BaseModel):
    """Ticket query for nearest-neighbor / duplicate detection."""

    title: str = Field(..., min_length=1, max_length=1000)
    body: str = Field(default="", max_length=10_000)
    top_k: int = Field(default=5, ge=1, le=20)
    duplicate_threshold: float = Field(default=0.80, ge=0.0, le=1.0)

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("title must not be blank or whitespace-only")
        return v


class SimilarityResponse(BaseModel):
    """Similarity search and duplicate-detection result."""

    is_potential_duplicate: bool
    max_similarity: float
    matches: list[dict[str, Any]] = Field(default_factory=list)


# ── MLOps: Drift Monitoring ───────────────────────────────────────────────────

class DriftRequest(BaseModel):
    """Batch of tickets to evaluate against the training reference profile."""

    tickets: list[TicketRequest] = Field(..., min_length=1, max_length=500)


class DriftResponse(BaseModel):
    """Drift detection report against the reference distribution."""

    status: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    alerts: list[str] = Field(default_factory=list)
    sample_size: int


# ── MLOps: Model Registry ─────────────────────────────────────────────────────

class RegistryResponse(BaseModel):
    """Model registry manifest snapshot."""

    models: dict[str, Any] = Field(default_factory=dict)
    active_backend: str = ""
    registry_path: str = ""
