"""Human-in-the-loop confidence routing and SQLite review queue."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_ROUTING_THRESHOLDS: dict[str, float] = {
    "priority": 0.65,
    "intent": 0.70,
    "category": 0.50,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def route_prediction(
    prediction: dict[str, Any],
    thresholds: dict[str, float] | None = None,
) -> tuple[bool, list[str]]:
    """Determine whether a prediction should be routed to human review."""
    active = {**DEFAULT_ROUTING_THRESHOLDS, **(thresholds or {})}
    reasons: list[str] = []

    priority_conf = float(prediction["priority"]["confidence"])
    if priority_conf < active["priority"]:
        reasons.append(f"low_priority_confidence:{priority_conf:.2f}<{active['priority']:.2f}")

    intent_conf = float(prediction["intent"]["confidence"])
    if intent_conf < active["intent"]:
        reasons.append(f"low_intent_confidence:{intent_conf:.2f}<{active['intent']:.2f}")

    categories = prediction.get("category") or []
    if categories:
        top_category_conf = float(categories[0]["confidence"])
        if top_category_conf < active["category"]:
            reasons.append(
                f"low_category_confidence:{top_category_conf:.2f}<{active['category']:.2f}"
            )

    return bool(reasons), reasons


class TriageQueueStore:
    """Thread-safe SQLite-backed store for ticket triage review and operator feedback."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    predicted_category_json TEXT NOT NULL,
                    predicted_priority TEXT NOT NULL,
                    priority_confidence REAL NOT NULL,
                    predicted_intent TEXT NOT NULL,
                    intent_confidence REAL NOT NULL,
                    needs_review INTEGER NOT NULL,
                    review_reasons_json TEXT NOT NULL,
                    status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id INTEGER NOT NULL,
                    submitted_at TEXT NOT NULL,
                    reviewer TEXT NOT NULL,
                    corrected_category_json TEXT,
                    corrected_priority TEXT,
                    corrected_intent TEXT,
                    notes TEXT NOT NULL,
                    agreed INTEGER NOT NULL,
                    FOREIGN KEY (ticket_id) REFERENCES tickets (id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets (status);
                CREATE INDEX IF NOT EXISTS idx_feedback_ticket_id ON feedback (ticket_id);
                """
            )
            conn.commit()

    def enqueue(
        self,
        title: str,
        body: str,
        prediction: dict[str, Any],
        needs_review: bool,
        review_reasons: list[str],
    ) -> int:
        """Persist a triaged ticket and return its integer ID."""
        status = "pending_review" if needs_review else "auto_triaged"
        pred_category = prediction.get("category") or []
        prio = prediction["priority"]
        intent = prediction["intent"]

        with self._lock, closing(self._connect()) as conn:
            cursor = conn.execute(
                """
                INSERT INTO tickets (
                    created_at, title, body, predicted_category_json,
                    predicted_priority, priority_confidence,
                    predicted_intent, intent_confidence,
                    needs_review, review_reasons_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _utc_now(),
                    title,
                    body,
                    json.dumps(pred_category),
                    str(prio["label"]),
                    float(prio["confidence"]),
                    str(intent["label"]),
                    float(intent["confidence"]),
                    1 if needs_review else 0,
                    json.dumps(list(review_reasons)),
                    status,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def _row_to_item(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "created_at": row["created_at"],
            "title": row["title"],
            "body": row["body"],
            "predicted_category": json.loads(row["predicted_category_json"]),
            "predicted_priority": row["predicted_priority"],
            "priority_confidence": float(row["priority_confidence"]),
            "predicted_intent": row["predicted_intent"],
            "intent_confidence": float(row["intent_confidence"]),
            "needs_review": bool(row["needs_review"]),
            "review_reasons": json.loads(row["review_reasons_json"]),
            "status": row["status"],
        }

    def list_items(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """List tickets optionally filtered by status, newest first."""
        with self._lock, closing(self._connect()) as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM tickets WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tickets ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def submit_feedback(
        self,
        ticket_id: int,
        corrected_category: list[str] | None,
        corrected_priority: str | None,
        corrected_intent: str | None,
        reviewer: str = "operator",
        notes: str = "",
    ) -> dict[str, Any]:
        """Record human feedback for a ticket and mark it as ``reviewed``."""
        with self._lock, closing(self._connect()) as conn:
            ticket = conn.execute(
                "SELECT * FROM tickets WHERE id = ?",
                (int(ticket_id),),
            ).fetchone()
            if ticket is None:
                raise KeyError(f"Ticket id={ticket_id} not found.")

            pred_category_entries = json.loads(ticket["predicted_category_json"])
            pred_category_labels = sorted(
                {str(entry["label"]) for entry in pred_category_entries if isinstance(entry, dict)}
            )
            pred_priority = str(ticket["predicted_priority"])
            pred_intent = str(ticket["predicted_intent"])

            eff_category = (
                sorted({str(c) for c in corrected_category})
                if corrected_category is not None
                else pred_category_labels
            )
            eff_priority = str(corrected_priority) if corrected_priority is not None else pred_priority
            eff_intent = str(corrected_intent) if corrected_intent is not None else pred_intent

            agreed = (
                eff_category == pred_category_labels
                and eff_priority == pred_priority
                and eff_intent == pred_intent
            )
            submitted_at = _utc_now()

            cursor = conn.execute(
                """
                INSERT INTO feedback (
                    ticket_id, submitted_at, reviewer,
                    corrected_category_json, corrected_priority, corrected_intent,
                    notes, agreed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(ticket_id),
                    submitted_at,
                    reviewer,
                    json.dumps(eff_category),
                    eff_priority,
                    eff_intent,
                    notes,
                    1 if agreed else 0,
                ),
            )
            conn.execute(
                "UPDATE tickets SET status = ? WHERE id = ?",
                ("reviewed", int(ticket_id)),
            )
            conn.commit()
            feedback_id = int(cursor.lastrowid)

        return {
            "id": feedback_id,
            "ticket_id": int(ticket_id),
            "submitted_at": submitted_at,
            "reviewer": reviewer,
            "corrected_category": eff_category,
            "corrected_priority": eff_priority,
            "corrected_intent": eff_intent,
            "notes": notes,
            "agreed": agreed,
            "status": "reviewed",
        }

    def metrics_summary(self) -> dict[str, Any]:
        """Return queue counts and human-agreement metrics."""
        with self._lock, closing(self._connect()) as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0])
            pending_review = int(
                conn.execute(
                    "SELECT COUNT(*) FROM tickets WHERE status = 'pending_review'"
                ).fetchone()[0]
            )
            reviewed = int(
                conn.execute("SELECT COUNT(*) FROM tickets WHERE status = 'reviewed'").fetchone()[0]
            )
            auto_triaged = int(
                conn.execute(
                    "SELECT COUNT(*) FROM tickets WHERE status = 'auto_triaged'"
                ).fetchone()[0]
            )
            latest_feedback_rows = conn.execute(
                """
                SELECT f.agreed
                FROM feedback f
                INNER JOIN (
                    SELECT ticket_id, MAX(id) AS max_id
                    FROM feedback
                    GROUP BY ticket_id
                ) latest ON f.id = latest.max_id
                """
            ).fetchall()

        fb_count = len(latest_feedback_rows)
        if fb_count == 0:
            agreement_rate = 0.0
            correction_rate = 0.0
        else:
            agreed_count = sum(int(row["agreed"]) for row in latest_feedback_rows)
            agreement_rate = round(agreed_count / fb_count, 4)
            correction_rate = round(1.0 - agreement_rate, 4)

        return {
            "total": total,
            "pending_review": pending_review,
            "reviewed": reviewed,
            "auto_triaged": auto_triaged,
            "agreement_rate": agreement_rate,
            "correction_rate": correction_rate,
        }

    def export_feedback_rows(self) -> list[dict[str, Any]]:
        """Export reviewed tickets joined with their latest feedback for retraining."""
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT
                    t.id AS ticket_id,
                    t.title,
                    t.body,
                    f.corrected_category_json,
                    f.corrected_priority,
                    f.corrected_intent,
                    f.reviewer,
                    f.notes,
                    f.agreed,
                    f.submitted_at
                FROM tickets t
                INNER JOIN (
                    SELECT ticket_id, MAX(id) AS max_id
                    FROM feedback
                    GROUP BY ticket_id
                ) latest ON t.id = latest.ticket_id
                INNER JOIN feedback f ON f.id = latest.max_id
                ORDER BY t.id ASC
                """
            ).fetchall()

        exported: list[dict[str, Any]] = []
        for row in rows:
            title = str(row["title"])
            body = str(row["body"])
            text = f"{title}\n{body}".strip() if body else title.strip()
            exported.append(
                {
                    "ticket_id": int(row["ticket_id"]),
                    "title": title,
                    "body": body,
                    "text": text,
                    "category": json.loads(row["corrected_category_json"]),
                    "priority": row["corrected_priority"],
                    "intent": row["corrected_intent"],
                    "reviewer": row["reviewer"],
                    "notes": row["notes"],
                    "agreed": bool(row["agreed"]),
                    "submitted_at": row["submitted_at"],
                }
            )
        return exported
