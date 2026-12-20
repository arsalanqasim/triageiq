"""TF-IDF cosine similarity index for duplicate ticket detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _combine_text(title: str, body: str) -> str:
    return f"{title or ''}\n{body or ''}".strip()


class TicketSimilarityIndex:
    """Compact TF-IDF cosine similarity index over historical support tickets."""

    def __init__(self) -> None:
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: Any = None
        self._records: list[dict[str, Any]] = []

    def fit(self, records: list[dict[str, Any]]) -> TicketSimilarityIndex:
        """Fit the TF-IDF index on a list of ticket records."""
        if not records:
            self._vectorizer = None
            self._matrix = None
            self._records = []
            return self

        texts = [_combine_text(str(r.get("title", "")), str(r.get("body", ""))) for r in records]
        vectorizer = TfidfVectorizer(
            max_features=15_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            norm="l2",
        )
        try:
            matrix = vectorizer.fit_transform(texts)
        except ValueError:
            self._vectorizer = None
            self._matrix = None
            self._records = []
            return self

        self._vectorizer = vectorizer
        self._matrix = matrix
        self._records = [
            {
                "id": record.get("id"),
                "title": str(record.get("title", "")),
                **({"labels": record["labels"]} if "labels" in record else {}),
            }
            for record in records
        ]
        return self

    def save(self, path: Path) -> None:
        """Serialize the fitted index to disk with joblib."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "vectorizer": self._vectorizer,
                "matrix": self._matrix,
                "records": self._records,
            },
            target,
        )

    @classmethod
    def load(cls, path: Path) -> TicketSimilarityIndex:
        """Load a previously saved similarity index from disk."""
        payload = joblib.load(Path(path))
        instance = cls()
        instance._vectorizer = payload["vectorizer"]
        instance._matrix = payload["matrix"]
        instance._records = payload["records"]
        return instance

    def query(
        self,
        title: str,
        body: str,
        top_k: int = 5,
        duplicate_threshold: float = 0.80,
    ) -> dict[str, Any]:
        """Find top-k most similar historical tickets and flag potential duplicates."""
        if (
            self._vectorizer is None
            or self._matrix is None
            or not self._records
            or top_k <= 0
        ):
            return {
                "is_potential_duplicate": False,
                "max_similarity": 0.0,
                "matches": [],
            }

        query_text = _combine_text(title, body)
        query_vec = self._vectorizer.transform([query_text])
        scores = np.asarray((self._matrix @ query_vec.T).toarray()).ravel()

        limit = min(int(top_k), len(scores))
        top_indices = np.argsort(scores)[::-1][:limit]
        max_sim = float(scores[top_indices[0]]) if len(top_indices) > 0 else 0.0

        matches: list[dict[str, Any]] = []
        for idx in top_indices:
            rec = self._records[int(idx)]
            match: dict[str, Any] = {
                "id": rec["id"],
                "title": rec["title"],
                "similarity": round(float(scores[int(idx)]), 4),
            }
            if "labels" in rec:
                match["labels"] = rec["labels"]
            matches.append(match)

        return {
            "is_potential_duplicate": max_sim >= duplicate_threshold,
            "max_similarity": round(max_sim, 4),
            "matches": matches,
        }
