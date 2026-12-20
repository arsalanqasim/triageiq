"""Local atomic model registry with optional MLflow alias synchronization."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty_manifest() -> dict[str, Any]:
    return {"models": {}}


class ModelRegistry:
    """Thread-safe JSON manifest registry supporting champion/challenger promotion and rollback."""

    def __init__(self, manifest_path: Path, tracking_uri: str | None = None) -> None:
        self.manifest_path = Path(manifest_path)
        self.tracking_uri = tracking_uri
        self._lock = threading.RLock()
        self._manifest = self._load_manifest()

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return _empty_manifest()
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict) or "models" not in data:
            return _empty_manifest()
        return data

    def _save_manifest(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self.manifest_path.parent,
            prefix=f".{self.manifest_path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self._manifest, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.manifest_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _sync_mlflow_alias(self, name: str, version: str, alias: str) -> None:
        entry = self._manifest["models"][name]["versions"][version]
        remote = entry.get("mlflow_version")
        if not self.tracking_uri or remote is None:
            entry["sync_status"] = "disabled"
        else:
            try:
                from mlflow.tracking import MlflowClient

                client = MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri)
                client.set_registered_model_alias(name=name, alias=alias, version=remote)
                if str(client.get_model_version_by_alias(name, alias).version) != remote:
                    raise RuntimeError("Alias readback failed")
                entry["sync_status"] = "verified"
            except Exception as exc:
                import logging

                entry["sync_status"] = "failed:" + type(exc).__name__
                logging.getLogger(__name__).warning("MLflow alias sync failed for %s/%s: %s",
                                                   name, alias, type(exc).__name__)
        self._save_manifest()

    def _ensure_model_bucket(self, name: str) -> dict[str, Any]:
        models = self._manifest.setdefault("models", {})
        if name not in models:
            models[name] = {
                "champion": None,
                "previous_champion": None,
                "versions": {},
                "history": [],
            }
        return models[name]

    def register_model(
        self,
        name: str,
        version: str,
        backend: str,
        metrics: dict[str, Any],
        split_sha256: str,
        artifact_path: str,
        alias: str = "challenger",
        mlflow_version: str | None = None,
    ) -> dict[str, Any]:
        """Register a model version and optionally assign it as ``champion``."""
        with self._lock:
            bucket = self._ensure_model_bucket(name)
            if mlflow_version is not None and (not mlflow_version.isdecimal() or int(mlflow_version) <= 0):
                raise ValueError("MLflow version must be a positive registry number")
            if str(version) in bucket["versions"]:
                raise ValueError("Version already registered")
            entry = {
                "mlflow_version": mlflow_version,
                "name": name,
                "version": str(version),
                "backend": backend,
                "metrics": copy.deepcopy(metrics),
                "split_sha256": split_sha256,
                "artifact_path": str(artifact_path),
                "alias": alias,
                "registered_at": _utc_now(),
            }
            bucket["versions"][str(version)] = entry

            if alias == "champion":
                current = bucket.get("champion")
                if current is not None and current != str(version):
                    bucket["previous_champion"] = current
                    if current in bucket["versions"]:
                        bucket["versions"][current]["alias"] = "previous_champion"
                bucket["champion"] = str(version)

            bucket["history"].append(
                {
                    "event": "register",
                    "timestamp": _utc_now(),
                    "version": str(version),
                    "alias": alias,
                    "previous_champion": bucket.get("previous_champion"),
                }
            )
            self._save_manifest()
            self._sync_mlflow_alias(name, str(version), alias)
            return copy.deepcopy(entry)

    def promote_challenger(
        self,
        name: str,
        version: str,
        metric_key: str,
        min_delta: float = 0.0,
        smoke_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Promote a challenger version if metric gate and optional smoke check pass."""
        with self._lock:
            bucket = self._manifest.get("models", {}).get(name)
            if bucket is None:
                return {
                    "promoted": False,
                    "reason": f"Model '{name}' is not registered.",
                    "champion": None,
                }

            current_ver = bucket.get("champion")
            current_entry = (
                copy.deepcopy(bucket["versions"].get(current_ver)) if current_ver else None
            )

            ver_str = str(version)
            challenger = bucket["versions"].get(ver_str)
            if challenger is None:
                return {
                    "promoted": False,
                    "reason": f"Version '{ver_str}' not found for model '{name}'.",
                    "champion": current_entry,
                }

            if current_entry and challenger["split_sha256"] != current_entry["split_sha256"]:
                raise ValueError("Cannot compare different split fingerprints")
            if metric_key not in challenger["metrics"]:
                return {
                    "promoted": False,
                    "reason": (
                        f"Metric '{metric_key}' missing on challenger '{name}:{ver_str}'."
                    ),
                    "champion": current_entry,
                }

            challenger_score = float(challenger["metrics"][metric_key])
            if current_entry is not None and metric_key in current_entry["metrics"]:
                champion_score = float(current_entry["metrics"][metric_key])
                delta = challenger_score - champion_score
                if delta < min_delta:
                    return {
                        "promoted": False,
                        "reason": (
                            f"Metric '{metric_key}' did not improve enough: "
                            f"challenger={challenger_score:.6f}, champion={champion_score:.6f}, "
                            f"delta={delta:.6f} < min_delta={min_delta:.6f}."
                        ),
                        "champion": current_entry,
                    }

            if smoke_check is not None:
                try:
                    smoke_ok = bool(smoke_check())
                except Exception as exc:
                    return {
                        "promoted": False,
                        "reason": f"Smoke check raised an error: {exc}",
                        "champion": current_entry,
                    }
                if not smoke_ok:
                    return {
                        "promoted": False,
                        "reason": "Smoke check failed.",
                        "champion": current_entry,
                    }

            if current_ver is not None and current_ver != ver_str:
                bucket["previous_champion"] = current_ver
                if current_ver in bucket["versions"]:
                    bucket["versions"][current_ver]["alias"] = "previous_champion"

            challenger["alias"] = "champion"
            bucket["champion"] = ver_str
            reason = f"Promoted '{ver_str}' on metric '{metric_key}' ({challenger_score:.6f})."
            bucket["history"].append(
                {
                    "event": "promote",
                    "timestamp": _utc_now(),
                    "version": ver_str,
                    "previous_champion": bucket.get("previous_champion"),
                    "metric_key": metric_key,
                    "reason": reason,
                }
            )
            self._save_manifest()
            self._sync_mlflow_alias(name, ver_str, "champion")
            return {
                "promoted": True,
                "reason": reason,
                "champion": copy.deepcopy(challenger),
            }

    def rollback(self, name: str) -> dict[str, Any]:
        """Swap champion back to previous_champion if one exists."""
        with self._lock:
            bucket = self._manifest.get("models", {}).get(name)
            if bucket is None:
                return {
                    "rolled_back": False,
                    "reason": f"Model '{name}' is not registered.",
                    "champion": None,
                }

            current_ver = bucket.get("champion")
            current_entry = (
                copy.deepcopy(bucket["versions"].get(current_ver)) if current_ver else None
            )
            prev_ver = bucket.get("previous_champion")
            if not prev_ver or prev_ver not in bucket["versions"]:
                return {
                    "rolled_back": False,
                    "reason": f"No previous champion available for model '{name}'.",
                    "champion": current_entry,
                }

            if current_ver and current_ver in bucket["versions"]:
                bucket["versions"][current_ver]["alias"] = "challenger"
            bucket["versions"][prev_ver]["alias"] = "champion"
            bucket["champion"] = prev_ver
            bucket["previous_champion"] = current_ver

            reason = f"Rolled back champion from '{current_ver}' to '{prev_ver}'."
            bucket["history"].append(
                {
                    "event": "rollback",
                    "timestamp": _utc_now(),
                    "version": prev_ver,
                    "previous_champion": current_ver,
                    "reason": reason,
                }
            )
            self._save_manifest()
            self._sync_mlflow_alias(name, prev_ver, "champion")
            return {
                "rolled_back": True,
                "reason": reason,
                "champion": copy.deepcopy(bucket["versions"][prev_ver]),
            }

    def get_active(self, name: str) -> dict[str, Any] | None:
        """Return the active champion entry for ``name``, or None."""
        with self._lock:
            bucket = self._manifest.get("models", {}).get(name)
            if bucket is None:
                return None
            champ = bucket.get("champion")
            if champ is None or champ not in bucket["versions"]:
                return None
            return copy.deepcopy(bucket["versions"][champ])

    def list_models(self) -> dict[str, Any]:
        """Return a deep copy of the full registry manifest."""
        with self._lock:
            return copy.deepcopy(self._manifest)
