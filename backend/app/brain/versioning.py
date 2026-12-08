from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.database.db import DatabaseManager
from .config import BrainWorkspace
from .models import ModelVersionRecord, ModelVersionStatus

_ALLOWED_TRANSITIONS: dict[ModelVersionStatus, set[ModelVersionStatus]] = {
    "Base": {"Approved", "Archived"},
    "Experimental": {"Training", "Evaluated", "Approved", "Archived"},
    "Training": {"Trained", "Experimental", "Archived"},
    "Trained": {"Evaluated", "Experimental", "Archived"},
    "Evaluated": {"Approved", "Experimental", "Archived"},
    "Approved": {"Evaluated", "Archived"},
    "Archived": {"Experimental", "Evaluated"},
}

_IMMUTABLE_CORE_STATUSES: set[ModelVersionStatus] = {"Base", "Experimental", "Approved"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", (name or "model").strip()).strip("_").lower()
    return (slug or "model")[:48]


class ModelVersionManager:
    """Manages immutable/controlled STAINCY Brain model versions in SQLite + `models/versions.json`."""

    def __init__(self, db: DatabaseManager, workspace: BrainWorkspace) -> None:
        self.db = db
        self.workspace = workspace

    def seed_defaults(self) -> List[ModelVersionRecord]:
        self.workspace.ensure_structure()
        existing = self.list_versions()
        if existing:
            self._sync_manifest()
            return existing

        now = _utc_now()
        defaults = [
            {
                "version_id": "ver_qwen3_4b_base",
                "model_name": "qwen3:4b",
                "base_model": "Qwen/Qwen3-4B",
                "runtime": "ollama",
                "quantization": "Q4_K_M",
                "status": "Base",
                "config": {"num_ctx": 4096, "temperature": 0.7, "supports_tools": True},
                "notes": "Primary recommended Apache 2.0 open-weight Brain foundation model for 16 GB RAM laptops.",
            },
            {
                "version_id": "ver_llama3_2_3b_base",
                "model_name": "llama3.2:3b",
                "base_model": "meta-llama/Llama-3.2-3B-Instruct",
                "runtime": "ollama",
                "quantization": "Q4_K_M",
                "status": "Approved",
                "config": {"num_ctx": 4096, "temperature": 0.7, "supports_tools": True},
                "notes": "Pre-installed local Ollama baseline model verified on host hardware.",
            },
        ]
        for d in defaults:
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO brain_model_versions (
                        version_id, model_name, base_model, runtime, quantization, status,
                        config_json, dataset_versions_json, training_config_json, evaluation_summary_json,
                        artifact_location, experiment_id, trained_at, notes, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, '[]', '{}', '{}', ?, NULL, NULL, ?, ?, ?)
                    """,
                    (
                        d["version_id"],
                        d["model_name"],
                        d["base_model"],
                        d["runtime"],
                        d["quantization"],
                        d["status"],
                        json.dumps(d["config"]),
                        f"ollama://{d['model_name']}",
                        d["notes"],
                        now,
                        now,
                    ),
                )
        self._sync_manifest()
        return self.list_versions()

    def list_versions(self) -> List[ModelVersionRecord]:
        rows = self.db.fetchall("SELECT * FROM brain_model_versions ORDER BY created_at DESC")
        return [self._row_to_model(r) for r in rows]

    def get_version(self, version_id: str) -> ModelVersionRecord:
        row = self.db.fetchone("SELECT * FROM brain_model_versions WHERE version_id = ?", (version_id,))
        if not row:
            raise FileNotFoundError(f"Model version '{version_id}' not found")
        return self._row_to_model(row)

    def create_version(
        self,
        *,
        model_name: str,
        base_model: str,
        runtime: str = "ollama",
        quantization: str = "Q4_K_M",
        status: ModelVersionStatus = "Experimental",
        config: Optional[Dict[str, Any]] = None,
        dataset_versions: Optional[List[str]] = None,
        training_config: Optional[Dict[str, Any]] = None,
        artifact_location: str = "",
        experiment_id: Optional[str] = None,
        notes: str = "",
        version_id: Optional[str] = None,
    ) -> ModelVersionRecord:
        if status == "Trained" and not experiment_id:
            raise ValueError("Cannot register status='Trained' without linking a real training experiment_id.")
        vid = version_id or f"ver_{_sanitize_slug(model_name)}_{uuid.uuid4().hex[:6]}"
        if self.db.fetchone("SELECT 1 FROM brain_model_versions WHERE version_id = ?", (vid,)):
            raise ValueError(
                f"Model version '{vid}' already exists and is immutable; create a new version ID instead of overwriting."
            )

        now = _utc_now()
        artifact = artifact_location or (f"ollama://{model_name}" if runtime == "ollama" else "")
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO brain_model_versions (
                    version_id, model_name, base_model, runtime, quantization, status,
                    config_json, dataset_versions_json, training_config_json, evaluation_summary_json,
                    artifact_location, experiment_id, trained_at, notes, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '{}', ?, ?, NULL, ?, ?, ?)
                """,
                (
                    vid,
                    model_name.strip(),
                    base_model.strip(),
                    runtime.strip(),
                    quantization.strip(),
                    status,
                    json.dumps(config or {}),
                    json.dumps(dataset_versions or []),
                    json.dumps(training_config or {}),
                    artifact,
                    experiment_id,
                    notes.strip(),
                    now,
                    now,
                ),
            )
        self._sync_manifest()
        return self.get_version(vid)

    def update_metadata(
        self,
        version_id: str,
        *,
        model_name: Optional[str] = None,
        base_model: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> ModelVersionRecord:
        """Update non-frozen notes, while protecting Base/Approved/Experimental core fields from silent mutation."""
        existing = self.get_version(version_id)
        if existing.status in _IMMUTABLE_CORE_STATUSES and (
            (model_name is not None and model_name != existing.model_name)
            or (base_model is not None and base_model != existing.base_model)
        ):
            raise ValueError(
                f"Version '{version_id}' ({existing.status}) is immutable for model/base weights; register a new version instead."
            )
        now = _utc_now()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE brain_model_versions
                SET model_name = ?, base_model = ?, notes = ?, updated_at = ?
                WHERE version_id = ?
                """,
                (
                    model_name if model_name is not None else existing.model_name,
                    base_model if base_model is not None else existing.base_model,
                    notes if notes is not None else existing.notes,
                    now,
                    version_id,
                ),
            )
        self._sync_manifest()
        return self.get_version(version_id)

    def transition_status(
        self,
        version_id: str,
        new_status: ModelVersionStatus,
        *,
        notes: Optional[str] = None,
    ) -> ModelVersionRecord:
        existing = self.get_version(version_id)
        if new_status == existing.status:
            return existing
        allowed = _ALLOWED_TRANSITIONS.get(existing.status, set())
        if new_status not in allowed:
            raise ValueError(
                f"Invalid status transition {existing.status} -> {new_status} for version '{version_id}'."
            )
        now = _utc_now()
        updated_notes = existing.notes if notes is None else notes
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE brain_model_versions SET status = ?, notes = ?, updated_at = ? WHERE version_id = ?",
                (new_status, updated_notes, now, version_id),
            )
        self._sync_manifest()
        return self.get_version(version_id)

    def attach_evaluation(self, version_id: str, summary: Dict[str, Any]) -> ModelVersionRecord:
        existing = self.get_version(version_id)
        now = _utc_now()
        new_status: ModelVersionStatus = existing.status
        if existing.status in ("Experimental", "Trained"):
            new_status = "Evaluated"
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE brain_model_versions SET evaluation_summary_json = ?, status = ?, updated_at = ? WHERE version_id = ?",
                (json.dumps(summary), new_status, now, version_id),
            )
        self._sync_manifest()
        return self.get_version(version_id)

    def _sync_manifest(self) -> None:
        self.workspace.ensure_structure()
        versions = [v.model_dump() for v in self.list_versions()]
        manifest = self.workspace.resolve_safe_path(self.workspace.models_dir, "versions.json")
        manifest.write_text(
            json.dumps({"updated_at": _utc_now(), "versions": versions}, indent=2),
            encoding="utf-8",
        )

    def _row_to_model(self, row: Any) -> ModelVersionRecord:
        return ModelVersionRecord(
            version_id=row["version_id"],
            model_name=row["model_name"],
            base_model=row["base_model"],
            runtime=row["runtime"],
            quantization=row["quantization"],
            status=row["status"],
            config=json.loads(row["config_json"] or "{}"),
            dataset_versions=json.loads(row["dataset_versions_json"] or "[]"),
            training_config=json.loads(row["training_config_json"] or "{}"),
            evaluation_summary=json.loads(row["evaluation_summary_json"] or "{}"),
            artifact_location=row["artifact_location"],
            experiment_id=row["experiment_id"],
            trained_at=row["trained_at"],
            notes=row["notes"] or "",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
