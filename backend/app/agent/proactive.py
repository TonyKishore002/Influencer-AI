from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

from app.database import DatabaseManager, utc_now_iso
from app.logging import get_logger
from app.tasks import TaskManager, TaskStatus

logger = get_logger("agent.proactive")

ProactiveEventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


class ProactiveConfig(BaseModel):
    enabled: bool = True
    paused: bool = False
    interval_seconds: int = Field(default=300, ge=30, le=3600)
    check_unfinished_tasks: bool = True
    check_training_jobs: bool = True
    check_project_health: bool = False
    quiet_until: Optional[str] = None


class ProactiveEventRecord(BaseModel):
    id: str
    rule_key: str
    severity: str = "info"
    title: str
    message: str
    suggested_action: str = ""
    payload: Dict[str, Any] = Field(default_factory=dict)
    status: str = "pending"
    created_at: str
    updated_at: str


class ProactiveManager:
    """User-controlled, transparent, non-intrusive proactive companion check engine."""

    CONFIG_KEY = "agent.proactive_config"

    def __init__(
        self,
        *,
        db: DatabaseManager,
        task_manager: TaskManager,
        workspace_root: Path,
        brain_core: Any = None,
    ) -> None:
        self.db = db
        self.task_manager = task_manager
        self.workspace_root = Path(workspace_root)
        self.brain_core = brain_core
        self._broadcaster: Optional[ProactiveEventCallback] = None

    def set_broadcaster(self, broadcaster: ProactiveEventCallback) -> None:
        self._broadcaster = broadcaster

    def get_config(self) -> ProactiveConfig:
        raw = self.db.get_setting(self.CONFIG_KEY)
        if not isinstance(raw, dict):
            return ProactiveConfig()
        try:
            return ProactiveConfig(**raw)
        except Exception:
            return ProactiveConfig()

    def update_config(self, patch: Dict[str, Any]) -> ProactiveConfig:
        current = self.get_config().model_dump()
        for k, v in patch.items():
            if k in current and v is not None:
                current[k] = v
        updated = ProactiveConfig(**current)
        self.db.set_setting(self.CONFIG_KEY, updated.model_dump())
        self.db.log_activity(
            category="agent",
            action="proactive_config_updated",
            message=f"Proactive mode enabled={updated.enabled}, paused={updated.paused}, interval={updated.interval_seconds}s",
        )
        return updated

    def list_events(self, *, status: Optional[str] = None, limit: int = 30) -> List[ProactiveEventRecord]:
        safe_limit = min(max(1, limit), 100)
        if status:
            rows = self.db.fetchall(
                "SELECT * FROM proactive_events WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status, safe_limit),
            )
        else:
            rows = self.db.fetchall(
                "SELECT * FROM proactive_events ORDER BY created_at DESC LIMIT ?",
                (safe_limit,),
            )
        return [self._row_to_model(r) for r in rows]

    def set_event_status(self, event_id: str, status: str) -> Optional[ProactiveEventRecord]:
        if status not in ("pending", "acknowledged", "dismissed", "acted"):
            raise ValueError(f"Unsupported proactive event status '{status}'")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            cur = conn.execute(
                "UPDATE proactive_events SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, event_id),
            )
            if cur.rowcount == 0:
                return None
        row = self.db.fetchone("SELECT * FROM proactive_events WHERE id = ?", (event_id,))
        return self._row_to_model(row) if row else None

    async def run_check_cycle(self, *, force: bool = False) -> List[ProactiveEventRecord]:
        cfg = self.get_config()
        if not force:
            if not cfg.enabled or cfg.paused:
                return []
            if cfg.quiet_until:
                try:
                    until_dt = datetime.fromisoformat(cfg.quiet_until)
                    if until_dt.tzinfo is None:
                        until_dt = until_dt.replace(tzinfo=timezone.utc)
                    if datetime.now(timezone.utc) < until_dt:
                        return []
                except Exception:
                    pass

        created: List[ProactiveEventRecord] = []

        if cfg.check_unfinished_tasks:
            tasks = self.task_manager.list_tasks(limit=25)
            waiting = [t for t in tasks if t.status == TaskStatus.WAITING and t.pending_approval is not None]
            if waiting:
                t = waiting[0]
                evt = self._create_if_absent(
                    rule_key=f"task_waiting:{t.id}",
                    severity="attention",
                    title="Action waiting for your approval",
                    message=f"Task '{t.title}' is paused waiting for your confirmation on tool '{t.pending_approval.tool_name}'.",
                    suggested_action="review_approval",
                    payload={"task_id": t.id, "conversation_id": t.conversation_id},
                )
                if evt:
                    created.append(evt)

            recoverable = [t for t in tasks if t.recoverable and t.status in (TaskStatus.FAILED, TaskStatus.RECEIVED)]
            if recoverable:
                t = recoverable[0]
                evt = self._create_if_absent(
                    rule_key=f"task_recoverable:{t.id}",
                    severity="info",
                    title="Unfinished task can be resumed",
                    message=f"'{t.title}' was interrupted before completion. Ready to retry whenever you are.",
                    suggested_action="resume_task",
                    payload={"task_id": t.id, "conversation_id": t.conversation_id},
                )
                if evt:
                    created.append(evt)

        if cfg.check_training_jobs and self.brain_core is not None:
            for exp in self.brain_core.training.list_experiments()[:10]:
                if exp.status in ("completed", "aborted_memory_guard", "failed"):
                    rule_key = f"training_job:{exp.experiment_id}:{exp.status}"
                    msg = (
                        f"Local training experiment '{exp.name}' completed cleanly (checkpoint={exp.checkpoint_path or 'saved'})."
                        if exp.status == "completed"
                        else f"Training experiment '{exp.name}' stopped with status '{exp.status}': {exp.error_message[:140]}"
                    )
                    evt = self._create_if_absent(
                        rule_key=rule_key,
                        severity="info" if exp.status == "completed" else "warning",
                        title="Brain training update",
                        message=msg,
                        suggested_action="open_brain_training",
                        payload={"experiment_id": exp.experiment_id, "status": exp.status},
                    )
                    if evt:
                        created.append(evt)

        if cfg.check_project_health and self.workspace_root.exists():
            markers = [m for m in ("package.json", "pyproject.toml", "README.md") if (self.workspace_root / m).exists()]
            if markers:
                evt = self._create_if_absent(
                    rule_key=f"project_check:{self.workspace_root.name}",
                    severity="info",
                    title="Workspace summary ready",
                    message=f"Workspace '{self.workspace_root.name}' is active with manifests: {', '.join(markers)}.",
                    suggested_action="summarize_workspace",
                    payload={"markers": markers},
                )
                if evt:
                    created.append(evt)

        if created and self._broadcaster is not None:
            for evt in created:
                try:
                    await self._broadcaster("agent.proactive", evt.model_dump())
                except Exception:
                    pass

        return created

    def _create_if_absent(
        self,
        *,
        rule_key: str,
        severity: str,
        title: str,
        message: str,
        suggested_action: str,
        payload: Dict[str, Any],
    ) -> Optional[ProactiveEventRecord]:
        existing = self.db.fetchone(
            "SELECT id FROM proactive_events WHERE rule_key = ? AND status IN ('pending', 'acknowledged')",
            (rule_key,),
        )
        if existing is not None:
            return None

        import json

        eid = f"pro_{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO proactive_events (
                    id, rule_key, severity, title, message, suggested_action, payload_json, status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (eid, rule_key, severity, title, message, suggested_action, json.dumps(payload), now, now),
            )
        row = self.db.fetchone("SELECT * FROM proactive_events WHERE id = ?", (eid,))
        return self._row_to_model(row) if row else None

    @staticmethod
    def _row_to_model(row: Any) -> ProactiveEventRecord:
        import json

        return ProactiveEventRecord(
            id=row["id"],
            rule_key=row["rule_key"],
            severity=row["severity"],
            title=row["title"],
            message=row["message"],
            suggested_action=row["suggested_action"] or "",
            payload=json.loads(row["payload_json"] or "{}"),
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
