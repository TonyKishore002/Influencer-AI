from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional

from app.database import DatabaseManager, utc_now_iso
from app.logging import get_logger
from .models import PendingApproval, PlanStep, TERMINAL_STATUSES, TaskEvent, TaskRecord, TaskStatus

logger = get_logger("tasks")

EventBroadcaster = Callable[[str, dict[str, Any]], Awaitable[None]]


class TaskManager:
    """Manages persistent agent tasks, lifecycle transitions, cancellation, approvals, and crash recovery."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self._cancel_events: Dict[str, asyncio.Event] = {}
        self._approval_futures: Dict[str, asyncio.Future[bool]] = {}
        self._broadcaster: Optional[EventBroadcaster] = None

    def set_broadcaster(self, broadcaster: EventBroadcaster) -> None:
        self._broadcaster = broadcaster

    async def _emit(self, event_name: str, payload: dict[str, Any]) -> None:
        if self._broadcaster is not None:
            try:
                await self._broadcaster(event_name, payload)
            except Exception as exc:
                logger.debug("Task event broadcast skipped (%s)", exc)

    @staticmethod
    def _row_to_record(row: dict[str, Any]) -> TaskRecord:
        plan_raw = json.loads(row["plan_json"] or "[]")
        pending_raw = row["pending_approval_json"]
        return TaskRecord(
            id=row["id"],
            conversation_id=row["conversation_id"],
            title=row["title"],
            user_request=row["user_request"],
            task_type=row["task_type"] or "chat",
            status=TaskStatus(row["status"]),
            plan=[PlanStep.model_validate(s) for s in plan_raw],
            current_step=int(row["current_step"] or 0),
            checkpoint=json.loads(row["checkpoint_json"] or "{}"),
            pending_approval=PendingApproval.model_validate_json(pending_raw) if pending_raw else None,
            result_text=row["result_text"],
            error_message=row["error_message"],
            recoverable=bool(row["recoverable"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    def create_task(
        self,
        *,
        user_request: str,
        title: str | None = None,
        conversation_id: str | None = None,
        task_type: str = "chat",
        checkpoint: dict[str, Any] | None = None,
    ) -> TaskRecord:
        task_id = f"task_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        clean_title = (title or " ".join(user_request.split())[:72]).strip() or "Agent Task"
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    id, conversation_id, title, user_request, task_type, status,
                    plan_json, current_step, checkpoint_json, pending_approval_json,
                    result_text, error_message, recoverable, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, '[]', 0, ?, NULL, NULL, NULL, 1, ?, ?, NULL)
                """,
                (
                    task_id,
                    conversation_id,
                    clean_title,
                    user_request,
                    task_type,
                    TaskStatus.RECEIVED.value,
                    json.dumps(checkpoint or {}),
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO task_events (task_id, status, event_type, message, payload_json, created_at)
                VALUES (?, ?, 'task_created', ?, '{}', ?)
                """,
                (task_id, TaskStatus.RECEIVED.value, f"Task received: {clean_title}", now),
            )
        self._cancel_events[task_id] = asyncio.Event()
        rec = self.get_task(task_id)
        assert rec is not None
        return rec

    async def transition(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        message: str = "",
        plan: list[PlanStep] | None = None,
        current_step: int | None = None,
        checkpoint: dict[str, Any] | None = None,
        pending_approval: PendingApproval | None = None,
        clear_pending_approval: bool = False,
        result_text: str | None = None,
        error_message: str | None = None,
        recoverable: bool | None = None,
        payload: dict[str, Any] | None = None,
    ) -> TaskRecord:
        existing = self.get_task(task_id)
        if existing is None:
            raise ValueError(f"Unknown task '{task_id}'")

        now = utc_now_iso()
        is_terminal = status in TERMINAL_STATUSES
        new_plan = plan if plan is not None else existing.plan
        new_step = current_step if current_step is not None else existing.current_step
        new_checkpoint = checkpoint if checkpoint is not None else existing.checkpoint
        if clear_pending_approval or is_terminal:
            new_pending = None
        elif pending_approval is not None:
            new_pending = pending_approval
        else:
            new_pending = existing.pending_approval
        new_result = result_text if result_text is not None else existing.result_text
        new_error = error_message if error_message is not None else existing.error_message
        if recoverable is not None:
            new_recoverable = recoverable
        elif is_terminal:
            new_recoverable = False
        else:
            new_recoverable = True
        completed_at = now if is_terminal else existing.completed_at

        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE tasks SET
                    status = ?, plan_json = ?, current_step = ?, checkpoint_json = ?,
                    pending_approval_json = ?, result_text = ?, error_message = ?,
                    recoverable = ?, updated_at = ?, completed_at = ?
                WHERE id = ?
                """,
                (
                    status.value,
                    json.dumps([s.model_dump() for s in new_plan]),
                    new_step,
                    json.dumps(new_checkpoint),
                    new_pending.model_dump_json() if new_pending else None,
                    new_result,
                    new_error,
                    int(new_recoverable),
                    now,
                    completed_at,
                    task_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO task_events (task_id, status, event_type, message, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    status.value,
                    f"status.{status.value.lower()}",
                    message or f"Task transitioned to {status.value}",
                    json.dumps(payload or {}),
                    now,
                ),
            )

        updated = self.get_task(task_id)
        assert updated is not None
        if is_terminal:
            for key, fut in list(self._approval_futures.items()):
                if key.startswith(f"{task_id}:") and not fut.done():
                    fut.set_result(False)
                if key.startswith(f"{task_id}:"):
                    self._approval_futures.pop(key, None)
            if status != TaskStatus.CANCELLED:
                self._cancel_events.pop(task_id, None)
        await self._emit(
            "task.updated",
            {"task": updated.model_dump(), "message": message or f"Status: {status.value}"},
        )
        return updated

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        row = self.db.fetchone("SELECT * FROM tasks WHERE id = ?", (task_id,))
        return self._row_to_record(row) if row is not None else None

    def list_tasks(
        self,
        *,
        conversation_id: str | None = None,
        status: TaskStatus | None = None,
        limit: int = 50,
    ) -> list[TaskRecord]:
        clauses = ["1=1"]
        params: list[object] = []
        if conversation_id is not None:
            clauses.append("conversation_id = ?")
            params.append(conversation_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        rows = self.db.fetchall(
            f"SELECT * FROM tasks WHERE {' AND '.join(clauses)} ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (*params, limit),
        )
        return [self._row_to_record(r) for r in rows]

    def list_events(self, task_id: str) -> list[TaskEvent]:
        rows = self.db.fetchall(
            "SELECT * FROM task_events WHERE task_id = ? ORDER BY id ASC",
            (task_id,),
        )
        return [
            TaskEvent(
                id=int(r["id"]),
                task_id=r["task_id"],
                status=TaskStatus(r["status"]),
                event_type=r["event_type"],
                message=r["message"],
                payload=json.loads(r["payload_json"] or "{}"),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def get_cancel_event(self, task_id: str) -> asyncio.Event:
        if task_id not in self._cancel_events:
            self._cancel_events[task_id] = asyncio.Event()
        return self._cancel_events[task_id]

    def is_cancelled(self, task_id: str) -> bool:
        ev = self._cancel_events.get(task_id)
        if ev is not None and ev.is_set():
            return True
        rec = self.get_task(task_id)
        return rec is not None and rec.status == TaskStatus.CANCELLED

    async def cancel_task(self, task_id: str, reason: str = "Cancelled by user") -> TaskRecord:
        ev = self.get_cancel_event(task_id)
        ev.set()
        for approval_id, fut in list(self._approval_futures.items()):
            if approval_id.startswith(f"{task_id}:") and not fut.done():
                fut.set_result(False)
        existing = self.get_task(task_id)
        if existing is None:
            raise ValueError(f"Unknown task '{task_id}'")
        if existing.status in TERMINAL_STATUSES:
            return existing
        updated = await self.transition(
            task_id,
            TaskStatus.CANCELLED,
            message=reason,
            clear_pending_approval=True,
            recoverable=False,
        )
        self.db.log_activity(
            category="tasks",
            action="task_cancelled",
            message=f"Task {task_id} cancelled: {reason}",
            task_id=task_id,
            conversation_id=existing.conversation_id,
        )
        return updated

    async def cancel_active_for_conversation(self, conversation_id: str) -> list[TaskRecord]:
        active = [
            t
            for t in self.list_tasks(conversation_id=conversation_id, limit=25)
            if t.status not in TERMINAL_STATUSES
        ]
        results = []
        for task in active:
            results.append(await self.cancel_task(task.id, "Stopped by user"))
        return results

    async def wait_for_approval(
        self,
        task_id: str,
        approval: PendingApproval,
    ) -> bool:
        key = f"{task_id}:{approval.approval_id}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        self._approval_futures[key] = fut

        await self.transition(
            task_id,
            TaskStatus.WAITING,
            message=f"Waiting for user approval to run '{approval.tool_name}'",
            pending_approval=approval,
            recoverable=True,
            payload={"approval": approval.model_dump()},
        )
        await self._emit(
            "approval.required",
            {"task_id": task_id, "approval": approval.model_dump()},
        )
        try:
            approved = await fut
            return bool(approved)
        finally:
            self._approval_futures.pop(key, None)

    async def resolve_approval(self, task_id: str, approval_id: str, *, approved: bool) -> TaskRecord:
        task = self.get_task(task_id)
        if task is None:
            raise ValueError(f"Unknown task '{task_id}'")

        key = f"{task_id}:{approval_id}"
        fut = self._approval_futures.get(key)
        decision_label = "approved" if approved else "denied"
        self.db.log_activity(
            category="security",
            action=f"approval_{decision_label}",
            message=f"User {decision_label} tool request '{approval_id}' for task {task_id}",
            task_id=task_id,
            conversation_id=task.conversation_id,
        )

        # Persist resolution in checkpoint even if task was restored after restart without in-memory future
        checkpoint = dict(task.checkpoint)
        checkpoint["last_approval"] = {"approval_id": approval_id, "approved": approved}
        updated = await self.transition(
            task_id,
            TaskStatus.EXECUTING if approved else TaskStatus.WAITING,
            message=f"Tool execution {decision_label} by user",
            checkpoint=checkpoint,
            clear_pending_approval=True,
            recoverable=True,
        )
        if fut is not None and not fut.done():
            fut.set_result(approved)
        return updated

    def recover_interrupted_tasks(self) -> list[TaskRecord]:
        """Mark tasks left active from a previous process as recoverable WAITING tasks."""
        active_statuses = ("RECEIVED", "ANALYZING", "PLANNING", "EXECUTING", "RESPONDING", "WAITING")
        placeholders = ",".join("?" for _ in active_statuses)
        rows = self.db.fetchall(
            f"SELECT * FROM tasks WHERE status IN ({placeholders}) ORDER BY updated_at DESC",
            active_statuses,
        )
        recovered: list[TaskRecord] = []
        now = utc_now_iso()
        for row in rows:
            task = self._row_to_record(row)
            checkpoint = dict(task.checkpoint)
            checkpoint["interrupted_from_status"] = task.status.value
            checkpoint["recovered_at"] = now
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE tasks SET
                        status = ?, checkpoint_json = ?, recoverable = 1, updated_at = ?
                    WHERE id = ?
                    """,
                    (TaskStatus.WAITING.value, json.dumps(checkpoint), now, task.id),
                )
                conn.execute(
                    """
                    INSERT INTO task_events (task_id, status, event_type, message, payload_json, created_at)
                    VALUES (?, ?, 'task_recovered', ?, ?, ?)
                    """,
                    (
                        task.id,
                        TaskStatus.WAITING.value,
                        f"Task interrupted during {task.status.value}; ready to resume or cancel after restart.",
                        json.dumps({"previous_status": task.status.value}),
                        now,
                    ),
                )
            refreshed = self.get_task(task.id)
            if refreshed is not None:
                recovered.append(refreshed)
        if recovered:
            logger.info("Recovered %d interrupted task(s) from previous run", len(recovered))
        return recovered
