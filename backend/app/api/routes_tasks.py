from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from app.core.container import AppContainer
from app.tasks import TaskStatus
from .deps import get_container

router = APIRouter(prefix="/api/tasks", tags=["tasks"])


class ApprovalDecisionRequest(BaseModel):
    approval_id: str
    approved: bool


@router.get("")
async def list_tasks(
    conversation_id: Optional[str] = None,
    status: Optional[TaskStatus] = None,
    limit: int = Query(default=40, ge=1, le=200),
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    tasks = container.task_manager.list_tasks(
        conversation_id=conversation_id,
        status=status,
        limit=limit,
    )
    return {"tasks": [t.model_dump() for t in tasks]}


@router.get("/{task_id}")
async def get_task(
    task_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    task = container.task_manager.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    events = container.task_manager.list_events(task_id)
    return {
        "task": task.model_dump(),
        "events": [e.model_dump() for e in events],
    }


@router.post("/{task_id}/cancel")
async def cancel_task(
    task_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    try:
        task = await container.task_manager.cancel_task(task_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"task": task.model_dump()}


@router.post("/{task_id}/resume")
async def resume_task(
    task_id: str,
    background: bool = Query(default=False),
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    existing = container.task_manager.get_task(task_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Task not found")
    if background:
        if task_id not in container.orchestrator._active_coroutines:
            container.orchestrator.track_background_task(
                container.orchestrator.resume_task(task_id),
                label=f"http_resume:{task_id}",
            )
        return {"task": existing.model_dump(), "dispatched": True}
    try:
        task = await container.orchestrator.resume_task(task_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"task": task.model_dump(), "dispatched": False}


@router.post("/{task_id}/approve")
async def approve_task_tool(
    task_id: str,
    body: ApprovalDecisionRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    try:
        task = await container.task_manager.resolve_approval(
            task_id, body.approval_id, approved=body.approved
        )
        if body.approved and task_id not in container.orchestrator._active_coroutines:
            container.orchestrator.track_background_task(
                container.orchestrator.resume_task(task_id),
                label=f"approve_resume:{task_id}",
            )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"task": task.model_dump()}
