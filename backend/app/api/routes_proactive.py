from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.container import AppContainer
from .deps import get_container

router = APIRouter(prefix="/api/agent/proactive", tags=["proactive_agent"])


class ProactiveConfigUpdateRequest(BaseModel):
    enabled: Optional[bool] = None
    paused: Optional[bool] = None
    interval_seconds: Optional[int] = Field(default=None, ge=30, le=3600)
    check_unfinished_tasks: Optional[bool] = None
    check_training_jobs: Optional[bool] = None
    check_project_health: Optional[bool] = None
    quiet_until: Optional[str] = None


@router.get("/config")
async def get_proactive_config(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    return {"config": container.proactive_manager.get_config().model_dump()}


@router.patch("/config")
async def update_proactive_config(
    body: ProactiveConfigUpdateRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    updated = container.proactive_manager.update_config(body.model_dump(exclude_none=True))
    return {"config": updated.model_dump()}


@router.get("/events")
async def list_proactive_events(
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    events = container.proactive_manager.list_events(status=status, limit=limit)
    return {"events": [e.model_dump() for e in events]}


@router.post("/check")
async def trigger_proactive_check(
    force: bool = Query(default=True),
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    created = await container.proactive_manager.run_check_cycle(force=force)
    return {
        "created": [e.model_dump() for e in created],
        "pending_events": [e.model_dump() for e in container.proactive_manager.list_events(status="pending")],
    }


@router.post("/events/{event_id}/acknowledge")
async def acknowledge_proactive_event(
    event_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    evt = container.proactive_manager.set_event_status(event_id, "acknowledged")
    if evt is None:
        raise HTTPException(status_code=404, detail="Proactive event not found")
    return {"event": evt.model_dump()}


@router.post("/events/{event_id}/dismiss")
async def dismiss_proactive_event(
    event_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    evt = container.proactive_manager.set_event_status(event_id, "dismissed")
    if evt is None:
        raise HTTPException(status_code=404, detail="Proactive event not found")
    return {"event": evt.model_dump()}
