from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from app.core.container import AppContainer
from app.memory import MemoryCategory, MemoryCreate, MemoryUpdate
from .deps import get_container

router = APIRouter(prefix="/api/memory", tags=["memory"])


class CorrectMemoryRequest(BaseModel):
    corrected_content: str
    title: Optional[str] = None
    importance: Optional[float] = None


@router.get("")
async def list_memories(
    category: Optional[MemoryCategory] = None,
    subtype: Optional[str] = None,
    approved_only: bool = Query(default=False),
    include_expired: bool = Query(default=False),
    project_id: Optional[str] = None,
    min_importance: float = Query(default=0.0, ge=0.0, le=1.0),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    items = container.memory_service.list_memories(
        category=category,
        subtype=subtype,
        approved_only=approved_only,
        include_expired=include_expired,
        project_id=project_id,
        min_importance=min_importance,
        limit=limit,
        offset=offset,
    )
    return {"memories": [m.model_dump() for m in items]}


@router.get("/stats")
async def memory_stats(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    return container.memory_service.stats()


@router.get("/search")
async def search_memories(
    q: str = Query(..., min_length=1),
    category: Optional[MemoryCategory] = None,
    project_id: Optional[str] = None,
    limit: int = Query(default=10, ge=1, le=50),
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    hits = await container.memory_service.search(
        q, category=category, project_id=project_id, limit=limit
    )
    return {
        "results": [
            {
                "memory": h.memory.model_dump(),
                "score": h.score,
                "lexical_score": h.lexical_score,
                "vector_score": h.vector_score,
            }
            for h in hits
        ]
    }


@router.post("")
async def create_memory(
    body: MemoryCreate,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    rec = await container.memory_service.store(body)
    return {"memory": rec.model_dump()}


@router.patch("/{memory_id}")
async def update_memory(
    memory_id: str,
    body: MemoryUpdate,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    rec = await container.memory_service.update(memory_id, body)
    if rec is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"memory": rec.model_dump()}


@router.delete("/{memory_id}")
async def delete_memory(
    memory_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    deleted = container.memory_service.delete(memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": True}


@router.delete("/category/{category}")
async def clear_memory_category(
    category: MemoryCategory,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    count = container.memory_service.clear_category(category)
    return {"deleted_count": count, "category": category.value}


@router.post("/{memory_id}/correct")
async def correct_memory(
    memory_id: str,
    body: CorrectMemoryRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    try:
        rec = await container.memory_service.correct_memory(
            memory_id,
            body.corrected_content,
            title=body.title,
            importance=body.importance,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if rec is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"memory": rec.model_dump()}


@router.post("/purge-expired")
async def purge_expired_memories(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    purged = container.memory_service.purge_expired()
    return {"purged_count": purged, "stats": container.memory_service.stats()}
