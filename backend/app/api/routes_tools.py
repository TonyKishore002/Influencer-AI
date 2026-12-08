from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.container import AppContainer
from .deps import get_container

router = APIRouter(prefix="/api/tools", tags=["tools"])


@router.get("")
async def list_tools(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    tools = container.tool_registry.list_tools()
    return {"tools": [t.model_dump() for t in tools]}
