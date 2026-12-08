from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.container import AppContainer
from app.identity import IdentityConfig
from .deps import get_container

router = APIRouter(prefix="/api/identity", tags=["identity"])


@router.get("")
async def get_identity(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    cfg = container.identity_manager.get_identity()
    return {
        "identity": cfg.model_dump(),
        "source_path": str(container.identity_manager.yaml_path),
    }


@router.put("")
async def update_identity(
    body: IdentityConfig,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    updated = container.identity_manager.update_identity(body)
    return {
        "identity": updated.model_dump(),
        "source_path": str(container.identity_manager.yaml_path),
    }


@router.post("/reload")
async def reload_identity(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    reloaded = container.identity_manager.reload_from_yaml()
    return {
        "identity": reloaded.model_dump(),
        "source_path": str(container.identity_manager.yaml_path),
    }
