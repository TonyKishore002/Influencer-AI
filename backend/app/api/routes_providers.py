from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.core.container import AppContainer
from .deps import get_container

router = APIRouter(prefix="/api/providers", tags=["ai_providers"])


class SelectProviderRequest(BaseModel):
    provider_id: str
    model: Optional[str] = None


class UpdateProviderConfigRequest(BaseModel):
    base_url: Optional[str] = None
    default_model: Optional[str] = None
    enabled: Optional[bool] = None
    timeout_seconds: Optional[float] = None
    max_retries: Optional[int] = None
    extra_config: Optional[Dict[str, Any]] = None


class SetApiKeyRequest(BaseModel):
    api_key: str


class FallbackUpdateRequest(BaseModel):
    enabled: Optional[bool] = None
    backup_provider_id: Optional[str] = None
    backup_model: Optional[str] = None


class ProviderOrderRequest(BaseModel):
    order: List[str]


@router.get("")
async def list_providers(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    active_id, active_model = container.provider_registry.get_active_selection()
    backup_id, backup_model = container.provider_registry.get_backup_selection()
    return {
        "active_provider_id": active_id,
        "active_model": active_model,
        "backup_provider_id": backup_id,
        "backup_model": backup_model,
        "provider_order": container.provider_registry.get_provider_order(),
        "fallback_enabled": container.provider_registry.is_fallback_enabled(),
        "providers": [p.model_dump() for p in container.provider_registry.list_public_statuses()],
    }


@router.get("/health")
async def get_providers_health(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    active_id, active_model = container.provider_registry.get_active_selection()
    statuses = container.provider_registry.list_public_statuses()
    return {
        "active_provider_id": active_id,
        "active_model": active_model,
        "provider_order": container.provider_registry.get_provider_order(),
        "health": {p.id: p.health for p in statuses},
    }


@router.put("/order")
@router.patch("/order")
async def update_provider_order(
    body: ProviderOrderRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    try:
        order = container.provider_registry.set_provider_order(body.order)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "provider_order": order,
        "providers": [p.model_dump() for p in container.provider_registry.list_public_statuses()],
    }


@router.post("/select")
async def select_provider(
    body: SelectProviderRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    target_cfg = container.provider_registry.get_config(body.provider_id)
    if target_cfg is None:
        raise HTTPException(status_code=404, detail=f"Unknown provider '{body.provider_id}'")
    if container.brain_core.get_local_only_effective() and not target_cfg.is_local:
        raise HTTPException(
            status_code=403,
            detail=(
                f"Cannot select external provider '{body.provider_id}' while Strict Local-Only Mode is enabled. "
                "Disable Local-Only Mode in Brain or Privacy settings first."
            ),
        )
    try:
        pid, model = container.provider_registry.set_active_selection(body.provider_id, body.model)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if pid == "staincy_brain":
        container.brain_core.update_inference_config({"active_model": model})
    backup_id, backup_model = container.provider_registry.get_backup_selection()
    return {
        "active_provider_id": pid,
        "active_model": model,
        "local_only_mode": container.brain_core.get_local_only_effective(),
        "backup_provider_id": backup_id,
        "backup_model": backup_model,
        "provider_order": container.provider_registry.get_provider_order(),
        "fallback_enabled": container.provider_registry.is_fallback_enabled(),
        "provider": container.provider_registry.get_public_status(pid),
    }


@router.patch("/fallback")
async def update_fallback(
    body: FallbackUpdateRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    if body.enabled is not None:
        container.provider_registry.set_fallback_enabled(body.enabled)
    if body.backup_provider_id is not None:
        try:
            container.provider_registry.set_backup_selection(body.backup_provider_id, body.backup_model)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    backup_id, backup_model = container.provider_registry.get_backup_selection()
    return {
        "fallback_enabled": container.provider_registry.is_fallback_enabled(),
        "backup_provider_id": backup_id,
        "backup_model": backup_model,
        "provider_order": container.provider_registry.get_provider_order(),
        "providers": [p.model_dump() for p in container.provider_registry.list_public_statuses()],
    }


@router.patch("/{provider_id}")
async def update_provider(
    provider_id: str,
    body: UpdateProviderConfigRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    try:
        container.provider_registry.update_config(provider_id, body.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"provider": container.provider_registry.get_public_status(provider_id)}


@router.post("/{provider_id}/reset-health")
async def reset_provider_health(
    provider_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    if container.provider_registry.get_config(provider_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown provider '{provider_id}'")
    adapter = container.provider_registry.build_adapter(provider_id)
    container.provider_registry.clear_runtime_error(provider_id)
    health_rec = container.provider_registry.health.reset_health(
        provider_id, is_configured=adapter.is_configured()
    )
    return {
        "health": health_rec.model_dump(),
        "provider": container.provider_registry.get_public_status(provider_id),
    }


@router.post("/{provider_id}/key")
async def set_provider_key(
    provider_id: str,
    body: SetApiKeyRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    cfg = container.provider_registry.get_config(provider_id)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"Unknown provider '{provider_id}'")
    if not cfg.requires_api_key:
        raise HTTPException(
            status_code=400,
            detail=f"Local provider '{provider_id}' runs on-device and does not accept cloud API keys.",
        )
    try:
        preview = container.provider_registry.set_api_key(provider_id, body.api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "saved": True,
        "masked_api_key": preview,
        "provider": container.provider_registry.get_public_status(provider_id),
    }


@router.delete("/{provider_id}/key")
async def delete_provider_key(
    provider_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    if container.provider_registry.get_config(provider_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown provider '{provider_id}'")
    deleted = container.provider_registry.delete_api_key(provider_id)
    return {
        "deleted": deleted,
        "provider": container.provider_registry.get_public_status(provider_id),
    }


@router.post("/{provider_id}/test")
async def test_provider_connection(
    provider_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    if container.provider_registry.get_config(provider_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown provider '{provider_id}'")
    result = await container.provider_registry.test_connection(provider_id)
    return {
        "result": result.model_dump(),
        "provider": container.provider_registry.get_public_status(provider_id),
    }
