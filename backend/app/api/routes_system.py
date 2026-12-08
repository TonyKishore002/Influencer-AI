from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from app.core.container import AppContainer
from app.websocket import WebSocketManager
from .deps import get_container, get_ws_manager

router = APIRouter(prefix="/api", tags=["system"])


class PermissionUpdateRequest(BaseModel):
    microphone_enabled: bool | None = None
    camera_enabled: bool | None = None
    screen_access_enabled: bool | None = None
    require_approval_for_writes: bool | None = None
    require_approval_for_external: bool | None = None


class AppSettingsUpdateRequest(BaseModel):
    auto_memory_selection: bool | None = None


class PrivacySettingsUpdateRequest(BaseModel):
    external_ai_allowed: bool | None = None
    share_memories_with_external_ai: bool | None = None
    share_project_context_with_external_ai: bool | None = None
    redact_secrets_before_send: bool | None = None


@router.get("/health")
async def health(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    return {
        "status": "ok",
        "service": container.settings.app_name,
        "version": container.settings.app_version,
    }


@router.get("/status")
async def service_status(
    container: AppContainer = Depends(get_container),
    ws_manager: WebSocketManager = Depends(get_ws_manager),
) -> dict[str, Any]:
    active_provider_id, active_model = container.provider_registry.get_active_selection()
    backup_provider_id, backup_model = container.provider_registry.get_backup_selection()
    active_status = container.provider_registry.get_public_status(active_provider_id)
    voice_status = container.voice_service.get_status()
    active_tasks = [
        t
        for t in container.task_manager.list_tasks(limit=20)
        if t.status.value not in ("COMPLETED", "FAILED", "CANCELLED")
    ]
    return {
        "backend_ready": True,
        "app_name": container.settings.app_name,
        "version": container.settings.app_version,
        "environment": container.settings.environment,
        "database": {
            "path": str(container.settings.resolved_db_path()),
            "migrations": container.db.list_migrations(),
        },
        "ai": {
            "active_provider_id": active_provider_id,
            "active_model": active_model,
            "is_local": bool(active_status.is_local) if active_status else False,
            "local_only_mode": container.brain_core.get_local_only_effective(),
            "configured": active_status.is_configured if active_status else False,
            "provider_display_name": active_status.display_name if active_status else active_provider_id,
            "fallback_enabled": container.provider_registry.is_fallback_enabled(),
            "backup_provider_id": backup_provider_id,
            "backup_model": backup_model,
            "provider_order": container.provider_registry.get_provider_order(),
            "health": active_status.health if active_status else {},
            "last_error": active_status.last_error if active_status else "",
            "usage_totals": container.ai_manager.get_usage_totals(),
        },
        "voice": {
            "state": voice_status.state.value,
            "stt_provider": voice_status.settings.stt_provider,
            "stt_available": voice_status.stt_available,
            "tts_provider": voice_status.settings.tts_provider,
            "tts_available": voice_status.tts_available,
        },
        "tasks": {
            "active_count": len(active_tasks),
            "recovered_on_startup": container.recovered_task_ids,
        },
        "memory": container.memory_service.stats(),
        "tools_count": len(container.tool_registry.list_tools()),
        "permissions": container.permissions.get_policy().model_dump(),
        "websocket_clients": ws_manager.connection_count,
        "legacy_cloud_secrets_count": len(container.secrets.list_legacy_cloud_secret_metadata()),
    }


@router.get("/settings")
async def get_app_settings(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    return {
        "auto_memory_selection": bool(
            container.db.get_setting("memory.auto_select", container.settings.auto_memory_selection)
        ),
        "permissions": container.permissions.get_policy().model_dump(),
        "voice": container.voice_service.get_settings().model_dump(),
        "ai": {
            "active_provider_id": container.provider_registry.get_active_selection()[0],
            "active_model": container.provider_registry.get_active_selection()[1],
            "backup_provider_id": container.provider_registry.get_backup_selection()[0],
            "backup_model": container.provider_registry.get_backup_selection()[1],
            "provider_order": container.provider_registry.get_provider_order(),
            "fallback_enabled": container.provider_registry.is_fallback_enabled(),
        },
        "privacy": container.ai_manager._get_privacy_policy(),
        "workspace_root": str(container.settings.workspace_root),
    }


@router.patch("/settings")
async def update_app_settings(
    body: AppSettingsUpdateRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if body.auto_memory_selection is not None:
        container.db.set_setting("memory.auto_select", body.auto_memory_selection)
    return await get_app_settings(container)


@router.patch("/settings/permissions")
async def update_permissions(
    body: PermissionUpdateRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    updates = body.model_dump(exclude_none=True)
    policy = container.permissions.update_policy(updates)
    container.db.log_activity(
        category="security",
        action="permissions_updated",
        message="Updated STAINCY privacy & permission policy",
        details=updates,
    )
    return {"permissions": policy.model_dump()}


@router.patch("/settings/privacy")
async def update_privacy_settings(
    body: PrivacySettingsUpdateRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    current = container.ai_manager._get_privacy_policy()
    updates = body.model_dump(exclude_none=True)
    current.update(updates)
    container.db.set_setting(container.ai_manager.PRIVACY_KEY, current)
    if body.external_ai_allowed is not None:
        cfg = container.brain_core.get_inference_config().model_copy(
            update={"local_only_mode": not body.external_ai_allowed}
        )
        container.db.set_setting(container.brain_core.CONFIG_KEY, cfg.model_dump())
        if not body.external_ai_allowed:
            active_id, _ = container.provider_registry.get_active_selection()
            active_cfg = container.provider_registry.get_config(active_id)
            if active_cfg is None or not active_cfg.is_local:
                container.brain_core.activate_as_provider(container.provider_registry)
    container.db.log_activity(
        category="security",
        action="privacy_updated",
        message="Updated STAINCY external AI privacy policy controls",
        details=updates,
    )
    return {"privacy": container.ai_manager._get_privacy_policy()}


@router.get("/logs")
async def list_logs(
    limit: int = Query(default=50, ge=1, le=200),
    category: str | None = None,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if category:
        rows = container.db.fetchall(
            "SELECT * FROM activity_logs WHERE category = ? ORDER BY id DESC LIMIT ?",
            (category, limit),
        )
    else:
        rows = container.db.fetchall(
            "SELECT * FROM activity_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        )
    return {"logs": rows}


@router.get("/system/legacy-cloud-secrets")
async def list_legacy_cloud_secrets(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    items = container.secrets.list_legacy_cloud_secret_metadata()
    return {"count": len(items), "items": items}


@router.delete("/system/legacy-cloud-secrets")
async def purge_legacy_cloud_secrets(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    removed = container.secrets.purge_legacy_cloud_secrets()
    container.db.log_activity(
        category="security",
        action="legacy_cloud_secrets_purged",
        message=f"Purged {removed} legacy cloud provider credential(s) from encrypted vault",
    )
    return {"purged": removed}
