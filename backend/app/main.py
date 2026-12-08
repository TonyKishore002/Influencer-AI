from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Optional
import uuid

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import ALL_ROUTERS
from app.config import AppSettings, get_settings
from app.core.container import AppContainer
from app.core.exceptions import StaincyError
from app.logging import get_logger
from app.voice import VoiceState
from app.websocket import WebSocketManager

logger = get_logger("main")


def create_app(
    settings: Optional[AppSettings] = None,
    *,
    prefer_dpapi: bool = True,
) -> FastAPI:
    resolved_settings = settings or get_settings()
    ws_manager = WebSocketManager()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        import asyncio

        container = AppContainer.create(resolved_settings, prefer_dpapi=prefer_dpapi)
        container.orchestrator.set_broadcaster(ws_manager.broadcast)
        container.voice_service.set_broadcaster(ws_manager.broadcast)
        container.proactive_manager.set_broadcaster(ws_manager.broadcast)
        app.state.container = container
        app.state.ws_manager = ws_manager

        async def _startup_brain_wait() -> None:
            try:
                if resolved_settings.environment == "test":
                    return
                cfg = container.brain_core.get_inference_config()
                if cfg.runtime == "ollama":
                    status = await container.brain_core.runtime.wait_until_ready(
                        active_model=cfg.active_model,
                        max_wait_seconds=10.0,
                        poll_interval=1.0,
                    )
                    await ws_manager.broadcast(
                        "system.brain_runtime",
                        {
                            "reachable": status.reachable,
                            "active_model": cfg.active_model,
                            "active_model_installed": status.active_model_installed,
                            "error": status.error,
                        },
                    )
            except Exception:
                pass

        async def _proactive_loop() -> None:
            if resolved_settings.environment == "test":
                return
            try:
                while True:
                    cfg = container.proactive_manager.get_config()
                    wait_sec = max(30, min(int(cfg.interval_seconds), 600))
                    await asyncio.sleep(wait_sec)
                    await container.proactive_manager.run_check_cycle(force=False)
            except asyncio.CancelledError:
                return
            except Exception:
                return

        startup_watcher = asyncio.create_task(_startup_brain_wait(), name="brain_startup_wait")
        proactive_watcher = asyncio.create_task(_proactive_loop(), name="proactive_agent_loop")
        logger.info("STAINCY FastAPI backend ready on %s:%s", resolved_settings.host, resolved_settings.port)
        try:
            yield
        finally:
            for bg in (startup_watcher, proactive_watcher):
                if not bg.done():
                    bg.cancel()
            container.shutdown()

    app = FastAPI(
        title="STAINCY Core Life System API",
        version=resolved_settings.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_origin_regex=r"^(https?://(127\.0\.0\.1|localhost)(:\d+)?|file://.*|app://.*|null)$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(StaincyError)
    async def staincy_error_handler(_request: Request, exc: StaincyError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": exc.code, "message": exc.message},
        )

    for router in ALL_ROUTERS:
        app.include_router(router)

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        container: AppContainer = app.state.container
        await ws_manager.connect(websocket)
        try:
            active_id, active_model = container.provider_registry.get_active_selection()
            backup_id, backup_model = container.provider_registry.get_backup_selection()
            active_status = container.provider_registry.get_public_status(active_id)
            await ws_manager.send_personal(
                websocket,
                "system.connected",
                {
                    "backend_ready": True,
                    "active_provider_id": active_id,
                    "active_model": active_model,
                    "active_is_local": bool(active_status.is_local) if active_status else False,
                    "local_only_mode": container.brain_core.get_local_only_effective(),
                    "backup_provider_id": backup_id,
                    "backup_model": backup_model,
                    "fallback_enabled": container.provider_registry.is_fallback_enabled(),
                    "provider_configured": active_status.is_configured if active_status else False,
                    "voice": container.voice_service.get_status().model_dump(),
                    "recovered_tasks": container.recovered_task_ids,
                },
            )

            while True:
                raw: dict[str, Any] = await websocket.receive_json()
                msg_type = str(raw.get("type") or "")
                payload = raw.get("payload") or {}

                if msg_type == "ping":
                    await ws_manager.send_personal(websocket, "pong", {})

                elif msg_type == "chat.send":
                    text = str(payload.get("message") or "").strip()
                    conv_id = payload.get("conversation_id")
                    req_id = f"req_{uuid.uuid4().hex[:10]}"
                    if not text:
                        await ws_manager.send_personal(
                            websocket,
                            "chat.error",
                            {
                                "conversation_id": conv_id,
                                "request_id": req_id,
                                "code": "empty_message",
                                "error": "Message cannot be empty.",
                            },
                        )
                        continue
                    try:
                        container.orchestrator.start_background_message(
                            conversation_id=conv_id,
                            user_text=text,
                            provider_id=payload.get("provider_id"),
                            model=payload.get("model"),
                            source=str(payload.get("source") or "text"),
                            request_id=req_id,
                        )
                    except Exception as exc:
                        logger.exception("[%s] Failed to dispatch WS chat.send", req_id)
                        await ws_manager.send_personal(
                            websocket,
                            "chat.error",
                            {
                                "conversation_id": conv_id,
                                "request_id": req_id,
                                "code": "dispatch_error",
                                "error": str(exc),
                            },
                        )

                elif msg_type == "chat.stop":
                    conv_id = payload.get("conversation_id")
                    stopped = await container.orchestrator.stop_active_generation(conv_id)
                    await ws_manager.broadcast(
                        "chat.stopped",
                        {"conversation_id": conv_id, "stopped_task_ids": stopped},
                    )

                elif msg_type == "task.approve":
                    task_id = str(payload.get("task_id") or "")
                    approval_id = str(payload.get("approval_id") or "")
                    approved = bool(payload.get("approved", False))
                    if task_id and approval_id:
                        await container.task_manager.resolve_approval(
                            task_id, approval_id, approved=approved
                        )

                elif msg_type == "task.cancel":
                    task_id = str(payload.get("task_id") or "")
                    if task_id:
                        await container.task_manager.cancel_task(task_id)

                elif msg_type == "task.resume":
                    task_id = str(payload.get("task_id") or "")
                    if task_id:
                        existing = container.task_manager.get_task(task_id)
                        if existing is None:
                            await ws_manager.send_personal(
                                websocket,
                                "chat.error",
                                {
                                    "task_id": task_id,
                                    "code": "task_not_found",
                                    "error": f"Task '{task_id}' not found.",
                                },
                            )
                        elif task_id not in container.orchestrator._active_coroutines:
                            container.orchestrator.track_background_task(
                                container.orchestrator.resume_task(task_id),
                                label=f"ws_resume:{task_id}",
                            )

                elif msg_type == "voice.interrupt":
                    await container.voice_service.interrupt()
                    await container.orchestrator.stop_active_generation()

                elif msg_type == "voice.client_state":
                    state_str = str(payload.get("state") or "IDLE")
                    try:
                        vstate = VoiceState(state_str)
                    except ValueError:
                        vstate = VoiceState.IDLE
                    await container.voice_service.set_state(
                        vstate,
                        error=payload.get("error"),
                    )

                elif msg_type == "voice.audio_level":
                    level = float(payload.get("level") or 0.0)
                    await container.voice_service.publish_audio_level(level)

        except WebSocketDisconnect:
            await ws_manager.disconnect(websocket)
        except Exception as exc:
            logger.warning("WebSocket error: %s", exc)
            await ws_manager.disconnect(websocket)

    return app


app = create_app()
