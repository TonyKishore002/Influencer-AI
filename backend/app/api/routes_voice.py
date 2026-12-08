from __future__ import annotations

import base64
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.core.container import AppContainer
from app.core.exceptions import PermissionDeniedError, ProviderNotConfiguredError, ProviderRequestError
from app.voice import VoiceState
from .deps import get_container

router = APIRouter(prefix="/api/voice", tags=["voice"])


class UpdateVoiceSettingsRequest(BaseModel):
    stt_provider: Optional[str] = None
    whisper_model: Optional[str] = None
    stt_language: Optional[str] = None
    tts_provider: Optional[str] = None
    tts_voice: Optional[str] = None
    tts_speed: Optional[float] = None
    tts_pitch: Optional[float] = None
    auto_speak_responses: Optional[bool] = None
    push_to_talk: Optional[bool] = None
    vad_enabled: Optional[bool] = None
    vad_silence_ms: Optional[int] = None
    input_device_index: Optional[int] = None
    output_device_index: Optional[int] = None
    piper_model_path: Optional[str] = None
    wake_word_enabled: Optional[bool] = None


class SpeakRequest(BaseModel):
    text: str
    return_audio_base64: bool = False


class VoiceStateReportRequest(BaseModel):
    state: VoiceState
    error: Optional[str] = None


class ListenStartRequest(BaseModel):
    conversation_id: Optional[str] = None


@router.get("/status")
async def voice_status(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    return container.voice_service.get_status().model_dump()


@router.get("/devices")
async def list_audio_devices(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    devices = container.voice_service.list_devices()
    return {"devices": [d.model_dump() for d in devices]}


@router.get("/providers")
async def list_voice_providers(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    return container.voice_service.list_providers_info()


@router.patch("/settings")
async def update_voice_settings(
    body: UpdateVoiceSettingsRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    updated = container.voice_service.update_settings(body.model_dump(exclude_none=True))
    return {
        "settings": updated.model_dump(),
        "status": container.voice_service.get_status().model_dump(),
    }


@router.post("/state")
async def report_voice_state(
    body: VoiceStateReportRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    await container.voice_service.set_state(body.state, error=body.error)
    return container.voice_service.get_status().model_dump()


@router.post("/listen/start")
async def start_listening(
    body: ListenStartRequest | None = None,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    conv_id = body.conversation_id if body else None

    async def _on_vad_auto_stop() -> None:
        tr = await container.voice_service.stop_listening_and_transcribe()
        if tr.text.strip():
            await container.orchestrator.handle_user_message(
                conversation_id=conv_id,
                user_text=tr.text,
                source="voice",
            )

    try:
        status = await container.voice_service.start_listening(on_auto_stop=_on_vad_auto_stop)
        return status.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=exc.message) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/listen/stop")
async def stop_listening(
    send_to_chat: bool = False,
    conversation_id: Optional[str] = None,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    try:
        result = await container.voice_service.stop_listening_and_transcribe()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=exc.message) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    task_dump = None
    if send_to_chat and result.text.strip():
        container.orchestrator.start_background_message(
            conversation_id=conversation_id,
            user_text=result.text,
            source="voice",
        )
    return {
        "transcript": result.model_dump(),
        "status": container.voice_service.get_status().model_dump(),
        "task": task_dump,
    }


@router.post("/transcribe")
async def transcribe_audio_file(
    file: UploadFile = File(...),
    send_to_chat: bool = Form(default=False),
    conversation_id: Optional[str] = Form(default=None),
    language: Optional[str] = Form(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    audio_bytes = await file.read()
    try:
        result = await container.voice_service.transcribe_input(
            audio_bytes=audio_bytes,
            filename=file.filename or "recording.webm",
            language=language,
        )
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=exc.message) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Transcription failed: {exc}") from exc

    dispatched = False
    if send_to_chat and result.text.strip():
        container.orchestrator.start_background_message(
            conversation_id=conversation_id,
            user_text=result.text,
            source="voice",
        )
        dispatched = True

    return {
        "transcript": result.model_dump(),
        "dispatched_to_chat": dispatched,
        "status": container.voice_service.get_status().model_dump(),
    }


@router.post("/speak")
async def speak_text(
    body: SpeakRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    try:
        if body.return_audio_base64:
            settings = container.voice_service.get_settings()
            tts = container.voice_service.get_tts_provider(settings.tts_provider)
            await container.voice_service.set_state(VoiceState.SPEAKING)
            res = await tts.synthesize(
                body.text,
                voice=settings.tts_voice,
                speed=settings.tts_speed,
                pitch=settings.tts_pitch,
            )
            payload = {
                "provider_id": res.provider_id,
                "mode": res.mode,
                "text": res.text,
                "mime_type": res.mime_type,
                "voice": res.voice,
                "speed": res.speed,
                "pitch": res.pitch,
                "audio_base64": base64.b64encode(res.audio_bytes).decode("ascii")
                if res.audio_bytes
                else None,
            }
            if res.mode == "client_speech":
                await container.voice_service._emit(
                    "voice.speak_command",
                    {
                        "text": res.text,
                        "voice": res.voice,
                        "speed": res.speed,
                        "pitch": res.pitch,
                    },
                )
            else:
                await container.voice_service.set_state(VoiceState.IDLE)
            return payload

        res = await container.voice_service.speak(body.text)
        return {
            "provider_id": res.provider_id,
            "mode": res.mode,
            "text": res.text,
            "mime_type": res.mime_type,
            "voice": res.voice,
            "speed": res.speed,
            "pitch": res.pitch,
        }
    except (ProviderNotConfiguredError, ProviderRequestError) as exc:
        await container.voice_service.set_state(VoiceState.ERROR, error=exc.message)
        raise HTTPException(status_code=400, detail=exc.message) from exc


@router.post("/interrupt")
async def interrupt_voice(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    status = await container.voice_service.interrupt()
    await container.orchestrator.stop_active_generation()
    return status.model_dump()
