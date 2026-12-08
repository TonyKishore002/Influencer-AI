from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Dict, List, Optional

import numpy as np

from app.ai import ProviderRegistry
from app.core.exceptions import PermissionDeniedError
from app.database import DatabaseManager
from app.logging import get_logger
from app.security import PermissionManager
from .audio import AudioDeviceManager, PushToTalkRecorder
from .models import (
    AudioDevice,
    TTSResult,
    TranscriptionResult,
    VoiceSettings,
    VoiceState,
    VoiceStatusPayload,
)
from .stt import BaseSTTProvider, FasterWhisperSTTProvider
from .tts import (
    BaseTTSProvider,
    BrowserSpeechTTSProvider,
    PiperTTSProvider,
    WindowsSAPITTSProvider,
)
from .wakeword import OptionalOpenWakeWordDetector

logger = get_logger("voice")

VoiceEventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


class VoiceService:
    """Coordinates voice state machine, push-to-talk capture, STT, TTS, and interruption."""

    SETTINGS_KEY = "voice.settings"

    def __init__(
        self,
        *,
        db: DatabaseManager,
        permissions: PermissionManager,
        provider_registry: ProviderRegistry,
        default_settings: Optional[VoiceSettings] = None,
    ) -> None:
        self.db = db
        self.permissions = permissions
        self.provider_registry = provider_registry
        self._default_settings = default_settings or VoiceSettings()

        self.state: VoiceState = VoiceState.IDLE
        self.audio_level: float = 0.0
        self.last_error: Optional[str] = None
        self.last_transcript: str = ""

        self.device_manager = AudioDeviceManager()
        self.recorder = PushToTalkRecorder()
        self.wake_word = OptionalOpenWakeWordDetector()
        self._broadcaster: Optional[VoiceEventCallback] = None
        self._speech_task: Optional[asyncio.Task[Any]] = None

        cfg = self.get_settings()
        self._stt_providers: Dict[str, BaseSTTProvider] = {
            "faster_whisper": FasterWhisperSTTProvider(model_name=cfg.whisper_model),
        }
        self._tts_providers: Dict[str, BaseTTSProvider] = {
            "browser_speech": BrowserSpeechTTSProvider(),
            "windows_sapi": WindowsSAPITTSProvider(),
            "piper": PiperTTSProvider(lambda: self.get_settings().piper_model_path),
        }

    def set_broadcaster(self, broadcaster: VoiceEventCallback) -> None:
        self._broadcaster = broadcaster

    def register_stt_provider(self, provider: BaseSTTProvider) -> None:
        self._stt_providers[provider.provider_id] = provider

    def register_tts_provider(self, provider: BaseTTSProvider) -> None:
        self._tts_providers[provider.provider_id] = provider

    async def _emit(self, event_name: str, payload: dict[str, Any]) -> None:
        if self._broadcaster is not None:
            try:
                await self._broadcaster(event_name, payload)
            except Exception as exc:
                logger.debug("Voice event emit skipped (%s)", exc)

    async def set_state(self, new_state: VoiceState, *, error: Optional[str] = None) -> None:
        self.state = new_state
        if new_state == VoiceState.ERROR:
            self.last_error = error
        elif new_state in (VoiceState.IDLE, VoiceState.LISTENING, VoiceState.SPEAKING):
            self.last_error = None
        if new_state == VoiceState.IDLE:
            self.audio_level = 0.0
        await self._emit(
            "voice.state",
            {
                "state": self.state.value,
                "audio_level": self.audio_level,
                "error": self.last_error,
            },
        )

    async def publish_audio_level(self, level: float) -> None:
        self.audio_level = max(0.0, min(1.0, float(level)))
        await self._emit(
            "voice.audio_level",
            {"state": self.state.value, "level": self.audio_level},
        )

    def get_settings(self) -> VoiceSettings:
        raw = self.db.get_setting(self.SETTINGS_KEY)
        if not isinstance(raw, dict):
            return self._default_settings.model_copy()
        merged = self._default_settings.model_dump()
        merged.update(raw)
        if merged.get("stt_provider") not in ("faster_whisper",):
            merged["stt_provider"] = "faster_whisper"
        if merged.get("tts_provider") not in ("browser_speech", "windows_sapi", "piper"):
            merged["tts_provider"] = "browser_speech"
        return VoiceSettings(**merged)

    def update_settings(self, patch: Dict[str, Any]) -> VoiceSettings:
        current = self.get_settings().model_dump()
        for k, v in patch.items():
            if k in current and v is not None:
                current[k] = v
        updated = VoiceSettings(**current)
        self.db.set_setting(self.SETTINGS_KEY, updated.model_dump())
        fw = self._stt_providers.get("faster_whisper")
        if isinstance(fw, FasterWhisperSTTProvider):
            fw.set_model_name(updated.whisper_model)
        return updated

    def list_devices(self) -> List[AudioDevice]:
        return self.device_manager.list_devices()

    def get_stt_provider(self, provider_id: Optional[str] = None) -> BaseSTTProvider:
        pid = provider_id or self.get_settings().stt_provider
        return self._stt_providers.get(pid) or self._stt_providers["faster_whisper"]

    def get_tts_provider(self, provider_id: Optional[str] = None) -> BaseTTSProvider:
        pid = provider_id or self.get_settings().tts_provider
        return self._tts_providers.get(pid) or self._tts_providers["browser_speech"]

    def list_providers_info(self) -> dict[str, Any]:
        stt_list = []
        for pid, p in self._stt_providers.items():
            ok, detail = p.check_availability()
            stt_list.append({"id": pid, "available": ok, "detail": detail})
        tts_list = []
        for pid, p in self._tts_providers.items():
            ok, detail = p.check_availability()
            tts_list.append(
                {
                    "id": pid,
                    "available": ok,
                    "detail": detail,
                    "voices": p.list_voices(),
                }
            )
        ww_ok, ww_detail = self.wake_word.is_available()
        return {
            "stt": stt_list,
            "tts": tts_list,
            "wake_word": {"available": ww_ok, "detail": ww_detail},
        }

    def get_status(self) -> VoiceStatusPayload:
        settings = self.get_settings()
        stt_ok, stt_detail = self.get_stt_provider(settings.stt_provider).check_availability()
        tts_ok, tts_detail = self.get_tts_provider(settings.tts_provider).check_availability()
        return VoiceStatusPayload(
            state=self.state,
            audio_level=self.audio_level,
            last_error=self.last_error,
            last_transcript=self.last_transcript,
            stt_available=stt_ok,
            stt_detail=stt_detail,
            tts_available=tts_ok,
            tts_detail=tts_detail,
            settings=settings,
        )

    def _require_mic_permission(self) -> None:
        if not self.permissions.get_policy().microphone_enabled:
            raise PermissionDeniedError("Microphone access is disabled in STAINCY privacy permissions.")

    async def start_listening(self, *, on_auto_stop=None) -> VoiceStatusPayload:
        self._require_mic_permission()
        settings = self.get_settings()
        loop = asyncio.get_running_loop()

        async def _vad_stop() -> None:
            if on_auto_stop:
                await on_auto_stop()

        try:
            self.recorder.start(
                loop=loop,
                device_index=settings.input_device_index,
                on_level=self.publish_audio_level,
                vad_enabled=settings.vad_enabled,
                vad_silence_ms=settings.vad_silence_ms,
                on_vad_end=_vad_stop if on_auto_stop else None,
            )
            await self.set_state(VoiceState.LISTENING)
        except Exception as exc:
            await self.set_state(VoiceState.ERROR, error=f"Microphone error: {exc}")
            raise
        return self.get_status()

    async def stop_listening_and_transcribe(self) -> TranscriptionResult:
        settings = self.get_settings()
        samples: np.ndarray = self.recorder.stop()
        await self.publish_audio_level(0.0)
        return await self.transcribe_input(
            audio_samples=samples,
            sample_rate=self.recorder.SAMPLE_RATE,
            language=settings.stt_language,
        )

    async def transcribe_input(
        self,
        *,
        audio_samples: Optional[np.ndarray] = None,
        sample_rate: int = 16000,
        audio_bytes: Optional[bytes] = None,
        filename: str = "audio.wav",
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        self._require_mic_permission()
        settings = self.get_settings()
        stt = self.get_stt_provider(settings.stt_provider)
        await self.set_state(VoiceState.TRANSCRIBING)
        try:
            result = await stt.transcribe(
                audio_samples=audio_samples,
                sample_rate=sample_rate,
                audio_bytes=audio_bytes,
                filename=filename,
                language=language or settings.stt_language,
            )
            self.last_transcript = result.text
            await self._emit("voice.transcript", result.model_dump())
            await self.set_state(VoiceState.IDLE)
            return result
        except Exception as exc:
            await self.set_state(VoiceState.ERROR, error=f"Transcription failed: {exc}")
            raise

    async def speak(self, text: str) -> TTSResult:
        clean = (text or "").strip()
        if not clean:
            return TTSResult(provider_id=self.get_settings().tts_provider, mode="client_speech", text="")

        settings = self.get_settings()
        tts = self.get_tts_provider(settings.tts_provider)
        await self.set_state(VoiceState.SPEAKING)
        try:
            res = await tts.synthesize(
                clean,
                voice=settings.tts_voice,
                speed=settings.tts_speed,
                pitch=settings.tts_pitch,
            )
            if res.mode == "client_speech":
                await self._emit(
                    "voice.speak_command",
                    {
                        "text": res.text,
                        "voice": res.voice,
                        "speed": res.speed,
                        "pitch": res.pitch,
                    },
                )
            elif res.mode == "audio_bytes" and res.audio_bytes:
                completed = await self.recorder.play_wav_bytes(
                    res.audio_bytes,
                    device_index=settings.output_device_index,
                    on_level=self.publish_audio_level,
                )
                if not completed:
                    await self.set_state(VoiceState.INTERRUPTED)
                    await asyncio.sleep(0.1)
                await self.set_state(VoiceState.IDLE)
            return res
        except Exception as exc:
            await self.set_state(VoiceState.ERROR, error=f"Speech synthesis failed: {exc}")
            raise

    async def interrupt(self) -> VoiceStatusPayload:
        if self.recorder.is_recording:
            self.recorder.stop()
        self.recorder.stop_playback()
        if self._speech_task and not self._speech_task.done():
            self._speech_task.cancel()
        await self.publish_audio_level(0.0)
        await self.set_state(VoiceState.INTERRUPTED)
        await self._emit("voice.interrupt", {"state": VoiceState.INTERRUPTED.value})
        await self.set_state(VoiceState.IDLE)
        return self.get_status()
