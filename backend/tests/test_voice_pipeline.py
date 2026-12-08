from __future__ import annotations

import asyncio

import numpy as np
import pytest

from app.core.container import AppContainer
from app.core.exceptions import PermissionDeniedError
from app.voice import VoiceState
from app.voice.stt import decode_audio_bytes_to_wav_16k, float32_to_wav_bytes


def test_voice_permission_and_state_machine(temp_settings) -> None:
    async def _run() -> None:
        container = AppContainer.create(temp_settings, prefer_dpapi=False)
        try:
            vs = container.voice_service
            assert vs.state == VoiceState.IDLE

            container.permissions.update_policy({"microphone_enabled": False})
            with pytest.raises(PermissionDeniedError):
                await vs.start_listening()

            with pytest.raises(PermissionDeniedError):
                await vs.transcribe_input(audio_samples=np.zeros(1600, dtype=np.float32))

            container.permissions.update_policy({"microphone_enabled": True})

            tone = 0.1 * np.sin(2 * np.pi * 440.0 * np.arange(8000) / 16000.0).astype(np.float32)
            wav_bytes = float32_to_wav_bytes(tone, 16000)
            decoded, sr, dur = decode_audio_bytes_to_wav_16k(wav_bytes, ".wav")
            assert sr == 16000
            assert 0.45 <= dur <= 0.55
            assert len(decoded) == 8000

            res = await vs.transcribe_input(audio_bytes=wav_bytes, filename="tone.wav")
            assert res.provider_id == "faster_whisper"
            assert vs.state == VoiceState.IDLE

            tts_res = await vs.speak("Hello from STAINCY voice system.")
            assert tts_res.mode == "client_speech"
            assert vs.state == VoiceState.SPEAKING

            status = await vs.interrupt()
            assert status.state == VoiceState.IDLE
        finally:
            container.shutdown()

    asyncio.run(_run())
