from __future__ import annotations

import asyncio
import base64
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

from app.core.exceptions import ProviderNotConfiguredError, ProviderRequestError
from app.logging import get_logger
from .models import TTSResult

logger = get_logger("voice.tts")


class BaseTTSProvider(ABC):
    provider_id: str = "base"

    @abstractmethod
    def check_availability(self) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def list_voices(self) -> List[Dict[str, str]]:
        ...

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        *,
        voice: str = "",
        speed: float = 1.0,
        pitch: float = 1.0,
    ) -> TTSResult:
        ...


class BrowserSpeechTTSProvider(BaseTTSProvider):
    """Coordinates TTS via Electron/Chromium Web Speech API (window.speechSynthesis)."""

    provider_id = "browser_speech"

    def check_availability(self) -> Tuple[bool, str]:
        return True, "Electron Web Speech synthesis ready (uses system voices in desktop window)"

    def list_voices(self) -> List[Dict[str, str]]:
        return [
            {"id": "auto-female", "name": "System Default Female / Natural", "lang": "en"},
            {"id": "Microsoft Zira Desktop", "name": "Microsoft Zira Desktop", "lang": "en-US"},
            {"id": "Microsoft Aria Online (Natural)", "name": "Microsoft Aria Online", "lang": "en-US"},
        ]

    async def synthesize(
        self,
        text: str,
        *,
        voice: str = "",
        speed: float = 1.0,
        pitch: float = 1.0,
    ) -> TTSResult:
        return TTSResult(
            provider_id=self.provider_id,
            mode="client_speech",
            text=text,
            voice=voice,
            speed=speed,
            pitch=pitch,
        )


class WindowsSAPITTSProvider(BaseTTSProvider):
    """Windows SAPI TTS producing WAV bytes cleanly via System.Speech / win32com."""

    provider_id = "windows_sapi"

    def __init__(self) -> None:
        self._cached_probe: Optional[Tuple[bool, List[Dict[str, str]], str]] = None

    def _probe_sapi_voices(self) -> Tuple[bool, List[Dict[str, str]], str]:
        if self._cached_probe is not None:
            return self._cached_probe
        if sys.platform != "win32":
            self._cached_probe = (False, [], "Windows SAPI is only supported on Windows.")
            return self._cached_probe
        try:
            import win32com.client

            sp = win32com.client.Dispatch("SAPI.SpVoice")
            voices = []
            for v in sp.GetVoices():
                desc = v.GetDescription()
                voices.append({"id": desc, "name": desc, "lang": "en"})
            if not voices:
                self._cached_probe = (
                    False,
                    [],
                    "No Windows SAPI voices installed or accessible in current environment.",
                )
            else:
                self._cached_probe = (True, voices, f"Windows SAPI ready ({len(voices)} voices)")
            return self._cached_probe
        except Exception as exc:
            self._cached_probe = (False, [], f"Windows SAPI unavailable in current environment: {exc}")
            return self._cached_probe

    def check_availability(self) -> Tuple[bool, str]:
        ok, _, detail = self._probe_sapi_voices()
        return ok, detail

    def list_voices(self) -> List[Dict[str, str]]:
        _, voices, _ = self._probe_sapi_voices()
        return voices

    def _synthesize_wav_sync(self, text: str, voice: str, speed: float) -> bytes:
        import win32com.client

        sp = win32com.client.Dispatch("SAPI.SpVoice")
        if voice:
            for v in sp.GetVoices():
                if voice.lower() in v.GetDescription().lower():
                    sp.Voice = v
                    break
        # SAPI rate is -10..+10 (0 is normal 1.0x)
        rate = max(-10, min(10, int(round((speed - 1.0) * 10))))
        sp.Rate = rate

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "sapi_out.wav"
            stream = win32com.client.Dispatch("SAPI.SpFileStream")
            # SSFMCreateForWrite = 3
            stream.Open(str(wav_path), 3, False)
            sp.AudioOutputStream = stream
            sp.Speak(text)
            stream.Close()
            return wav_path.read_bytes()

    async def synthesize(
        self,
        text: str,
        *,
        voice: str = "",
        speed: float = 1.0,
        pitch: float = 1.0,
    ) -> TTSResult:
        ok, _, detail = self._probe_sapi_voices()
        if not ok:
            raise ProviderNotConfiguredError(self.provider_id, detail)
        wav_bytes = await asyncio.to_thread(self._synthesize_wav_sync, text, voice, speed)
        return TTSResult(
            provider_id=self.provider_id,
            mode="audio_bytes",
            text=text,
            audio_bytes=wav_bytes,
            mime_type="audio/wav",
            voice=voice,
            speed=speed,
            pitch=pitch,
        )


class PiperTTSProvider(BaseTTSProvider):
    """Local neural ONNX TTS via piper-tts when a .onnx voice model path is provided."""

    provider_id = "piper"

    def __init__(self, get_model_path_fn) -> None:
        self._get_model_path = get_model_path_fn

    def check_availability(self) -> Tuple[bool, str]:
        if importlib.util.find_spec("piper") is None:
            return False, "piper-tts package is not installed."
        model_path = (self._get_model_path() or "").strip()
        if not model_path or not Path(model_path).exists():
            return False, "No Piper .onnx voice model configured on disk."
        return True, f"Piper TTS ready ({Path(model_path).name})"

    def list_voices(self) -> List[Dict[str, str]]:
        model_path = (self._get_model_path() or "").strip()
        if model_path and Path(model_path).exists():
            name = Path(model_path).stem
            return [{"id": model_path, "name": name, "lang": "en"}]
        return []

    def _synthesize_sync(self, text: str, model_path: str, speed: float) -> bytes:
        from piper import PiperVoice
        from piper.config import SynthesisConfig

        voice_obj = PiperVoice.load(model_path)
        length_scale = max(0.5, min(2.0, 1.0 / max(0.5, speed)))
        syn_cfg = SynthesisConfig(length_scale=length_scale)
        buf = tempfile.SpooledTemporaryFile()
        with wave.open(buf, "wb") as wav_file:
            voice_obj.synthesize_wav(text, wav_file, syn_config=syn_cfg)
        buf.seek(0)
        return buf.read()

    async def synthesize(
        self,
        text: str,
        *,
        voice: str = "",
        speed: float = 1.0,
        pitch: float = 1.0,
    ) -> TTSResult:
        model_path = (voice or self._get_model_path() or "").strip()
        if not model_path or not Path(model_path).exists():
            raise ProviderNotConfiguredError(
                self.provider_id, "Piper .onnx model file is not configured or missing."
            )
        wav_bytes = await asyncio.to_thread(self._synthesize_sync, text, model_path, speed)
        return TTSResult(
            provider_id=self.provider_id,
            mode="audio_bytes",
            text=text,
            audio_bytes=wav_bytes,
            mime_type="audio/wav",
            voice=Path(model_path).stem,
            speed=speed,
            pitch=pitch,
        )
