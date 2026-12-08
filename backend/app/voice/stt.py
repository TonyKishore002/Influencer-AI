from __future__ import annotations

import asyncio
import importlib.util
import io
import shutil
import subprocess
import tempfile
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Tuple

import httpx
import numpy as np
import soundfile as sf

from app.core.exceptions import ProviderNotConfiguredError, ProviderRequestError
from app.logging import get_logger
from .models import TranscriptionResult

logger = get_logger("voice.stt")


def decode_audio_bytes_to_wav_16k(audio_bytes: bytes, source_ext: str = ".wav") -> tuple[np.ndarray, int, float]:
    """Decode WAV/FLAC/OGG/WebM audio bytes into mono 16kHz float32 numpy array."""
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != 16000 and len(data) > 0:
            duration = len(data) / float(sr)
            new_len = max(1, int(round(duration * 16000)))
            x_old = np.linspace(0.0, 1.0, len(data), endpoint=False)
            x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
            data = np.interp(x_new, x_old, data).astype(np.float32)
            sr = 16000
        duration = len(data) / float(sr) if sr else 0.0
        return data.astype(np.float32), sr, duration
    except Exception:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("Unsupported audio format and ffmpeg is not installed.")
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / f"input{source_ext or '.webm'}"
            out_path = Path(tmp) / "out.wav"
            in_path.write_bytes(audio_bytes)
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(in_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "wav",
                    str(out_path),
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0 or not out_path.exists():
                err = proc.stderr.decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"ffmpeg audio decode failed: {err}")
            data, sr = sf.read(str(out_path), dtype="float32", always_2d=False)
            duration = len(data) / float(sr) if sr else 0.0
            return data.astype(np.float32), sr, duration


def float32_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class BaseSTTProvider(ABC):
    provider_id: str = "base"

    @abstractmethod
    def check_availability(self) -> Tuple[bool, str]:
        ...

    @abstractmethod
    async def transcribe(
        self,
        audio_samples: Optional[np.ndarray] = None,
        *,
        sample_rate: int = 16000,
        audio_bytes: Optional[bytes] = None,
        filename: str = "audio.wav",
        language: str = "en",
    ) -> TranscriptionResult:
        ...


class FasterWhisperSTTProvider(BaseSTTProvider):
    """Local CPU-friendly Whisper STT via faster-whisper (CTranslate2 int8)."""

    provider_id = "faster_whisper"

    def __init__(self, model_name: str = "tiny.en") -> None:
        self.model_name = model_name
        self._model = None
        self._loaded_name: Optional[str] = None
        self._lock = asyncio.Lock()

    def set_model_name(self, model_name: str) -> None:
        if model_name and model_name != self.model_name:
            self.model_name = model_name
            self._model = None
            self._loaded_name = None

    def check_availability(self) -> Tuple[bool, str]:
        if importlib.util.find_spec("faster_whisper") is None:
            return False, "faster-whisper package is not installed."
        return True, f"faster-whisper ready (CPU int8, model: {self.model_name})"

    def _load_model_sync(self):
        from faster_whisper import WhisperModel

        if self._model is not None and self._loaded_name == self.model_name:
            return self._model
        try:
            self._model = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type="int8",
                local_files_only=True,
            )
        except Exception:
            self._model = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type="int8",
                local_files_only=False,
            )
        self._loaded_name = self.model_name
        return self._model

    async def transcribe(
        self,
        audio_samples: Optional[np.ndarray] = None,
        *,
        sample_rate: int = 16000,
        audio_bytes: Optional[bytes] = None,
        filename: str = "audio.wav",
        language: str = "en",
    ) -> TranscriptionResult:
        if audio_samples is None:
            if not audio_bytes:
                raise ValueError("No audio samples or bytes supplied for transcription.")
            ext = Path(filename).suffix or ".wav"
            audio_samples, sample_rate, duration = await asyncio.to_thread(
                decode_audio_bytes_to_wav_16k, audio_bytes, ext
            )
        else:
            duration = len(audio_samples) / float(sample_rate) if sample_rate else 0.0

        if len(audio_samples) == 0 or duration < 0.08:
            return TranscriptionResult(
                text="",
                language=language,
                duration_seconds=round(duration, 3),
                provider_id=self.provider_id,
                model=self.model_name,
            )

        async with self._lock:
            def _run() -> Tuple[str, str]:
                model = self._load_model_sync()
                lang = None if language in ("", "auto") else language
                segments, info = model.transcribe(
                    audio_samples,
                    language=lang,
                    vad_filter=True,
                    beam_size=1,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
                detected = getattr(info, "language", language) or language
                return text, detected

            text, detected_lang = await asyncio.to_thread(_run)

        return TranscriptionResult(
            text=text,
            language=detected_lang,
            duration_seconds=round(duration, 3),
            provider_id=self.provider_id,
            model=self.model_name,
        )
