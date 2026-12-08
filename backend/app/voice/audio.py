from __future__ import annotations

import asyncio
import io
import time
from typing import Awaitable, Callable, List, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
import webrtcvad

from app.logging import get_logger
from .models import AudioDevice

logger = get_logger("voice.audio")

AudioLevelCallback = Callable[[float], Awaitable[None]]
AutoStopCallback = Callable[[], Awaitable[None]]


class AudioDeviceManager:
    """Enumerates real system microphones and speakers via sounddevice."""

    def list_devices(self) -> List[AudioDevice]:
        try:
            devices = sd.query_devices()
            default_in, default_out = sd.default.device
        except Exception as exc:
            logger.warning("Failed querying audio devices: %s", exc)
            return []

        result: List[AudioDevice] = []
        for idx, d in enumerate(devices):
            result.append(
                AudioDevice(
                    index=idx,
                    name=str(d.get("name", f"Device {idx}")),
                    max_input_channels=int(d.get("max_input_channels", 0)),
                    max_output_channels=int(d.get("max_output_channels", 0)),
                    default_samplerate=float(d.get("default_samplerate", 16000.0)),
                    is_default_input=(idx == default_in),
                    is_default_output=(idx == default_out),
                )
            )
        return result


class PushToTalkRecorder:
    """Explicit-consent microphone capture with real RMS levels and optional webrtcvad auto-stop."""

    SAMPLE_RATE = 16000
    FRAME_MS = 30
    FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)

    def __init__(self) -> None:
        self._stream: Optional[sd.InputStream] = None
        self._frames: List[np.ndarray] = []
        self._recording = False
        self._last_level_ts = 0.0
        self._speech_detected = False
        self._silence_ms = 0
        self._vad = webrtcvad.Vad(2)
        self._playback_stop_event = asyncio.Event()

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start(
        self,
        *,
        loop: asyncio.AbstractEventLoop,
        device_index: Optional[int] = None,
        on_level: Optional[AudioLevelCallback] = None,
        vad_enabled: bool = False,
        vad_silence_ms: int = 1400,
        on_vad_end: Optional[AutoStopCallback] = None,
    ) -> None:
        if self._recording:
            return
        self._frames = []
        self._speech_detected = False
        self._silence_ms = 0
        self._last_level_ts = 0.0
        vad_triggered = False

        def _callback(indata: np.ndarray, frames_count: int, _time_info, status) -> None:
            nonlocal vad_triggered
            if status:
                logger.debug("Audio input status: %s", status)
            mono = indata[:, 0].copy()
            self._frames.append(mono)

            rms = float(np.sqrt(np.mean(np.square(mono)))) if len(mono) else 0.0
            normalized = min(1.0, rms * 6.5)

            now = time.monotonic()
            if on_level and (now - self._last_level_ts >= 0.05):
                self._last_level_ts = now
                asyncio.run_coroutine_threadsafe(on_level(round(normalized, 3)), loop)

            if vad_enabled and not vad_triggered and on_vad_end:
                pcm16 = (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                try:
                    is_speech = self._vad.is_speech(pcm16, self.SAMPLE_RATE)
                except Exception:
                    is_speech = normalized > 0.08
                if is_speech:
                    self._speech_detected = True
                    self._silence_ms = 0
                elif self._speech_detected:
                    self._silence_ms += self.FRAME_MS
                    if self._silence_ms >= vad_silence_ms:
                        vad_triggered = True
                        asyncio.run_coroutine_threadsafe(on_vad_end(), loop)

        self._stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=self.FRAME_SAMPLES,
            device=device_index,
            callback=_callback,
        )
        self._stream.start()
        self._recording = True

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                logger.debug("Error closing audio input stream: %s", exc)
            self._stream = None
        self._recording = False
        if not self._frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self._frames).astype(np.float32)

    async def play_wav_bytes(
        self,
        wav_bytes: bytes,
        *,
        device_index: Optional[int] = None,
        on_level: Optional[AudioLevelCallback] = None,
    ) -> bool:
        """Play WAV bytes on selected output device with real level callbacks; returns False if interrupted."""
        self._playback_stop_event.clear()
        data, sr = await asyncio.to_thread(sf.read, io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
        if data.ndim > 1:
            mono = np.mean(data, axis=1)
        else:
            mono = data
        total_samples = len(data)
        if total_samples == 0:
            return True

        sd.play(data, samplerate=sr, device=device_index)
        chunk_size = max(1, int(sr * 0.05))
        pos = 0
        interrupted = False
        try:
            while pos < total_samples:
                if self._playback_stop_event.is_set():
                    sd.stop()
                    interrupted = True
                    break
                segment = mono[pos : pos + chunk_size]
                rms = float(np.sqrt(np.mean(np.square(segment)))) if len(segment) else 0.0
                if on_level:
                    await on_level(round(min(1.0, rms * 5.0), 3))
                pos += chunk_size
                await asyncio.sleep(0.05)
        finally:
            if on_level:
                await on_level(0.0)
        return not interrupted

    def stop_playback(self) -> None:
        self._playback_stop_event.set()
        try:
            sd.stop()
        except Exception:
            pass
