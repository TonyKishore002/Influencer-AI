from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class VoiceState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    RESPONDING = "RESPONDING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"
    ERROR = "ERROR"


class AudioDevice(BaseModel):
    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    is_default_input: bool = False
    is_default_output: bool = False


class VoiceSettings(BaseModel):
    stt_provider: str = "faster_whisper"
    whisper_model: str = "tiny.en"
    stt_language: str = "en"
    tts_provider: str = "browser_speech"
    tts_voice: str = ""
    tts_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    tts_pitch: float = Field(default=1.0, ge=0.5, le=2.0)
    auto_speak_responses: bool = True
    push_to_talk: bool = True
    vad_enabled: bool = False
    vad_silence_ms: int = Field(default=1400, ge=400, le=5000)
    input_device_index: Optional[int] = None
    output_device_index: Optional[int] = None
    piper_model_path: str = ""
    wake_word_enabled: bool = False


class TranscriptionResult(BaseModel):
    text: str
    language: str = "en"
    duration_seconds: float = 0.0
    provider_id: str = ""
    model: str = ""


class TTSResult(BaseModel):
    provider_id: str
    mode: str  # "audio_bytes" | "client_speech"
    text: str
    audio_bytes: Optional[bytes] = Field(default=None, exclude=True)
    mime_type: str = "audio/wav"
    voice: str = ""
    speed: float = 1.0
    pitch: float = 1.0


class VoiceStatusPayload(BaseModel):
    state: VoiceState
    audio_level: float = 0.0
    last_error: Optional[str] = None
    last_transcript: str = ""
    stt_available: bool = True
    stt_detail: str = ""
    tts_available: bool = True
    tts_detail: str = ""
    settings: VoiceSettings
