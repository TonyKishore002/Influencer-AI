from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent


class AppSettings(BaseSettings):
    """Centralized configuration for STAINCY Phase 1 backend."""

    model_config = SettingsConfigDict(
        env_prefix="STAINCY_",
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "STAINCY"
    app_version: str = "0.1.0"
    environment: str = "development"
    host: str = "127.0.0.1"
    port: int = 8765
    log_level: str = "INFO"

    backend_root: Path = Field(default=BACKEND_ROOT)
    workspace_root: Path = Field(default=PROJECT_ROOT)
    brain_root: Path | None = None
    data_dir: Path = Field(default=BACKEND_ROOT / "data")
    db_path: Path | None = None
    identity_path: Path = Field(default=BACKEND_ROOT / "config" / "identity.yaml")
    log_dir: Path | None = None
    secret_key_path: Path | None = None

    cors_origins: List[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:8765",
            "http://localhost:8765",
            "app://staincy",
            "app://.",
        ]
    )

    # AI Provider defaults (STAINCY Brain local-first)
    default_provider: str = "staincy_brain"
    default_model: str = "llama3.2:3b"
    ai_connect_timeout_seconds: float = 5.0
    ai_first_token_timeout_seconds: float = 75.0
    ai_stream_idle_timeout_seconds: float = 45.0
    ai_request_timeout_seconds: float = 180.0
    ai_max_retries: int = 2
    enable_provider_fallback: bool = False

    # Context & Memory defaults
    max_context_tokens: int = 6000
    memory_retrieval_limit: int = 6
    memory_min_relevance: float = 0.18
    auto_memory_selection: bool = True

    # Voice defaults
    default_stt_provider: str = "faster_whisper"
    default_whisper_model: str = "tiny.en"
    default_tts_provider: str = "browser_speech"
    default_tts_speed: float = 1.0
    mic_permission_granted: bool = True
    camera_permission_granted: bool = False
    screen_permission_granted: bool = False

    # Security / Tool permissions
    permitted_roots: List[Path] = Field(default_factory=list)
    require_approval_for_writes: bool = True
    max_file_read_bytes: int = 128 * 1024

    def resolved_data_dir(self) -> Path:
        return Path(self.data_dir).resolve()

    def resolved_db_path(self) -> Path:
        if self.db_path is not None:
            return Path(self.db_path).resolve()
        return self.resolved_data_dir() / "staincy.db"

    def resolved_log_dir(self) -> Path:
        if self.log_dir is not None:
            return Path(self.log_dir).resolve()
        return self.resolved_data_dir() / "logs"

    def resolved_secret_key_path(self) -> Path:
        if self.secret_key_path is not None:
            return Path(self.secret_key_path).resolve()
        return self.resolved_data_dir() / ".vault.key"

    def resolved_permitted_roots(self) -> List[Path]:
        if self.permitted_roots:
            return [Path(p).resolve() for p in self.permitted_roots]
        return [Path(self.workspace_root).resolve()]

    def resolved_brain_root(self) -> Path:
        if self.brain_root is not None:
            return Path(self.brain_root).resolve()
        return Path(self.workspace_root).resolve() / "staincy_brain"

    def ensure_directories(self) -> None:
        self.resolved_data_dir().mkdir(parents=True, exist_ok=True)
        self.resolved_db_path().parent.mkdir(parents=True, exist_ok=True)
        self.resolved_log_dir().mkdir(parents=True, exist_ok=True)
        self.resolved_secret_key_path().parent.mkdir(parents=True, exist_ok=True)
        Path(self.identity_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    settings = AppSettings()
    settings.ensure_directories()
    return settings
