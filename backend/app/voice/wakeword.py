from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from typing import Tuple

from app.logging import get_logger

logger = get_logger("voice.wakeword")


class BaseWakeWordDetector(ABC):
    """Architectural hook for optional wake-word detection without redesigning VoiceService."""

    @abstractmethod
    def is_available(self) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def start(self) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...


class OptionalOpenWakeWordDetector(BaseWakeWordDetector):
    """Optional wake-word hook backed by openwakeword when explicitly enabled by user consent."""

    def __init__(self) -> None:
        self._running = False

    def is_available(self) -> Tuple[bool, str]:
        if importlib.util.find_spec("openwakeword") is not None:
            return True, "openwakeword package available (optional, disabled by default)"
        return False, "openwakeword package not installed"

    def start(self) -> None:
        self._running = True
        logger.info("Wake-word detector hook initialized (passive wake-word listening remains opt-in)")

    def stop(self) -> None:
        self._running = False
