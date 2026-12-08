from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator, Optional

from .models import (
    AIRequest,
    AIResponse,
    AIStreamChunk,
    ConnectionTestResult,
    ProviderCapabilities,
    ProviderConfig,
)


class BaseAIProvider(ABC):
    """Unified abstraction across heterogeneous online and optional local AI APIs."""

    def __init__(self, config: ProviderConfig, api_key: Optional[str] = None) -> None:
        self.config = config
        self.api_key = api_key

    @property
    def provider_id(self) -> str:
        return self.config.id

    def is_configured(self) -> bool:
        if not self.config.enabled:
            return False
        if self.config.requires_api_key:
            return bool(self.api_key and self.api_key.strip())
        return True

    def get_capabilities(self, model: Optional[str] = None) -> ProviderCapabilities:
        """Detect effective provider/model capabilities from configured catalog specs."""
        target_id = (model or self.config.default_model or "").strip()
        spec = next((m for m in self.config.available_models if m.id == target_id), None)
        return ProviderCapabilities(
            supports_text=True,
            supports_streaming=spec.supports_streaming if spec is not None else True,
            supports_tools=spec.supports_tools if spec is not None else True,
            supports_conversation_context=True,
            supports_system_prompt=True,
            supports_usage_tracking=True,
        )

    @abstractmethod
    async def generate(self, request: AIRequest) -> AIResponse:
        ...

    @abstractmethod
    async def generate_stream(self, request: AIRequest) -> AsyncIterator[AIStreamChunk]:
        ...

    @abstractmethod
    async def test_connection(self) -> ConnectionTestResult:
        ...
