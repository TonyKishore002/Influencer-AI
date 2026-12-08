from __future__ import annotations

import time
from typing import TYPE_CHECKING, AsyncIterator, Optional

from app.ai.base import BaseAIProvider
from app.ai.models import (
    AIRequest,
    AIResponse,
    AIStreamChunk,
    ConnectionTestResult,
    ProviderCapabilities,
    ProviderConfig,
)
from app.core.exceptions import ProviderNotConfiguredError

if TYPE_CHECKING:
    from .core import BrainCore


class BrainLocalProvider(BaseAIProvider):
    """AI provider adapter integrating STAINCY Brain's local inference runtime cleanly into ProviderRegistry."""

    def __init__(
        self,
        config: ProviderConfig,
        api_key: Optional[str] = None,
        *,
        brain_core: Optional[BrainCore] = None,
    ) -> None:
        super().__init__(config, api_key)
        self.brain_core = brain_core

    def is_configured(self) -> bool:
        return bool(self.config.enabled and self.brain_core is not None)

    def _effective_model(self, model: Optional[str] = None) -> str:
        raw = (model or "").strip()
        if raw and raw not in ("staincy_brain", "default"):
            return raw
        if self.brain_core is not None:
            return self.brain_core.get_inference_config().active_model
        return self.config.default_model

    def get_capabilities(self, model: Optional[str] = None) -> ProviderCapabilities:
        target = self._effective_model(model)
        if self.brain_core is not None:
            cached = self.brain_core.runtime._capability_cache.get(target)
            if cached is not None and cached[1].supports_tools is not None:
                return ProviderCapabilities(
                    supports_text=True,
                    supports_streaming=True,
                    supports_tools=bool(cached[1].supports_tools),
                    supports_conversation_context=True,
                    supports_system_prompt=True,
                    supports_usage_tracking=True,
                )
        spec = next((m for m in self.config.available_models if m.id == target), None)
        if spec is not None:
            return ProviderCapabilities(
                supports_text=True,
                supports_streaming=spec.supports_streaming,
                supports_tools=spec.supports_tools,
                supports_conversation_context=True,
                supports_system_prompt=True,
                supports_usage_tracking=True,
            )
        if self.brain_core is not None:
            cat_hit = next((c for c in self.brain_core.catalog() if c.ollama_tag == target or c.model_id == target), None)
            if cat_hit is not None:
                return ProviderCapabilities(
                    supports_text=True,
                    supports_streaming=cat_hit.supports_streaming,
                    supports_tools=cat_hit.supports_tools,
                    supports_conversation_context=True,
                    supports_system_prompt=True,
                    supports_usage_tracking=True,
                )
        return super().get_capabilities(target)

    async def generate(self, request: AIRequest) -> AIResponse:
        if not self.config.enabled:
            raise ProviderNotConfiguredError(self.provider_id, "STAINCY Brain provider is disabled.")
        if self.brain_core is None:
            raise ProviderNotConfiguredError(self.provider_id, "STAINCY Brain subsystem is not initialized.")
        effective_model = self._effective_model(request.model)
        req = request.model_copy(update={"model": effective_model})
        return await self.brain_core.generate_local(req)

    async def generate_stream(self, request: AIRequest) -> AsyncIterator[AIStreamChunk]:
        if not self.config.enabled:
            raise ProviderNotConfiguredError(self.provider_id, "STAINCY Brain provider is disabled.")
        if self.brain_core is None:
            raise ProviderNotConfiguredError(self.provider_id, "STAINCY Brain subsystem is not initialized.")
        effective_model = self._effective_model(request.model)
        req = request.model_copy(update={"model": effective_model})
        async for chunk in self.brain_core.generate_local_stream(req):
            yield chunk

    async def test_connection(self) -> ConnectionTestResult:
        if not self.config.enabled:
            return ConnectionTestResult(
                provider_id=self.provider_id,
                success=False,
                status="unconfigured",
                message="STAINCY Brain local provider is disabled.",
            )
        if self.brain_core is None:
            return ConnectionTestResult(
                provider_id=self.provider_id,
                success=False,
                status="unconfigured",
                message="STAINCY Brain subsystem is not initialized.",
            )

        cfg = self.brain_core.get_inference_config()
        t0 = time.perf_counter()
        status = await self.brain_core.runtime.get_status(active_model=cfg.active_model)
        latency = status.latency_ms if status.latency_ms is not None else round((time.perf_counter() - t0) * 1000, 1)
        if not status.reachable:
            return ConnectionTestResult(
                provider_id=self.provider_id,
                success=False,
                status="unreachable",
                message=status.error or f"Ollama runtime unreachable at {status.base_url}",
                latency_ms=latency,
            )

        if status.active_model_installed:
            await self.brain_core.runtime.inspect_model(cfg.active_model)
            return ConnectionTestResult(
                provider_id=self.provider_id,
                success=True,
                status="ok",
                message=f"STAINCY Brain ready via Ollama ({cfg.active_model}).",
                latency_ms=latency,
                discovered_models=[m.name for m in status.installed_models],
            )

        installed_names = [m.name for m in status.installed_models]
        hint = (
            f"Ollama is running, but active Brain model '{cfg.active_model}' is not pulled yet. "
            f"Run `ollama pull {cfg.active_model}` or switch to an installed model: {', '.join(installed_names) or 'none'}."
        )
        return ConnectionTestResult(
            provider_id=self.provider_id,
            success=False,
            status="error",
            message=hint,
            latency_ms=latency,
            discovered_models=installed_names,
        )
