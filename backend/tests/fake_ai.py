from __future__ import annotations

from typing import AsyncIterator

from app.ai.base import BaseAIProvider
from app.ai.models import AIRequest, AIResponse, AIStreamChunk, ConnectionTestResult, TokenUsage


class FakeStreamingAIProvider(BaseAIProvider):
    """Deterministic test provider supporting streaming, tool calls, and connection tests."""

    def __init__(self, config, api_key=None, *, scripted_turns=None, configured=True):
        super().__init__(config, api_key)
        self.scripted_turns = list(scripted_turns or [])
        self._configured = configured
        self.calls: list[AIRequest] = []

    def is_configured(self) -> bool:
        return self._configured

    async def generate(self, request: AIRequest) -> AIResponse:
        self.calls.append(request)
        if self.scripted_turns:
            turn = self.scripted_turns.pop(0)
            if isinstance(turn, Exception):
                raise turn
            return turn
        return AIResponse(
            provider_id=self.provider_id,
            model=request.model or self.config.default_model,
            content="Deterministic test response from STAINCY.",
            usage=TokenUsage(input_tokens=15, output_tokens=8, total_tokens=23),
        )

    async def generate_stream(self, request: AIRequest) -> AsyncIterator[AIStreamChunk]:
        self.calls.append(request)
        if self.scripted_turns:
            turn = self.scripted_turns.pop(0)
            if isinstance(turn, Exception):
                raise turn
            if isinstance(turn, list):
                for chunk in turn:
                    yield chunk
                return
            if isinstance(turn, AIResponse):
                for word in turn.content.split(" "):
                    if word:
                        yield AIStreamChunk(event_type="text_delta", text=word + " ")
                for tc in turn.tool_calls:
                    yield AIStreamChunk(event_type="tool_call", tool_call=tc)
                yield AIStreamChunk(event_type="usage", usage=turn.usage)
                yield AIStreamChunk(event_type="done", finish_reason=turn.finish_reason)
                return

        yield AIStreamChunk(event_type="text_delta", text="Hello ")
        yield AIStreamChunk(event_type="text_delta", text="from STAINCY.")
        yield AIStreamChunk(
            event_type="usage",
            usage=TokenUsage(input_tokens=12, output_tokens=4, total_tokens=16),
        )
        yield AIStreamChunk(event_type="done", finish_reason="stop")

    async def test_connection(self) -> ConnectionTestResult:
        if not self.is_configured():
            return ConnectionTestResult(
                provider_id=self.provider_id,
                success=False,
                status="unconfigured",
                message="Not configured",
            )
        return ConnectionTestResult(
            provider_id=self.provider_id,
            success=True,
            status="ok",
            message="Mock connection ok",
            latency_ms=1.2,
        )
