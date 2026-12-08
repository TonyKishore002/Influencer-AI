from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator

import httpx

from app.core.exceptions import ProviderNotConfiguredError, ProviderRequestError
from .base import BaseAIProvider
from .models import (
    AIRequest,
    AIResponse,
    AIStreamChunk,
    AIToolCall,
    ConnectionTestResult,
    TokenUsage,
)


class OllamaProvider(BaseAIProvider):
    """Optional local Ollama adapter (/api/chat). Never required by core STAINCY."""

    DEFAULT_BASE_URL = "http://127.0.0.1:11434"

    def _base_url(self) -> str:
        return (self.config.base_url or self.DEFAULT_BASE_URL).rstrip("/")

    @staticmethod
    def _build_messages(request: AIRequest) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if request.system_prompt:
            out.append({"role": "system", "content": request.system_prompt})
        for msg in request.messages:
            if msg.role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                        for tc in msg.tool_calls
                    ]
                out.append(entry)
            elif msg.role == "tool":
                entry = {"role": "tool", "content": msg.content}
                if msg.tool_name:
                    entry["tool_name"] = msg.tool_name
                out.append(entry)
            else:
                out.append({"role": msg.role, "content": msg.content})
        return out

    def _build_payload(self, request: AIRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model or self.config.default_model,
            "messages": self._build_messages(request),
            "stream": stream,
        }
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in request.tools
            ]
        return payload

    async def generate(self, request: AIRequest) -> AIResponse:
        if not self.config.enabled:
            raise ProviderNotConfiguredError(self.provider_id, "Ollama provider is disabled")
        url = f"{self._base_url()}/api/chat"
        req_timeout = max(5.0, float(self.config.timeout_seconds))
        timeout = httpx.Timeout(req_timeout, connect=5.0, read=req_timeout, write=15.0, pool=10.0)
        try:
            async with asyncio.timeout(req_timeout):
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(url, json=self._build_payload(request, stream=False))
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise ProviderRequestError(
                self.provider_id,
                f"Ollama request timed out after {req_timeout:.0f}s: {exc}",
                status_code=504,
                retryable=True,
                error_category="timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(
                self.provider_id,
                f"Ollama unreachable at {self._base_url()}: {exc}",
                retryable=False,
                error_category="network",
            ) from exc

        if resp.status_code >= 400:
            raise ProviderRequestError(
                self.provider_id,
                f"Ollama error ({resp.status_code}): {resp.text[:250]}",
                status_code=resp.status_code,
            )
        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderRequestError(
                self.provider_id,
                f"Malformed JSON from Ollama: {exc}",
                status_code=502,
                retryable=False,
                error_category="malformed_response",
            ) from exc
        msg = data.get("message") or {}
        tool_calls: list[AIToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            tool_calls.append(
                AIToolCall(
                    id=f"call_{uuid.uuid4().hex[:10]}",
                    name=fn.get("name", ""),
                    arguments=fn.get("arguments") or {},
                )
            )
        inp = int(data.get("prompt_eval_count") or 0)
        out = int(data.get("eval_count") or 0)
        return AIResponse(
            provider_id=self.provider_id,
            model=data.get("model") or request.model or self.config.default_model,
            content=msg.get("content") or "",
            tool_calls=tool_calls,
            usage=TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=inp + out),
            finish_reason="tool_calls" if tool_calls else "stop",
        )

    async def generate_stream(self, request: AIRequest) -> AsyncIterator[AIStreamChunk]:
        if not self.config.enabled:
            raise ProviderNotConfiguredError(self.provider_id, "Ollama provider is disabled")
        url = f"{self._base_url()}/api/chat"
        req_timeout = max(5.0, float(self.config.timeout_seconds))
        timeout = httpx.Timeout(req_timeout, connect=5.0, read=req_timeout, write=15.0, pool=10.0)
        try:
            async with asyncio.timeout(req_timeout):
                async with httpx.AsyncClient(timeout=timeout) as client:
                    async with client.stream(
                        "POST", url, json=self._build_payload(request, stream=True)
                    ) as resp:
                        if resp.status_code >= 400:
                            raw = (await resp.aread()).decode("utf-8", errors="replace")
                            raise ProviderRequestError(
                                self.provider_id,
                                f"Ollama error ({resp.status_code}): {raw[:250]}",
                                status_code=resp.status_code,
                            )
                        async for line in resp.aiter_lines():
                            if not line.strip():
                                continue
                            try:
                                evt = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            msg = evt.get("message") or {}
                            if msg.get("content"):
                                yield AIStreamChunk(event_type="text_delta", text=msg["content"])
                            for tc in msg.get("tool_calls") or []:
                                fn = tc.get("function") or {}
                                yield AIStreamChunk(
                                    event_type="tool_call",
                                    tool_call=AIToolCall(
                                        id=f"call_{uuid.uuid4().hex[:10]}",
                                        name=fn.get("name", ""),
                                        arguments=fn.get("arguments") or {},
                                    ),
                                )
                            if evt.get("done"):
                                inp = int(evt.get("prompt_eval_count") or 0)
                                out = int(evt.get("eval_count") or 0)
                                yield AIStreamChunk(
                                    event_type="usage",
                                    usage=TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=inp + out),
                                )
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise ProviderRequestError(
                self.provider_id,
                f"Ollama stream timed out after {req_timeout:.0f}s: {exc}",
                status_code=504,
                retryable=True,
                error_category="timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(
                self.provider_id,
                f"Ollama unreachable at {self._base_url()}: {exc}",
                retryable=False,
                error_category="network",
            ) from exc
        yield AIStreamChunk(event_type="done", finish_reason="stop")

    async def test_connection(self) -> ConnectionTestResult:
        if not self.config.enabled:
            return ConnectionTestResult(
                provider_id=self.provider_id,
                success=False,
                status="unconfigured",
                message="Optional Ollama provider is disabled.",
            )
        t0 = time.perf_counter()
        url = f"{self._base_url()}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url)
            latency = round((time.perf_counter() - t0) * 1000, 1)
            if resp.status_code >= 400:
                return ConnectionTestResult(
                    provider_id=self.provider_id,
                    success=False,
                    status="error",
                    message=f"Ollama returned HTTP {resp.status_code}",
                    latency_ms=latency,
                )
            models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
            return ConnectionTestResult(
                provider_id=self.provider_id,
                success=True,
                status="ok",
                message=f"Ollama reachable ({len(models)} local models).",
                latency_ms=latency,
                discovered_models=models,
            )
        except httpx.HTTPError:
            return ConnectionTestResult(
                provider_id=self.provider_id,
                success=False,
                status="unreachable",
                message=f"Optional Ollama server is not running at {self._base_url()}.",
            )
