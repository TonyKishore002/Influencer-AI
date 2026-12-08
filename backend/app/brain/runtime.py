from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional

import httpx

from app.ai.models import AIRequest, AIResponse, AIStreamChunk, AIToolCall, TokenUsage
from app.core.exceptions import ProviderNotConfiguredError, ProviderRequestError
from .models import BrainInferenceConfig, RuntimeModelInfo, RuntimeStatus

_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")


class LocalRuntimeAdapter(ABC):
    """Runtime abstraction so additional local backends (llama.cpp, vLLM, HF) can plug into STAINCY Brain."""

    runtime_id: str = "base"

    @abstractmethod
    async def get_status(self, active_model: str = "") -> RuntimeStatus:
        ...

    @abstractmethod
    async def inspect_model(self, model_name: str) -> Optional[RuntimeModelInfo]:
        ...

    @abstractmethod
    async def generate(self, request: AIRequest, config: BrainInferenceConfig) -> AIResponse:
        ...

    @abstractmethod
    async def generate_stream(self, request: AIRequest, config: BrainInferenceConfig) -> AsyncIterator[AIStreamChunk]:
        ...

    @abstractmethod
    async def pull_model(self, model_name: str, *, confirm: bool = False) -> Dict[str, Any]:
        ...


class OllamaRuntimeAdapter(LocalRuntimeAdapter):
    """Local Ollama runtime detector, capability inspector, inference engine, and explicit pull controller."""

    runtime_id = "ollama"
    DEFAULT_BASE_URL = "http://127.0.0.1:11434"

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.base_url = (base_url or self.DEFAULT_BASE_URL).rstrip("/")
        self._transport = transport
        self._capability_cache: dict[str, tuple[float, RuntimeModelInfo]] = {}
        self._cli_version_cache: tuple[float, str] = (0.0, "")

    def _make_client(self, timeout: httpx.Timeout) -> httpx.AsyncClient:
        if self._transport is not None:
            return httpx.AsyncClient(timeout=timeout, transport=self._transport)
        return httpx.AsyncClient(timeout=timeout)

    @staticmethod
    def _effective_timeouts(config: BrainInferenceConfig) -> tuple[float, float, float, float]:
        connect_t = max(0.2, float(getattr(config, "connect_timeout_seconds", 5.0)))
        first_token_t = max(0.05, float(getattr(config, "first_token_timeout_seconds", 75.0)))
        idle_t = max(0.05, float(getattr(config, "stream_idle_timeout_seconds", 45.0)))
        total_t = max(
            0.2,
            float(getattr(config, "total_timeout_seconds", 180.0)),
            float(getattr(config, "timeout_seconds", 180.0)),
        )
        return connect_t, first_token_t, idle_t, total_t

    async def _get_cli_version_cached(self, binary_path: Optional[str]) -> str:
        if not binary_path:
            return ""
        now = time.monotonic()
        if self._cli_version_cache[1] and (now - self._cli_version_cache[0]) < 120.0:
            return self._cli_version_cache[1]
        ver = await asyncio.to_thread(self.get_cli_version, binary_path)
        self._cli_version_cache = (now, ver)
        return ver

    @staticmethod
    def find_binary() -> Optional[str]:
        found = shutil.which("ollama")
        if found:
            return found
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            candidate = Path(local_app) / "Programs" / "Ollama" / "ollama.exe"
            if candidate.exists():
                return str(candidate)
        return None

    @classmethod
    def get_cli_version(cls, binary_path: Optional[str]) -> str:
        if not binary_path:
            return ""
        try:
            proc = subprocess.run(
                [binary_path, "--version"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            out = (proc.stdout or proc.stderr or "").strip().splitlines()
            return out[0][:120] if out else ""
        except Exception:
            return ""

    @staticmethod
    def install_instructions() -> list[str]:
        return [
            "1. Install Ollama for Windows from https://ollama.com/download (or run `winget install Ollama.Ollama`).",
            "2. Ensure Ollama is running (`ollama serve` or launch the Ollama tray app).",
            "3. Recommended primary model for 16 GB RAM CPU laptops: `ollama pull qwen3:4b`.",
            "4. Recommended fast fallback model: `ollama pull qwen2.5:3b` (or use installed `llama3.2:3b`).",
        ]

    @staticmethod
    def validate_model_name(model_name: str) -> str:
        clean = (model_name or "").strip()
        if not _MODEL_NAME_RE.fullmatch(clean):
            raise ValueError(f"Invalid local model identifier: '{model_name}'")
        return clean

    async def get_status(self, active_model: str = "") -> RuntimeStatus:
        binary = self.find_binary()
        version = await self._get_cli_version_cached(binary) if binary else ""
        t0 = time.perf_counter()
        installed_models: list[RuntimeModelInfo] = []
        server_version = ""
        error = ""
        running = False
        reachable = False

        try:
            timeout = httpx.Timeout(4.0, connect=2.5)
            async with self._make_client(timeout) as client:
                tags_resp = await client.get(f"{self.base_url}/api/tags")
                latency = round((time.perf_counter() - t0) * 1000, 1)
                if tags_resp.status_code >= 400:
                    error = f"Ollama returned HTTP {tags_resp.status_code}"
                else:
                    running = True
                    reachable = True
                    try:
                        ver_resp = await client.get(f"{self.base_url}/api/version")
                        if ver_resp.status_code == 200:
                            server_version = str(ver_resp.json().get("version") or "")
                    except Exception:
                        pass

                    for raw_m in tags_resp.json().get("models", []):
                        name = str(raw_m.get("name") or "").strip()
                        if not name:
                            continue
                        details = raw_m.get("details") or {}
                        cached = self._capability_cache.get(name)
                        caps = cached[1].capabilities if cached else []
                        supports_tools = cached[1].supports_tools if cached else None
                        ctx_len = cached[1].context_length if cached else 0
                        installed_models.append(
                            RuntimeModelInfo(
                                name=name,
                                size_bytes=int(raw_m.get("size") or 0),
                                parameter_size=str(details.get("parameter_size") or ""),
                                quantization_level=str(details.get("quantization_level") or ""),
                                family=str(details.get("family") or ""),
                                context_length=ctx_len,
                                capabilities=caps,
                                supports_tools=supports_tools,
                                modified_at=raw_m.get("modified_at"),
                            )
                        )
        except httpx.TimeoutException:
            latency = round((time.perf_counter() - t0) * 1000, 1)
            error = f"Ollama runtime did not respond at {self.base_url}. Ensure `ollama serve` is running."
        except httpx.HTTPError as exc:
            latency = round((time.perf_counter() - t0) * 1000, 1)
            error = f"Could not connect to Ollama at {self.base_url}: {exc}"

        installed_names = {m.name for m in installed_models}
        active_available = bool(
            active_model
            and (active_model in installed_names or f"{active_model}:latest" in installed_names)
        )
        return RuntimeStatus(
            runtime_id=self.runtime_id,
            installed=bool(binary) or reachable,
            binary_path=binary or "",
            version=server_version or version,
            running=running,
            reachable=reachable,
            base_url=self.base_url,
            installed_models=installed_models,
            active_model=active_model,
            active_model_installed=active_available,
            latency_ms=latency,
            error=error,
            install_instructions=self.install_instructions(),
        )

    async def wait_until_ready(
        self,
        active_model: str = "",
        *,
        max_wait_seconds: float = 12.0,
        poll_interval: float = 0.8,
    ) -> RuntimeStatus:
        """Poll local Ollama runtime briefly during startup or recovery until reachable or deadline."""
        deadline = time.monotonic() + max(0.5, max_wait_seconds)
        last = await self.get_status(active_model=active_model)
        while not last.reachable and time.monotonic() < deadline:
            await asyncio.sleep(min(poll_interval, max(0.1, deadline - time.monotonic())))
            last = await self.get_status(active_model=active_model)
        return last

    async def warmup_model(self, model_name: str, *, keep_alive: str = "10m") -> Dict[str, Any]:
        """Pre-load a local model into memory so the first chat message avoids cold-start lag."""
        clean = self.validate_model_name(model_name)
        timeout = httpx.Timeout(90.0, connect=5.0, read=85.0)
        t0 = time.perf_counter()
        try:
            async with self._make_client(timeout) as client:
                resp = await client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": clean, "prompt": "", "stream": False, "keep_alive": keep_alive},
                )
        except httpx.TimeoutException as exc:
            raise ProviderRequestError(
                "staincy_brain",
                f"Model warmup timed out loading '{clean}' into memory.",
                status_code=504,
                retryable=True,
                error_category="first_token_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(
                "staincy_brain",
                f"Cannot warm up '{clean}': Ollama runtime unreachable at {self.base_url}: {exc}",
                retryable=False,
                error_category="network",
            ) from exc
        if resp.status_code >= 400:
            raise ProviderRequestError(
                "staincy_brain",
                f"Warmup failed for '{clean}' ({resp.status_code}): {resp.text[:200]}",
                status_code=resp.status_code,
            )
        return {
            "model": clean,
            "warmed": True,
            "keep_alive": keep_alive,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    async def inspect_model(self, model_name: str) -> Optional[RuntimeModelInfo]:
        clean = (model_name or "").strip()
        if not clean:
            return None
        cached = self._capability_cache.get(clean)
        if cached and (time.monotonic() - cached[0]) < 120.0:
            return cached[1]

        try:
            async with self._make_client(httpx.Timeout(5.0, connect=2.5)) as client:
                resp = await client.post(f"{self.base_url}/api/show", json={"model": clean})
            if resp.status_code >= 400:
                return None
            data = resp.json()
            details = data.get("details") or {}
            model_info = data.get("model_info") or {}
            caps = [str(c) for c in (data.get("capabilities") or [])]
            ctx_len = 0
            for k, v in model_info.items():
                if k.endswith(".context_length") and isinstance(v, (int, float)):
                    ctx_len = int(v)
                    break
            info = RuntimeModelInfo(
                name=clean,
                parameter_size=str(details.get("parameter_size") or ""),
                quantization_level=str(details.get("quantization_level") or ""),
                family=str(details.get("family") or ""),
                context_length=ctx_len,
                capabilities=caps,
                supports_tools=("tools" in caps) if caps else None,
                modified_at=data.get("modified_at"),
            )
            self._capability_cache[clean] = (time.monotonic(), info)
            return info
        except Exception:
            return None

    async def pull_model(self, model_name: str, *, confirm: bool = False) -> Dict[str, Any]:
        if not confirm:
            raise ValueError(
                "Model downloads are disabled without explicit user confirmation (confirm=True required)."
            )
        clean = self.validate_model_name(model_name)
        status = await self.get_status(clean)
        if not status.reachable:
            raise ProviderNotConfiguredError(
                "staincy_brain",
                f"Cannot download '{clean}': Ollama runtime is not reachable at {self.base_url}.",
            )
        timeout = httpx.Timeout(600.0, connect=10.0, read=120.0)
        last_status = ""
        total = 0
        completed = 0
        async with self._make_client(timeout) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/pull",
                json={"model": clean, "stream": True},
            ) as resp:
                if resp.status_code >= 400:
                    raw = (await resp.aread()).decode("utf-8", errors="replace")
                    raise ProviderRequestError("staincy_brain", f"Ollama pull failed ({resp.status_code}): {raw[:250]}")
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        evt = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if evt.get("error"):
                        raise ProviderRequestError("staincy_brain", f"Ollama pull error: {evt['error']}")
                    last_status = str(evt.get("status") or last_status)
                    if isinstance(evt.get("total"), int):
                        total = evt["total"]
                    if isinstance(evt.get("completed"), int):
                        completed = evt["completed"]
        self._capability_cache.pop(clean, None)
        return {
            "model": clean,
            "status": last_status or "success",
            "total_bytes": total,
            "completed_bytes": completed,
        }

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
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            },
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

    @classmethod
    def _build_payload(
        cls,
        request: AIRequest,
        config: BrainInferenceConfig,
        *,
        stream: bool,
        supports_tools: bool = True,
    ) -> dict[str, Any]:
        target_model = (request.model or config.active_model).strip()
        options: dict[str, Any] = {
            "num_ctx": int(config.num_ctx),
            "temperature": float(request.temperature if request.temperature is not None else config.temperature),
            "top_p": float(config.top_p),
            "num_predict": int(request.max_tokens if request.max_tokens is not None else config.max_tokens),
            "repeat_penalty": float(config.repeat_penalty),
        }
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": cls._build_messages(request),
            "stream": stream,
            "options": options,
        }
        if supports_tools and request.tools:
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

    async def generate(self, request: AIRequest, config: BrainInferenceConfig) -> AIResponse:
        target_model = (request.model or config.active_model).strip()
        info = await self.inspect_model(target_model)
        supports_tools = bool(info.supports_tools) if (info and info.supports_tools is not None) else True
        connect_t, first_token_t, _idle_t, total_t = self._effective_timeouts(config)
        timeout = httpx.Timeout(total_t, connect=connect_t, read=max(first_token_t, total_t), write=15.0, pool=10.0)
        payload = self._build_payload(request, config, stream=False, supports_tools=supports_tools)
        payload["keep_alive"] = "10m"

        try:
            async with asyncio.timeout(total_t):
                async with self._make_client(timeout) as client:
                    resp = await client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.ConnectTimeout as exc:
            raise ProviderRequestError(
                "staincy_brain",
                f"Timed out after {connect_t:.0f}s connecting to local Ollama runtime at {self.base_url}.",
                status_code=504,
                retryable=False,
                error_category="connect_timeout",
            ) from exc
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise ProviderRequestError(
                "staincy_brain",
                f"Local brain inference timed out after {total_t:.0f}s on model '{target_model}' (CPU model load or generation exceeded deadline).",
                status_code=504,
                retryable=True,
                error_category="timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(
                "staincy_brain",
                f"Local Ollama runtime unreachable at {self.base_url}: {exc}",
                retryable=False,
                error_category="network",
            ) from exc

        if resp.status_code >= 400:
            if resp.status_code == 404 or "not found" in resp.text.lower():
                raise ProviderRequestError(
                    "staincy_brain",
                    f"Local model '{target_model}' is not installed in Ollama. Pull it (`ollama pull {target_model}`) or select an installed model.",
                    status_code=resp.status_code,
                    retryable=False,
                    error_category="model_not_found",
                )
            raise ProviderRequestError(
                "staincy_brain",
                f"Local brain error ({resp.status_code}): {resp.text[:250]}",
                status_code=resp.status_code,
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderRequestError(
                "staincy_brain",
                f"Malformed response from Ollama: {exc}",
                status_code=502,
                error_category="malformed_response",
            ) from exc

        msg = data.get("message") or {}
        tool_calls: list[AIToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            tool_calls.append(
                AIToolCall(
                    id=f"call_{uuid.uuid4().hex[:10]}",
                    name=str(fn.get("name") or ""),
                    arguments=args if isinstance(args, dict) else {},
                )
            )
        inp = int(data.get("prompt_eval_count") or 0)
        out = int(data.get("eval_count") or 0)
        return AIResponse(
            provider_id="staincy_brain",
            model=data.get("model") or target_model,
            content=str(msg.get("content") or ""),
            tool_calls=tool_calls,
            usage=TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=inp + out),
            finish_reason="tool_calls" if tool_calls else "stop",
        )

    async def generate_stream(self, request: AIRequest, config: BrainInferenceConfig) -> AsyncIterator[AIStreamChunk]:
        target_model = (request.model or config.active_model).strip()
        info = await self.inspect_model(target_model)
        supports_tools = bool(info.supports_tools) if (info and info.supports_tools is not None) else True
        connect_t, first_token_t, idle_t, total_t = self._effective_timeouts(config)
        timeout = httpx.Timeout(None, connect=connect_t, read=max(first_token_t, idle_t), write=15.0, pool=10.0)
        payload = self._build_payload(request, config, stream=True, supports_tools=supports_tools)
        payload["keep_alive"] = "10m"

        deadline = time.monotonic() + total_t
        first_chunk_received = False

        try:
            async with self._make_client(timeout) as client:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Total inference deadline expired before request start")
                async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                    if resp.status_code >= 400:
                        raw = (await resp.aread()).decode("utf-8", errors="replace")
                        if resp.status_code == 404 or "not found" in raw.lower():
                            raise ProviderRequestError(
                                "staincy_brain",
                                f"Local model '{target_model}' is not installed in Ollama. Pull it (`ollama pull {target_model}`) or select an installed model.",
                                status_code=resp.status_code,
                                retryable=False,
                                error_category="model_not_found",
                            )
                        raise ProviderRequestError(
                            "staincy_brain",
                            f"Local brain error ({resp.status_code}): {raw[:250]}",
                            status_code=resp.status_code,
                        )
                    line_iter = resp.aiter_lines().__aiter__()
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise ProviderRequestError(
                                "staincy_brain",
                                f"Local brain stream reached total deadline ({total_t:.0f}s) on model '{target_model}'.",
                                status_code=504,
                                retryable=True,
                                error_category="total_timeout",
                            )
                        step_timeout = min(remaining, idle_t if first_chunk_received else first_token_t)
                        try:
                            line = await asyncio.wait_for(line_iter.__anext__(), timeout=max(0.05, step_timeout))
                        except StopAsyncIteration:
                            break
                        except asyncio.TimeoutError as exc:
                            if not first_chunk_received:
                                raise ProviderRequestError(
                                    "staincy_brain",
                                    f"Timed out waiting {first_token_t:.0f}s for first token from '{target_model}' (model may still be loading into RAM on CPU).",
                                    status_code=504,
                                    retryable=True,
                                    error_category="first_token_timeout",
                                ) from exc
                            raise ProviderRequestError(
                                "staincy_brain",
                                f"Local brain stream stalled for {idle_t:.0f}s between tokens on model '{target_model}'.",
                                status_code=504,
                                retryable=True,
                                error_category="stream_idle_timeout",
                            ) from exc

                        if not line.strip():
                            continue
                        try:
                            evt = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if evt.get("error"):
                            raise ProviderRequestError("staincy_brain", f"Ollama error: {evt['error']}")
                        msg = evt.get("message") or {}
                        if msg.get("content"):
                            first_chunk_received = True
                            yield AIStreamChunk(event_type="text_delta", text=str(msg["content"]))
                        for tc in msg.get("tool_calls") or []:
                            first_chunk_received = True
                            fn = tc.get("function") or {}
                            args = fn.get("arguments")
                            if isinstance(args, str):
                                try:
                                    args = json.loads(args)
                                except json.JSONDecodeError:
                                    args = {}
                            yield AIStreamChunk(
                                event_type="tool_call",
                                tool_call=AIToolCall(
                                    id=f"call_{uuid.uuid4().hex[:10]}",
                                    name=str(fn.get("name") or ""),
                                    arguments=args if isinstance(args, dict) else {},
                                ),
                            )
                        if evt.get("done"):
                            first_chunk_received = True
                            inp = int(evt.get("prompt_eval_count") or 0)
                            out = int(evt.get("eval_count") or 0)
                            yield AIStreamChunk(
                                event_type="usage",
                                usage=TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=inp + out),
                            )
        except ProviderRequestError:
            raise
        except asyncio.CancelledError:
            raise
        except httpx.ConnectTimeout as exc:
            raise ProviderRequestError(
                "staincy_brain",
                f"Timed out after {connect_t:.0f}s connecting to Ollama at {self.base_url}.",
                status_code=504,
                retryable=False,
                error_category="connect_timeout",
            ) from exc
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise ProviderRequestError(
                "staincy_brain",
                f"Local brain stream timed out on model '{target_model}': {exc}",
                status_code=504,
                retryable=True,
                error_category="first_token_timeout" if not first_chunk_received else "stream_idle_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(
                "staincy_brain",
                f"Local Ollama runtime unreachable at {self.base_url}: {exc}",
                retryable=False,
                error_category="network",
            ) from exc
        yield AIStreamChunk(event_type="done", finish_reason="stop")
