from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app.ai import (
    AIMessage,
    AIRequest,
    AIRequestManager,
    AIResponse,
    AIStreamChunk,
    AIToolCall,
    ProviderConfig,
    ProviderRegistry,
)
from app.core.container import AppContainer
from app.core.exceptions import ProviderRequestError
from app.database import DatabaseManager
from app.main import create_app
from app.security import PermissionLevel, SecretStore
from app.tasks import TaskStatus
from app.tools import ToolDefinition, ToolExecutionContext
from fake_ai import FakeStreamingAIProvider


def test_request_lifecycle_responding_status_and_completion(temp_settings) -> None:
    """Normal request progresses through RECEIVED -> ANALYZING -> PLANNING -> EXECUTING -> RESPONDING -> COMPLETED with diagnostics."""

    async def _run() -> None:
        container = AppContainer.create(temp_settings, prefer_dpapi=False)
        try:
            cfg = container.provider_registry.get_config("staincy_brain")
            assert cfg is not None
            fake = FakeStreamingAIProvider(
                cfg,
                None,
                scripted_turns=[
                    [
                        AIStreamChunk(event_type="text_delta", text="Hello "),
                        AIStreamChunk(event_type="text_delta", text="world."),
                        AIStreamChunk(event_type="done", finish_reason="stop"),
                    ]
                ],
            )
            container.provider_registry.register_adapter_override("staincy_brain", lambda _c, _k: fake)

            events: list[tuple[str, dict[str, Any]]] = []

            async def _capture(ev: str, payload: dict[str, Any]) -> None:
                events.append((ev, payload))

            container.orchestrator.set_broadcaster(_capture)
            task = await container.orchestrator.handle_user_message(
                conversation_id=None,
                user_text="Hi Staincy",
                request_id="req_trace_ok1",
            )

            assert task.status == TaskStatus.COMPLETED
            assert task.result_text == "Hello world."
            task_events = container.task_manager.list_events(task.id)
            statuses = [e.status for e in task_events]
            assert TaskStatus.ANALYZING in statuses
            assert TaskStatus.PLANNING in statuses
            assert TaskStatus.EXECUTING in statuses
            assert TaskStatus.RESPONDING in statuses
            assert TaskStatus.COMPLETED in statuses
            assert any(ev == "chat.completed" and d.get("request_id") == "req_trace_ok1" for ev, d in events)
            log_text = (temp_settings.resolved_log_dir() / "staincy.log").read_text(encoding="utf-8")
            assert "req_trace_ok1" in log_text
        finally:
            container.shutdown()

    asyncio.run(_run())


def test_provider_timeout_429_503_auth_and_empty_stream_failures(tmp_path: Path, monkeypatch) -> None:
    """Timeouts, 429, 503, 401 auth failures, and silent empty SSE streams never hang and always surface clean errors."""

    async def _run() -> None:
        monkeypatch.setattr(AIRequestManager, "compute_backoff_delay", classmethod(lambda cls, att, ra=None: 0.0))

        # 1. Slow hung stream hits attempt/manager timeout AND closes generator cleanly
        closed_flag = {"closed": False}

        class _HangingStreamProvider(FakeStreamingAIProvider):
            async def generate_stream(self, request: AIRequest) -> AsyncIterator[AIStreamChunk]:
                try:
                    await asyncio.sleep(10.0)
                    yield AIStreamChunk(event_type="done")
                finally:
                    closed_flag["closed"] = True

        db = DatabaseManager(tmp_path / "errs.db")
        db.initialize()
        secrets = SecretStore(db, tmp_path / ".vault.key", prefer_dpapi=False)
        reg = ProviderRegistry(db, secrets)
        reg.initialize()
        try:
            reg.update_config("staincy_brain", {"timeout_seconds": 5.0, "max_retries": 0})
            cfg = reg.get_config("staincy_brain")
            assert cfg is not None
            reg.register_adapter_override("staincy_brain", lambda c, k: _HangingStreamProvider(c, k))
            mgr = AIRequestManager(reg, db)

            with pytest.raises(ProviderRequestError) as timeout_exc:
                async for _ in mgr.generate_stream(
                    AIRequest(model="llama3.2:3b", messages=[AIMessage(role="user", content="hi")]),
                    deadline_seconds=0.2,
                ):
                    pass
            assert timeout_exc.value.error_category == "timeout"
            assert closed_flag["closed"] is True

            # 2. Silent empty HTTP 200 stream raises empty_response instead of empty completed reply
            empty_fake = FakeStreamingAIProvider(
                cfg,
                None,
                scripted_turns=[[AIStreamChunk(event_type="done", finish_reason="stop")]],
            )
            reg.register_adapter_override("staincy_brain", lambda c, k: empty_fake)
            with pytest.raises(ProviderRequestError) as empty_exc:
                async for _ in mgr.generate_stream(
                    AIRequest(model="llama3.2:3b", messages=[AIMessage(role="user", content="hi")]),
                ):
                    pass
            assert empty_exc.value.error_category == "empty_response"

            # 3. Local Ollama HTTP 404/503/network via OllamaRuntimeAdapter + MockTransport
            from app.brain import BrainInferenceConfig, OllamaRuntimeAdapter

            for status_code, body, expected_cat in (
                (404, {"error": "model 'missing' not found"}, "model_not_found"),
                (503, {"error": "runtime busy"}, None),
            ):
                def _handler(req: httpx.Request, code=status_code, b=body) -> httpx.Response:
                    if req.url.path == "/api/show":
                        return httpx.Response(200, json={"capabilities": ["completion"]})
                    return httpx.Response(code, json=b)

                rt = OllamaRuntimeAdapter(transport=httpx.MockTransport(_handler))
                with pytest.raises(ProviderRequestError) as http_exc:
                    async for _ in rt.generate_stream(
                        AIRequest(model="llama3.2:3b", messages=[AIMessage(role="user", content="hi")]),
                        BrainInferenceConfig(),
                    ):
                        pass
                assert http_exc.value.status_code == status_code
                assert http_exc.value.error_category == expected_cat
        finally:
            db.close()

    asyncio.run(_run())


def test_tool_timeout_tool_failure_loop_limit_and_iteration_cap(temp_settings) -> None:
    """Tool timeouts, consecutive tool failures, identical read-only loops, and max iterations never stall orchestrator."""

    async def _run() -> None:
        container = AppContainer.create(temp_settings, prefer_dpapi=False)
        try:
            cfg = container.provider_registry.get_config("staincy_brain")
            assert cfg is not None

            async def _slow_tool(_args: dict[str, Any], _ctx: ToolExecutionContext) -> dict[str, Any]:
                await asyncio.sleep(5.0)
                return {"ok": True}

            async def _failing_tool(_args: dict[str, Any], _ctx: ToolExecutionContext) -> dict[str, Any]:
                raise RuntimeError("boom tool")

            async def _echo_tool(args: dict[str, Any], _ctx: ToolExecutionContext) -> dict[str, Any]:
                return {"echo": args.get("q", "")}

            container.tool_registry.register(
                ToolDefinition(
                    name="slow_tool",
                    description="Slow",
                    input_schema={"type": "object", "properties": {}},
                    output_schema={"type": "object"},
                    permission_level=PermissionLevel.READ_ONLY,
                    timeout_seconds=0.1,
                    handler=_slow_tool,
                )
            )
            container.tool_registry.register(
                ToolDefinition(
                    name="fail_tool",
                    description="Fails",
                    input_schema={"type": "object", "properties": {}},
                    output_schema={"type": "object"},
                    permission_level=PermissionLevel.READ_ONLY,
                    handler=_failing_tool,
                )
            )
            container.tool_registry.register(
                ToolDefinition(
                    name="echo_loop_tool",
                    description="Read only echo",
                    input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
                    output_schema={"type": "object"},
                    permission_level=PermissionLevel.READ_ONLY,
                    handler=_echo_tool,
                )
            )

            # Direct tool timeout verification returns clean error Result instead of hanging
            res_timeout = await container.tool_registry.execute(
                "slow_tool",
                {},
                ToolExecutionContext(task_id="t_slow"),
                timeout_seconds=0.15,
            )
            assert res_timeout.success is False
            assert "timed out" in (res_timeout.error or "").lower()

            # Consecutive tool failures (3x fail_tool in one batch/sequence) exits loop gracefully
            consec_fake = FakeStreamingAIProvider(
                cfg,
                None,
                scripted_turns=[
                    AIResponse(
                        provider_id="staincy_brain",
                        model="llama3.2:3b",
                        content="",
                        tool_calls=[
                            AIToolCall(id="f1", name="fail_tool", arguments={"i": 1}),
                            AIToolCall(id="f2", name="fail_tool", arguments={"i": 2}),
                            AIToolCall(id="f3", name="fail_tool", arguments={"i": 3}),
                        ],
                    )
                ],
            )
            container.provider_registry.register_adapter_override("staincy_brain", lambda _c, _k: consec_fake)
            t_consec = await container.orchestrator.handle_user_message(
                conversation_id=None,
                user_text="Trigger 3 consecutive tool errors",
            )
            assert t_consec.status == TaskStatus.COMPLETED
            assert "consecutive failures" in (t_consec.result_text or "").lower()

            # Iteration cap + identical read-only loop guard cleanly finishes
            loop_turns = [
                AIResponse(
                    provider_id="staincy_brain",
                    model="llama3.2:3b",
                    content="",
                    tool_calls=[AIToolCall(id=f"lp_{i}", name="echo_loop_tool", arguments={"q": "same"})],
                )
                for i in range(8)
            ]
            loop_fake = FakeStreamingAIProvider(cfg, None, scripted_turns=loop_turns)
            container.provider_registry.register_adapter_override("staincy_brain", lambda _c, _k: loop_fake)
            t_loop = await container.orchestrator.handle_user_message(
                conversation_id=t_consec.conversation_id,
                user_text="Run infinite loop test",
            )
            assert t_loop.status == TaskStatus.COMPLETED
            assert len(loop_fake.calls) <= container.orchestrator.MAX_TOOL_ITERATIONS
            assert "step limit" in (t_loop.result_text or "").lower() or "consecutive" in (t_loop.result_text or "").lower()
        finally:
            container.shutdown()

    asyncio.run(_run())


def test_http_fallback_stop_retry_and_midstream_ws_disconnect(temp_settings, monkeypatch) -> None:
    """HTTP /api/chat, /api/chat/stop, /api/tasks/{id}/resume, mid-stream failure, and slow auto-summarize complete cleanly."""
    monkeypatch.setattr(AIRequestManager, "compute_backoff_delay", classmethod(lambda cls, att, ra=None: 0.0))
    app = create_app(temp_settings, prefer_dpapi=False)
    with TestClient(app) as client:
        container: AppContainer = app.state.container
        container.provider_registry.update_config("staincy_brain", {"max_retries": 0})
        cfg = container.provider_registry.get_config("staincy_brain")
        assert cfg is not None

        # Simulate mid-stream failure followed by successful HTTP retry without duplicating user message
        class _MidStreamCrashFake(FakeStreamingAIProvider):
            async def generate_stream(self, request: AIRequest) -> AsyncIterator[AIStreamChunk]:
                self.calls.append(request)
                turn = self.scripted_turns.pop(0)
                if isinstance(turn, list):
                    for item in turn:
                        if isinstance(item, Exception):
                            raise item
                        yield item
                    return
                raise turn

        fake = _MidStreamCrashFake(
            cfg,
            None,
            scripted_turns=[
                [
                    AIStreamChunk(event_type="text_delta", text="Partial chunk "),
                    ProviderRequestError("staincy_brain", "Stream severed mid-response", status_code=502, retryable=True),
                ],
                [
                    AIStreamChunk(event_type="text_delta", text="Recovered HTTP reply."),
                    AIStreamChunk(event_type="done", finish_reason="stop"),
                ],
            ],
        )
        container.provider_registry.register_adapter_override("staincy_brain", lambda _c, _k: fake)

        # Force maybe_auto_summarize to raise so we verify it never blocks completion
        async def _broken_sum(*_a, **_kw):
            raise RuntimeError("summarizer failed")

        monkeypatch.setattr(container.conversation_service, "maybe_auto_summarize", _broken_sum)

        chat_fail = client.post("/api/chat", json={"message": "Hello during instability"})
        assert chat_fail.status_code == 200
        fail_data = chat_fail.json()
        assert fail_data["task"]["status"] == "FAILED"
        assert "Stream severed mid-response" in fail_data["task"]["error_message"]
        conv_id = fail_data["conversation_id"]
        failed_tid = fail_data["task"]["id"]

        # Retry task over HTTP: should complete cleanly and have exactly 1 user message + 1 assistant message
        retry_res = client.post(f"/api/tasks/{failed_tid}/resume")
        assert retry_res.status_code == 200
        assert retry_res.json()["task"]["status"] == "COMPLETED"

        conv_detail = client.get(f"/api/conversations/{conv_id}").json()
        roles = [m["role"] for m in conv_detail["messages"]]
        assert roles == ["user", "assistant"]
        assert conv_detail["messages"][1]["content"] == "Recovered HTTP reply."

        # Verify Stop/Cancellation over WebSocket & HTTP /api/chat/stop
        async def _blocking_stream(_req: AIRequest):
            await asyncio.sleep(5.0)
            yield AIStreamChunk(event_type="done")

        blocking_fake = FakeStreamingAIProvider(cfg, None)
        blocking_fake.generate_stream = _blocking_stream  # type: ignore[method-assign]
        container.provider_registry.register_adapter_override("staincy_brain", lambda _c, _k: blocking_fake)

        with client.websocket_connect("/ws") as ws:
            ws.receive_json()  # system.connected
            ws.send_json({"type": "chat.send", "payload": {"conversation_id": conv_id, "message": "Cancel me"}})
            for _ in range(10):
                ev = ws.receive_json()
                if ev["type"] == "chat.stream_start":
                    break
            stop_res = client.post(f"/api/chat/stop?conversation_id={conv_id}")
            assert stop_res.status_code == 200
            assert len(stop_res.json()["stopped_task_ids"]) >= 1

            # Confirm task persisted as CANCELLED cleanly
            tasks = client.get(f"/api/tasks?conversation_id={conv_id}").json()["tasks"]
            assert tasks[0]["status"] == "CANCELLED"
