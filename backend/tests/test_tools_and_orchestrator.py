from __future__ import annotations

import asyncio

from app.ai import AIResponse, AIToolCall, TokenUsage
from app.core.container import AppContainer
from app.tasks import TaskStatus
from app.tools import ToolExecutionContext
from fake_ai import FakeStreamingAIProvider


def test_tool_approval_gate_execution_and_logging(temp_settings) -> None:
    async def _run() -> None:
        container = AppContainer.create(temp_settings, prefer_dpapi=False)
        try:
            denied = await container.tool_registry.execute(
                "workspace_write_note",
                {"filename": "roadmap.md", "content": "Phase 1 milestone"},
                context=ToolExecutionContext(),
                approved=False,
            )
            assert denied.success is False
            assert denied.requires_approval_denied is True

            brain_cfg = container.provider_registry.get_config("staincy_brain")
            assert brain_cfg is not None
            scripted_provider = FakeStreamingAIProvider(
                brain_cfg,
                None,
                scripted_turns=[
                    AIResponse(
                        provider_id="staincy_brain",
                        model="llama3.2:3b",
                        content="",
                        tool_calls=[
                            AIToolCall(
                                id="tc_note_1",
                                name="workspace_write_note",
                                arguments={"filename": "roadmap.md", "content": "Phase 1 complete"},
                            )
                        ],
                    ),
                    AIResponse(
                        provider_id="staincy_brain",
                        model="llama3.2:3b",
                        content="Saved your roadmap note safely.",
                        usage=TokenUsage(input_tokens=20, output_tokens=10, total_tokens=30),
                    ),
                ],
            )
            container.provider_registry.register_adapter_override(
                "staincy_brain",
                lambda _cfg, _key: scripted_provider,
            )

            approval_seen = asyncio.Event()
            approval_payload: dict = {}

            async def capture(evt_name: str, payload: dict) -> None:
                if evt_name == "approval.required":
                    approval_payload.update(payload)
                    approval_seen.set()

            container.orchestrator.set_broadcaster(capture)
            bg = container.orchestrator.start_background_message(
                conversation_id=None,
                user_text="Please write a note named roadmap.md with Phase 1 complete",
            )

            await asyncio.wait_for(approval_seen.wait(), timeout=5.0)
            task_id = approval_payload["task_id"]
            approval_id = approval_payload["approval"]["approval_id"]
            waiting_task = container.task_manager.get_task(task_id)
            assert waiting_task is not None and waiting_task.status == TaskStatus.WAITING

            await container.task_manager.resolve_approval(task_id, approval_id, approved=True)
            final_task = await asyncio.wait_for(bg, timeout=5.0)
            assert final_task.status == TaskStatus.COMPLETED
            assert "Saved your roadmap note" in (final_task.result_text or "")

            written = temp_settings.resolved_data_dir() / "notes" / "roadmap.md"
            assert written.exists()
            assert written.read_text(encoding="utf-8") == "Phase 1 complete"
        finally:
            container.shutdown()

    asyncio.run(_run())


def test_task_cancellation_and_restart_recovery(temp_settings) -> None:
    async def _run() -> None:
        c1 = AppContainer.create(temp_settings, prefer_dpapi=False)
        t = c1.task_manager.create_task(user_request="Analyze phase 1 tasks", task_type="multi_step_task")
        await c1.task_manager.transition(t.id, TaskStatus.EXECUTING, message="In flight")
        c1.shutdown()

        c2 = AppContainer.create(temp_settings, prefer_dpapi=False)
        try:
            assert t.id in c2.recovered_task_ids
            recovered = c2.task_manager.get_task(t.id)
            assert recovered is not None
            assert recovered.status == TaskStatus.WAITING
            assert recovered.recoverable is True

            cancelled = await c2.task_manager.cancel_task(t.id, "Cancelled after restart")
            assert cancelled.status == TaskStatus.CANCELLED
            assert cancelled.recoverable is False
        finally:
            c2.shutdown()

    asyncio.run(_run())
