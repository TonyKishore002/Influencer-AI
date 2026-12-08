from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.ai import AIMessage, AIRequest, AIStreamChunk
from app.brain import BrainInferenceConfig, OllamaRuntimeAdapter, TrainingConfigSpec
from app.core.container import AppContainer
from app.core.exceptions import ProviderRequestError
from app.database import DatabaseManager
from app.main import create_app
from app.memory import MemoryCategory, MemoryCreate
from app.security import SecretStore
from app.tools import ToolExecutionContext
from fake_ai import FakeStreamingAIProvider


def test_v02_non_destructive_migration_preserves_user_data_and_purges_secrets(temp_settings) -> None:
    """Upgrading a pre-V0.2 DB preserves conversations, memories, and legacy secrets while moving active AI to staincy_brain."""
    db_path = temp_settings.resolved_db_path()
    db = DatabaseManager(db_path)
    # Apply migrations up to 003 first via normal initialize, then seed legacy V0.1 rows before booting container
    db.initialize()
    secret_val = "AQ.LegacyGeminiSecret123456789"
    store = SecretStore(db, temp_settings.resolved_secret_key_path(), prefer_dpapi=False)
    store.set_secret("provider:gemini", secret_val)

    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO conversations (id, title, summary, project_id, message_count, created_at, updated_at)
            VALUES ('conv_legacy_1', 'Legacy Project Chat', '', 'proj_keep', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO messages (id, conversation_id, role, content, created_at)
            VALUES ('msg_legacy_1', 'conv_legacy_1', 'user', 'Keep my project context intact.', '2026-01-01T00:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO memories (id, category, title, content, importance, project_id, created_at, updated_at)
            VALUES ('mem_legacy_1', 'project', 'Old Fact', 'Preserved project detail.', 0.9, 'proj_keep', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
            """
        )

    db.set_setting("ai.active_provider", "gemini")
    db.set_setting("ai.active_model", "gemini-4-hydrogen")
    db.set_setting("ai.provider_order", ["gemini", "groq", "openai"])
    db.set_setting("ai.runtime_errors", {"gemini": {"message": "503 high demand"}})
    db.set_setting("voice.settings", {"stt_provider": "openai_stt", "tts_provider": "gemini_tts"})
    db.close()

    app = create_app(temp_settings, prefer_dpapi=False)
    with TestClient(app) as tc:
        st = tc.get("/api/status").json()
        assert st["ai"]["active_provider_id"] == "staincy_brain"
        assert st["ai"]["active_model"] == "llama3.2:3b"
        assert st["ai"]["local_only_mode"] is True
        assert st["ai"]["last_error"] == ""
        assert st["ai"]["provider_order"] == ["staincy_brain", "ollama"]
        assert st["voice"]["stt_provider"] == "faster_whisper"
        assert st["voice"]["tts_provider"] == "browser_speech"
        assert st["legacy_cloud_secrets_count"] == 1

        # Legacy conversation & memory are preserved 100%
        conv = tc.get("/api/conversations/conv_legacy_1").json()
        assert len(conv["messages"]) == 1
        assert conv["messages"][0]["content"] == "Keep my project context intact."
        mems = tc.get("/api/memory").json()["memories"]
        assert any(m["id"] == "mem_legacy_1" for m in mems)

        # Legacy secret metadata endpoint never exposes plaintext secret
        sec_list = tc.get("/api/system/legacy-cloud-secrets").json()
        assert sec_list["count"] == 1
        assert secret_val not in json.dumps(sec_list)

        # Explicit user purge cleanly deletes legacy cloud credentials
        purge = tc.delete("/api/system/legacy-cloud-secrets").json()
        assert purge["purged"] == 1
        assert tc.get("/api/system/legacy-cloud-secrets").json()["count"] == 0


def test_separated_timeouts_first_token_vs_stream_idle() -> None:
    """First-token cold start and mid-stream inter-chunk idle timeouts report exact categories."""

    async def _run() -> None:
        class _SlowFirstChunkStream(httpx.AsyncByteStream):
            def __init__(self, mode: str) -> None:
                self.mode = mode

            async def __aiter__(self):
                if self.mode == "slow_first_token":
                    await asyncio.sleep(0.6)
                    yield b'{"message":{"role":"assistant","content":"late"},"done":false}\n'
                elif self.mode == "slow_idle_gap":
                    yield b'{"message":{"role":"assistant","content":"First "},"done":false}\n'
                    await asyncio.sleep(0.6)
                    yield b'{"message":{"role":"assistant","content":"second"},"done":false}\n'

        def _make_runtime(mode: str) -> OllamaRuntimeAdapter:
            def _handler(req: httpx.Request) -> httpx.Response:
                if req.url.path == "/api/show":
                    return httpx.Response(200, json={"capabilities": ["completion"]})
                if req.url.path == "/api/chat":
                    return httpx.Response(200, stream=_SlowFirstChunkStream(mode))
                return httpx.Response(404)

            return OllamaRuntimeAdapter(transport=httpx.MockTransport(_handler))

        # Use model_copy directly to bypass Field ge=5.0 validation cleanly for fast unit test timing
        fast_cfg = BrainInferenceConfig().model_copy(
            update={
                "connect_timeout_seconds": 2.0,
                "first_token_timeout_seconds": 0.25,
                "stream_idle_timeout_seconds": 0.25,
                "total_timeout_seconds": 5.0,
                "timeout_seconds": 5.0,
            }
        )

        # 1. Stall before token 1 -> first_token_timeout
        rt1 = _make_runtime("slow_first_token")
        with pytest.raises(ProviderRequestError) as exc1:
            async for _ in rt1.generate_stream(
                AIRequest(model="llama3.2:3b", messages=[AIMessage(role="user", content="hi")]),
                fast_cfg,
            ):
                pass
        assert exc1.value.error_category == "first_token_timeout"

        # 2. Chunk 1 arrives fast, then stall between chunks -> stream_idle_timeout
        rt2 = _make_runtime("slow_idle_gap")
        seen = []
        with pytest.raises(ProviderRequestError) as exc2:
            async for ch in rt2.generate_stream(
                AIRequest(model="llama3.2:3b", messages=[AIMessage(role="user", content="hi")]),
                fast_cfg,
            ):
                seen.append(ch)
        assert any(c.event_type == "text_delta" and c.text == "First " for c in seen)
        assert exc2.value.error_category == "stream_idle_timeout"

    asyncio.run(_run())


def test_background_task_resume_ws_and_identity_memory_v02(temp_settings) -> None:
    """Covers background HTTP/WS task resume, memory TTL + correction, new workspace tools, and proactive controls."""
    app = create_app(temp_settings, prefer_dpapi=False)
    with TestClient(app) as tc:
        c: AppContainer = app.state.container
        c.provider_registry.update_config("staincy_brain", {"max_retries": 0})
        cfg = c.provider_registry.get_config("staincy_brain")
        assert cfg is not None

        fake = FakeStreamingAIProvider(
            cfg,
            None,
            scripted_turns=[
                ProviderRequestError("staincy_brain", "Transient load timeout", status_code=504, retryable=True, error_category="first_token_timeout"),
                [AIStreamChunk(event_type="text_delta", text="Recovered smoothly."), AIStreamChunk(event_type="done", finish_reason="stop")],
            ],
        )
        c.provider_registry.register_adapter_override("staincy_brain", lambda _c, _k: fake)

        fail_res = tc.post("/api/chat", json={"message": "Hello during load"})
        assert fail_res.status_code == 200
        fail_task = fail_res.json()["task"]
        assert fail_task["status"] == "FAILED"
        assert fail_task["recoverable"] is True

        # Non-blocking background resume returns immediately with dispatched=True
        bg_res = tc.post(f"/api/tasks/{fail_task['id']}/resume?background=true")
        assert bg_res.status_code == 200
        assert bg_res.json()["dispatched"] is True
        for _ in range(25):
            cur = tc.get(f"/api/tasks/{fail_task['id']}").json()["task"]
            if cur["status"] == "COMPLETED":
                break
            time.sleep(0.05)
        assert cur["status"] == "COMPLETED"
        assert cur["result_text"] == "Recovered smoothly."

        # Memory V0.2: expiration TTL filtering, correction audit, and purge
        async def _mem_ops() -> None:
            expiring = await c.memory_service.store(
                MemoryCreate(
                    category=MemoryCategory.TASK,
                    subtype="working",
                    title="Temp Check",
                    content="Transient scratch detail already expired.",
                    expires_at="2020-01-01T00:00:00+00:00",
                )
            )
            assert expiring.expires_at is not None
            visible = c.memory_service.list_memories()
            assert all(m.id != expiring.id for m in visible)

            pref = await c.memory_service.store(
                MemoryCreate(
                    category=MemoryCategory.USER_CONTEXT,
                    subtype="preference",
                    title="Preferred Language",
                    content="User prefers JavaScript for backend APIs.",
                    importance=0.85,
                )
            )
            assert c.memory_service.stats()["expired_count"] >= 1
            purged = tc.post("/api/memory/purge-expired").json()
            assert purged["purged_count"] >= 1

            corr = tc.post(
                f"/api/memory/{pref.id}/correct",
                json={"corrected_content": "User prefers Python FastAPI for backend APIs."},
            )
            assert corr.status_code == 200
            assert "Python FastAPI" in corr.json()["memory"]["content"]
            assert corr.json()["memory"]["metadata"]["corrected"] is True

            # New builtin tools: system_resource_status & workspace_search_text
            res_sys = await c.tool_registry.execute("system_resource_status", {}, ToolExecutionContext())
            assert res_sys.success is True
            assert res_sys.output["ram_total_gb"] > 0

            res_search = await c.tool_registry.execute(
                "workspace_search_text", {"query": "STAINCY"}, ToolExecutionContext()
            )
            assert res_search.success is True
            assert len(res_search.output["matches"]) >= 1

        asyncio.run(_mem_ops())

        # Proactive Engine opt-in toggles & check cycle
        pro_cfg = tc.patch("/api/agent/proactive/config", json={"enabled": True, "paused": False}).json()["config"]
        assert pro_cfg["enabled"] is True

        # Create a recoverable failed task to trigger a real proactive suggestion
        t_rec = c.task_manager.create_task(user_request="Pending review task", task_type="chat")
        asyncio.run(c.task_manager.transition(t_rec.id, c.task_manager.get_task(t_rec.id).status.__class__("FAILED"), message="Temp fail", recoverable=True))

        check_res = tc.post("/api/agent/proactive/check?force=false").json()
        assert len(check_res["created"]) >= 1
        evt_id = check_res["created"][0]["id"]
        # Running again does not duplicate the same pending notification
        check_res2 = tc.post("/api/agent/proactive/check?force=false").json()
        assert check_res2["created"] == []

        dis = tc.post(f"/api/agent/proactive/events/{evt_id}/dismiss").json()
        assert dis["event"]["status"] == "dismissed"


def test_real_cpu_lora_subprocess_worker_and_resource_guards(temp_settings, monkeypatch) -> None:
    """Spawns the standalone PyTorch CPU LoRA worker subprocess, verifies real metrics/checkpoint + cancel + memory guard."""
    app = create_app(temp_settings, prefer_dpapi=False)
    with TestClient(app) as tc:
        c: AppContainer = app.state.container
        # Ensure curated v2 splits exist cleanly with zero leakage across train/val/eval
        dm = c.brain_core.datasets
        train_hashes = {json.dumps(r["messages"], sort_keys=True) for r in dm.read_records("staincy_persona_v2_train")}
        val_hashes = {json.dumps(r["messages"], sort_keys=True) for r in dm.read_records("staincy_persona_v2_val")}
        eval_hashes = {json.dumps(r["messages"], sort_keys=True) for r in dm.read_records("staincy_persona_v2_eval")}
        assert train_hashes.isdisjoint(val_hashes)
        assert train_hashes.isdisjoint(eval_hashes)
        assert val_hashes.isdisjoint(eval_hashes)

        # 1. Create & run real isolated CPU LoRA training subprocess (local_micro_lm pipeline backend)
        exp_res = tc.post(
            "/api/brain/training/experiments",
            json={
                "name": "v02_cpu_lora_micro_verify",
                "train_dataset_id": "staincy_persona_v2_train",
                "val_dataset_id": "staincy_persona_v2_val",
                "training_config": {
                    "method": "cpu_lora",
                    "model_backend": "local_micro_lm",
                    "base_model_repo": "local/micro-transformer-smoke",
                    "ollama_base_tag": "micro-smoke",
                    "lora_r": 4,
                    "lora_alpha": 8,
                    "max_seq_length": 96,
                    "per_device_train_batch_size": 1,
                    "learning_rate": 0.002,
                    "max_steps": 6,
                    "checkpoint_every_steps": 3,
                    "max_cpu_threads": 2,
                    "max_ram_mb": 2048,
                    "min_free_ram_mb": 256,
                },
            },
        )
        assert exp_res.status_code == 200
        exp_id = exp_res.json()["experiment"]["experiment_id"]

        start_res = tc.post(f"/api/brain/training/experiments/{exp_id}/start")
        assert start_res.status_code == 200
        assert start_res.json()["experiment"]["status"] in ("running", "completed")

        final_exp: dict[str, Any] = start_res.json()["experiment"]
        for _ in range(280):
            final_exp = tc.get(f"/api/brain/training/experiments/{exp_id}").json()["experiment"]
            if final_exp["status"] in ("completed", "failed", "aborted_memory_guard", "cancelled"):
                break
            time.sleep(0.25)

        logs_res = tc.get(f"/api/brain/training/experiments/{exp_id}/logs").json()
        assert final_exp["status"] == "completed", f"Worker error: {final_exp.get('error_message')} stderr={logs_res.get('stderr_tail')}"
        assert final_exp["progress_pct"] == 100.0
        assert final_exp["checkpoint_path"]
        ckpt_full = c.brain_core.workspace.resolve_existing_brain_path(final_exp["checkpoint_path"])
        assert ckpt_full.exists()
        assert final_exp["metrics"]["steps_completed"] == 6
        assert isinstance(final_exp["metrics"]["train_loss_start"], float)
        assert isinstance(final_exp["metrics"]["train_loss_end"], float)
        assert final_exp["metrics"]["val_loss_after"] > 0

        assert len(logs_res["progress"]) >= 1

        # 2. Resource guard refuses launch cleanly when free RAM floor cannot be satisfied
        low_ram_exp = tc.post(
            "/api/brain/training/experiments",
            json={
                "name": "v02_low_ram_guard",
                "train_dataset_id": "staincy_persona_v2_train",
                "training_config": {
                    "method": "cpu_lora",
                    "model_backend": "local_micro_lm",
                    "min_free_ram_mb": 4096,
                    "max_steps": 4,
                },
            },
        ).json()["experiment"]
        from types import SimpleNamespace
        import psutil as _psutil

        real_vmem = _psutil.virtual_memory
        monkeypatch.setattr(
            _psutil,
            "virtual_memory",
            lambda: SimpleNamespace(total=real_vmem().total, available=512 * 1024 * 1024),
        )
        blocked_res = tc.post(f"/api/brain/training/experiments/{low_ram_exp['experiment_id']}/start").json()["experiment"]
        assert blocked_res["status"] == "blocked_low_memory"
        monkeypatch.setattr(_psutil, "virtual_memory", real_vmem)

        # 3. Cooperative cancellation cleanly stops long step loop via STOP_REQUESTED
        cancel_exp = tc.post(
            "/api/brain/training/experiments",
            json={
                "name": "v02_cancel_worker",
                "train_dataset_id": "staincy_persona_v2_train",
                "training_config": {
                    "method": "cpu_lora",
                    "model_backend": "local_micro_lm",
                    "max_steps": 120,
                    "checkpoint_every_steps": 50,
                    "max_cpu_threads": 2,
                    "min_free_ram_mb": 256,
                },
            },
        ).json()["experiment"]
        tc.post(f"/api/brain/training/experiments/{cancel_exp['experiment_id']}/start")
        time.sleep(0.3)
        tc.post(f"/api/brain/training/experiments/{cancel_exp['experiment_id']}/cancel")
        stopped: dict[str, Any] = {}
        for _ in range(200):
            stopped = tc.get(f"/api/brain/training/experiments/{cancel_exp['experiment_id']}").json()["experiment"]
            if stopped["status"] in ("cancelled", "completed", "failed"):
                break
            time.sleep(0.25)
        assert stopped["status"] == "cancelled"
