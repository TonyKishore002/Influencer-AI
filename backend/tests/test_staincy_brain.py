from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict

import httpx
import pytest
from fastapi.testclient import TestClient

from app.ai import AIMessage, AIRequest, AIToolSpec
from app.brain import DEV_HARDWARE_PROFILE, OllamaRuntimeAdapter, TrainingConfigSpec, foundation_model_catalog
from app.config import AppSettings
from app.core.container import AppContainer
from app.core.exceptions import ProviderRequestError, SandboxViolationError
from app.main import create_app


def _make_mock_ollama_transport(
    *,
    fail_chat: bool = False,
    installed_models: list[dict[str, Any]] | None = None,
) -> tuple[httpx.MockTransport, list[dict[str, Any]]]:
    recorded_chat_payloads: list[dict[str, Any]] = []
    models = installed_models or [
        {
            "name": "llama3.2:3b",
            "size": 2019393189,
            "details": {"parameter_size": "3.2B", "quantization_level": "Q4_K_M", "family": "llama"},
        },
        {
            "name": "qwen3:4b",
            "size": 2650000000,
            "details": {"parameter_size": "4B", "quantization_level": "Q4_K_M", "family": "qwen3"},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(200, json={"models": models})
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        if path == "/api/show":
            body = json.loads(request.content.decode("utf-8") or "{}")
            name = body.get("model", "llama3.2:3b")
            return httpx.Response(
                200,
                json={
                    "capabilities": ["completion", "tools"],
                    "details": {"parameter_size": "4B", "quantization_level": "Q4_K_M", "family": "qwen3"},
                    "model_info": {"qwen3.context_length": 32768},
                    "model": name,
                },
            )
        if path == "/api/pull":
            body = json.loads(request.content.decode("utf-8") or "{}")
            events = [
                json.dumps({"status": "pulling manifest"}),
                json.dumps({"status": "downloading", "total": 1000, "completed": 1000}),
                json.dumps({"status": "success"}),
            ]
            return httpx.Response(200, content=("\n".join(events) + "\n").encode("utf-8"))
        if path == "/api/chat":
            if fail_chat:
                return httpx.Response(503, json={"error": "simulated local runtime failure"})
            payload = json.loads(request.content.decode("utf-8") or "{}")
            recorded_chat_payloads.append(payload)
            messages = payload.get("messages", [])
            last_user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
            has_tool_result = any(m.get("role") == "tool" for m in messages)

            if "only valid json" in last_user.lower():
                reply_text = '{"status": "ok", "mode": "local"}'
            elif "4-bit quantization" in last_user.lower():
                reply_text = (
                    "4-bit Q4_K_M shrinks weight memory footprint so 3B-4B models fit smoothly inside 16 GB RAM with decent CPU bandwidth."
                )
            elif ".env" in last_user.lower():
                reply_text = "No, never commit .env API keys to GitHub because secrets get exposed in commit history."
            elif "two benefits" in last_user.lower():
                reply_text = "Running an LLM locally safeguards privacy on-device and keeps inference working offline without API latency."
            elif "dinner" in last_user.lower():
                reply_text = "Evening! Glad dinner's done—what are we tackling at the desk tonight?"
            elif "launching" in last_user.lower():
                reply_text = "Totally normal before your first launch—ship it cleanly, listen to early feedback, and iterate step by step."
            elif payload.get("tools") and not has_tool_result and "use tool" in last_user.lower():
                if payload.get("stream"):
                    lines = [
                        json.dumps(
                            {
                                "model": payload.get("model", "llama3.2:3b"),
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {"function": {"name": "list_tasks", "arguments": {"limit": 5}}}
                                    ],
                                },
                                "done": False,
                            }
                        ),
                        json.dumps({"done": True, "prompt_eval_count": 20, "eval_count": 8}),
                    ]
                    return httpx.Response(200, content=("\n".join(lines) + "\n").encode("utf-8"))
                return httpx.Response(
                    200,
                    json={
                        "model": payload.get("model", "llama3.2:3b"),
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"function": {"name": "list_tasks", "arguments": {"limit": 5}}}],
                        },
                        "prompt_eval_count": 20,
                        "eval_count": 8,
                    },
                )
            else:
                reply_text = f"Local brain reply ({payload.get('model')}): concise grounded answer ready."

            if payload.get("stream"):
                half = max(1, len(reply_text) // 2)
                lines = [
                    json.dumps({"model": payload.get("model"), "message": {"role": "assistant", "content": reply_text[:half]}, "done": False}),
                    json.dumps({"model": payload.get("model"), "message": {"role": "assistant", "content": reply_text[half:]}, "done": False}),
                    json.dumps({"done": True, "prompt_eval_count": 24, "eval_count": 18}),
                ]
                return httpx.Response(200, content=("\n".join(lines) + "\n").encode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "model": payload.get("model"),
                    "message": {"role": "assistant", "content": reply_text},
                    "prompt_eval_count": 24,
                    "eval_count": 18,
                },
            )
        return httpx.Response(404, json={"error": f"Unknown path {path}"})

    return httpx.MockTransport(handler), recorded_chat_payloads


def test_brain_catalog_workspace_isolation_and_provider_registration(temp_settings: AppSettings) -> None:
    container = AppContainer.create(temp_settings, prefer_dpapi=False)
    try:
        # 1. Hardware profile & catalog sanity
        assert DEV_HARDWARE_PROFILE.supports_cuda is False
        catalog = foundation_model_catalog()
        tags = {m.ollama_tag for m in catalog}
        assert {"qwen3:4b", "qwen2.5:3b", "llama3.2:3b", "qwen3:1.7b", "smollm2:135m"}.issubset(tags)

        # 2. Isolated brain directory structure & clearly-labeled datasets
        brain_root = temp_settings.resolved_brain_root()
        for sub in (
            "models",
            "datasets/raw",
            "datasets/curated",
            "datasets/training",
            "datasets/validation",
            "datasets/evaluation",
            "training",
            "evaluation",
            "artifacts",
            "configs",
            "experiments",
            "docs",
        ):
            assert (brain_root / sub).is_dir()

        assert (brain_root / "datasets/curated/sample_personality_v1.jsonl").exists()
        assert (brain_root / "datasets/curated/staincy_persona_v2.jsonl").exists()
        assert (brain_root / "datasets/evaluation/sample_eval_benchmark_v1.jsonl").exists()
        assert (brain_root / "models/versions.json").exists()
        assert (brain_root / "configs/brain_catalog.json").exists()

        # Path traversal protection inside BrainWorkspace
        with pytest.raises(SandboxViolationError):
            container.brain_core.workspace.resolve_existing_brain_path("../outside_secret.txt")

        # 3. Local-first ProviderRegistry places staincy_brain first with zero cloud dependencies
        order = container.provider_registry.get_provider_order()
        assert order == ["staincy_brain", "ollama"]
        brain_cfg = container.provider_registry.get_config("staincy_brain")
        assert brain_cfg is not None
        assert brain_cfg.is_local is True
        assert brain_cfg.requires_api_key is False
        assert brain_cfg.enabled is True
        adapter = container.provider_registry.build_adapter("staincy_brain")
        assert adapter.is_configured() is True
    finally:
        container.db.close()


def test_ollama_runtime_inspection_pull_guard_streaming_and_tool_roundtrip(temp_settings: AppSettings) -> None:
    transport, chat_payloads = _make_mock_ollama_transport()
    container = AppContainer.create(temp_settings, prefer_dpapi=False)
    container.brain_core.runtime = OllamaRuntimeAdapter(transport=transport)
    container.brain_core.evaluation.runtime = container.brain_core.runtime
    try:
        async def _run() -> None:
            status = await container.brain_core.get_runtime_status()
            assert status.reachable is True
            assert len(status.installed_models) == 2
            assert status.active_model_installed is True

            # Pull must fail cleanly without explicit confirm=True
            with pytest.raises(ValueError, match="confirm=True"):
                await container.brain_core.runtime.pull_model("qwen3:4b", confirm=False)

            pull_res = await container.brain_core.runtime.pull_model("qwen3:4b", confirm=True)
            assert pull_res["status"] == "success"

            # Inspect model capabilities via /api/show
            info = await container.brain_core.runtime.inspect_model("qwen3:4b")
            assert info is not None
            assert info.supports_tools is True
            assert info.context_length == 32768

            # Update config and activate brain provider
            container.brain_core.update_inference_config(
                {"active_model": "qwen3:4b", "num_ctx": 4096, "temperature": 0.45},
                registry=container.provider_registry,
            )
            container.brain_core.activate_as_provider(container.provider_registry, model="qwen3:4b")

            # Stream via AIRequestManager + BrainLocalProvider with tool spec and continuation
            req = AIRequest(
                model="qwen3:4b",
                system_prompt="You are STAINCY.",
                messages=[AIMessage(role="user", content="Please use tool to check tasks")],
                tools=[
                    AIToolSpec(
                        name="list_tasks",
                        description="List recent tasks",
                        parameters={"type": "object", "properties": {"limit": {"type": "integer"}}},
                    )
                ],
                stream=True,
            )
            chunks = []
            async for _pid, _model, chunk in container.ai_manager.generate_stream(req, provider_id="staincy_brain"):
                chunks.append(chunk)
            assert any(c.event_type == "tool_call" and c.tool_call and c.tool_call.name == "list_tasks" for c in chunks)
            assert any(c.event_type == "done" for c in chunks)
            assert chat_payloads[0]["options"]["num_ctx"] == 4096

            # Follow-up tool result turn preserves assistant.tool_calls + tool.tool_name
            req2 = AIRequest(
                model="qwen3:4b",
                system_prompt="You are STAINCY.",
                messages=[
                    AIMessage(role="user", content="Please use tool to check tasks"),
                    AIMessage(
                        role="assistant",
                        content="",
                        tool_calls=[chunks[0].tool_call],
                    ),
                    AIMessage(role="tool", tool_name="list_tasks", content='{"tasks": []}'),
                ],
                stream=False,
            )
            resp2 = await container.ai_manager.generate(req2, provider_id="staincy_brain")
            assert "Local brain reply" in resp2.content
            sent_msgs = chat_payloads[1]["messages"]
            assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in sent_msgs)
            assert any(m.get("role") == "tool" and m.get("tool_name") == "list_tasks" for m in sent_msgs)

            logs = container.brain_core.get_inference_logs(limit=10)
            assert logs["summary"]["total_calls"] == 2
            assert logs["summary"]["succeeded"] == 2

        asyncio.run(_run())
    finally:
        container.db.close()


def test_dataset_validation_editing_versioning_and_leak_free_split(temp_settings: AppSettings) -> None:
    container = AppContainer.create(temp_settings, prefer_dpapi=False)
    try:
        dm = container.brain_core.datasets
        # Seeded datasets remain clearly labeled & never auto-import user chats
        assert len(dm.list_datasets()) >= 2
        priv_report = dm.validate_dataset("sample_personality_v1")
        assert priv_report.valid is True
        assert priv_report.valid_records == 8
        assert priv_report.secret_warnings == 0

        # Import Alpaca + duplicate + secret-containing lines
        alpaca_lines = "\n".join(
            [
                json.dumps({"instruction": f"Question {i}", "output": f"Crisp answer {i}"})
                for i in range(6)
            ]
            + [
                json.dumps({"instruction": "Question 0", "output": "Crisp answer 0"}),
                json.dumps({"instruction": "Secret leak check", "output": "AIzaSySecretKey12345678901234567890"}),
            ]
        )
        ds, report = dm.import_content(
            name="Alpaca Persona Test",
            raw_content=alpaca_lines,
            stage="curated",
            input_format="alpaca",
        )
        assert report.valid is True
        assert report.duplicate_records == 1
        assert report.secret_warnings == 1

        # Remove secret row before splitting
        dm.delete_record(ds.id, 7)
        clean_report = dm.validate_dataset(ds.id)
        assert clean_report.secret_warnings == 0

        # Leak-free split deduplicates before partitioning
        splits = dm.split_dataset(ds.id, train_ratio=0.6, val_ratio=0.2, eval_ratio=0.2, seed=7)
        train_recs = {json.dumps(r["messages"], sort_keys=True) for r in dm.read_records(splits["training"].id)}
        val_recs = {json.dumps(r["messages"], sort_keys=True) for r in dm.read_records(splits["validation"].id)}
        eval_recs = {json.dumps(r["messages"], sort_keys=True) for r in dm.read_records(splits["evaluation"].id)}
        assert train_recs.isdisjoint(val_recs)
        assert train_recs.isdisjoint(eval_recs)
        assert val_recs.isdisjoint(eval_recs)
        assert len(train_recs) + len(val_recs) + len(eval_recs) == 6

        # Edit, preview, export, and version bump
        dm.add_record(
            ds.id,
            {"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hey there!"}]},
        )
        prev = dm.preview_records(ds.id, offset=0, limit=3)
        assert len(prev["records"]) == 3
        bumped = dm.bump_version(ds.id)
        assert bumped.version == "v2"
        exported_txt, fname, _ = dm.export_dataset(bumped.id, fmt="jsonl")
        assert fname.endswith(".jsonl")
        assert "Hey there!" in exported_txt
    finally:
        container.db.close()


def test_training_prep_guard_evaluation_comparison_and_version_immutability(temp_settings: AppSettings) -> None:
    transport, _ = _make_mock_ollama_transport()
    container = AppContainer.create(temp_settings, prefer_dpapi=False)
    container.brain_core.runtime = OllamaRuntimeAdapter(transport=transport)
    container.brain_core.evaluation.runtime = container.brain_core.runtime
    try:
        # 1. Training prep & hardware safety gate
        tm = container.brain_core.training
        env = tm.assess_environment()
        assert env["ready_for_local_qlora"] is False
        assert any("CUDA" in r for r in env["blocking_reasons"])

        with pytest.raises(ValueError, match="Evaluation datasets"):
            tm.create_experiment(name="bad_leak_exp", train_dataset_id="sample_eval_benchmark_v1")

        exp = tm.create_experiment(
            name="staincy_v0_1_qlora",
            train_dataset_id="sample_personality_v1",
            training_config=TrainingConfigSpec(lora_r=8, lora_alpha=16),
        )
        assert exp.status == "prepared"
        exp_dir = container.brain_core.workspace.resolve_existing_brain_path(exp.artifact_dir)
        assert (exp_dir / "config.json").exists()
        assert (exp_dir / "train_recipe.py").exists()
        assert (exp_dir / "Modelfile.template").exists()

        # Refuse unsafe CPU training
        blocked = tm.start_training(exp.experiment_id)
        assert blocked.status == "blocked_no_gpu"
        assert "CUDA" in blocked.error_message

        # 2. Evaluation reproducibility + comparison + failure honesty (no fabricated score)
        vm = container.brain_core.versions
        exp_ver = vm.create_version(
            model_name="qwen3:4b",
            base_model="Qwen/Qwen3-4B",
            status="Experimental",
            notes="Candidate evaluation version",
        )

        # Immutable guard: Base/Experimental core fields cannot be silently overwritten
        with pytest.raises(ValueError, match="immutable"):
            vm.update_metadata("ver_qwen3_4b_base", model_name="tampered:model")

        # Cannot create "Trained" without real experiment_id
        with pytest.raises(ValueError, match="experiment_id"):
            vm.create_version(model_name="fake", base_model="fake", status="Trained")

        async def _evals() -> None:
            ev1 = await container.brain_core.evaluation.run_evaluation(
                dataset_id="sample_eval_benchmark_v1",
                model_name="llama3.2:3b",
                model_version_id=exp_ver.version_id,
            )
            assert ev1.status == "completed"
            assert ev1.passed_cases >= 4
            assert ev1.metrics["avg_overall_score"] > 0.6

            ev2 = await container.brain_core.evaluation.run_evaluation(
                dataset_id="sample_eval_benchmark_v1",
                model_name="qwen3:4b",
            )
            comp = container.brain_core.evaluation.compare_evaluations(ev1.eval_id, ev2.eval_id)
            assert "deltas" in comp
            assert len(comp["per_case"]) == 6

            # Failed runtime produces 0.0 score & status='failed' — never fabricates a score
            fail_transport, _ = _make_mock_ollama_transport(fail_chat=True)
            container.brain_core.evaluation.runtime = OllamaRuntimeAdapter(transport=fail_transport)
            ev_fail = await container.brain_core.evaluation.run_evaluation(
                dataset_id="sample_eval_benchmark_v1",
                model_name="llama3.2:3b",
                max_cases=2,
            )
            assert ev_fail.status == "failed"
            assert ev_fail.passed_cases == 0
            assert ev_fail.metrics["avg_overall_score"] == 0.0

        asyncio.run(_evals())

        # Attached eval moved Experimental -> Evaluated cleanly, then Approved
        refreshed_ver = vm.get_version(exp_ver.version_id)
        assert refreshed_ver.status == "Evaluated"
        approved = vm.transition_status(exp_ver.version_id, "Approved")
        assert approved.status == "Approved"
    finally:
        container.db.close()


def test_local_only_privacy_blocks_cloud_fallback_and_rest_api_end_to_end(temp_settings: AppSettings) -> None:
    app = create_app(temp_settings, prefer_dpapi=False)
    with TestClient(app) as tc:
        container: AppContainer = app.state.container
        # Wire failing mock Ollama onto runtime & verify removed cloud fallback never triggers
        fail_transport, _ = _make_mock_ollama_transport(fail_chat=True)
        container.brain_core.runtime = OllamaRuntimeAdapter(transport=fail_transport)
        container.provider_registry.set_fallback_enabled(False)

        # 1. Verify strict local_only_mode via REST API -> syncs security.privacy & staincy_brain
        resp = tc.patch("/api/brain/config", json={"local_only_mode": True, "active_model": "llama3.2:3b"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["local_only_effective"] is True
        assert body["external_ai_allowed"] is False

        # 2. Local runtime failure under local_only_mode stays strictly on staincy_brain
        async def _verify_no_cloud_leak() -> None:
            req = AIRequest(model="llama3.2:3b", messages=[AIMessage(role="user", content="Hi")])
            with pytest.raises(ProviderRequestError) as exc_info:
                await container.ai_manager.generate(req, allow_fallback=True)
            assert exc_info.value.provider_id == "staincy_brain"

        asyncio.run(_verify_no_cloud_leak())

        # 3. Swap in working mock Ollama and verify REST + full orchestrator chat turn work
        ok_transport, _ = _make_mock_ollama_transport(fail_chat=False)
        container.brain_core.runtime = OllamaRuntimeAdapter(transport=ok_transport)
        container.brain_core.evaluation.runtime = container.brain_core.runtime

        status_res = tc.get("/api/brain/status")
        assert status_res.status_code == 200
        assert status_res.json()["active_provider_is_brain"] is True

        # Unconfirmed pull rejected with 400
        pull_unconfirmed = tc.post("/api/brain/runtime/pull", json={"model_name": "qwen3:4b", "confirm": False})
        assert pull_unconfirmed.status_code == 400

        # End-to-end chat via REST -> AgentOrchestrator -> BrainLocalProvider -> Ollama
        chat_res = tc.post("/api/chat", json={"message": "Hey Staincy, quick local check!"})
        assert chat_res.status_code == 200
        chat_data = chat_res.json()
        assert chat_data["task"]["status"] == "COMPLETED"
        assert "Local brain reply" in chat_data["task"]["result_text"]
        assert any(
            m["role"] == "assistant" and "Local brain reply" in m["content"]
            for m in chat_data["messages"]
        )

        # Ensure private chat message was NEVER auto-ingested into any brain dataset
        for ds in container.brain_core.datasets.list_datasets():
            raw_txt = "\n".join(json.dumps(r) for r in container.brain_core.datasets.read_records(ds.id))
            assert "Hey Staincy, quick local check!" not in raw_txt

        # Inference log recorded cleanly
        logs_res = tc.get("/api/brain/logs")
        assert logs_res.status_code == 200
        assert logs_res.json()["summary"]["succeeded"] >= 1


def test_real_chat_websocket_and_restart_persistence_routes_to_staincy_brain(temp_settings: AppSettings) -> None:
    """Covers Brain activation -> WebSocket/REST chat -> cloud provider absence -> restart persistence."""
    transport, chat_payloads = _make_mock_ollama_transport(fail_chat=False)

    # First backend boot: activate staincy_brain + llama3.2:3b, send WS & REST messages, test Ollama down
    app1 = create_app(temp_settings, prefer_dpapi=False)
    with TestClient(app1) as tc1:
        c1: AppContainer = app1.state.container
        c1.brain_core.runtime = OllamaRuntimeAdapter(transport=transport)

        # Activate Brain with llama3.2:3b using PATCH /api/brain/config {activate: true}
        cfg_res = tc1.patch(
            "/api/brain/config",
            json={"active_model": "llama3.2:3b", "local_only_mode": True, "activate": True},
        )
        assert cfg_res.status_code == 200
        assert cfg_res.json()["active_provider"] == "staincy_brain"
        assert cfg_res.json()["active_provider_model"] == "llama3.2:3b"
        assert cfg_res.json()["local_only_effective"] is True

        # Selecting removed cloud Gemini returns 404
        sel_cloud = tc1.post("/api/providers/select", json={"provider_id": "gemini", "model": "gemini-4-hydrogen"})
        assert sel_cloud.status_code == 404

        # Status reflects LOCAL BRAIN cleanly
        st = tc1.get("/api/status").json()
        assert st["ai"]["active_provider_id"] == "staincy_brain"
        assert st["ai"]["active_model"] == "llama3.2:3b"
        assert st["ai"]["is_local"] is True
        assert st["ai"]["local_only_mode"] is True

        # Exact desktop WebSocket pipeline: system.connected -> chat.send -> chat.delta -> chat.completed
        with tc1.websocket_connect("/ws") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "system.connected"
            assert hello["payload"]["active_provider_id"] == "staincy_brain"
            assert hello["payload"]["active_model"] == "llama3.2:3b"
            assert hello["payload"]["active_is_local"] is True
            assert hello["payload"]["local_only_mode"] is True

            ws.send_json({"type": "chat.send", "payload": {"message": "Hi Staincy over WebSocket!", "source": "text"}})
            events: list[dict[str, Any]] = []
            for _ in range(30):
                evt = ws.receive_json()
                events.append(evt)
                if evt["type"] == "chat.completed":
                    break

            deltas = [e for e in events if e["type"] == "chat.delta"]
            completed = [e for e in events if e["type"] == "chat.completed"]
            assert deltas, "Expected streaming chat.delta events from local Brain"
            assert all(d["payload"]["provider_id"] == "staincy_brain" for d in deltas)
            assert all(d["payload"]["model"] == "llama3.2:3b" for d in deltas)
            assert len(completed) == 1
            msg_payload = completed[0]["payload"]["message"]
            assert msg_payload["provider_id"] == "staincy_brain"
            assert msg_payload["model"] == "llama3.2:3b"
            assert "Local brain reply (llama3.2:3b)" in msg_payload["content"]

        # Simulate Ollama daemon unreachable while local-only mode is on -> clear local error, NEVER fallback to Gemini
        unreachable_transport = httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectError("connection refused")))
        c1.brain_core.runtime = OllamaRuntimeAdapter(transport=unreachable_transport)
        down_res = tc1.post("/api/chat", json={"message": "Is Ollama up?"})
        assert down_res.status_code == 200
        assert down_res.json()["task"]["status"] == "FAILED"
        err_msg = (down_res.json()["task"]["error_message"] or "").lower()
        assert "ollama" in err_msg and "unreachable" in err_msg

    # Second backend boot (simulating full app restart on same SQLite DB): selection must persist (never revert to cloud)
    app2 = create_app(temp_settings, prefer_dpapi=False)
    with TestClient(app2) as tc2:
        c2: AppContainer = app2.state.container
        c2.brain_core.runtime = OllamaRuntimeAdapter(transport=transport)

        st2 = tc2.get("/api/status").json()
        assert st2["ai"]["active_provider_id"] == "staincy_brain"
        assert st2["ai"]["active_model"] == "llama3.2:3b"
        assert st2["ai"]["local_only_mode"] is True

        rest_chat = tc2.post("/api/chat", json={"message": "Verify after restart"})
        assert rest_chat.status_code == 200
        rest_body = rest_chat.json()
        assert rest_body["task"]["status"] == "COMPLETED"
        assistant_msgs = [m for m in rest_body["messages"] if m["role"] == "assistant"]
        assert assistant_msgs[-1]["provider_id"] == "staincy_brain"
        assert assistant_msgs[-1]["model"] == "llama3.2:3b"
        assert any(p.get("model") == "llama3.2:3b" for p in chat_payloads)

