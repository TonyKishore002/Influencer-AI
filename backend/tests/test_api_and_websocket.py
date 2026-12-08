from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app
from fake_ai import FakeStreamingAIProvider


def test_rest_api_endpoints_and_local_first_defaults(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    st = client.get("/api/status").json()
    assert st["backend_ready"] is True
    assert st["ai"]["active_provider_id"] == "staincy_brain"
    assert st["ai"]["active_model"] == "llama3.2:3b"
    assert st["ai"]["is_local"] is True
    assert st["ai"]["local_only_mode"] is True
    assert st["ai"]["configured"] is True
    assert st["tools_count"] >= 9

    # Identity endpoint
    ident = client.get("/api/identity").json()["identity"]
    assert ident["character"]["name"] == "STAINCY"
    assert len(ident["values"]) >= 1
    assert len(ident["capabilities"]) >= 1

    # Disabled local provider must fail honestly, never fake an AI reply
    client.patch("/api/providers/staincy_brain", json={"enabled": False})
    chat_res = client.post("/api/chat", json={"message": "Hello STAINCY"})
    assert chat_res.status_code == 200
    assert chat_res.json()["task"]["status"] == "FAILED"
    assert "disabled" in chat_res.json()["task"]["error_message"].lower() or "not configured" in chat_res.json()["task"]["error_message"].lower()
    client.patch("/api/providers/staincy_brain", json={"enabled": True})

    # Local provider rejects cloud API keys cleanly; removed cloud providers return 404
    kres = client.post("/api/providers/staincy_brain/key", json={"api_key": "dummy"})
    assert kres.status_code == 400
    assert client.post("/api/providers/gemini/key", json={"api_key": "dummy"}).status_code == 404

    # Memory CRUD via REST
    mcreate = client.post(
        "/api/memory",
        json={
            "category": "project",
            "title": "Launch Goal",
            "content": "Ship STAINCY Phase 1 with clean desktop UX.",
            "importance": 0.85,
        },
    )
    assert mcreate.status_code == 200
    mem_id = mcreate.json()["memory"]["id"]

    msearch = client.get("/api/memory/search", params={"q": "Phase 1 desktop"})
    assert msearch.status_code == 200
    assert any(r["memory"]["id"] == mem_id for r in msearch.json()["results"])

    assert client.delete(f"/api/memory/{mem_id}").status_code == 200

    # Tools metadata endpoint
    tools = client.get("/api/tools").json()["tools"]
    tool_map = {t["name"]: t for t in tools}
    assert "workspace_write_note" in tool_map
    assert tool_map["workspace_write_note"]["requires_approval"] is True

    # Conversations + summary + logs + voice device/provider discovery
    conv_res = client.post("/api/conversations", json={"title": "Phase 1 Review"})
    assert conv_res.status_code == 200
    conv_id = conv_res.json()["conversation"]["id"]
    sum_res = client.post(f"/api/conversations/{conv_id}/summarize")
    assert sum_res.status_code == 200

    vp = client.get("/api/voice/providers")
    assert vp.status_code == 200
    assert any(p["id"] == "faster_whisper" for p in vp.json()["stt"])

    vdev = client.get("/api/voice/devices")
    assert vdev.status_code == 200
    assert isinstance(vdev.json()["devices"], list)

    logs_res = client.get("/api/logs")
    assert logs_res.status_code == 200
    assert len(logs_res.json()["logs"]) >= 1


def test_websocket_streaming_chat_and_ping(temp_settings) -> None:
    app = create_app(temp_settings, prefer_dpapi=False)
    with TestClient(app) as client:
        container = app.state.container
        container.provider_registry.register_adapter_override(
            "staincy_brain",
            lambda cfg, key: FakeStreamingAIProvider(cfg, key),
        )

        with client.websocket_connect("/ws") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "system.connected"
            assert hello["payload"]["backend_ready"] is True

            ws.send_json({"type": "ping", "payload": {}})
            pong = ws.receive_json()
            assert pong["type"] == "pong"

            ws.send_json({"type": "chat.send", "payload": {"message": "Hello over WebSocket"}})

            seen_types: list[str] = []
            deltas: list[str] = []
            for _ in range(20):
                evt = ws.receive_json()
                seen_types.append(evt["type"])
                if evt["type"] == "chat.delta":
                    deltas.append(evt["payload"]["delta"])
                if evt["type"] == "chat.completed":
                    break

            assert "chat.stream_start" in seen_types
            assert "chat.completed" in seen_types
            assert "".join(deltas) == "Hello from STAINCY."
