from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.ai import (
    AIMessage,
    AIRequest,
    AIRequestManager,
    ProviderRegistry,
    ProviderRouter,
    estimate_request_cost_usd,
)
from app.brain import BrainCore
from app.core.exceptions import ProviderRequestError
from app.database import DatabaseManager
from app.security import SecretStore
from fake_ai import FakeStreamingAIProvider


def _make_registry(tmp_path: Path) -> tuple[DatabaseManager, ProviderRegistry]:
    db = DatabaseManager(tmp_path / "multiprovider.db")
    db.initialize()
    secrets = SecretStore(db, tmp_path / ".vault.key", prefer_dpapi=False)
    brain = BrainCore(db, tmp_path / "staincy_brain")
    brain.initialize()
    reg = ProviderRegistry(db, secrets)
    reg.attach_brain_core(brain)
    reg.initialize()
    return db, reg


def test_local_provider_catalog_order_capabilities_and_zero_cost(tmp_path: Path) -> None:
    db, reg = _make_registry(tmp_path)
    try:
        order = reg.get_provider_order()
        assert order == ["staincy_brain", "ollama"]

        for pid in ("staincy_brain", "ollama"):
            cfg = reg.get_config(pid)
            assert cfg is not None
            assert cfg.is_local is True
            assert cfg.requires_api_key is False
            status = reg.get_public_status(pid)
            assert status is not None
            assert status.is_configured is True
            assert status.capabilities.supports_streaming is True

        assert estimate_request_cost_usd("staincy_brain", "llama3.2:3b", 1000, 500) == 0.0
        assert estimate_request_cost_usd("ollama", "qwen3:4b", 1000, 500) == 0.0
    finally:
        db.close()


def test_health_cooldown_and_router_candidate_selection(tmp_path: Path) -> None:
    db, reg = _make_registry(tmp_path)
    try:
        router = ProviderRouter(reg, reg.health)
        reg.set_fallback_enabled(True)
        reg.health.record_failure(
            "staincy_brain",
            model="llama3.2:3b",
            message="Simulated timeout",
            http_status=504,
            error_category="timeout",
            consecutive_failure_threshold=1,
            cooldown_seconds=60.0,
        )
        req = AIRequest(model="llama3.2:3b", messages=[AIMessage(role="user", content="Hi")])
        plan = router.plan_route(req, allow_fallback=True, external_ai_allowed=False)
        assert [c.provider_id for c in plan.candidates] == ["ollama"]
        assert any(s["provider_id"] == "staincy_brain" for s in plan.skipped)
    finally:
        db.close()


def test_stream_mid_failure_never_silently_switches_provider(tmp_path: Path, monkeypatch) -> None:
    async def _run() -> None:
        monkeypatch.setattr(AIRequestManager, "compute_backoff_delay", classmethod(lambda cls, att, ra=None: 0.0))
        db, reg = _make_registry(tmp_path)
        try:
            reg.set_fallback_enabled(True)
            reg.update_config("staincy_brain", {"max_retries": 0})
            cfg = reg.get_config("staincy_brain")
            assert cfg is not None

            from app.ai import AIStreamChunk

            class _MidFailFake(FakeStreamingAIProvider):
                async def generate_stream(self, request: AIRequest):
                    yield AIStreamChunk(event_type="text_delta", text="Partial ")
                    raise ProviderRequestError("staincy_brain", "Local stream interrupted", status_code=504)

            reg.register_adapter_override("staincy_brain", lambda c, k: _MidFailFake(c, k))
            mgr = AIRequestManager(reg, db)
            with pytest.raises(ProviderRequestError, match="Local stream interrupted"):
                async for _ in mgr.generate_stream(
                    AIRequest(model="llama3.2:3b", messages=[AIMessage(role="user", content="Hi")]),
                    allow_fallback=True,
                ):
                    pass
        finally:
            db.close()

    asyncio.run(_run())
