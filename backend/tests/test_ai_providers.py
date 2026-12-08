from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.ai import (
    AIMessage,
    AIRequest,
    AIRequestManager,
    AIStreamChunk,
    OllamaProvider,
    ProviderRegistry,
)
from app.brain import BrainCore
from app.core.exceptions import ProviderNotConfiguredError, ProviderRequestError
from app.database import DatabaseManager
from app.security import SecretStore
from fake_ai import FakeStreamingAIProvider


def _make_registry(tmp_path: Path) -> tuple[DatabaseManager, ProviderRegistry]:
    db = DatabaseManager(tmp_path / "ai.db")
    db.initialize()
    secrets = SecretStore(db, tmp_path / ".vault.key", prefer_dpapi=False)
    brain = BrainCore(db, tmp_path / "staincy_brain")
    brain.initialize()
    reg = ProviderRegistry(db, secrets)
    reg.attach_brain_core(brain)
    reg.initialize()
    return db, reg


def test_local_first_defaults_and_disabled_provider_honesty(tmp_path: Path) -> None:
    async def _run() -> None:
        db, reg = _make_registry(tmp_path)
        active_id, active_model = reg.get_active_selection()
        assert active_id == "staincy_brain"
        assert active_model == "llama3.2:3b"
        assert reg.get_provider_order() == ["staincy_brain", "ollama"]
        for removed in ("gemini", "groq", "openrouter", "mistral", "cloudflare", "openai", "anthropic"):
            assert reg.get_config(removed) is None

        reg.update_config("staincy_brain", {"enabled": False})
        mgr = AIRequestManager(reg, db)
        with pytest.raises(ProviderNotConfiguredError):
            await mgr.generate(
                AIRequest(model="llama3.2:3b", messages=[AIMessage(role="user", content="hi")]),
                provider_id="staincy_brain",
                allow_fallback=False,
            )
        db.close()

    asyncio.run(_run())


def test_local_fallback_between_staincy_brain_and_ollama(tmp_path: Path) -> None:
    async def _run() -> None:
        db, reg = _make_registry(tmp_path)
        reg.set_fallback_enabled(True)
        reg.set_backup_selection("ollama", "llama3.2:3b")

        reg.register_adapter_override(
            "staincy_brain",
            lambda cfg, key: FakeStreamingAIProvider(
                cfg,
                key,
                scripted_turns=[ProviderRequestError("staincy_brain", "Busy cold load", status_code=503, retryable=False)],
            ),
        )
        reg.register_adapter_override(
            "ollama",
            lambda cfg, key: FakeStreamingAIProvider(cfg, key),
        )

        mgr = AIRequestManager(reg, db)
        resp = await mgr.generate(AIRequest(model="", messages=[AIMessage(role="user", content="Hello")]))
        assert resp.provider_id == "ollama"
        assert "STAINCY" in resp.content

        usage = mgr.get_usage_totals()
        assert usage["total_tokens"] == 23
        assert usage["estimated_cost_usd"] == 0.0
        db.close()

    asyncio.run(_run())


def test_ollama_provider_build_adapter(tmp_path: Path) -> None:
    db, reg = _make_registry(tmp_path)
    adapter = reg.build_adapter("ollama")
    assert isinstance(adapter, OllamaProvider)
    assert adapter.is_configured() is True
    db.close()
