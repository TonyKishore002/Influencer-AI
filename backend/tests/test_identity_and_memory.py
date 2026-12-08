from __future__ import annotations

import asyncio
from pathlib import Path

from app.database import DatabaseManager
from app.identity import IdentityManager
from app.memory import MemoryCategory, MemoryCreate, MemoryService, MemoryUpdate


def test_identity_loads_composes_and_updates(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "id.db")
    db.initialize()
    yaml_copy = tmp_path / "identity.yaml"
    src_yaml = Path(__file__).resolve().parents[1] / "config" / "identity.yaml"
    yaml_copy.write_text(src_yaml.read_text(encoding="utf-8"), encoding="utf-8")

    mgr = IdentityManager(db, yaml_copy)
    cfg = mgr.initialize()
    assert cfg.character.name == "STAINCY"
    assert "independent-minded" in cfg.personality_traits

    prompt = mgr.compose_system_prompt(
        relevant_memories=["[user_context] User prefers direct critique."],
        available_tool_names=["get_system_datetime"],
    )
    assert "STAINCY" in prompt
    assert "Never blindly agree" in prompt
    assert "CONVERSATION & RESPONSE CALIBRATION" in prompt
    assert "Casual Conversation:" in prompt
    assert "Emotional / Personal Moments:" in prompt
    assert "User prefers direct critique." in prompt

    prev_version = cfg.version
    cfg.personality_traits.append("analytical")
    updated = mgr.update_identity(cfg)
    assert updated.version == prev_version + 1
    assert "analytical" in mgr.get_identity().personality_traits

    # Re-instantiate from DB to verify persistence
    mgr2 = IdentityManager(db, yaml_copy)
    assert "analytical" in mgr2.initialize().personality_traits
    db.close()


def test_identity_v1_db_upgrades_to_v2_calibration(tmp_path: Path) -> None:
    """Existing v1 SQLite identity rows upgrade to v2 calibration, while custom tone overrides survive."""
    db = DatabaseManager(tmp_path / "id_upgrade.db")
    db.initialize()
    src_yaml = Path(__file__).resolve().parents[1] / "config" / "identity.yaml"
    yaml_copy = tmp_path / "identity.yaml"
    yaml_copy.write_text(src_yaml.read_text(encoding="utf-8"), encoding="utf-8")

    # Seed legacy v1 row in DB
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO identity_configs (id, version, config_json, source_path, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                IdentityManager.PRIMARY_ID,
                1,
                '{"version":1,"character":{"name":"STAINCY","role":"Persistent AI Companion & Creator Agent","pronouns":"she/her","self_description":"Legacy","nature_disclosure":"AI"},"personality_traits":["brave"],"behavioral_rules":["Never blindly agree"],"communication_style":{"tone":"Formal legacy tone","conciseness":"Short","advice_approach":"Advice","disagreement_style":"Direct"}}',
                str(yaml_copy),
                "2026-01-01T00:00:00Z",
            ),
        )

    mgr = IdentityManager(db, yaml_copy)
    upgraded = mgr.initialize()
    assert upgraded.version == 2
    assert upgraded.response_calibration.casual
    assert upgraded.response_calibration.emotional
    assert upgraded.response_calibration.complex
    assert len(upgraded.conversational_behaviors) > 0
    assert len(upgraded.avoid_over_explaining) > 0
    db.close()


def test_memory_categories_hybrid_search_and_selective_curation(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(tmp_path / "mem.db")
        db.initialize()
        svc = MemoryService(db)

        m1 = await svc.store(
            MemoryCreate(
                category=MemoryCategory.USER_CONTEXT,
                title="Creator Niche",
                content="User is launching a tech storytelling YouTube channel called SignalCraft.",
                importance=0.9,
                project_id="proj_signalcraft",
                tags=["youtube", "branding"],
            )
        )
        m2 = await svc.store(
            MemoryCreate(
                category=MemoryCategory.PROJECT,
                title="Visual Palette",
                content="SignalCraft thumbnails use high-contrast cyan and slate monochrome styling.",
                importance=0.8,
                project_id="proj_signalcraft",
            )
        )
        await svc.store(
            MemoryCreate(
                category=MemoryCategory.SEMANTIC,
                title="Python Runtime",
                content="Backend runs on FastAPI with SQLite WAL persistence.",
                importance=0.6,
            )
        )

        assert svc.stats()["total"] == 3

        hits = await svc.retrieve_relevant_context(
            "What branding style did we pick for SignalCraft thumbnails?",
            project_id="proj_signalcraft",
            min_relevance=0.18,
        )
        hit_ids = [h.memory.id for h in hits]
        assert m2.id in hit_ids

        unrelated = await svc.retrieve_relevant_context(
            "Tell me about quantum chromodynamics lattice simulations",
            min_relevance=0.25,
        )
        assert unrelated == []

        updated = await svc.update(m1.id, MemoryUpdate(importance=0.95))
        assert updated is not None and updated.importance == 0.95
        assert svc.delete(m1.id) is True
        assert svc.retrieve(m1.id) is None

        skipped = await svc.consider_interaction(user_message="ok thanks")
        assert skipped is None

        kept = await svc.consider_interaction(
            user_message="Please remember that my preferred video release schedule is Tuesdays at 9am."
        )
        assert kept is not None
        assert kept.category == MemoryCategory.USER_CONTEXT
        db.close()

    asyncio.run(_run())
