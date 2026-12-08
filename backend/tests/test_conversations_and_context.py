from __future__ import annotations

import asyncio
from pathlib import Path

from app.conversations import ConversationService
from app.database import DatabaseManager


def test_conversation_persistence_window_and_summarization(tmp_path: Path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "conv.db"
        db = DatabaseManager(db_path)
        db.initialize()

        svc = ConversationService(db, max_context_tokens=1000)
        session = svc.create_session(title="Creator Strategy", project_id="proj_alpha")
        assert session.project_id == "proj_alpha"

        for i in range(12):
            svc.add_message(session.id, role="user", content=f"Planning message number {i} about content cadence.")
            svc.add_message(session.id, role="assistant", content=f"Response {i}: consider weekly deep dives.")

        messages = svc.get_messages(session.id)
        assert len(messages) == 24

        selected, _ = svc.context_manager.select_recent_messages(messages, reserved_prompt_tokens=200)
        assert len(selected) > 0
        assert selected[-1].content.startswith("Response 11:")

        summarized = await svc.summarize_session(session.id, keep_recent=4)
        assert summarized.summary != ""
        assert summarized.last_summarized_message_id is not None

        db.close()
        db2 = DatabaseManager(db_path)
        db2.initialize()
        svc2 = ConversationService(db2)
        reloaded = svc2.get_session(session.id)
        assert reloaded is not None
        assert reloaded.summary == summarized.summary
        assert len(svc2.get_messages(session.id)) == 24
        db2.close()

    asyncio.run(_run())
