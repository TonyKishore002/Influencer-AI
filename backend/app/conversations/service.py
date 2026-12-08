from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional

from app.ai import AIMessage, AIRequest, AIRequestManager
from app.database import DatabaseManager, utc_now_iso
from app.logging import get_logger
from .context import ContextWindowManager
from .models import ConversationSession, MessageRecord

logger = get_logger("conversations")


class ConversationService:
    """Persistent multi-session conversation store with context management and summarization."""

    def __init__(self, db: DatabaseManager, max_context_tokens: int = 6000) -> None:
        self.db = db
        self.context_manager = ContextWindowManager(max_context_tokens=max_context_tokens)

    @staticmethod
    def _row_to_session(row: dict[str, Any]) -> ConversationSession:
        return ConversationSession(
            id=row["id"],
            title=row["title"],
            summary=row["summary"] or "",
            project_id=row["project_id"],
            active_provider_id=row["active_provider_id"],
            active_model=row["active_model"],
            last_summarized_message_id=row["last_summarized_message_id"],
            message_count=int(row["message_count"] or 0),
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_message(row: dict[str, Any]) -> MessageRecord:
        return MessageRecord(
            id=row["id"],
            conversation_id=row["conversation_id"],
            role=row["role"],
            content=row["content"],
            tool_calls=json.loads(row["tool_calls_json"] or "[]"),
            tool_results=json.loads(row["tool_results_json"] or "[]"),
            task_id=row["task_id"],
            provider_id=row["provider_id"],
            model=row["model"],
            token_usage=json.loads(row["token_usage_json"] or "{}"),
            is_summarized=bool(row["is_summarized"]),
            created_at=row["created_at"],
        )

    def create_session(
        self,
        *,
        title: str = "New Conversation",
        project_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ConversationSession:
        conv_id = f"conv_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO conversations (
                    id, title, summary, project_id, active_provider_id, active_model,
                    last_summarized_message_id, message_count, metadata_json, created_at, updated_at
                ) VALUES (?, ?, '', ?, NULL, NULL, NULL, 0, ?, ?, ?)
                """,
                (conv_id, title.strip() or "New Conversation", project_id, json.dumps(metadata or {}), now, now),
            )
        rec = self.get_session(conv_id)
        assert rec is not None
        return rec

    def get_session(self, conversation_id: str) -> Optional[ConversationSession]:
        row = self.db.fetchone("SELECT * FROM conversations WHERE id = ?", (conversation_id,))
        return self._row_to_session(row) if row is not None else None

    def get_or_create_default(self) -> ConversationSession:
        rows = self.db.fetchall("SELECT * FROM conversations ORDER BY updated_at DESC LIMIT 1")
        if rows:
            return self._row_to_session(rows[0])
        return self.create_session(title="Main Session")

    def list_sessions(self, limit: int = 30) -> List[ConversationSession]:
        rows = self.db.fetchall(
            "SELECT * FROM conversations ORDER BY updated_at DESC, rowid DESC LIMIT ?",
            (limit,),
        )
        return [self._row_to_session(r) for r in rows]

    def update_session(
        self,
        conversation_id: str,
        *,
        title: Optional[str] = None,
        summary: Optional[str] = None,
        project_id: Optional[str] = None,
        active_provider_id: Optional[str] = None,
        active_model: Optional[str] = None,
    ) -> Optional[ConversationSession]:
        existing = self.get_session(conversation_id)
        if existing is None:
            return None
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE conversations SET
                    title = ?, summary = ?, project_id = ?,
                    active_provider_id = ?, active_model = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title if title is not None else existing.title,
                    summary if summary is not None else existing.summary,
                    project_id if project_id is not None else existing.project_id,
                    active_provider_id if active_provider_id is not None else existing.active_provider_id,
                    active_model if active_model is not None else existing.active_model,
                    utc_now_iso(),
                    conversation_id,
                ),
            )
        return self.get_session(conversation_id)

    def delete_session(self, conversation_id: str) -> bool:
        with self.db.transaction() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return cur.rowcount > 0

    def add_message(
        self,
        conversation_id: str,
        *,
        role: str,
        content: str,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        tool_results: Optional[List[Dict[str, Any]]] = None,
        task_id: Optional[str] = None,
        provider_id: Optional[str] = None,
        model: Optional[str] = None,
        token_usage: Optional[Dict[str, Any]] = None,
    ) -> MessageRecord:
        session = self.get_session(conversation_id)
        if session is None:
            raise ValueError(f"Unknown conversation '{conversation_id}'")

        msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()

        # Auto-name default new sessions from the first meaningful user message
        new_title = session.title
        if role == "user" and session.message_count == 0 and session.title in ("New Conversation", "Main Session"):
            clean = " ".join(content.split())
            if clean:
                new_title = clean[:48] + ("..." if len(clean) > 48 else "")

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, tool_calls_json, tool_results_json,
                    task_id, provider_id, model, token_usage_json, is_summarized, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    msg_id,
                    conversation_id,
                    role,
                    content,
                    json.dumps(tool_calls or []),
                    json.dumps(tool_results or []),
                    task_id,
                    provider_id,
                    model,
                    json.dumps(token_usage or {}),
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE conversations SET
                    title = ?,
                    message_count = message_count + 1,
                    active_provider_id = COALESCE(?, active_provider_id),
                    active_model = COALESCE(?, active_model),
                    updated_at = ?
                WHERE id = ?
                """,
                (new_title, provider_id, model, now, conversation_id),
            )

        row = self.db.fetchone("SELECT * FROM messages WHERE id = ?", (msg_id,))
        assert row is not None
        return self._row_to_message(row)

    def get_messages(self, conversation_id: str, limit: int = 200) -> List[MessageRecord]:
        rows = self.db.fetchall(
            """
            SELECT * FROM (
                SELECT rowid AS _rid, * FROM messages WHERE conversation_id = ?
                ORDER BY created_at DESC, rowid DESC LIMIT ?
            ) ORDER BY created_at ASC, _rid ASC
            """,
            (conversation_id, limit),
        )
        return [self._row_to_message(r) for r in rows]

    async def summarize_session(
        self,
        conversation_id: str,
        *,
        ai_manager: Optional[AIRequestManager] = None,
        keep_recent: int = 6,
    ) -> ConversationSession:
        session = self.get_session(conversation_id)
        if session is None:
            raise ValueError(f"Unknown conversation '{conversation_id}'")

        all_messages = self.get_messages(conversation_id, limit=500)
        unsummarized = [m for m in all_messages if not m.is_summarized and m.role in ("user", "assistant")]
        if len(unsummarized) <= keep_recent:
            to_summarize = unsummarized
        else:
            to_summarize = unsummarized[:-keep_recent]

        if not to_summarize:
            return session

        summary_text = ""
        if ai_manager is not None:
            try:
                transcript = "\n".join(f"{m.role.upper()}: {m.content}" for m in to_summarize[-20:])
                prompt = (
                    "Summarize the following conversation segment concisely in 4-7 bullet points, "
                    "preserving facts, decisions, user preferences, and open tasks.\n\n"
                    f"Existing summary:\n{session.summary or '(none)'}\n\n"
                    f"Messages:\n{transcript}"
                )
                resp = await ai_manager.generate(
                    AIRequest(
                        model="",
                        system_prompt="You produce crisp, accurate conversation memory summaries.",
                        messages=[AIMessage(role="user", content=prompt)],
                        stream=False,
                        max_tokens=320,
                    ),
                    allow_fallback=False,
                    deadline_seconds=12.0,
                )
                summary_text = resp.content.strip()
            except Exception as exc:
                logger.debug("AI summarization unavailable (%s); using extractive summary", exc)

        if not summary_text:
            summary_text = self.context_manager.build_extractive_summary(session.summary, to_summarize)

        last_id = to_summarize[-1].id
        ids = [m.id for m in to_summarize]
        placeholders = ",".join("?" for _ in ids)
        with self.db.transaction() as conn:
            conn.execute(
                f"UPDATE messages SET is_summarized = 1 WHERE id IN ({placeholders})",
                tuple(ids),
            )
            conn.execute(
                """
                UPDATE conversations SET
                    summary = ?, last_summarized_message_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (summary_text, last_id, utc_now_iso(), conversation_id),
            )

        updated = self.get_session(conversation_id)
        assert updated is not None
        return updated

    async def maybe_auto_summarize(
        self,
        conversation_id: str,
        *,
        ai_manager: Optional[AIRequestManager] = None,
        threshold_messages: int = 18,
    ) -> None:
        rows = self.db.fetchall(
            "SELECT COUNT(*) AS cnt FROM messages WHERE conversation_id = ? AND is_summarized = 0",
            (conversation_id,),
        )
        cnt = int(rows[0]["cnt"]) if rows else 0
        if cnt >= threshold_messages:
            await self.summarize_session(conversation_id, ai_manager=ai_manager, keep_recent=8)
