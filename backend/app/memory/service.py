from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from app.database import DatabaseManager, utc_now_iso
from app.logging import get_logger
from .curator import MemoryCurator
from .embeddings import BaseEmbeddingProvider, LocalHashedNgramEmbedder
from .models import (
    MemoryCategory,
    MemoryCreate,
    MemoryRecord,
    MemorySearchHit,
    MemoryUpdate,
)

logger = get_logger("memory")
_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class MemoryService:
    """SQLite-backed persistent memory across all 6 memory categories with hybrid search."""

    def __init__(
        self,
        db: DatabaseManager,
        embedder: BaseEmbeddingProvider | None = None,
        curator: MemoryCurator | None = None,
    ) -> None:
        self.db = db
        self.embedder: BaseEmbeddingProvider = embedder or LocalHashedNgramEmbedder()
        self.curator = curator or MemoryCurator()

    def set_embedder(self, embedder: BaseEmbeddingProvider) -> None:
        self.embedder = embedder

    @staticmethod
    def _row_to_record(row: dict) -> MemoryRecord:
        keys = row.keys() if hasattr(row, "keys") else ()
        return MemoryRecord(
            id=row["id"],
            category=MemoryCategory(row["category"]),
            title=row["title"] or "",
            content=row["content"],
            summary=row["summary"] or "",
            importance=float(row["importance"]),
            project_id=row["project_id"],
            source_conversation_id=row["source_conversation_id"],
            source_task_id=row["source_task_id"],
            tags=json.loads(row["tags_json"] or "[]"),
            subtype=(row["subtype"] or "") if "subtype" in keys else "",
            approved=bool(row["approved"]) if "approved" in keys and row["approved"] is not None else True,
            expires_at=row["expires_at"] if "expires_at" in keys else None,
            metadata=json.loads(row["metadata_json"] or "{}") if "metadata_json" in keys else {},
            embedding_model=row["embedding_model"] or "",
            access_count=int(row["access_count"] or 0),
            last_accessed_at=row["last_accessed_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def store(self, item: MemoryCreate, *, deduplicate: bool = True) -> MemoryRecord:
        clean_content = item.content.strip()
        if not clean_content:
            raise ValueError("Memory content cannot be empty")

        text_for_vec = f"{item.title} {clean_content}".strip()
        vectors = await self.embedder.embed([text_for_vec])
        vec = vectors[0] if vectors else []

        if deduplicate:
            existing = await self._find_near_duplicate(
                clean_content=clean_content,
                vec=vec,
                category=item.category,
                project_id=item.project_id,
            )
            if existing is not None:
                new_importance = max(existing.importance, item.importance)
                merged_tags = sorted(set(existing.tags) | set(item.tags))
                return await self.update(
                    existing.id,
                    MemoryUpdate(
                        importance=new_importance,
                        tags=merged_tags,
                        summary=item.summary or existing.summary,
                    ),
                ) or existing

        mem_id = f"mem_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        title = item.title.strip() or MemoryCurator._make_title(clean_content)
        expires_at = item.expires_at
        if expires_at is None and item.ttl_seconds is not None:
            expires_at = (datetime.now(timezone.utc) + timedelta(seconds=int(item.ttl_seconds))).isoformat()

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO memories (
                    id, category, title, content, summary, importance,
                    project_id, source_conversation_id, source_task_id,
                    tags_json, subtype, approved, expires_at, metadata_json,
                    embedding_json, embedding_model,
                    access_count, last_accessed_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)
                """,
                (
                    mem_id,
                    item.category.value,
                    title,
                    clean_content,
                    item.summary.strip(),
                    float(item.importance),
                    item.project_id,
                    item.source_conversation_id,
                    item.source_task_id,
                    json.dumps(item.tags),
                    (item.subtype or "").strip(),
                    1 if item.approved else 0,
                    expires_at,
                    json.dumps(item.metadata or {}),
                    json.dumps(vec),
                    self.embedder.model_name,
                    now,
                    now,
                ),
            )

        self.db.log_activity(
            category="memory",
            action="memory_stored",
            message=f"Stored {item.category.value} memory: {title}",
            conversation_id=item.source_conversation_id,
            task_id=item.source_task_id,
            details={"memory_id": mem_id, "importance": item.importance},
        )
        record = self.retrieve(mem_id, track_access=False)
        assert record is not None
        return record

    async def _find_near_duplicate(
        self,
        *,
        clean_content: str,
        vec: list[float],
        category: MemoryCategory,
        project_id: str | None,
    ) -> Optional[MemoryRecord]:
        rows = self.db.fetchall(
            """
            SELECT * FROM memories
            WHERE category = ? AND COALESCE(project_id, '') = COALESCE(?, '')
            ORDER BY updated_at DESC LIMIT 60
            """,
            (category.value, project_id),
        )
        lowered = " ".join(clean_content.lower().split())
        for row in rows:
            existing_norm = " ".join(row["content"].lower().split())
            if existing_norm == lowered:
                return self._row_to_record(row)
            if vec and row["embedding_json"]:
                try:
                    existing_vec = json.loads(row["embedding_json"])
                    if (
                        row["embedding_model"] == self.embedder.model_name
                        and self.embedder.cosine_similarity(vec, existing_vec) >= 0.94
                    ):
                        return self._row_to_record(row)
                except Exception:
                    continue
        return None

    def retrieve(self, memory_id: str, *, track_access: bool = True) -> Optional[MemoryRecord]:
        row = self.db.fetchone("SELECT * FROM memories WHERE id = ?", (memory_id,))
        if row is None:
            return None
        if track_access:
            now = utc_now_iso()
            with self.db.transaction() as conn:
                conn.execute(
                    "UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? WHERE id = ?",
                    (now, memory_id),
                )
            row["access_count"] = int(row["access_count"] or 0) + 1
            row["last_accessed_at"] = now
        return self._row_to_record(row)

    def list_memories(
        self,
        *,
        category: MemoryCategory | None = None,
        subtype: str | None = None,
        approved_only: bool = False,
        include_expired: bool = False,
        project_id: str | None = None,
        min_importance: float = 0.0,
        limit: int = 50,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        clauses = ["importance >= ?"]
        params: list[object] = [min_importance]
        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        if subtype:
            clauses.append("subtype = ?")
            params.append(subtype.strip())
        if approved_only:
            clauses.append("approved = 1")
        if not include_expired:
            clauses.append("(expires_at IS NULL OR expires_at > ?)")
            params.append(utc_now_iso())
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        where = " AND ".join(clauses)
        rows = self.db.fetchall(
            f"SELECT * FROM memories WHERE {where} ORDER BY importance DESC, updated_at DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        return [self._row_to_record(r) for r in rows]

    async def update(self, memory_id: str, patch: MemoryUpdate) -> Optional[MemoryRecord]:
        existing = self.db.fetchone("SELECT * FROM memories WHERE id = ?", (memory_id,))
        if existing is None:
            return None

        title = patch.title if patch.title is not None else existing["title"]
        content = patch.content.strip() if patch.content is not None else existing["content"]
        summary = patch.summary if patch.summary is not None else existing["summary"]
        importance = patch.importance if patch.importance is not None else float(existing["importance"])
        project_id = patch.project_id if patch.project_id is not None else existing["project_id"]
        category = patch.category.value if patch.category is not None else existing["category"]
        tags_json = json.dumps(patch.tags) if patch.tags is not None else existing["tags_json"]
        subtype = patch.subtype if patch.subtype is not None else (existing["subtype"] or "")
        approved = (1 if patch.approved else 0) if patch.approved is not None else int(existing["approved"] if existing["approved"] is not None else 1)
        expires_at = existing["expires_at"]
        if patch.expires_at is not None:
            expires_at = patch.expires_at
        elif patch.ttl_seconds is not None:
            expires_at = (datetime.now(timezone.utc) + timedelta(seconds=int(patch.ttl_seconds))).isoformat()
        meta_obj = json.loads(existing["metadata_json"] or "{}")
        if patch.metadata is not None:
            meta_obj.update(patch.metadata)

        embedding_json = existing["embedding_json"]
        embedding_model = existing["embedding_model"]
        if patch.content is not None or patch.title is not None:
            vecs = await self.embedder.embed([f"{title} {content}".strip()])
            if vecs:
                embedding_json = json.dumps(vecs[0])
                embedding_model = self.embedder.model_name

        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE memories SET
                    category = ?, title = ?, content = ?, summary = ?,
                    importance = ?, project_id = ?, tags_json = ?,
                    subtype = ?, approved = ?, expires_at = ?, metadata_json = ?,
                    embedding_json = ?, embedding_model = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    category,
                    title,
                    content,
                    summary,
                    float(importance),
                    project_id,
                    tags_json,
                    subtype,
                    approved,
                    expires_at,
                    json.dumps(meta_obj),
                    embedding_json,
                    embedding_model,
                    utc_now_iso(),
                    memory_id,
                ),
            )
        return self.retrieve(memory_id, track_access=False)

    async def correct_memory(
        self,
        memory_id: str,
        corrected_content: str,
        *,
        title: Optional[str] = None,
        importance: Optional[float] = None,
    ) -> Optional[MemoryRecord]:
        """Explicitly correct an outdated/mistaken stored memory while preserving correction audit metadata."""
        clean = (corrected_content or "").strip()
        if not clean:
            raise ValueError("Corrected memory content cannot be empty.")
        existing = self.retrieve(memory_id, track_access=False)
        if existing is None:
            return None
        history = list(existing.metadata.get("correction_history") or [])
        history.append({"previous_content": existing.content[:300], "corrected_at": utc_now_iso()})
        updated = await self.update(
            memory_id,
            MemoryUpdate(
                title=title,
                content=clean,
                importance=importance,
                approved=True,
                metadata={"correction_history": history[-5:], "corrected": True},
            ),
        )
        self.db.log_activity(
            category="memory",
            action="memory_corrected",
            message=f"Corrected memory {memory_id}",
        )
        return updated

    def purge_expired(self) -> int:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (now,),
            )
            count = cur.rowcount
        if count:
            self.db.log_activity(
                category="memory",
                action="expired_memories_purged",
                message=f"Purged {count} expired memory record(s)",
            )
        return count

    def delete(self, memory_id: str) -> bool:
        with self.db.transaction() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            deleted = cur.rowcount > 0
        if deleted:
            self.db.log_activity(
                category="memory",
                action="memory_deleted",
                message=f"Deleted memory {memory_id}",
            )
        return deleted

    def clear_category(self, category: MemoryCategory) -> int:
        with self.db.transaction() as conn:
            cur = conn.execute("DELETE FROM memories WHERE category = ?", (category.value,))
            count = cur.rowcount
        self.db.log_activity(
            category="memory",
            action="memory_category_cleared",
            message=f"Cleared {count} memories in category {category.value}",
        )
        return count

    async def mark_importance(self, memory_id: str, importance: float) -> Optional[MemoryRecord]:
        return await self.update(memory_id, MemoryUpdate(importance=max(0.0, min(1.0, importance))))

    async def associate_project(self, memory_id: str, project_id: str) -> Optional[MemoryRecord]:
        return await self.update(memory_id, MemoryUpdate(project_id=project_id))

    async def search(
        self,
        query: str,
        *,
        category: MemoryCategory | None = None,
        project_id: str | None = None,
        limit: int = 8,
        min_score: float = 0.05,
    ) -> list[MemorySearchHit]:
        clean_q = (query or "").strip()
        if not clean_q:
            records = self.list_memories(category=category, project_id=project_id, limit=limit)
            return [MemorySearchHit(memory=r, score=r.importance) for r in records]

        query_vec = (await self.embedder.embed([clean_q]))[0]
        fts_scores: dict[str, float] = {}

        tokens = _FTS_TOKEN_RE.findall(clean_q.lower())
        if tokens:
            fts_expr = " OR ".join(f'"{t}"' for t in tokens[:12])
            try:
                fts_rows = self.db.fetchall(
                    """
                    SELECT m.id, bm25(memories_fts) AS rank
                    FROM memories_fts
                    JOIN memories m ON m.rowid = memories_fts.rowid
                    WHERE memories_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT 40
                    """,
                    (fts_expr,),
                )
                for r in fts_rows:
                    # bm25 returns negative numbers closer to 0 or more negative for better matches depending on SQLite build
                    raw_rank = abs(float(r["rank"]))
                    fts_scores[r["id"]] = min(1.0, 0.35 + (raw_rank / (raw_rank + 2.0)) * 0.65)
            except Exception as exc:
                logger.debug("FTS5 search skipped (%s)", exc)

        clauses = ["(expires_at IS NULL OR expires_at > ?)"]
        params: list[object] = [utc_now_iso()]
        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        if project_id is not None:
            clauses.append("(project_id = ? OR project_id IS NULL)")
            params.append(project_id)

        candidate_rows = self.db.fetchall(
            f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY importance DESC, updated_at DESC LIMIT 250",
            tuple(params),
        )

        now_ts = datetime.now(timezone.utc).timestamp()
        hits: list[MemorySearchHit] = []
        for row in candidate_rows:
            mem_id = row["id"]
            lex = fts_scores.get(mem_id, 0.0)
            if lex == 0.0 and tokens:
                haystack = f"{row['title']} {row['content']} {row['tags_json']}".lower()
                matched = sum(1 for t in set(tokens) if t in haystack)
                if matched:
                    lex = matched / max(1, len(set(tokens)))

            vec_score = 0.0
            if row["embedding_json"]:
                try:
                    stored_vec = json.loads(row["embedding_json"])
                    if row["embedding_model"] == self.embedder.model_name:
                        vec_score = self.embedder.cosine_similarity(query_vec, stored_vec)
                except Exception:
                    vec_score = 0.0

            relevance = max(vec_score, lex * 0.85, (vec_score * 0.55) + (lex * 0.45))
            if relevance < min_score:
                continue

            importance_bonus = float(row["importance"]) * 0.2
            project_bonus = 0.12 if (project_id and row["project_id"] == project_id) else 0.0
            try:
                updated_ts = datetime.fromisoformat(row["updated_at"]).timestamp()
                age_days = max(0.0, (now_ts - updated_ts) / 86400.0)
                recency_bonus = 0.08 * math.exp(-age_days / 30.0)
            except Exception:
                recency_bonus = 0.0

            total_score = relevance + importance_bonus + project_bonus + recency_bonus
            hits.append(
                MemorySearchHit(
                    memory=self._row_to_record(row),
                    score=round(total_score, 4),
                    lexical_score=round(lex, 4),
                    vector_score=round(vec_score, 4),
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]

    async def retrieve_relevant_context(
        self,
        query: str,
        *,
        project_id: str | None = None,
        limit: int = 6,
        min_relevance: float = 0.18,
    ) -> list[MemorySearchHit]:
        """Retrieve relevant, bounded memories without injecting unrelated noise."""
        hits = await self.search(
            query,
            project_id=project_id,
            limit=limit * 2,
            min_score=min_relevance,
        )
        selected = [h for h in hits if max(h.vector_score, h.lexical_score) >= min_relevance][:limit]
        for hit in selected:
            self.retrieve(hit.memory.id, track_access=True)
        return selected

    async def consider_interaction(
        self,
        *,
        user_message: str,
        assistant_response: str = "",
        conversation_id: str | None = None,
        task_id: str | None = None,
        project_id: str | None = None,
        enabled: bool = True,
    ) -> Optional[MemoryRecord]:
        """Selectively retain durable memories from an interaction turn."""
        if not enabled:
            return None
        decision = self.curator.evaluate_turn(
            user_message=user_message,
            assistant_response=assistant_response,
            project_id=project_id,
        )
        if not decision.should_store:
            return None
        return await self.store(
            MemoryCreate(
                category=decision.category,
                title=decision.title,
                content=decision.content,
                importance=decision.importance,
                project_id=project_id,
                source_conversation_id=conversation_id,
                source_task_id=task_id,
                tags=decision.tags,
            )
        )

    def summarize_memories(self, records: list[MemoryRecord]) -> str:
        if not records:
            return "No stored memories match this filter."
        lines = []
        for rec in records[:20]:
            prefix = f"[{rec.category.value} | imp={rec.importance:.2f}]"
            body = rec.summary.strip() or rec.content.strip()
            if len(body) > 160:
                body = body[:157] + "..."
            lines.append(f"{prefix} {body}")
        return "\n".join(lines)

    def stats(self) -> dict[str, object]:
        now = utc_now_iso()
        rows = self.db.fetchall(
            "SELECT category, COUNT(*) AS count FROM memories WHERE expires_at IS NULL OR expires_at > ? GROUP BY category",
            (now,),
        )
        counts = {cat.value: 0 for cat in MemoryCategory}
        total = 0
        for row in rows:
            counts[row["category"]] = int(row["count"])
            total += int(row["count"])
        sub_rows = self.db.fetchall(
            "SELECT subtype, COUNT(*) AS count FROM memories WHERE (expires_at IS NULL OR expires_at > ?) AND subtype != '' GROUP BY subtype",
            (now,),
        )
        by_subtype = {r["subtype"]: int(r["count"]) for r in sub_rows}
        exp_row = self.db.fetchone(
            "SELECT COUNT(*) AS c FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
            (now,),
        )
        unapp_row = self.db.fetchone("SELECT COUNT(*) AS c FROM memories WHERE approved = 0")
        return {
            "total": total,
            "by_category": counts,
            "by_subtype": by_subtype,
            "expired_count": int(exp_row["c"]) if exp_row else 0,
            "unapproved_count": int(unapp_row["c"]) if unapp_row else 0,
            "embedding_model": self.embedder.model_name,
        }
