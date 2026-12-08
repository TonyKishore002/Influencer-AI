from __future__ import annotations

import re

from .models import MemoryCandidateDecision, MemoryCategory


_TRIVIAL_MESSAGES = {
    "hi",
    "hello",
    "hey",
    "yo",
    "ok",
    "okay",
    "k",
    "thanks",
    "thank you",
    "thx",
    "cool",
    "nice",
    "great",
    "got it",
    "sounds good",
    "yes",
    "no",
    "sure",
    "bye",
    "good morning",
    "good night",
    "test",
    "testing",
}

_EXPLICIT_REMEMBER_RE = re.compile(
    r"\b(remember|don't forget|do not forget|keep in mind|note that|save this)\b",
    re.IGNORECASE,
)
_USER_CONTEXT_RE = re.compile(
    r"\b(my name is|i am |i'm |i prefer|i work on|my goal|my style|i live in|i use |call me)\b",
    re.IGNORECASE,
)
_PROJECT_RE = re.compile(
    r"\b(project|architecture|roadmap|milestone|requirement|brand|channel|audience|phase \d|deliverable|build)\b",
    re.IGNORECASE,
)
_DECISION_RE = re.compile(
    r"\b(decided|we will use|let's go with|chosen|requirement is|constraint is|always use|never use)\b",
    re.IGNORECASE,
)


class MemoryCurator:
    """Evaluates whether an interaction contains durable, useful information worth storing."""

    def evaluate_turn(
        self,
        *,
        user_message: str,
        assistant_response: str = "",
        project_id: str | None = None,
    ) -> MemoryCandidateDecision:
        cleaned = (user_message or "").strip()
        lowered = re.sub(r"[.!?,]+$", "", cleaned.lower()).strip()

        if not cleaned or len(cleaned) < 12 or lowered in _TRIVIAL_MESSAGES:
            return MemoryCandidateDecision(
                should_store=False,
                reason="Trivial greeting or short acknowledgement; skipped permanent storage.",
            )

        # Transient utility queries shouldn't pollute long-term memory
        if cleaned.endswith("?") and len(cleaned) < 65 and not _EXPLICIT_REMEMBER_RE.search(cleaned):
            if any(
                phrase in lowered
                for phrase in ("what time", "what is the date", "what's the weather", "who are you", "are you working")
            ):
                return MemoryCandidateDecision(
                    should_store=False,
                    reason="Transient question with no durable fact or preference.",
                )

        if _EXPLICIT_REMEMBER_RE.search(cleaned):
            category = MemoryCategory.PROJECT if project_id or _PROJECT_RE.search(cleaned) else MemoryCategory.USER_CONTEXT
            return MemoryCandidateDecision(
                should_store=True,
                category=category,
                title=self._make_title(cleaned),
                content=cleaned,
                importance=0.88,
                tags=["explicit", category.value],
                reason="User explicitly requested retention.",
            )

        if _USER_CONTEXT_RE.search(cleaned):
            return MemoryCandidateDecision(
                should_store=True,
                category=MemoryCategory.USER_CONTEXT,
                title=self._make_title(cleaned),
                content=cleaned,
                importance=0.80,
                tags=["user_preference", "context"],
                reason="Contains user preference, identity, or ongoing goal.",
            )

        if _DECISION_RE.search(cleaned) or (project_id and _PROJECT_RE.search(cleaned)):
            return MemoryCandidateDecision(
                should_store=True,
                category=MemoryCategory.PROJECT,
                title=self._make_title(cleaned),
                content=cleaned,
                importance=0.76,
                tags=["project_decision"],
                reason="Contains project requirement or architectural decision.",
            )

        # Substantial multi-clause statements or planning discussions become episodic notes if substantive
        if len(cleaned.split()) >= 18 and not cleaned.endswith("?"):
            return MemoryCandidateDecision(
                should_store=True,
                category=MemoryCategory.EPISODIC,
                title=self._make_title(cleaned),
                content=cleaned,
                importance=0.58,
                tags=["episodic"],
                reason="Substantive interaction context worth retaining.",
            )

        return MemoryCandidateDecision(
            should_store=False,
            reason="No high-signal preference, decision, or durable fact detected.",
        )

    @staticmethod
    def _make_title(text: str, max_len: int = 64) -> str:
        one_line = " ".join(text.split())
        if len(one_line) <= max_len:
            return one_line
        return one_line[: max_len - 3].rstrip() + "..."
