from __future__ import annotations

from typing import List, Tuple

from app.ai.models import AIMessage
from .models import MessageRecord


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    # Conservative local estimator (roughly 3.5-4 chars/token) without network fetch dependency
    return max(1, (len(text) + 3) // 4)


class ContextWindowManager:
    """Slices conversation history to stay within token budgets while preserving turn coherence."""

    def __init__(self, max_context_tokens: int = 6000) -> None:
        self.max_context_tokens = max(1000, max_context_tokens)

    def select_recent_messages(
        self,
        messages: List[MessageRecord],
        *,
        reserved_prompt_tokens: int = 1200,
    ) -> Tuple[List[AIMessage], bool]:
        budget = max(512, self.max_context_tokens - reserved_prompt_tokens)
        selected_rev: list[AIMessage] = []
        used_tokens = 0
        truncated = False

        for msg in reversed(messages):
            msg_tokens = estimate_tokens(msg.content) + 12
            if selected_rev and (used_tokens + msg_tokens > budget):
                truncated = True
                break
            selected_rev.append(
                AIMessage(
                    role=msg.role,
                    content=msg.content,
                )
            )
            used_tokens += msg_tokens

        selected_rev.reverse()
        return selected_rev, truncated

    @staticmethod
    def build_extractive_summary(previous_summary: str, messages: List[MessageRecord]) -> str:
        lines: list[str] = []
        if previous_summary.strip():
            lines.append(previous_summary.strip())
        for m in messages:
            snippet = " ".join(m.content.split())
            if not snippet:
                continue
            if len(snippet) > 140:
                snippet = snippet[:137] + "..."
            lines.append(f"- {m.role.capitalize()}: {snippet}")
        combined = "\n".join(lines[-12:])
        if len(combined) > 1600:
            combined = combined[-1600:]
        return combined
