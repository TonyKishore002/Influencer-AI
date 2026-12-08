from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ConversationSession(BaseModel):
    id: str
    title: str
    summary: str = ""
    project_id: Optional[str] = None
    active_provider_id: Optional[str] = None
    active_model: Optional[str] = None
    last_summarized_message_id: Optional[str] = None
    message_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class MessageRecord(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant", "tool", "system"]
    content: str
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)
    task_id: Optional[str] = None
    provider_id: Optional[str] = None
    model: Optional[str] = None
    token_usage: Dict[str, Any] = Field(default_factory=dict)
    is_summarized: bool = False
    created_at: str
