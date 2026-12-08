from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class MemoryCategory(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    USER_CONTEXT = "user_context"
    PROJECT = "project"
    TASK = "task"
    IDENTITY = "identity"


class MemoryCreate(BaseModel):
    category: MemoryCategory
    title: str = ""
    content: str
    summary: str = ""
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    project_id: Optional[str] = None
    source_conversation_id: Optional[str] = None
    source_task_id: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    subtype: str = ""
    approved: bool = True
    ttl_seconds: Optional[int] = Field(default=None, ge=10)
    expires_at: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MemoryUpdate(BaseModel):
    title: Optional[str] = None
    content: Optional[str] = None
    summary: Optional[str] = None
    importance: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    project_id: Optional[str] = None
    category: Optional[MemoryCategory] = None
    tags: Optional[List[str]] = None
    subtype: Optional[str] = None
    approved: Optional[bool] = None
    ttl_seconds: Optional[int] = Field(default=None, ge=10)
    expires_at: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class MemoryRecord(BaseModel):
    id: str
    category: MemoryCategory
    title: str = ""
    content: str
    summary: str = ""
    importance: float = 0.5
    project_id: Optional[str] = None
    source_conversation_id: Optional[str] = None
    source_task_id: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    subtype: str = ""
    approved: bool = True
    expires_at: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding_model: str = ""
    access_count: int = 0
    last_accessed_at: Optional[str] = None
    created_at: str
    updated_at: str


class MemorySearchHit(BaseModel):
    memory: MemoryRecord
    score: float
    lexical_score: float = 0.0
    vector_score: float = 0.0


class MemoryCandidateDecision(BaseModel):
    should_store: bool
    category: MemoryCategory = MemoryCategory.EPISODIC
    title: str = ""
    content: str = ""
    importance: float = 0.5
    tags: List[str] = Field(default_factory=list)
    reason: str = ""
