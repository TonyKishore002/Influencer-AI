from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    RECEIVED = "RECEIVED"
    ANALYZING = "ANALYZING"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    RESPONDING = "RESPONDING"
    WAITING = "WAITING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_STATUSES = {
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
}


class PlanStep(BaseModel):
    step_index: int
    title: str
    status: str = "pending"
    tool_name: Optional[str] = None
    notes: str = ""


class PendingApproval(BaseModel):
    approval_id: str
    tool_name: str
    permission_level: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    requested_at: str


class TaskEvent(BaseModel):
    id: int
    task_id: str
    status: TaskStatus
    event_type: str
    message: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    created_at: str


class TaskRecord(BaseModel):
    id: str
    conversation_id: Optional[str] = None
    title: str
    user_request: str
    task_type: str = "chat"
    status: TaskStatus
    plan: List[PlanStep] = Field(default_factory=list)
    current_step: int = 0
    checkpoint: Dict[str, Any] = Field(default_factory=dict)
    pending_approval: Optional[PendingApproval] = None
    result_text: Optional[str] = None
    error_message: Optional[str] = None
    recoverable: bool = False
    created_at: str
    updated_at: str
    completed_at: Optional[str] = None
