from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, Optional

from pydantic import BaseModel, Field

from app.security import PermissionLevel


class ToolExecutionContext(BaseModel):
    task_id: Optional[str] = None
    conversation_id: Optional[str] = None
    project_id: Optional[str] = None


class ToolResult(BaseModel):
    tool_name: str
    success: bool
    output: Any = None
    error: Optional[str] = None
    duration_ms: float = 0.0
    requires_approval_denied: bool = False


ToolHandler = Callable[[Dict[str, Any], ToolExecutionContext], Awaitable[Any]]


class ToolDefinition(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    name: str
    description: str
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    permission_level: PermissionLevel
    requires_approval: bool = False
    is_filesystem_write: bool = False
    enabled: bool = True
    timeout_seconds: float = 25.0
    handler: Optional[ToolHandler] = Field(default=None, exclude=True)


class ToolPublicInfo(BaseModel):
    name: str
    description: str
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    permission_level: PermissionLevel
    requires_approval: bool
    enabled: bool
