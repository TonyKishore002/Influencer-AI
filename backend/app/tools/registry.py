from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional

from app.ai.models import AIToolSpec
from app.core.exceptions import PermissionDeniedError, SandboxViolationError
from app.database import DatabaseManager, utc_now_iso
from app.logging import get_logger
from app.security import PermissionLevel, PermissionManager
from .models import ToolDefinition, ToolExecutionContext, ToolPublicInfo, ToolResult

logger = get_logger("tools")


class ToolRegistry:
    """Explicit registry for permitted tools with schema metadata, permission checks, and logging."""

    DEFAULT_TOOL_TIMEOUT_SECONDS = 25.0

    def __init__(self, db: DatabaseManager, permissions: PermissionManager) -> None:
        self.db = db
        self.permissions = permissions
        self._tools: Dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if tool.handler is None:
            raise ValueError(f"Tool '{tool.name}' must define an execution handler")
        self._tools[tool.name] = tool
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO tool_registry (
                    name, description, permission_level, requires_approval,
                    input_schema_json, output_schema_json, enabled, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    description = excluded.description,
                    permission_level = excluded.permission_level,
                    requires_approval = excluded.requires_approval,
                    input_schema_json = excluded.input_schema_json,
                    output_schema_json = excluded.output_schema_json,
                    enabled = excluded.enabled,
                    updated_at = excluded.updated_at
                """,
                (
                    tool.name,
                    tool.description,
                    tool.permission_level.value,
                    int(tool.requires_approval),
                    json.dumps(tool.input_schema),
                    json.dumps(tool.output_schema),
                    int(tool.enabled),
                    utc_now_iso(),
                ),
            )

    def get(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def list_tools(self) -> List[ToolPublicInfo]:
        return [
            ToolPublicInfo(
                name=t.name,
                description=t.description,
                input_schema=t.input_schema,
                output_schema=t.output_schema,
                permission_level=t.permission_level,
                requires_approval=self.needs_approval(t),
                enabled=t.enabled,
            )
            for t in sorted(self._tools.values(), key=lambda x: x.name)
        ]

    def to_ai_tool_specs(self) -> List[AIToolSpec]:
        return [
            AIToolSpec(
                name=t.name,
                description=t.description,
                parameters=t.input_schema,
            )
            for t in sorted(self._tools.values(), key=lambda x: x.name)
            if t.enabled
        ]

    def needs_approval(self, tool: ToolDefinition) -> bool:
        policy = self.permissions.get_policy()
        if tool.permission_level == PermissionLevel.SYSTEM_SENSITIVE:
            return True
        if tool.permission_level == PermissionLevel.EXTERNAL_ACTION:
            return policy.require_approval_for_external or tool.requires_approval
        if tool.is_filesystem_write:
            return policy.require_approval_for_writes or tool.requires_approval
        return tool.requires_approval

    @staticmethod
    def _validate_basic_args(tool: ToolDefinition, args: Dict[str, Any]) -> Optional[str]:
        required = tool.input_schema.get("required") or []
        for field in required:
            if field not in args or args[field] is None or args[field] == "":
                return f"Missing required parameter '{field}' for tool '{tool.name}'"
        return None

    async def execute(
        self,
        name: str,
        arguments: Dict[str, Any],
        context: ToolExecutionContext,
        *,
        approved: bool = False,
        timeout_seconds: Optional[float] = None,
    ) -> ToolResult:
        t0 = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"Tool '{name}' is not registered.",
            )
        if not tool.enabled:
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"Tool '{name}' is currently disabled.",
            )
        if self.needs_approval(tool) and not approved:
            self.db.log_activity(
                category="tools",
                level="WARNING",
                action="tool_approval_required",
                message=f"Blocked unapproved execution of '{name}'",
                task_id=context.task_id,
                conversation_id=context.conversation_id,
            )
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"User approval is required before executing '{name}'.",
                requires_approval_denied=True,
            )

        validation_err = self._validate_basic_args(tool, arguments)
        if validation_err:
            return ToolResult(tool_name=name, success=False, error=validation_err)

        eff_timeout = max(1.0, float(timeout_seconds if timeout_seconds is not None else getattr(tool, "timeout_seconds", self.DEFAULT_TOOL_TIMEOUT_SECONDS)))
        try:
            assert tool.handler is not None
            output = await asyncio.wait_for(tool.handler(arguments, context), timeout=eff_timeout)
            duration = round((time.perf_counter() - t0) * 1000, 2)
            self.db.log_activity(
                category="tools",
                action="tool_executed",
                message=f"Executed tool '{name}' in {duration}ms",
                task_id=context.task_id,
                conversation_id=context.conversation_id,
                details={"arguments": arguments},
            )
            return ToolResult(
                tool_name=name,
                success=True,
                output=output,
                duration_ms=duration,
            )
        except asyncio.TimeoutError:
            duration = round((time.perf_counter() - t0) * 1000, 2)
            msg = f"Tool '{name}' timed out after {eff_timeout:.0f}s."
            logger.warning("%s (task=%s)", msg, context.task_id)
            self.db.log_activity(
                category="tools",
                level="ERROR",
                action="tool_timeout",
                message=msg,
                task_id=context.task_id,
                conversation_id=context.conversation_id,
            )
            return ToolResult(
                tool_name=name,
                success=False,
                error=msg,
                duration_ms=duration,
            )
        except (SandboxViolationError, PermissionDeniedError) as exc:
            duration = round((time.perf_counter() - t0) * 1000, 2)
            self.db.log_activity(
                category="security",
                level="WARNING",
                action="tool_permission_denied",
                message=f"Tool '{name}' denied: {exc.message}",
                task_id=context.task_id,
                conversation_id=context.conversation_id,
            )
            return ToolResult(
                tool_name=name,
                success=False,
                error=exc.message,
                duration_ms=duration,
            )
        except Exception as exc:
            duration = round((time.perf_counter() - t0) * 1000, 2)
            logger.exception("Tool '%s' raised an error", name)
            self.db.log_activity(
                category="tools",
                level="ERROR",
                action="tool_failed",
                message=f"Tool '{name}' failed: {exc}",
                task_id=context.task_id,
                conversation_id=context.conversation_id,
            )
            return ToolResult(
                tool_name=name,
                success=False,
                error=str(exc),
                duration_ms=duration,
            )
