from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from app.memory import MemoryCategory, MemoryCreate, MemoryService
from app.security import PathSandbox, PermissionLevel
from app.tasks import TaskManager
from .models import ToolDefinition, ToolExecutionContext
from .registry import ToolRegistry


def register_builtin_tools(
    registry: ToolRegistry,
    *,
    sandbox: PathSandbox,
    memory_service: MemoryService,
    task_manager: TaskManager,
    max_file_read_bytes: int = 128 * 1024,
) -> None:
    """Register controlled, sandboxed Phase 1 tools."""

    async def handle_get_datetime(_args: Dict[str, Any], _ctx: ToolExecutionContext) -> dict:
        local_now = datetime.now().astimezone()
        utc_now = datetime.now(timezone.utc)
        return {
            "local_iso": local_now.isoformat(),
            "utc_iso": utc_now.isoformat(),
            "weekday": local_now.strftime("%A"),
            "timezone": str(local_now.tzinfo or "local"),
        }

    registry.register(
        ToolDefinition(
            name="get_system_datetime",
            description="Returns the current local and UTC date, time, weekday, and timezone.",
            input_schema={"type": "object", "properties": {}, "required": []},
            output_schema={
                "type": "object",
                "properties": {
                    "local_iso": {"type": "string"},
                    "utc_iso": {"type": "string"},
                    "weekday": {"type": "string"},
                    "timezone": {"type": "string"},
                },
            },
            permission_level=PermissionLevel.READ_ONLY,
            requires_approval=False,
            handler=handle_get_datetime,
        )
    )

    async def handle_list_files(args: Dict[str, Any], _ctx: ToolExecutionContext) -> dict:
        rel = str(args.get("path") or ".")
        target = sandbox.resolve_read_path(rel)
        if not target.exists():
            raise FileNotFoundError(f"Directory does not exist: {rel}")
        if not target.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {rel}")
        limit = min(100, max(1, int(args.get("limit") or 50)))
        entries = []
        for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if item.name in sandbox.PROTECTED_FILENAMES or item.name in (".git", "node_modules", "__pycache__"):
                continue
            entries.append(
                {
                    "name": item.name,
                    "type": "directory" if item.is_dir() else "file",
                    "size_bytes": item.stat().st_size if item.is_file() else None,
                }
            )
            if len(entries) >= limit:
                break
        return {"directory": str(target), "entries": entries}

    registry.register(
        ToolDefinition(
            name="workspace_list_files",
            description="Lists files and directories within the permitted workspace root.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative or permitted path (default '.')"},
                    "limit": {"type": "integer", "description": "Maximum entries to return (1-100)"},
                },
                "required": [],
            },
            output_schema={
                "type": "object",
                "properties": {
                    "directory": {"type": "string"},
                    "entries": {"type": "array"},
                },
            },
            permission_level=PermissionLevel.READ_ONLY,
            requires_approval=False,
            handler=handle_list_files,
        )
    )

    async def handle_read_file(args: Dict[str, Any], _ctx: ToolExecutionContext) -> dict:
        raw_path = str(args["path"])
        target = sandbox.resolve_read_path(raw_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {raw_path}")
        size = target.stat().st_size
        raw_bytes = target.read_bytes()[:max_file_read_bytes]
        text = raw_bytes.decode("utf-8", errors="replace")
        return {
            "path": str(target),
            "size_bytes": size,
            "truncated": size > max_file_read_bytes,
            "content": text,
        }

    registry.register(
        ToolDefinition(
            name="workspace_read_file",
            description="Safely reads a UTF-8 text file inside the permitted workspace root.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path inside permitted workspace"},
                },
                "required": ["path"],
            },
            output_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "size_bytes": {"type": "integer"},
                    "truncated": {"type": "boolean"},
                    "content": {"type": "string"},
                },
            },
            permission_level=PermissionLevel.READ_ONLY,
            requires_approval=False,
            handler=handle_read_file,
        )
    )

    async def handle_write_note(args: Dict[str, Any], _ctx: ToolExecutionContext) -> dict:
        filename = str(args["filename"])
        content = str(args["content"])
        append = bool(args.get("append", False))
        target: Path = sandbox.resolve_write_note_path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        if append and target.exists():
            prev = target.read_text(encoding="utf-8")
            target.write_text(prev + ("\n" if prev and not prev.endswith("\n") else "") + content, encoding="utf-8")
        else:
            target.write_text(content, encoding="utf-8")
        return {
            "path": str(target),
            "bytes_written": len(content.encode("utf-8")),
            "mode": "append" if append else "overwrite",
        }

    registry.register(
        ToolDefinition(
            name="workspace_write_note",
            description="Creates or updates a markdown/text note inside the sandboxed STAINCY notes folder. Requires user approval.",
            input_schema={
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Relative filename inside sandboxed notes folder"},
                    "content": {"type": "string", "description": "Text content to write"},
                    "append": {"type": "boolean", "description": "Append instead of overwriting"},
                },
                "required": ["filename", "content"],
            },
            output_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "bytes_written": {"type": "integer"},
                    "mode": {"type": "string"},
                },
            },
            permission_level=PermissionLevel.WORKSPACE_WRITE,
            requires_approval=True,
            is_filesystem_write=True,
            handler=handle_write_note,
        )
    )

    async def handle_memory_search(args: Dict[str, Any], ctx: ToolExecutionContext) -> dict:
        query = str(args.get("query") or "")
        cat_raw = args.get("category")
        cat = MemoryCategory(cat_raw) if cat_raw else None
        limit = min(20, max(1, int(args.get("limit") or 5)))
        hits = await memory_service.search(
            query,
            category=cat,
            project_id=args.get("project_id") or ctx.project_id,
            limit=limit,
        )
        return {
            "matches": [
                {
                    "id": h.memory.id,
                    "category": h.memory.category.value,
                    "title": h.memory.title,
                    "content": h.memory.content,
                    "importance": h.memory.importance,
                    "score": h.score,
                }
                for h in hits
            ]
        }

    registry.register(
        ToolDefinition(
            name="memory_search",
            description="Searches STAINCY's persistent SQLite memories by semantic and keyword relevance.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": [c.value for c in MemoryCategory],
                    },
                    "project_id": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
            output_schema={"type": "object", "properties": {"matches": {"type": "array"}}},
            permission_level=PermissionLevel.READ_ONLY,
            requires_approval=False,
            handler=handle_memory_search,
        )
    )

    async def handle_memory_save(args: Dict[str, Any], ctx: ToolExecutionContext) -> dict:
        cat_raw = str(args.get("category") or MemoryCategory.SEMANTIC.value)
        rec = await memory_service.store(
            MemoryCreate(
                category=MemoryCategory(cat_raw),
                title=str(args.get("title") or ""),
                content=str(args["content"]),
                importance=float(args.get("importance") or 0.7),
                project_id=args.get("project_id") or ctx.project_id,
                source_conversation_id=ctx.conversation_id,
                source_task_id=ctx.task_id,
                tags=list(args.get("tags") or []),
            )
        )
        return {"memory_id": rec.id, "category": rec.category.value, "title": rec.title}

    registry.register(
        ToolDefinition(
            name="memory_save",
            description="Stores an important fact, preference, decision, or project detail into STAINCY's persistent memory.",
            input_schema={
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": [c.value for c in MemoryCategory],
                    },
                    "title": {"type": "string"},
                    "importance": {"type": "number"},
                    "project_id": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["content"],
            },
            output_schema={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string"},
                    "category": {"type": "string"},
                    "title": {"type": "string"},
                },
            },
            permission_level=PermissionLevel.WORKSPACE_WRITE,
            requires_approval=False,
            is_filesystem_write=False,
            handler=handle_memory_save,
        )
    )

    async def handle_task_list(_args: Dict[str, Any], ctx: ToolExecutionContext) -> dict:
        tasks = task_manager.list_tasks(conversation_id=ctx.conversation_id, limit=15)
        return {
            "tasks": [
                {
                    "id": t.id,
                    "title": t.title,
                    "status": t.status.value,
                    "current_step": t.current_step,
                    "updated_at": t.updated_at,
                }
                for t in tasks
            ]
        }

    registry.register(
        ToolDefinition(
            name="task_list",
            description="Lists recent and active STAINCY tasks and their lifecycle statuses.",
            input_schema={"type": "object", "properties": {}, "required": []},
            output_schema={"type": "object", "properties": {"tasks": {"type": "array"}}},
            permission_level=PermissionLevel.READ_ONLY,
            requires_approval=False,
            handler=handle_task_list,
        )
    )

    async def handle_system_resource_status(_args: Dict[str, Any], _ctx: ToolExecutionContext) -> dict:
        import os
        import psutil

        vm = psutil.virtual_memory()
        root = sandbox.permitted_roots[0]
        disk = psutil.disk_usage(str(root))
        return {
            "cpu_logical_cores": os.cpu_count() or 0,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "ram_available_gb": round(vm.available / (1024 ** 3), 2),
            "ram_used_percent": vm.percent,
            "workspace_root": str(root),
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        }

    registry.register(
        ToolDefinition(
            name="system_resource_status",
            description="Reads current local CPU, RAM, and workspace disk availability for hardware-aware assistance.",
            input_schema={"type": "object", "properties": {}, "required": []},
            output_schema={"type": "object"},
            permission_level=PermissionLevel.READ_ONLY,
            requires_approval=False,
            handler=handle_system_resource_status,
        )
    )

    async def handle_workspace_search_text(args: Dict[str, Any], _ctx: ToolExecutionContext) -> dict:
        query = str(args.get("query") or "").strip()
        if len(query) < 2:
            raise ValueError("Search query must be at least 2 characters.")
        max_results = min(30, max(1, int(args.get("limit") or 15)))
        raw_root = str(args.get("path") or ".").strip() or "."
        base = sandbox.permitted_roots[0] if raw_root == "." else sandbox.resolve_read_path(raw_root)
        if not base.exists() or not base.is_dir():
            raise FileNotFoundError(f"Directory not found inside permitted workspace: {raw_root}")

        ignored_dirs = {".git", "node_modules", "__pycache__", ".venv", "dist", "dist-electron"}
        q_lower = query.lower()
        matches: list[dict[str, Any]] = []
        for fpath in base.rglob("*"):
            if any(part in ignored_dirs for part in fpath.parts):
                continue
            if not fpath.is_file() or fpath.stat().st_size > 262144:
                continue
            try:
                text = fpath.read_text(encoding="utf-8")
            except Exception:
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                if q_lower in line.lower():
                    matches.append(
                        {
                            "file": fpath.relative_to(sandbox.permitted_roots[0]).as_posix()
                            if sandbox.permitted_roots[0] in fpath.parents
                            else str(fpath),
                            "line": line_no,
                            "preview": line.strip()[:160],
                        }
                    )
                    if len(matches) >= max_results:
                        return {"query": query, "matches": matches, "truncated": True}
        return {"query": query, "matches": matches, "truncated": False}

    registry.register(
        ToolDefinition(
            name="workspace_search_text",
            description="Searches UTF-8 project files inside the permitted workspace root for a text pattern.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text or symbol to find"},
                    "path": {"type": "string", "description": "Optional relative subdirectory"},
                    "limit": {"type": "integer", "description": "Maximum matches (default 15)"},
                },
                "required": ["query"],
            },
            output_schema={"type": "object", "properties": {"matches": {"type": "array"}}},
            permission_level=PermissionLevel.READ_ONLY,
            requires_approval=False,
            handler=handle_workspace_search_text,
        )
    )
