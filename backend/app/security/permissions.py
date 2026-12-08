from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel

from app.core.exceptions import PermissionDeniedError, SandboxViolationError
from app.database import DatabaseManager


class PermissionLevel(str, Enum):
    READ_ONLY = "READ_ONLY"
    WORKSPACE_WRITE = "WORKSPACE_WRITE"
    EXTERNAL_ACTION = "EXTERNAL_ACTION"
    SYSTEM_SENSITIVE = "SYSTEM_SENSITIVE"


class PermissionPolicy(BaseModel):
    microphone_enabled: bool = True
    camera_enabled: bool = False
    screen_access_enabled: bool = False
    require_approval_for_writes: bool = True
    require_approval_for_external: bool = True
    allow_shell_execution: bool = False


class PathSandbox:
    """Enforces path resolution inside explicitly permitted directory boundaries."""

    PROTECTED_FILENAMES = {".vault.key", "staincy.db", "staincy.db-wal", "staincy.db-shm"}

    def __init__(self, permitted_roots: Iterable[Path], notes_root: Path) -> None:
        self.permitted_roots = [Path(p).resolve() for p in permitted_roots]
        self.notes_root = Path(notes_root).resolve()
        self.notes_root.mkdir(parents=True, exist_ok=True)
        if self.notes_root not in self.permitted_roots:
            self.permitted_roots.append(self.notes_root)

    def resolve_read_path(self, raw_path: str) -> Path:
        if not raw_path or not raw_path.strip():
            raise SandboxViolationError("<empty>")
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = self.permitted_roots[0] / candidate
        resolved = candidate.resolve()

        if resolved.name in self.PROTECTED_FILENAMES or resolved.suffix == ".key":
            raise PermissionDeniedError(f"Access to protected credential/database file denied: {resolved.name}")

        if not self._is_within(resolved, self.permitted_roots):
            raise SandboxViolationError(str(raw_path))
        return resolved

    def resolve_write_note_path(self, relative_path: str) -> Path:
        if not relative_path or not relative_path.strip():
            raise SandboxViolationError("<empty>")
        candidate = Path(relative_path)
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            resolved = (self.notes_root / candidate).resolve()

        if not self._is_within(resolved, [self.notes_root]):
            raise SandboxViolationError(
                f"Write permitted only inside sandboxed notes directory ({self.notes_root}): {relative_path}"
            )
        return resolved

    @staticmethod
    def _is_within(target: Path, roots: list[Path]) -> bool:
        for root in roots:
            try:
                target.relative_to(root)
                return True
            except ValueError:
                continue
        return False


class PermissionManager:
    """Manages runtime device/tool permissions persisted in SQLite."""

    SETTING_KEY = "security.permissions"

    def __init__(self, db: DatabaseManager, default_policy: PermissionPolicy | None = None) -> None:
        self.db = db
        self.default_policy = default_policy or PermissionPolicy()

    def get_policy(self) -> PermissionPolicy:
        raw = self.db.get_setting(self.SETTING_KEY)
        if not isinstance(raw, dict):
            return self.default_policy.model_copy()
        merged = self.default_policy.model_dump()
        merged.update(raw)
        # Phase 1 safety invariant: never allow unrestricted automatic shell execution
        merged["allow_shell_execution"] = False
        return PermissionPolicy(**merged)

    def update_policy(self, updates: dict[str, object]) -> PermissionPolicy:
        current = self.get_policy().model_dump()
        for key in (
            "microphone_enabled",
            "camera_enabled",
            "screen_access_enabled",
            "require_approval_for_writes",
            "require_approval_for_external",
        ):
            if key in updates and isinstance(updates[key], bool):
                current[key] = updates[key]
        current["allow_shell_execution"] = False
        self.db.set_setting(self.SETTING_KEY, current)
        return PermissionPolicy(**current)

    def requires_approval(self, level: PermissionLevel, explicit_tool_flag: bool) -> bool:
        policy = self.get_policy()
        if level == PermissionLevel.SYSTEM_SENSITIVE:
            return True
        if level == PermissionLevel.EXTERNAL_ACTION:
            return policy.require_approval_for_external or explicit_tool_flag
        if level == PermissionLevel.WORKSPACE_WRITE:
            return policy.require_approval_for_writes or explicit_tool_flag
        return explicit_tool_flag
