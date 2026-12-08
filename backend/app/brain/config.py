from __future__ import annotations

from pathlib import Path
from app.core.exceptions import SandboxViolationError


class BrainWorkspace:
    """Manages isolated STAINCY Brain directories under `<repo>/staincy_brain` with path safety."""

    SUBDIRS = (
        "models",
        "datasets/raw",
        "datasets/curated",
        "datasets/training",
        "datasets/validation",
        "datasets/evaluation",
        "training",
        "evaluation",
        "artifacts",
        "configs",
        "experiments",
        "docs",
    )

    def __init__(self, root_dir: Path) -> None:
        self.root = Path(root_dir).resolve()

    def ensure_structure(self) -> None:
        for rel in self.SUBDIRS:
            (self.root / rel).mkdir(parents=True, exist_ok=True)

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def training_dir(self) -> Path:
        return self.root / "training"

    @property
    def evaluation_dir(self) -> Path:
        return self.root / "evaluation"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"

    @property
    def experiments_dir(self) -> Path:
        return self.root / "experiments"

    @property
    def docs_dir(self) -> Path:
        return self.root / "docs"

    def stage_dir(self, stage: str) -> Path:
        if stage not in ("raw", "curated", "training", "validation", "evaluation"):
            raise ValueError(f"Unsupported dataset stage '{stage}'")
        return self.datasets_dir / stage

    def resolve_safe_path(self, base_dir: Path, filename: str) -> Path:
        clean = (filename or "").strip().replace("\\", "/")
        if not clean or clean.startswith("/") or ".." in Path(clean).parts:
            raise SandboxViolationError(filename)
        base_resolved = base_dir.resolve()
        target = (base_resolved / clean).resolve()
        try:
            target.relative_to(base_resolved)
        except ValueError as exc:
            raise SandboxViolationError(filename) from exc
        return target

    def resolve_existing_brain_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path)
        resolved = candidate.resolve() if candidate.is_absolute() else (self.root / candidate).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise SandboxViolationError(raw_path) from exc
        return resolved
