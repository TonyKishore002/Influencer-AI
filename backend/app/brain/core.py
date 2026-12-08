from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, List, Optional

from app.ai.models import AIRequest, AIResponse, AIStreamChunk, TokenUsage
from app.core.exceptions import ProviderRequestError
from app.database.db import DatabaseManager
from app.logging import get_logger
from .catalog import DEV_HARDWARE_PROFILE, foundation_model_catalog
from .config import BrainWorkspace
from .datasets import DatasetManager
from .evaluation import EvaluationEngine
from .models import BrainInferenceConfig, FoundationModelSpec, RuntimeStatus
from .runtime import OllamaRuntimeAdapter
from .training import TrainingManager, render_qlora_recipe_script
from .models import TrainingConfigSpec
from .versioning import ModelVersionManager

if TYPE_CHECKING:
    from app.ai.registry import ProviderRegistry

logger = get_logger("brain.core")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BrainCore:
    """Top-level coordinator for STAINCY Brain V0.1 (local runtime, datasets, training prep, eval, versions)."""

    CONFIG_KEY = "ai.brain_config"
    PRIVACY_KEY = "security.privacy"

    def __init__(
        self,
        db: DatabaseManager,
        brain_root: Path,
        *,
        runtime: Optional[OllamaRuntimeAdapter] = None,
    ) -> None:
        self.db = db
        self.workspace = BrainWorkspace(brain_root)
        self.runtime = runtime or OllamaRuntimeAdapter()
        self.datasets = DatasetManager(db, self.workspace)
        self.versions = ModelVersionManager(db, self.workspace)
        self.training = TrainingManager(db, self.workspace, self.datasets)
        self.evaluation = EvaluationEngine(db, self.workspace, self.datasets, self.runtime, self.versions)

    @staticmethod
    def catalog() -> List[FoundationModelSpec]:
        return foundation_model_catalog()

    def initialize(self) -> None:
        """Create isolated folders, seed sample-only datasets & base version registry, write catalog snapshot."""
        self.workspace.ensure_structure()
        self.datasets.seed_samples()
        self.versions.seed_defaults()

        # Persist default brain inference config only if not already set in DB
        if self.db.get_setting(self.CONFIG_KEY) is None:
            default_cfg = BrainInferenceConfig()
            self.db.set_setting(self.CONFIG_KEY, default_cfg.model_dump())

        if not self.db.get_setting("ai.brain_v02_migrated", False):
            raw = self.db.get_setting(self.CONFIG_KEY)
            if isinstance(raw, dict):
                raw["local_only_mode"] = True
                if float(raw.get("total_timeout_seconds", 0) or 0) < 180.0:
                    raw["total_timeout_seconds"] = 180.0
                    raw["timeout_seconds"] = 180.0
                raw.setdefault("connect_timeout_seconds", 5.0)
                raw.setdefault("first_token_timeout_seconds", 75.0)
                raw.setdefault("stream_idle_timeout_seconds", 45.0)
                self.db.set_setting(self.CONFIG_KEY, BrainInferenceConfig(**raw).model_dump())
            privacy = self.db.get_setting(self.PRIVACY_KEY)
            if not isinstance(privacy, dict):
                privacy = {}
            privacy["external_ai_allowed"] = False
            privacy["share_memories_with_external_ai"] = False
            privacy["share_project_context_with_external_ai"] = False
            privacy.setdefault("redact_secrets_before_send", True)
            self.db.set_setting(self.PRIVACY_KEY, privacy)
            self.db.set_setting("ai.brain_v02_migrated", True)

        cfg = self.get_inference_config()
        self._write_workspace_configs(cfg)
        logger.info("STAINCY Brain V0.2 initialized at %s (active_model=%s, local_only=%s)", self.workspace.root, cfg.active_model, cfg.local_only_mode)

    def _write_workspace_configs(self, cfg: BrainInferenceConfig) -> None:
        catalog_file = self.workspace.resolve_safe_path(self.workspace.configs_dir, "brain_catalog.json")
        catalog_payload = {
            "hardware_profile": DEV_HARDWARE_PROFILE.model_dump(),
            "foundation_models": [m.model_dump() for m in self.catalog()],
        }
        catalog_file.write_text(json.dumps(catalog_payload, indent=2), encoding="utf-8")

        runtime_file = self.workspace.resolve_safe_path(self.workspace.configs_dir, "brain_runtime_config.json")
        runtime_file.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

        template_file = self.workspace.resolve_safe_path(self.workspace.training_dir, "qlora_recipe_template.py")
        if not template_file.exists():
            template_file.write_text(
                render_qlora_recipe_script(
                    experiment_id="template_qwen3_4b",
                    config=TrainingConfigSpec(),
                    dataset_rel_path="datasets/curated/sample_personality_v1.jsonl",
                ),
                encoding="utf-8",
            )

    def get_inference_config(self) -> BrainInferenceConfig:
        raw = self.db.get_setting(self.CONFIG_KEY)
        if not isinstance(raw, dict):
            return BrainInferenceConfig()
        try:
            return BrainInferenceConfig(**raw)
        except Exception:
            return BrainInferenceConfig()

    def is_external_ai_allowed(self) -> bool:
        privacy = self.db.get_setting(self.PRIVACY_KEY)
        if isinstance(privacy, dict) and "external_ai_allowed" in privacy:
            return bool(privacy["external_ai_allowed"])
        return True

    def get_local_only_effective(self) -> bool:
        return bool(self.get_inference_config().local_only_mode or not self.is_external_ai_allowed())

    def update_inference_config(
        self,
        patch: Dict[str, Any],
        *,
        registry: Optional[ProviderRegistry] = None,
        activate: Optional[bool] = None,
    ) -> BrainInferenceConfig:
        current = self.get_inference_config().model_dump()
        for k in (
            "runtime",
            "active_model",
            "fallback_model",
            "num_ctx",
            "temperature",
            "top_p",
            "max_tokens",
            "repeat_penalty",
            "connect_timeout_seconds",
            "first_token_timeout_seconds",
            "stream_idle_timeout_seconds",
            "total_timeout_seconds",
            "timeout_seconds",
            "local_only_mode",
        ):
            if k in patch and patch[k] is not None:
                current[k] = patch[k]
        if "total_timeout_seconds" in patch and patch["total_timeout_seconds"] is not None and "timeout_seconds" not in patch:
            current["timeout_seconds"] = patch["total_timeout_seconds"]
        elif "timeout_seconds" in patch and patch["timeout_seconds"] is not None and "total_timeout_seconds" not in patch:
            current["total_timeout_seconds"] = patch["timeout_seconds"]
        updated = BrainInferenceConfig(**current)
        self.db.set_setting(self.CONFIG_KEY, updated.model_dump())
        self._write_workspace_configs(updated)

        if "local_only_mode" in patch and patch["local_only_mode"] is not None:
            privacy = self.db.get_setting(self.PRIVACY_KEY)
            if not isinstance(privacy, dict):
                privacy = {}
            privacy["external_ai_allowed"] = not bool(updated.local_only_mode)
            self.db.set_setting(self.PRIVACY_KEY, privacy)
            if registry is not None and updated.local_only_mode:
                registry.update_config("staincy_brain", {"enabled": True, "default_model": updated.active_model})
                registry.set_active_selection("staincy_brain", model=updated.active_model)

        if registry is not None:
            brain_cfg = registry.get_config("staincy_brain")
            if brain_cfg is not None:
                if "active_model" in patch and patch["active_model"]:
                    registry.update_config(
                        "staincy_brain",
                        {"default_model": updated.active_model},
                    )
                if activate is True:
                    registry.update_config("staincy_brain", {"enabled": True, "default_model": updated.active_model})
                    registry.set_active_selection("staincy_brain", model=updated.active_model)
                elif "active_model" in patch and patch["active_model"]:
                    active_id, _ = registry.get_active_selection()
                    if active_id == "staincy_brain":
                        registry.set_active_selection("staincy_brain", model=updated.active_model)

        return updated

    def activate_as_provider(self, registry: ProviderRegistry, *, model: Optional[str] = None) -> Dict[str, Any]:
        cfg = self.get_inference_config()
        target_model = (model or cfg.active_model).strip()
        if target_model != cfg.active_model:
            cfg = self.update_inference_config({"active_model": target_model}, registry=registry)
        registry.update_config("staincy_brain", {"enabled": True, "default_model": target_model})
        registry.set_active_selection("staincy_brain", model=target_model)
        return {
            "active_provider": "staincy_brain",
            "active_provider_is_brain": True,
            "active_model": target_model,
            "local_only_effective": self.get_local_only_effective(),
            "config": cfg.model_dump(),
        }

    async def get_runtime_status(self) -> RuntimeStatus:
        cfg = self.get_inference_config()
        return await self.runtime.get_status(active_model=cfg.active_model)

    async def generate_local(self, request: AIRequest) -> AIResponse:
        cfg = self.get_inference_config()
        target_model = (request.model or cfg.active_model).strip()
        req_id = f"binf_{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()
        try:
            resp = await self.runtime.generate(request, cfg)
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            self._record_inference_log(
                request_id=req_id,
                model_name=resp.model or target_model,
                runtime=cfg.runtime,
                streaming=False,
                tools_requested=bool(request.tools),
                usage=resp.usage,
                latency_ms=latency_ms,
                success=True,
                error_category=None,
            )
            return resp
        except ProviderRequestError as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            self._record_inference_log(
                request_id=req_id,
                model_name=target_model,
                runtime=cfg.runtime,
                streaming=False,
                tools_requested=bool(request.tools),
                usage=TokenUsage(),
                latency_ms=latency_ms,
                success=False,
                error_category=exc.error_category,
            )
            raise

    async def generate_local_stream(self, request: AIRequest) -> AsyncIterator[AIStreamChunk]:
        cfg = self.get_inference_config()
        target_model = (request.model or cfg.active_model).strip()
        req_id = f"binf_{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()
        usage = TokenUsage()
        success = False
        err_cat: Optional[str] = None
        try:
            async for chunk in self.runtime.generate_stream(request, cfg):
                if chunk.usage is not None:
                    usage = chunk.usage
                if chunk.event_type == "done":
                    success = True
                yield chunk
        except ProviderRequestError as exc:
            err_cat = exc.error_category
            raise
        except Exception as exc:
            err_cat = type(exc).__name__
            raise
        finally:
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            self._record_inference_log(
                request_id=req_id,
                model_name=target_model,
                runtime=cfg.runtime,
                streaming=True,
                tools_requested=bool(request.tools),
                usage=usage,
                latency_ms=latency_ms,
                success=success,
                error_category=err_cat,
            )

    def _record_inference_log(
        self,
        *,
        request_id: str,
        model_name: str,
        runtime: str,
        streaming: bool,
        tools_requested: bool,
        usage: TokenUsage,
        latency_ms: float,
        success: bool,
        error_category: Optional[str],
    ) -> None:
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO brain_inference_logs (
                        request_id, model_name, runtime, streaming, tools_requested,
                        input_tokens, output_tokens, latency_ms, success, error_category, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        request_id,
                        model_name,
                        runtime,
                        1 if streaming else 0,
                        1 if tools_requested else 0,
                        int(usage.input_tokens),
                        int(usage.output_tokens),
                        float(latency_ms),
                        1 if success else 0,
                        error_category,
                        _utc_now(),
                    ),
                )
        except Exception as exc:
            logger.debug("Skipping inference log write: %s", exc)

    def get_inference_logs(self, limit: int = 30) -> Dict[str, Any]:
        safe_limit = min(max(1, limit), 200)
        rows = self.db.fetchall(
            "SELECT * FROM brain_inference_logs ORDER BY id DESC LIMIT ?",
            (safe_limit,),
        )
        agg = self.db.fetchone(
            """
            SELECT
                COUNT(*) AS total_calls,
                COALESCE(SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), 0) AS succeeded,
                COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
            FROM brain_inference_logs
            """
        )
        items = [
            {
                "id": int(r["id"]),
                "request_id": r["request_id"],
                "model_name": r["model_name"],
                "runtime": r["runtime"],
                "streaming": bool(r["streaming"]),
                "tools_requested": bool(r["tools_requested"]),
                "input_tokens": int(r["input_tokens"]),
                "output_tokens": int(r["output_tokens"]),
                "latency_ms": float(r["latency_ms"]),
                "success": bool(r["success"]),
                "error_category": r["error_category"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        return {
            "summary": {
                "total_calls": int(agg["total_calls"]) if agg else 0,
                "succeeded": int(agg["succeeded"]) if agg else 0,
                "total_input_tokens": int(agg["total_input_tokens"]) if agg else 0,
                "total_output_tokens": int(agg["total_output_tokens"]) if agg else 0,
                "avg_latency_ms": round(float(agg["avg_latency_ms"]), 1) if agg else 0.0,
            },
            "recent": items,
        }

    async def get_overview(
        self,
        *,
        registry: Optional[ProviderRegistry] = None,
        include_runtime: bool = True,
    ) -> Dict[str, Any]:
        cfg = self.get_inference_config()
        runtime_status = (
            await self.runtime.get_status(active_model=cfg.active_model)
            if include_runtime
            else RuntimeStatus(active_model=cfg.active_model)
        )
        datasets = self.datasets.list_datasets()
        versions = self.versions.list_versions()
        experiments = self.training.list_experiments()
        evaluations = self.evaluation.list_evaluations()
        env = await asyncio.to_thread(self.training.assess_environment)
        inf_logs = self.get_inference_logs(limit=15)

        active_provider = None
        active_provider_model = None
        if registry is not None:
            active_provider, active_provider_model = registry.get_active_selection()

        return {
            "version": "0.2.0",
            "workspace_root": str(self.workspace.root),
            "hardware_profile": DEV_HARDWARE_PROFILE.model_dump(),
            "config": cfg.model_dump(),
            "local_only_effective": self.get_local_only_effective(),
            "external_ai_allowed": self.is_external_ai_allowed(),
            "active_provider": active_provider,
            "active_provider_model": active_provider_model,
            "active_provider_is_brain": active_provider == "staincy_brain",
            "runtime": runtime_status.model_dump(),
            "catalog": [m.model_dump() for m in self.catalog()],
            "datasets": [d.model_dump() for d in datasets],
            "versions": [v.model_dump() for v in versions],
            "experiments": [e.model_dump() for e in experiments],
            "evaluations": [ev.model_dump() for ev in evaluations[:20]],
            "training_environment": env,
            "inference_stats": inf_logs["summary"],
            "recent_inference_logs": inf_logs["recent"],
        }
