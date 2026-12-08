from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional

from app.database import DatabaseManager, utc_now_iso
from app.logging import get_logger
from app.logging.logger import redact_text
from app.security import SecretStore
from .base import BaseAIProvider
from .health import ProviderHealthService
from .models import (
    ConnectionTestResult,
    ModelSpec,
    ProviderConfig,
    ProviderPublicStatus,
)
from .ollama_provider import OllamaProvider

logger = get_logger("ai.registry")

DEFAULT_PROVIDER_ORDER = [
    "staincy_brain",
    "ollama",
]


def default_provider_catalog() -> list[ProviderConfig]:
    """Local-first provider catalog for STAINCY Brain V0.2 (no active cloud LLM dependencies)."""
    return [
        ProviderConfig(
            id="staincy_brain",
            display_name="STAINCY Brain (Local)",
            provider_type="brain_local",
            base_url="http://127.0.0.1:11434",
            default_model="llama3.2:3b",
            pricing_summary="Local STAINCY Brain inference (zero API fee; runs on this device)",
            privacy_policy="Strict local-only runtime; conversation data never leaves this device.",
            docs_url="staincy_brain/docs/README.md",
            available_models=[
                ModelSpec(
                    id="llama3.2:3b",
                    display_name="Llama 3.2 3B (Installed Baseline)",
                    context_window=131072,
                    notes="Q4_K_M ~2.0 GB weights, verified local Ollama baseline",
                ),
                ModelSpec(
                    id="qwen3:4b",
                    display_name="Qwen3 4B (Primary Recommendation)",
                    context_window=32768,
                    notes="Apache 2.0, Q4_K_M ~2.6 GB weights, strong reasoning + tools",
                ),
                ModelSpec(
                    id="qwen2.5:3b",
                    display_name="Qwen 2.5 3B Instruct (Fast Fallback)",
                    context_window=32768,
                    notes="Apache 2.0, Q4_K_M ~2.1 GB weights, 15-25 CPU tok/s",
                ),
                ModelSpec(
                    id="qwen3:1.7b",
                    display_name="Qwen3 1.7B (Ultra-Light)",
                    context_window=32768,
                    notes="Apache 2.0, Q4_K_M ~1.4 GB weights, lowest RAM usage",
                ),
            ],
            enabled=True,
            is_local=True,
            requires_api_key=False,
            priority=10,
            timeout_seconds=180.0,
        ),
        ProviderConfig(
            id="ollama",
            display_name="Ollama Direct (Local)",
            provider_type="ollama",
            base_url="http://127.0.0.1:11434",
            default_model="llama3.2:3b",
            pricing_summary="Direct local Ollama inference (zero API fee)",
            privacy_policy="Local loopback execution only; conversation data stays on this device.",
            available_models=[
                ModelSpec(id="llama3.2:3b", display_name="Llama 3.2 3B", context_window=131072),
                ModelSpec(id="qwen2.5:3b", display_name="Qwen 2.5 3B", context_window=32768),
            ],
            enabled=True,
            is_local=True,
            requires_api_key=False,
            priority=20,
            timeout_seconds=180.0,
        ),
    ]


class ProviderRegistry:
    """Persistent registry of AI reasoning providers, credentials, and active selection."""

    ACTIVE_PROVIDER_KEY = "ai.active_provider"
    ACTIVE_MODEL_KEY = "ai.active_model"
    BACKUP_PROVIDER_KEY = "ai.backup_provider"
    BACKUP_MODEL_KEY = "ai.backup_model"
    PROVIDER_ORDER_KEY = "ai.provider_order"
    FALLBACK_ENABLED_KEY = "ai.enable_fallback"
    RUNTIME_ERRORS_KEY = "ai.runtime_errors"

    def __init__(
        self,
        db: DatabaseManager,
        secrets: SecretStore,
        *,
        default_provider_id: str = "staincy_brain",
        default_model: str = "llama3.2:3b",
        health_service: Optional[ProviderHealthService] = None,
    ) -> None:
        self.db = db
        self.secrets = secrets
        self.default_provider_id = default_provider_id
        self.default_model = default_model
        self.health = health_service or ProviderHealthService(db)
        self.brain_core = None
        self._overrides: Dict[str, Callable[[ProviderConfig, Optional[str]], BaseAIProvider]] = {}

    def attach_brain_core(self, brain_core) -> None:
        self.brain_core = brain_core

    def register_adapter_override(
        self,
        provider_id: str,
        factory: Callable[[ProviderConfig, Optional[str]], BaseAIProvider],
    ) -> None:
        self._overrides[provider_id] = factory

    def initialize(self) -> None:
        now = utc_now_iso()
        for cfg in default_provider_catalog():
            extra_meta = dict(cfg.extra_config)
            if cfg.pricing_summary:
                extra_meta["pricing_summary"] = cfg.pricing_summary
            if cfg.privacy_policy:
                extra_meta["privacy_policy"] = cfg.privacy_policy
            if cfg.docs_url:
                extra_meta["docs_url"] = cfg.docs_url

            existing = self.db.fetchone("SELECT id FROM ai_providers WHERE id = ?", (cfg.id,))
            if existing is not None:
                # Additive catalog sync for newly verified models & policy metadata without clobbering user config
                cur_cfg = self.get_config(cfg.id)
                if cur_cfg is not None:
                    seen_ids = {m.id for m in cur_cfg.available_models}
                    added_models = [m for m in cfg.available_models if m.id not in seen_ids]
                    merged_extra = dict(cur_cfg.extra_config)
                    extra_changed = False
                    if cfg.pricing_summary and not merged_extra.get("pricing_summary"):
                        merged_extra["pricing_summary"] = cfg.pricing_summary
                        extra_changed = True
                    if cfg.privacy_policy and not merged_extra.get("privacy_policy"):
                        merged_extra["privacy_policy"] = cfg.privacy_policy
                        extra_changed = True
                    if cfg.docs_url and not merged_extra.get("docs_url"):
                        merged_extra["docs_url"] = cfg.docs_url
                        extra_changed = True
                    if added_models or extra_changed:
                        patch: dict = {}
                        if added_models:
                            patch["available_models"] = [m.model_dump() for m in (cur_cfg.available_models + added_models)]
                        if extra_changed:
                            patch["extra_config"] = merged_extra
                        self.update_config(cfg.id, patch)
                continue
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO ai_providers (
                        id, display_name, provider_type, base_url, default_model,
                        available_models_json, enabled, is_local, requires_api_key,
                        priority, timeout_seconds, max_retries, extra_config_json,
                        last_test_status, last_test_message, last_tested_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cfg.id,
                        cfg.display_name,
                        cfg.provider_type,
                        cfg.base_url,
                        cfg.default_model,
                        json.dumps([m.model_dump() for m in cfg.available_models]),
                        int(cfg.enabled),
                        int(cfg.is_local),
                        int(cfg.requires_api_key),
                        cfg.priority,
                        cfg.timeout_seconds,
                        cfg.max_retries,
                        json.dumps(extra_meta),
                        cfg.last_test_status,
                        cfg.last_test_message,
                        cfg.last_tested_at,
                        now,
                    ),
                )

        with self.db.transaction() as conn:
            conn.execute("DELETE FROM ai_providers WHERE is_local = 0")

        brain_model = (
            self.brain_core.get_inference_config().active_model
            if self.brain_core is not None
            else self.default_model
        )
        local_ids = {cfg.id for cfg in default_provider_catalog()}

        current_active = self.db.get_setting(self.ACTIVE_PROVIDER_KEY)
        if not current_active or str(current_active) not in local_ids:
            self.db.set_setting(self.ACTIVE_PROVIDER_KEY, self.default_provider_id)
            self.db.set_setting(self.ACTIVE_MODEL_KEY, brain_model or self.default_model)
        elif self.db.get_setting(self.ACTIVE_MODEL_KEY) is None:
            self.db.set_setting(self.ACTIVE_MODEL_KEY, brain_model or self.default_model)

        if self.db.get_setting(self.FALLBACK_ENABLED_KEY) is None:
            self.db.set_setting(self.FALLBACK_ENABLED_KEY, False)

        stored_order = self.db.get_setting(self.PROVIDER_ORDER_KEY)
        if not isinstance(stored_order, list) or any(str(pid) not in local_ids for pid in stored_order):
            self.db.set_setting(self.PROVIDER_ORDER_KEY, list(DEFAULT_PROVIDER_ORDER))

        backup_pid = self.db.get_setting(self.BACKUP_PROVIDER_KEY)
        if backup_pid and str(backup_pid) not in local_ids:
            self.db.set_setting(self.BACKUP_PROVIDER_KEY, None)
            self.db.set_setting(self.BACKUP_MODEL_KEY, None)

        # Clean stale legacy cloud errors/health statuses non-destructively
        errors = self.db.get_setting(self.RUNTIME_ERRORS_KEY)
        if isinstance(errors, dict):
            cleaned_errs = {k: v for k, v in errors.items() if k in local_ids}
            if len(cleaned_errs) != len(errors):
                self.db.set_setting(self.RUNTIME_ERRORS_KEY, cleaned_errs)

        health_key = getattr(self.health, "STORAGE_KEY", None) or getattr(self.health, "SETTINGS_KEY", None)
        raw_health = self.db.get_setting(health_key) if health_key else None
        if isinstance(raw_health, dict) and health_key:
            cleaned_health = {k: v for k, v in raw_health.items() if k in local_ids}
            if len(cleaned_health) != len(raw_health):
                self.db.set_setting(health_key, cleaned_health)

    @staticmethod
    def _catalog_map() -> dict[str, ProviderConfig]:
        return {cfg.id: cfg for cfg in default_provider_catalog()}

    @classmethod
    def _row_to_config(cls, row: dict) -> ProviderConfig:
        models_raw = json.loads(row["available_models_json"] or "[]")
        extra_cfg = json.loads(row["extra_config_json"] or "{}")
        cat = cls._catalog_map().get(row["id"])
        pricing_summary = str(extra_cfg.get("pricing_summary") or (cat.pricing_summary if cat else ""))
        privacy_policy = str(extra_cfg.get("privacy_policy") or (cat.privacy_policy if cat else ""))
        docs_url = str(extra_cfg.get("docs_url") or (cat.docs_url if cat else ""))
        return ProviderConfig(
            id=row["id"],
            display_name=row["display_name"],
            provider_type=row["provider_type"],
            base_url=row["base_url"] or "",
            default_model=row["default_model"],
            available_models=[ModelSpec.model_validate(m) for m in models_raw],
            enabled=bool(row["enabled"]),
            is_local=bool(row["is_local"]),
            requires_api_key=bool(row["requires_api_key"]),
            priority=int(row["priority"]),
            timeout_seconds=float(row["timeout_seconds"]),
            max_retries=int(row["max_retries"]),
            pricing_summary=pricing_summary,
            privacy_policy=privacy_policy,
            docs_url=docs_url,
            extra_config=extra_cfg,
            last_test_status=row["last_test_status"] or "untested",
            last_test_message=row["last_test_message"] or "",
            last_tested_at=row["last_tested_at"],
            updated_at=row["updated_at"],
        )

    def list_configs(self) -> List[ProviderConfig]:
        rows = self.db.fetchall("SELECT * FROM ai_providers ORDER BY priority ASC, id ASC")
        return [self._row_to_config(r) for r in rows]

    def get_config(self, provider_id: str) -> Optional[ProviderConfig]:
        row = self.db.fetchone("SELECT * FROM ai_providers WHERE id = ?", (provider_id,))
        return self._row_to_config(row) if row is not None else None

    def get_active_selection(self) -> tuple[str, str]:
        provider_id = str(self.db.get_setting(self.ACTIVE_PROVIDER_KEY, self.default_provider_id))
        cfg = self.get_config(provider_id)
        fallback_model = cfg.default_model if cfg else self.default_model
        model = str(self.db.get_setting(self.ACTIVE_MODEL_KEY, fallback_model))
        return provider_id, model

    def set_active_selection(self, provider_id: str, model: Optional[str] = None) -> tuple[str, str]:
        cfg = self.get_config(provider_id)
        if cfg is None:
            raise ValueError(f"Unknown provider '{provider_id}'")
        chosen_model = (model or "").strip() or cfg.default_model
        self.db.set_setting(self.ACTIVE_PROVIDER_KEY, provider_id)
        self.db.set_setting(self.ACTIVE_MODEL_KEY, chosen_model)
        if chosen_model and all(m.id != chosen_model for m in cfg.available_models):
            cfg.available_models.insert(0, ModelSpec(id=chosen_model, display_name=chosen_model))
            self.update_config(provider_id, {"available_models": [m.model_dump() for m in cfg.available_models]})
        self.db.log_activity(
            category="ai",
            action="provider_selected",
            message=f"Selected reasoning provider={provider_id}, model={chosen_model}",
        )
        return provider_id, chosen_model

    def get_backup_selection(self) -> tuple[Optional[str], Optional[str]]:
        raw_pid = self.db.get_setting(self.BACKUP_PROVIDER_KEY, None)
        pid = str(raw_pid).strip() if raw_pid else None
        if not pid:
            return None, None
        cfg = self.get_config(pid)
        if cfg is None:
            return None, None
        raw_model = self.db.get_setting(self.BACKUP_MODEL_KEY, None)
        model = str(raw_model).strip() if raw_model else cfg.default_model
        return pid, model

    def set_backup_selection(
        self,
        provider_id: Optional[str],
        model: Optional[str] = None,
    ) -> tuple[Optional[str], Optional[str]]:
        clean_pid = (provider_id or "").strip()
        if not clean_pid:
            self.db.set_setting(self.BACKUP_PROVIDER_KEY, None)
            self.db.set_setting(self.BACKUP_MODEL_KEY, None)
            self.db.log_activity(
                category="ai",
                action="backup_provider_cleared",
                message="Cleared explicit backup provider (using priority auto-order if fallback enabled)",
            )
            return None, None
        cfg = self.get_config(clean_pid)
        if cfg is None:
            raise ValueError(f"Unknown backup provider '{clean_pid}'")
        chosen_model = (model or "").strip() or cfg.default_model
        self.db.set_setting(self.BACKUP_PROVIDER_KEY, clean_pid)
        self.db.set_setting(self.BACKUP_MODEL_KEY, chosen_model)
        if chosen_model and all(m.id != chosen_model for m in cfg.available_models):
            cfg.available_models.insert(0, ModelSpec(id=chosen_model, display_name=chosen_model))
            self.update_config(clean_pid, {"available_models": [m.model_dump() for m in cfg.available_models]})
        self.db.log_activity(
            category="ai",
            action="backup_provider_selected",
            message=f"Selected backup provider={clean_pid}, model={chosen_model}",
        )
        return clean_pid, chosen_model

    def get_provider_order(self) -> List[str]:
        stored = self.db.get_setting(self.PROVIDER_ORDER_KEY, list(DEFAULT_PROVIDER_ORDER))
        known = [cfg.id for cfg in self.list_configs()]
        known_set = set(known)
        seen: set[str] = set()
        result: list[str] = []
        if isinstance(stored, list):
            for item in stored:
                pid = str(item).strip()
                if pid in known_set and pid not in seen:
                    result.append(pid)
                    seen.add(pid)
        for pid in DEFAULT_PROVIDER_ORDER:
            if pid in known_set and pid not in seen:
                result.append(pid)
                seen.add(pid)
        for pid in known:
            if pid not in seen:
                result.append(pid)
                seen.add(pid)
        return result

    def set_provider_order(self, order: List[str]) -> List[str]:
        known = [cfg.id for cfg in self.list_configs()]
        known_set = set(known)
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw_pid in order:
            pid = str(raw_pid).strip()
            if pid not in known_set:
                raise ValueError(f"Unknown provider in order: '{pid}'")
            if pid not in seen:
                cleaned.append(pid)
                seen.add(pid)
        for pid in self.get_provider_order():
            if pid not in seen:
                cleaned.append(pid)
                seen.add(pid)
        self.db.set_setting(self.PROVIDER_ORDER_KEY, cleaned)
        for idx, pid in enumerate(cleaned):
            self.update_config(pid, {"priority": (idx + 1) * 10})
        self.db.log_activity(
            category="ai",
            action="provider_order_updated",
            message=f"Updated provider failover order: {' -> '.join(cleaned[:6])}",
        )
        return cleaned

    def update_config(self, provider_id: str, patch: dict) -> ProviderConfig:
        cfg = self.get_config(provider_id)
        if cfg is None:
            raise ValueError(f"Unknown provider '{provider_id}'")
        data = cfg.model_dump()
        for field in (
            "display_name",
            "base_url",
            "default_model",
            "enabled",
            "priority",
            "timeout_seconds",
            "max_retries",
            "pricing_summary",
            "privacy_policy",
            "docs_url",
            "available_models",
        ):
            if field in patch and patch[field] is not None:
                data[field] = patch[field]
        extra = dict(data.get("extra_config") or {})
        if "extra_config" in patch and isinstance(patch["extra_config"], dict):
            extra.update(patch["extra_config"])
        if data.get("pricing_summary"):
            extra["pricing_summary"] = data["pricing_summary"]
        if data.get("privacy_policy"):
            extra["privacy_policy"] = data["privacy_policy"]
        if data.get("docs_url"):
            extra["docs_url"] = data["docs_url"]
        data["extra_config"] = extra
        data["timeout_seconds"] = max(5.0, min(300.0, float(data.get("timeout_seconds", 60.0))))
        data["max_retries"] = max(0, min(5, int(data.get("max_retries", 2))))
        updated = ProviderConfig.model_validate(data)
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE ai_providers SET
                    display_name = ?, base_url = ?, default_model = ?,
                    available_models_json = ?, enabled = ?, priority = ?,
                    timeout_seconds = ?, max_retries = ?, extra_config_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    updated.display_name,
                    updated.base_url,
                    updated.default_model,
                    json.dumps([m.model_dump() for m in updated.available_models]),
                    int(updated.enabled),
                    updated.priority,
                    updated.timeout_seconds,
                    updated.max_retries,
                    json.dumps(updated.extra_config),
                    utc_now_iso(),
                    provider_id,
                ),
            )
        if patch.get("extra_config") and isinstance(patch["extra_config"], dict) and "account_id" in patch["extra_config"]:
            adapter = self.build_adapter(provider_id)
            if adapter.is_configured():
                self.health.reset_health(provider_id, is_configured=True)
        return self.get_config(provider_id) or updated

    def set_api_key(self, provider_id: str, api_key: str) -> str:
        if self.get_config(provider_id) is None:
            raise ValueError(f"Unknown provider '{provider_id}'")
        preview = self.secrets.set_secret(f"provider:{provider_id}", api_key)
        self.clear_runtime_error(provider_id)
        adapter = self.build_adapter(provider_id)
        self.health.reset_health(provider_id, is_configured=adapter.is_configured())
        self.db.log_activity(
            category="security",
            action="api_key_saved",
            message=f"Saved encrypted API key for provider '{provider_id}' ({preview})",
        )
        return preview

    def delete_api_key(self, provider_id: str) -> bool:
        deleted = self.secrets.delete_secret(f"provider:{provider_id}")
        self.health.reset_health(provider_id, is_configured=False)
        if deleted:
            self.db.log_activity(
                category="security",
                action="api_key_deleted",
                message=f"Deleted stored API key for provider '{provider_id}'",
            )
        return deleted

    def record_runtime_error(self, provider_id: str, message: str) -> None:
        errors = self.db.get_setting(self.RUNTIME_ERRORS_KEY, {})
        if not isinstance(errors, dict):
            errors = {}
        errors[provider_id] = {
            "message": redact_text(message)[:400],
            "at": utc_now_iso(),
        }
        self.db.set_setting(self.RUNTIME_ERRORS_KEY, errors)

    def clear_runtime_error(self, provider_id: str) -> None:
        errors = self.db.get_setting(self.RUNTIME_ERRORS_KEY, {})
        if isinstance(errors, dict) and provider_id in errors:
            errors.pop(provider_id, None)
            self.db.set_setting(self.RUNTIME_ERRORS_KEY, errors)

    def build_adapter(self, provider_id: str) -> BaseAIProvider:
        cfg = self.get_config(provider_id)
        if cfg is None:
            raise ValueError(f"Unknown provider '{provider_id}'")
        api_key = self.secrets.get_secret(f"provider:{provider_id}") if cfg.requires_api_key else None
        if provider_id in self._overrides:
            return self._overrides[provider_id](cfg, api_key)
        if cfg.provider_type == "ollama":
            return OllamaProvider(cfg, api_key)
        if cfg.provider_type == "brain_local":
            from app.brain.adapter import BrainLocalProvider

            return BrainLocalProvider(cfg, api_key, brain_core=self.brain_core)
        raise ValueError(
            f"Provider type '{cfg.provider_type}' is not active in STAINCY V0.2 local-first architecture."
        )

    def get_public_status(self, provider_id: str) -> Optional[ProviderPublicStatus]:
        cfg = self.get_config(provider_id)
        if cfg is None:
            return None
        active_id, active_model = self.get_active_selection()
        backup_id, backup_model = self.get_backup_selection()
        meta = self.secrets.get_secret_metadata(f"provider:{provider_id}")
        adapter = self.build_adapter(provider_id)
        configured = adapter.is_configured()
        target_model = (
            active_model
            if cfg.id == active_id
            else (backup_model if cfg.id == backup_id and backup_model else cfg.default_model)
        )
        runtime_errors = self.db.get_setting(self.RUNTIME_ERRORS_KEY, {})
        err_entry = runtime_errors.get(provider_id, {}) if isinstance(runtime_errors, dict) else {}
        acct_id = ""
        if cfg.provider_type == "cloudflare":
            acct_id = str(
                cfg.extra_config.get("account_id")
                or os.environ.get("CLOUDFLARE_ACCOUNT_ID")
                or os.environ.get("CF_ACCOUNT_ID")
                or ""
            )
        health_rec = self.health.get_health(cfg.id, is_configured=configured)
        return ProviderPublicStatus(
            id=cfg.id,
            display_name=cfg.display_name,
            provider_type=cfg.provider_type,
            base_url=cfg.base_url,
            default_model=cfg.default_model,
            available_models=cfg.available_models,
            enabled=cfg.enabled,
            is_local=cfg.is_local,
            requires_api_key=cfg.requires_api_key,
            has_api_key=bool(meta["has_key"]),
            api_key_source=str(meta["source"]),
            masked_api_key=str(meta["masked_preview"]),
            is_configured=configured,
            is_active=(cfg.id == active_id),
            is_backup=(cfg.id == backup_id),
            priority=cfg.priority,
            timeout_seconds=cfg.timeout_seconds,
            max_retries=cfg.max_retries,
            pricing_summary=cfg.pricing_summary,
            privacy_policy=cfg.privacy_policy,
            docs_url=cfg.docs_url,
            account_id=acct_id,
            capabilities=adapter.get_capabilities(target_model),
            health=health_rec.model_dump(),
            last_error=str(err_entry.get("message") or health_rec.failure_reason or ""),
            last_error_at=err_entry.get("at") or health_rec.last_failure_at,
            last_test_status=cfg.last_test_status,
            last_test_message=cfg.last_test_message,
            last_tested_at=cfg.last_tested_at,
        )

    def list_public_statuses(self) -> List[ProviderPublicStatus]:
        order_index = {pid: i for i, pid in enumerate(self.get_provider_order())}
        configs = sorted(self.list_configs(), key=lambda c: (order_index.get(c.id, 999), c.priority, c.id))
        return [
            status
            for cfg in configs
            if (status := self.get_public_status(cfg.id)) is not None
        ]

    async def test_connection(self, provider_id: str) -> ConnectionTestResult:
        adapter = self.build_adapter(provider_id)
        result = await adapter.test_connection()
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE ai_providers SET
                    last_test_status = ?, last_test_message = ?, last_tested_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (result.status, redact_text(result.message), now, now, provider_id),
            )
        if result.success:
            self.clear_runtime_error(provider_id)
            self.health.record_success(
                provider_id,
                latency_ms=result.latency_ms,
                rate_limit_details=result.rate_limit_details or None,
            )
            if result.discovered_models:
                cfg = self.get_config(provider_id)
                if cfg is not None and cfg.provider_type == "ollama":
                    discovered = [
                        ModelSpec(id=m, display_name=m) for m in result.discovered_models
                    ]
                    self.update_config(provider_id, {"available_models": [m.model_dump() for m in discovered]})
        else:
            self.record_runtime_error(provider_id, result.message)
            status_code = 401 if result.status == "auth_error" else None
            self.health.record_failure(
                provider_id,
                message=result.message,
                http_status=status_code,
                latency_ms=result.latency_ms,
                error_category="auth_error" if result.status == "auth_error" else None,
                rate_limit_details=result.rate_limit_details or None,
            )
        self.db.log_activity(
            category="ai",
            action="provider_test",
            level="INFO" if result.success else "WARNING",
            message=f"Connection test for '{provider_id}': {result.status} — {redact_text(result.message)}",
        )
        return result

    def is_fallback_enabled(self) -> bool:
        return bool(self.db.get_setting(self.FALLBACK_ENABLED_KEY, False))

    def set_fallback_enabled(self, enabled: bool) -> None:
        self.db.set_setting(self.FALLBACK_ENABLED_KEY, bool(enabled))
