from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from app.logging import get_logger
from .health import ProviderHealthService
from .models import AIRequest
from .registry import ProviderRegistry

logger = get_logger("ai.router")


@dataclass
class RouteCandidate:
    provider_id: str
    model: str
    is_primary: bool


@dataclass
class RoutePlan:
    candidates: List[RouteCandidate] = field(default_factory=list)
    skipped: List[dict[str, str]] = field(default_factory=list)


class ProviderRouter:
    """Routes AI requests across ordered providers using capability, context, and health/cooldown checks."""

    def __init__(self, registry: ProviderRegistry, health: ProviderHealthService) -> None:
        self.registry = registry
        self.health = health

    @staticmethod
    def _estimate_request_tokens(request: AIRequest) -> int:
        total_chars = len(request.system_prompt or "")
        for msg in request.messages:
            total_chars += len(msg.content or "") + 32
        for tool in request.tools:
            total_chars += len(tool.name) + len(tool.description) + 120
        return max(1, (total_chars + 3) // 4)

    def _ordered_candidate_pairs(
        self,
        *,
        preferred_provider_id: Optional[str],
        explicit_model: Optional[str],
        allow_fallback: bool,
        external_ai_allowed: bool = True,
    ) -> list[RouteCandidate]:
        active_id, active_model = self.registry.get_active_selection()
        primary_id = preferred_provider_id or active_id
        primary_cfg = self.registry.get_config(primary_id)
        if explicit_model:
            primary_model = explicit_model
        elif primary_id == active_id:
            primary_model = active_model
        else:
            primary_model = primary_cfg.default_model if primary_cfg else active_model

        pairs: list[RouteCandidate] = [
            RouteCandidate(provider_id=primary_id, model=primary_model, is_primary=True)
        ]

        if not allow_fallback or not self.registry.is_fallback_enabled():
            return pairs

        seen = {primary_id}
        backup_id, backup_model = self.registry.get_backup_selection()
        if backup_id and backup_id not in seen:
            bcfg = self.registry.get_config(backup_id)
            if bcfg is not None and (external_ai_allowed or bcfg.is_local):
                pairs.append(
                    RouteCandidate(
                        provider_id=backup_id,
                        model=backup_model or bcfg.default_model,
                        is_primary=False,
                    )
                )
                seen.add(backup_id)

        for pid in self.registry.get_provider_order():
            if pid in seen:
                continue
            cfg = self.registry.get_config(pid)
            if cfg is None:
                continue
            if not external_ai_allowed and not cfg.is_local:
                continue
            pairs.append(
                RouteCandidate(
                    provider_id=pid,
                    model=cfg.default_model,
                    is_primary=False,
                )
            )
            seen.add(pid)
        return pairs

    def plan_route(
        self,
        request: AIRequest,
        *,
        preferred_provider_id: Optional[str] = None,
        allow_fallback: bool = True,
        require_stream: bool = False,
        external_ai_allowed: bool = True,
    ) -> RoutePlan:
        """Evaluate ordered candidates by configuration, capabilities, context fit, and cooldown."""
        raw_candidates = self._ordered_candidate_pairs(
            preferred_provider_id=preferred_provider_id,
            explicit_model=request.model or None,
            allow_fallback=allow_fallback,
            external_ai_allowed=external_ai_allowed,
        )
        need_tools = bool(request.tools)
        est_tokens = self._estimate_request_tokens(request)

        eligible: list[RouteCandidate] = []
        cooldown_fallback_pool: list[RouteCandidate] = []
        skipped: list[dict[str, str]] = []

        for cand in raw_candidates:
            cfg = self.registry.get_config(cand.provider_id)
            if cfg is None:
                skipped.append({"provider_id": cand.provider_id, "reason": "unknown provider"})
                continue
            if not cfg.enabled:
                skipped.append({"provider_id": cand.provider_id, "reason": "disabled"})
                continue
            if not external_ai_allowed and not cfg.is_local:
                skipped.append({"provider_id": cand.provider_id, "reason": "blocked by local-only / privacy policy"})
                continue
            adapter = self.registry.build_adapter(cand.provider_id)
            if not adapter.is_configured():
                skipped.append({"provider_id": cand.provider_id, "reason": "not configured / missing credentials"})
                continue

            caps = adapter.get_capabilities(cand.model)
            if need_tools and not caps.supports_tools:
                skipped.append(
                    {"provider_id": cand.provider_id, "reason": f"model '{cand.model}' does not support tool calling"}
                )
                continue
            if require_stream and not caps.supports_streaming:
                skipped.append(
                    {"provider_id": cand.provider_id, "reason": f"model '{cand.model}' does not support streaming"}
                )
                continue

            model_spec = next((m for m in cfg.available_models if m.id == cand.model), None)
            if model_spec is not None and est_tokens > model_spec.context_window:
                skipped.append(
                    {
                        "provider_id": cand.provider_id,
                        "reason": f"context size (~{est_tokens} tokens) exceeds {cand.model} limit ({model_spec.context_window})",
                    }
                )
                continue

            in_cd, cd_reason = self.health.is_in_cooldown(cand.provider_id, is_configured=True)
            if in_cd:
                health_rec = self.health.get_health(cand.provider_id, is_configured=True)
                skipped.append({"provider_id": cand.provider_id, "reason": cd_reason or "in cooldown"})
                # Never retry auth_error automatically as a last resort; temporary cooldowns can be kept as fallback only if nothing else exists
                if cand.is_primary and not allow_fallback and health_rec.status != "auth_error":
                    cooldown_fallback_pool.append(cand)
                continue

            eligible.append(cand)

        if not eligible and cooldown_fallback_pool:
            # Explicit single-provider request (fallback off): still attempt cooled-down transient provider if caller forced it directly
            eligible = cooldown_fallback_pool

        return RoutePlan(candidates=eligible, skipped=skipped)
