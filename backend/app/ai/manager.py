from __future__ import annotations

import asyncio
import random
import time
import uuid
from contextlib import aclosing
from typing import AsyncIterator, Callable, Optional

from app.core.exceptions import ProviderNotConfiguredError, ProviderRequestError
from app.database import DatabaseManager
from app.logging import get_logger
from app.logging.logger import redact_text
from .models import AIMessage, AIRequest, AIResponse, AIStreamChunk, TokenUsage
from .pricing import estimate_request_cost_usd
from .registry import ProviderRegistry
from .router import ProviderRouter

logger = get_logger("ai.manager")


class AIRequestManager:
    """Executes AI generation via ProviderRouter with jittered retries, health/cooldown tracking, cost accounting, and safe fallback."""

    USAGE_KEY = "ai.usage_totals"
    PRIVACY_KEY = "security.privacy"
    MAX_RETRIES_CAP = 5
    BASE_BACKOFF_SECONDS = 0.75
    MAX_BACKOFF_SECONDS = 12.0
    MAX_RETRY_AFTER_SECONDS = 10.0
    JITTER_RATIO = 0.35
    DEFAULT_TOTAL_REQUEST_BUDGET_SECONDS = 195.0

    def __init__(self, registry: ProviderRegistry, db: DatabaseManager) -> None:
        self.registry = registry
        self.db = db
        self.router = ProviderRouter(registry, registry.health)

    @classmethod
    def compute_backoff_delay(
        cls,
        attempt: int,
        retry_after_seconds: Optional[float] = None,
    ) -> float:
        """Compute bounded exponential backoff with jitter."""
        if retry_after_seconds is not None:
            bounded = max(0.0, min(cls.MAX_RETRY_AFTER_SECONDS, float(retry_after_seconds)))
            if bounded <= 0.0:
                return 0.0
            return bounded + random.uniform(0.0, min(0.25, bounded * 0.1))
        exp = min(cls.MAX_BACKOFF_SECONDS, cls.BASE_BACKOFF_SECONDS * (2 ** max(0, attempt)))
        jitter = random.uniform(0.0, exp * cls.JITTER_RATIO)
        return min(cls.MAX_BACKOFF_SECONDS, exp + jitter)

    @staticmethod
    async def _sleep_with_cancel(
        delay: float,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        if cancel_check is not None and cancel_check():
            raise asyncio.CancelledError("AI retry cancelled")
        if delay <= 0:
            return
        if cancel_check is None:
            await asyncio.sleep(delay)
            return
        remaining = delay
        while remaining > 0:
            if cancel_check():
                raise asyncio.CancelledError("AI retry cancelled")
            slice_sec = min(0.1, remaining)
            await asyncio.sleep(slice_sec)
            remaining -= slice_sec

    @staticmethod
    def _has_in_flight_tool_continuation(request: AIRequest) -> bool:
        """True when messages include unresolved/active tool results from the current execution loop."""
        return any(m.role == "tool" for m in request.messages)

    def _get_privacy_policy(self) -> dict[str, bool]:
        raw = self.db.get_setting(self.PRIVACY_KEY, {})
        defaults = {
            "external_ai_allowed": False,
            "share_memories_with_external_ai": False,
            "share_project_context_with_external_ai": False,
            "redact_secrets_before_send": True,
        }
        if isinstance(raw, dict):
            for k in defaults:
                if k in raw and isinstance(raw[k], bool):
                    defaults[k] = raw[k]
        brain_core = getattr(self.registry, "_brain_core", None)
        if brain_core is not None and brain_core.get_inference_config().local_only_mode:
            defaults["external_ai_allowed"] = False
        return defaults

    @staticmethod
    def _sanitize_request_for_provider(
        request: AIRequest,
        *,
        provider_type: str,
        model: str,
        stream: bool,
        supports_tools: bool,
        redact_external: bool = False,
    ) -> AIRequest:
        """Isolate provider-specific metadata and optionally scrub sensitive tokens before external transmission."""
        sanitized_messages: list[AIMessage] = []
        for msg in request.messages:
            content = redact_text(msg.content) if (redact_external and msg.content) else msg.content
            if provider_type != "gemini" and (msg.provider_steps or any(tc.signature for tc in msg.tool_calls)):
                cleaned_calls = [tc.model_copy(update={"signature": None}) for tc in msg.tool_calls]
                sanitized_messages.append(
                    msg.model_copy(
                        update={
                            "content": content,
                            "provider_steps": [],
                            "tool_calls": cleaned_calls,
                        }
                    )
                )
            elif content != msg.content:
                sanitized_messages.append(msg.model_copy(update={"content": content}))
            else:
                sanitized_messages.append(msg)

        sys_prompt = redact_text(request.system_prompt) if (redact_external and request.system_prompt) else request.system_prompt
        updates: dict = {
            "model": model,
            "stream": stream,
            "messages": sanitized_messages,
            "system_prompt": sys_prompt,
        }
        if not supports_tools and request.tools:
            updates["tools"] = []
        return request.model_copy(update=updates)

    def _candidate_providers(
        self,
        preferred_provider_id: Optional[str] = None,
        *,
        allow_fallback: bool = True,
        explicit_model: Optional[str] = None,
    ) -> list[tuple[str, str]]:
        dummy_req = AIRequest(model=explicit_model or "", messages=[])
        plan = self.router.plan_route(
            dummy_req,
            preferred_provider_id=preferred_provider_id,
            allow_fallback=allow_fallback,
        )
        return [(c.provider_id, c.model) for c in plan.candidates]

    def _empty_usage_totals(self) -> dict:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "requests": 0,
            "successes": 0,
            "failures": 0,
            "estimated_cost_usd": 0.0,
            "cost_known_requests": 0,
            "cost_unknown_requests": 0,
            "by_provider": {},
        }

    def _record_outcome_usage(
        self,
        provider_id: str,
        model: str,
        *,
        success: bool,
        usage: Optional[TokenUsage] = None,
    ) -> None:
        totals = self.db.get_setting(self.USAGE_KEY, self._empty_usage_totals())
        for k, default in self._empty_usage_totals().items():
            totals.setdefault(k, default)

        totals["requests"] = int(totals.get("requests", 0)) + 1
        by_p = totals.setdefault("by_provider", {})
        p_entry = by_p.setdefault(
            provider_id,
            {
                "requests": 0,
                "successes": 0,
                "failures": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "cost_known_requests": 0,
                "cost_unknown_requests": 0,
                "last_model": model,
            },
        )
        p_entry["requests"] = int(p_entry.get("requests", 0)) + 1
        p_entry["last_model"] = model

        if success:
            totals["successes"] = int(totals.get("successes", 0)) + 1
            p_entry["successes"] = int(p_entry.get("successes", 0)) + 1
        else:
            totals["failures"] = int(totals.get("failures", 0)) + 1
            p_entry["failures"] = int(p_entry.get("failures", 0)) + 1

        if usage is not None and (usage.total_tokens > 0 or usage.input_tokens > 0 or usage.output_tokens > 0):
            totals["input_tokens"] = int(totals.get("input_tokens", 0)) + usage.input_tokens
            totals["output_tokens"] = int(totals.get("output_tokens", 0)) + usage.output_tokens
            totals["total_tokens"] = int(totals.get("total_tokens", 0)) + usage.total_tokens
            p_entry["input_tokens"] = int(p_entry.get("input_tokens", 0)) + usage.input_tokens
            p_entry["output_tokens"] = int(p_entry.get("output_tokens", 0)) + usage.output_tokens
            p_entry["total_tokens"] = int(p_entry.get("total_tokens", 0)) + usage.total_tokens

            cost = estimate_request_cost_usd(provider_id, model, usage.input_tokens, usage.output_tokens)
            if cost is not None:
                totals["estimated_cost_usd"] = round(float(totals.get("estimated_cost_usd", 0.0)) + cost, 8)
                totals["cost_known_requests"] = int(totals.get("cost_known_requests", 0)) + 1
                p_entry["estimated_cost_usd"] = round(float(p_entry.get("estimated_cost_usd", 0.0)) + cost, 8)
                p_entry["cost_known_requests"] = int(p_entry.get("cost_known_requests", 0)) + 1
            else:
                totals["cost_unknown_requests"] = int(totals.get("cost_unknown_requests", 0)) + 1
                p_entry["cost_unknown_requests"] = int(p_entry.get("cost_unknown_requests", 0)) + 1

        self.db.set_setting(self.USAGE_KEY, totals)

    def _record_usage(self, provider_id: str, model: str, usage: TokenUsage) -> None:
        # Backward-compatible helper wrapper
        if usage.total_tokens <= 0 and usage.input_tokens <= 0 and usage.output_tokens <= 0:
            return
        self._record_outcome_usage(provider_id, model, success=True, usage=usage)

    def get_usage_totals(self) -> dict:
        raw = self.db.get_setting(self.USAGE_KEY, self._empty_usage_totals())
        base = self._empty_usage_totals()
        if isinstance(raw, dict):
            base.update(raw)
        return base

    def _raise_no_candidates(
        self,
        preferred_provider_id: Optional[str],
        skipped: list[dict[str, str]],
    ) -> None:
        active_id, _ = self.registry.get_active_selection()
        primary = preferred_provider_id or active_id
        summary = "; ".join(f"{s['provider_id']}: {s['reason']}" for s in skipped) or "No configured AI provider available"
        only_unconfigured = bool(skipped) and all(
            "not configured" in s["reason"] or "disabled" in s["reason"] for s in skipped
        )
        if only_unconfigured:
            raise ProviderNotConfiguredError(primary, summary)
        if any("privacy policy" in s["reason"] for s in skipped):
            raise ProviderRequestError(
                primary,
                f"Blocked by local-only / privacy policy ({summary})",
                status_code=403,
                retryable=False,
                error_category="privacy_blocked",
            )
        raise ProviderRequestError(
            primary,
            f"No healthy compatible AI provider available ({summary})",
            status_code=503,
            retryable=False,
        )

    async def generate(
        self,
        request: AIRequest,
        *,
        provider_id: Optional[str] = None,
        allow_fallback: bool = True,
        cancel_check: Optional[Callable[[], bool]] = None,
        deadline_seconds: Optional[float] = None,
        request_id: Optional[str] = None,
    ) -> AIResponse:
        req_id = request_id or f"req_{uuid.uuid4().hex[:10]}"
        privacy = self._get_privacy_policy()
        in_tool_cont = self._has_in_flight_tool_continuation(request)
        safe_fallback = allow_fallback and not in_tool_cont
        plan = self.router.plan_route(
            request,
            preferred_provider_id=provider_id,
            allow_fallback=safe_fallback,
            require_stream=False,
            external_ai_allowed=privacy["external_ai_allowed"],
        )
        if not plan.candidates:
            logger.warning("[%s] No compatible AI candidates available (%s)", req_id, plan.skipped)
            self._raise_no_candidates(provider_id, plan.skipped)
        active_id, _ = self.registry.get_active_selection()
        primary_id = provider_id or active_id
        brain_core = getattr(self.registry, "_brain_core", None)
        brain_total = (
            float(brain_core.get_inference_config().total_timeout_seconds)
            if brain_core is not None
            else self.DEFAULT_TOTAL_REQUEST_BUDGET_SECONDS
        )
        default_budget = max(self.DEFAULT_TOTAL_REQUEST_BUDGET_SECONDS, brain_total + 15.0)
        budget = max(0.2, float(deadline_seconds)) if deadline_seconds is not None else default_budget
        deadline_at = time.monotonic() + budget
        last_error: Optional[Exception] = None
        fallback_reason: Optional[str] = (
            "; ".join(f"{s['provider_id']}: {s['reason']}" for s in plan.skipped) if plan.skipped else None
        )
        logger.info("[%s] AI generate start primary=%s candidates=%s budget=%.1fs", req_id, primary_id, [c.provider_id for c in plan.candidates], budget)

        for cand in plan.candidates:
            if cancel_check is not None and cancel_check():
                raise asyncio.CancelledError("AI request cancelled")
            if time.monotonic() >= deadline_at:
                break

            pid, model = cand.provider_id, cand.model
            adapter = self.registry.build_adapter(pid)
            if not privacy["external_ai_allowed"] and not adapter.config.is_local:
                last_error = ProviderRequestError(
                    pid,
                    f"Blocked request to external provider '{pid}' by Privacy Policy setting.",
                    status_code=403,
                    retryable=False,
                    error_category="privacy_blocked",
                )
                continue

            caps = adapter.get_capabilities(model)
            req = self._sanitize_request_for_provider(
                request,
                provider_type=adapter.config.provider_type,
                model=model,
                stream=False,
                supports_tools=caps.supports_tools,
                redact_external=(privacy["redact_secrets_before_send"] and not adapter.config.is_local),
            )
            max_retries = min(self.MAX_RETRIES_CAP, max(0, adapter.config.max_retries))
            is_fallback_candidate = pid != primary_id

            for attempt in range(max_retries + 1):
                if cancel_check is not None and cancel_check():
                    raise asyncio.CancelledError("AI request cancelled")
                remaining = deadline_at - time.monotonic()
                if remaining <= (0.02 if attempt == 0 else 0.5):
                    last_error = last_error or ProviderRequestError(
                        pid,
                        f"AI request exceeded {budget:.0f}s request timeout budget.",
                        status_code=504,
                        retryable=False,
                        error_category="timeout",
                    )
                    break

                configured_timeout = max(2.0, float(adapter.config.timeout_seconds))
                if adapter.config.provider_type == "brain_local" and brain_core is not None:
                    configured_timeout = max(configured_timeout, brain_total)
                attempt_timeout = min(configured_timeout, remaining)
                t0 = time.perf_counter()
                logger.info("[%s] Provider request start provider=%s model=%s attempt=%d timeout=%.1fs", req_id, pid, model, attempt + 1, attempt_timeout)
                try:
                    async with asyncio.timeout(attempt_timeout):
                        response = await adapter.generate(req)
                    if not (response.content or "").strip() and not response.tool_calls:
                        raise ProviderRequestError(
                            pid,
                            f"Provider '{pid}' returned an empty response.",
                            status_code=502,
                            retryable=True,
                            error_category="empty_response",
                        )
                    latency = (time.perf_counter() - t0) * 1000
                    self.registry.clear_runtime_error(pid)
                    self.registry.health.record_success(
                        pid,
                        model=response.model,
                        latency_ms=latency,
                        rate_limit_details=response.rate_limit_details or None,
                        fallback_used=is_fallback_candidate,
                    )
                    self._record_outcome_usage(pid, response.model, success=True, usage=response.usage)
                    logger.info("[%s] Provider response completed provider=%s model=%s latency_ms=%.0f", req_id, pid, response.model, latency)
                    if is_fallback_candidate:
                        response.fallback_from = primary_id
                        response.fallback_reason = fallback_reason or "Primary provider unavailable"
                        self.db.log_activity(
                            category="ai",
                            action="provider_fallback",
                            level="WARNING",
                            message=f"Fell back from {primary_id} to {pid} ({response.model}): {response.fallback_reason}",
                        )
                    return response
                except TimeoutError as exc:
                    latency = (time.perf_counter() - t0) * 1000
                    timeout_exc = ProviderRequestError(
                        pid,
                        f"Provider '{pid}' timed out after {attempt_timeout:.0f}s",
                        status_code=504,
                        retryable=True,
                        error_category="timeout",
                    )
                    last_error = timeout_exc
                    fallback_reason = timeout_exc.message
                    self.registry.record_runtime_error(pid, timeout_exc.message)
                    self.registry.health.record_failure(
                        pid,
                        model=model,
                        message=timeout_exc.message,
                        http_status=504,
                        latency_ms=latency,
                        error_category="timeout",
                        fallback_used=is_fallback_candidate,
                    )
                    self._record_outcome_usage(pid, model, success=False)
                    logger.warning("[%s] Provider timeout provider=%s after %.0fms (%s)", req_id, pid, latency, exc)
                    break
                except ProviderRequestError as exc:
                    latency = (time.perf_counter() - t0) * 1000
                    last_error = exc
                    fallback_reason = exc.message
                    self.registry.record_runtime_error(pid, exc.message)
                    delay = self.compute_backoff_delay(attempt, exc.retry_after_seconds)
                    budget_left = deadline_at - time.monotonic()
                    if not exc.retryable or attempt >= max_retries or (budget_left - delay) <= 2.0:
                        self.registry.health.record_failure(
                            pid,
                            model=model,
                            message=exc.message,
                            http_status=exc.status_code,
                            latency_ms=latency,
                            error_category=exc.error_category,
                            rate_limit_reset_seconds=exc.rate_limit_reset_seconds,
                            rate_limit_details=exc.rate_limit_details or None,
                            fallback_used=is_fallback_candidate,
                        )
                        self._record_outcome_usage(pid, model, success=False)
                        logger.warning("[%s] Provider %s failed (attempt %d, status=%s): %s", req_id, pid, attempt + 1, exc.status_code, exc.message)
                        break
                    logger.info("[%s] Retrying %s in %.2fs after transient error (%s)", req_id, pid, delay, exc.status_code)
                    await self._sleep_with_cancel(delay, cancel_check)

        if last_error is not None:
            raise last_error
        raise ProviderNotConfiguredError(primary_id, "No configured AI provider available")

    async def generate_stream(
        self,
        request: AIRequest,
        *,
        provider_id: Optional[str] = None,
        allow_fallback: bool = True,
        cancel_check: Optional[Callable[[], bool]] = None,
        deadline_seconds: Optional[float] = None,
        request_id: Optional[str] = None,
    ) -> AsyncIterator[tuple[str, str, AIStreamChunk]]:
        """Yields (provider_id, model, chunk) with routing, health cooldowns, jittered retry, strict timeouts, and safe fallback."""
        req_id = request_id or f"req_{uuid.uuid4().hex[:10]}"
        privacy = self._get_privacy_policy()
        in_tool_cont = self._has_in_flight_tool_continuation(request)
        safe_fallback = allow_fallback and not in_tool_cont
        plan = self.router.plan_route(
            request,
            preferred_provider_id=provider_id,
            allow_fallback=safe_fallback,
            require_stream=True,
            external_ai_allowed=privacy["external_ai_allowed"],
        )
        if not plan.candidates:
            logger.warning("[%s] No compatible streaming AI candidates available (%s)", req_id, plan.skipped)
            self._raise_no_candidates(provider_id, plan.skipped)
        active_id, _ = self.registry.get_active_selection()
        primary_id = provider_id or active_id
        brain_core = getattr(self.registry, "_brain_core", None)
        brain_total = (
            float(brain_core.get_inference_config().total_timeout_seconds)
            if brain_core is not None
            else self.DEFAULT_TOTAL_REQUEST_BUDGET_SECONDS
        )
        default_budget = max(self.DEFAULT_TOTAL_REQUEST_BUDGET_SECONDS, brain_total + 15.0)
        budget = max(0.2, float(deadline_seconds)) if deadline_seconds is not None else default_budget
        deadline_at = time.monotonic() + budget
        last_error: Optional[Exception] = None
        fallback_reason: Optional[str] = (
            "; ".join(f"{s['provider_id']}: {s['reason']}" for s in plan.skipped) if plan.skipped else None
        )
        logger.info("[%s] AI stream start primary=%s candidates=%s budget=%.1fs", req_id, primary_id, [c.provider_id for c in plan.candidates], budget)

        for cand in plan.candidates:
            if cancel_check is not None and cancel_check():
                raise asyncio.CancelledError("AI stream cancelled")
            if time.monotonic() >= deadline_at:
                break

            pid, model = cand.provider_id, cand.model
            adapter = self.registry.build_adapter(pid)
            if not privacy["external_ai_allowed"] and not adapter.config.is_local:
                last_error = ProviderRequestError(
                    pid,
                    f"Blocked request to external provider '{pid}' by Privacy Policy setting.",
                    status_code=403,
                    retryable=False,
                    error_category="privacy_blocked",
                )
                continue

            caps = adapter.get_capabilities(model)
            req = self._sanitize_request_for_provider(
                request,
                provider_type=adapter.config.provider_type,
                model=model,
                stream=True,
                supports_tools=caps.supports_tools,
                redact_external=(privacy["redact_secrets_before_send"] and not adapter.config.is_local),
            )
            max_retries = min(self.MAX_RETRIES_CAP, max(0, adapter.config.max_retries))
            is_fallback_candidate = pid != primary_id
            fallback_announced = False

            for attempt in range(max_retries + 1):
                if cancel_check is not None and cancel_check():
                    raise asyncio.CancelledError("AI stream cancelled")
                remaining = deadline_at - time.monotonic()
                if remaining <= (0.02 if attempt == 0 else 0.5):
                    last_error = last_error or ProviderRequestError(
                        pid,
                        f"AI request exceeded {budget:.0f}s request timeout budget.",
                        status_code=504,
                        retryable=False,
                        error_category="timeout",
                    )
                    break

                configured_timeout = max(2.0, float(adapter.config.timeout_seconds))
                if adapter.config.provider_type == "brain_local" and brain_core is not None:
                    configured_timeout = max(configured_timeout, brain_total)
                attempt_timeout = min(configured_timeout, remaining)
                emitted_any_content = False
                has_non_empty_text = False
                has_tool_call = False
                stream_usage: Optional[TokenUsage] = None
                stream_rl: dict = {}
                t0 = time.perf_counter()
                logger.info("[%s] Stream attempt start provider=%s model=%s attempt=%d timeout=%.1fs", req_id, pid, model, attempt + 1, attempt_timeout)
                try:
                    async with asyncio.timeout(attempt_timeout):
                        async with aclosing(adapter.generate_stream(req)) as stream_iter:
                            async for chunk in stream_iter:
                                if cancel_check is not None and cancel_check():
                                    raise asyncio.CancelledError("AI stream cancelled")
                                if not fallback_announced and is_fallback_candidate:
                                    fallback_announced = True
                                    reason = fallback_reason or "Primary provider unavailable"
                                    self.db.log_activity(
                                        category="ai",
                                        action="provider_fallback",
                                        level="WARNING",
                                        message=f"Fell back from {primary_id} to {pid} ({model}): {reason}",
                                    )
                                    yield (
                                        pid,
                                        model,
                                        AIStreamChunk(
                                            event_type="provider_fallback",
                                            fallback_from=primary_id,
                                            fallback_reason=reason,
                                        ),
                                    )
                                if chunk.event_type == "text_delta" and chunk.text:
                                    emitted_any_content = True
                                    if chunk.text.strip():
                                        has_non_empty_text = True
                                elif chunk.event_type == "tool_call" and chunk.tool_call is not None:
                                    emitted_any_content = True
                                    has_tool_call = True
                                elif chunk.event_type == "usage" and chunk.usage is not None:
                                    stream_usage = chunk.usage
                                if chunk.rate_limit_details:
                                    stream_rl = chunk.rate_limit_details
                                yield pid, model, chunk

                    if not has_non_empty_text and not has_tool_call:
                        raise ProviderRequestError(
                            pid,
                            f"Provider '{pid}' completed stream without output or tool calls.",
                            status_code=502,
                            retryable=not emitted_any_content,
                            error_category="empty_response",
                        )

                    latency = (time.perf_counter() - t0) * 1000
                    self.registry.clear_runtime_error(pid)
                    self.registry.health.record_success(
                        pid,
                        model=model,
                        latency_ms=latency,
                        rate_limit_details=stream_rl or None,
                        fallback_used=is_fallback_candidate,
                    )
                    self._record_outcome_usage(pid, model, success=True, usage=stream_usage)
                    logger.info("[%s] Stream completed provider=%s model=%s latency_ms=%.0f", req_id, pid, model, latency)
                    return
                except TimeoutError as exc:
                    latency = (time.perf_counter() - t0) * 1000
                    timeout_exc = ProviderRequestError(
                        pid,
                        f"Provider '{pid}' timed out after {attempt_timeout:.0f}s",
                        status_code=504,
                        retryable=True,
                        error_category="timeout",
                    )
                    last_error = timeout_exc
                    fallback_reason = timeout_exc.message
                    self.registry.record_runtime_error(pid, timeout_exc.message)
                    self.registry.health.record_failure(
                        pid,
                        model=model,
                        message=timeout_exc.message,
                        http_status=504,
                        latency_ms=latency,
                        error_category="timeout",
                        fallback_used=is_fallback_candidate,
                    )
                    self._record_outcome_usage(pid, model, success=False)
                    logger.warning("[%s] Provider stream timeout provider=%s after %.0fms (%s)", req_id, pid, latency, exc)
                    if emitted_any_content:
                        raise timeout_exc from exc
                    break
                except ProviderRequestError as exc:
                    latency = (time.perf_counter() - t0) * 1000
                    last_error = exc
                    fallback_reason = exc.message
                    self.registry.record_runtime_error(pid, exc.message)
                    delay = self.compute_backoff_delay(attempt, exc.retry_after_seconds)
                    budget_left = deadline_at - time.monotonic()
                    if emitted_any_content or not exc.retryable or attempt >= max_retries or (budget_left - delay) <= 2.0:
                        self.registry.health.record_failure(
                            pid,
                            model=model,
                            message=exc.message,
                            http_status=exc.status_code,
                            latency_ms=latency,
                            error_category=exc.error_category,
                            rate_limit_reset_seconds=exc.rate_limit_reset_seconds,
                            rate_limit_details=exc.rate_limit_details or None,
                            fallback_used=is_fallback_candidate,
                        )
                        self._record_outcome_usage(pid, model, success=False)
                        logger.warning("[%s] Provider %s stream error (attempt %d, status=%s): %s", req_id, pid, attempt + 1, exc.status_code, exc.message)
                        if emitted_any_content:
                            raise
                        break
                    logger.info("[%s] Retrying %s stream in %.2fs after transient error (%s)", req_id, pid, delay, exc.status_code)
                    await self._sleep_with_cancel(delay, cancel_check)

        if last_error is not None:
            raise last_error
        raise ProviderNotConfiguredError(primary_id, "No configured AI provider available")
