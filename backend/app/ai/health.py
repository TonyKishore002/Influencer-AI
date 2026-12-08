from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Mapping, Optional

from pydantic import BaseModel, Field

from app.core.exceptions import ProviderRequestError
from app.database import DatabaseManager, utc_now_iso
from app.logging import get_logger
from app.logging.logger import redact_text

logger = get_logger("ai.health")

HealthStatusLiteral = Literal[
    "healthy",
    "degraded",
    "rate_limited",
    "cooldown",
    "circuit_open",
    "unconfigured",
    "auth_error",
    "unreachable",
]

_RETRY_IN_RE = re.compile(
    r"retry\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)
_DURATION_TOKEN_RE = re.compile(r"(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s", re.IGNORECASE)


def parse_duration_seconds(raw: Any) -> Optional[float]:
    """Parse seconds from numeric values, compact duration tokens (e.g. '1m5s'), or retry text."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    text = str(raw).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    m = _RETRY_IN_RE.search(text) or _DURATION_TOKEN_RE.fullmatch(text)
    if not m:
        return None
    hours = int(m.group(1) or 0)
    minutes = int(m.group(2) or 0)
    seconds = float(m.group(3) or 0.0)
    return max(0.0, hours * 3600 + minutes * 60 + seconds)


def parse_rate_limit_headers(headers: Mapping[str, str]) -> dict[str, Any]:
    """Extract genuine provider-reported rate-limit / quota headers without fabricating values."""
    lower = {k.lower(): v for k, v in headers.items()}
    info: dict[str, Any] = {}

    if "retry-after" in lower:
        sec = parse_duration_seconds(lower["retry-after"])
        if sec is not None:
            info["retry_after_seconds"] = sec

    for hdr, field in (
        ("x-ratelimit-remaining-requests", "remaining_requests"),
        ("x-ratelimit-limit-requests", "limit_requests"),
        ("x-ratelimit-remaining-tokens", "remaining_tokens"),
        ("x-ratelimit-limit-tokens", "limit_tokens"),
        ("x-ratelimit-remaining", "remaining"),
        ("x-ratelimit-limit", "limit"),
    ):
        val = lower.get(hdr)
        if val is not None:
            try:
                info[field] = int(float(val))
            except ValueError:
                info[field] = val

    for hdr, field in (
        ("x-ratelimit-reset-requests", "reset_requests_seconds"),
        ("x-ratelimit-reset-tokens", "reset_tokens_seconds"),
        ("x-ratelimit-reset", "reset_seconds"),
    ):
        val = lower.get(hdr)
        if val is not None:
            dur = parse_duration_seconds(val)
            if dur is not None:
                # Unix timestamps in seconds/ms vs relative duration
                if dur > 1_000_000_000_000:
                    dur = max(0.0, dur / 1000.0 - datetime.now(timezone.utc).timestamp())
                elif dur > 1_000_000_000:
                    dur = max(0.0, dur - datetime.now(timezone.utc).timestamp())
                info[field] = round(dur, 2)

    return info


def classify_error_category(status_code: Optional[int], message: str) -> str:
    msg = (message or "").lower()
    if status_code == 401 or "invalid api key" in msg or "authentication" in msg:
        return "auth_error"
    if status_code == 403:
        if "network settings" in msg or "access denied" in msg or "cloudflare" in msg:
            return "network_blocked"
        return "auth_error"
    if status_code == 429 or "rate limit" in msg or "quota" in msg or "resource_exhausted" in msg:
        return "rate_limit"
    if status_code in (503, 529) or "high demand" in msg or "unavailable" in msg or "overloaded" in msg:
        return "capacity_unavailable"
    if status_code in (408, 504) or "timed out" in msg or "timeout" in msg:
        return "timeout"
    if status_code in (500, 502):
        return "upstream_error"
    if "network" in msg or "unreachable" in msg or "connect" in msg:
        return "network"
    if status_code in (400, 404, 422):
        return "bad_request"
    return "unknown"


class RequestOutcome(BaseModel):
    timestamp: str
    model: str = ""
    success: bool
    http_status: Optional[int] = None
    latency_ms: Optional[float] = None
    error_category: Optional[str] = None
    fallback_used: bool = False


class ProviderHealthRecord(BaseModel):
    provider_id: str
    status: HealthStatusLiteral = "unconfigured"
    last_success_at: Optional[str] = None
    last_failure_at: Optional[str] = None
    failure_reason: str = ""
    error_category: Optional[str] = None
    http_status: Optional[int] = None
    latency_ms: Optional[float] = None
    consecutive_failures: int = 0
    total_requests: int = 0
    total_successes: int = 0
    total_failures: int = 0
    rate_limit_events: int = 0
    cooldown_until: Optional[str] = None
    circuit_open: bool = False
    quota_status: str = "Quota information unavailable."
    quota_reset_at: Optional[str] = None
    rate_limit_details: Dict[str, Any] = Field(default_factory=dict)
    recent_outcomes: List[RequestOutcome] = Field(default_factory=list)


class ProviderHealthService:
    """Tracks per-provider health, latency, HTTP rate-limit headers, cooldowns, and circuit breakers."""

    STORAGE_KEY = "ai.provider_health"
    CIRCUIT_FAILURE_THRESHOLD = 2
    BASE_COOLDOWN_SECONDS = 30.0
    MAX_COOLDOWN_SECONDS = 1800.0

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def _load_all_raw(self) -> dict[str, dict[str, Any]]:
        raw = self.db.get_setting(self.STORAGE_KEY, {})
        return raw if isinstance(raw, dict) else {}

    def _save_record(self, rec: ProviderHealthRecord) -> ProviderHealthRecord:
        all_raw = self._load_all_raw()
        all_raw[rec.provider_id] = rec.model_dump()
        self.db.set_setting(self.STORAGE_KEY, all_raw)
        return rec

    @staticmethod
    def _utcnow() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
        if not ts:
            return None
        try:
            dt = datetime.fromisoformat(ts)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            return None

    @staticmethod
    def _format_quota_status(details: dict[str, Any], reset_at: Optional[str]) -> str:
        parts: list[str] = []
        if "remaining_requests" in details:
            lim = details.get("limit_requests")
            parts.append(f"Requests remaining: {details['remaining_requests']}" + (f"/{lim}" if lim is not None else ""))
        elif "remaining" in details:
            lim = details.get("limit")
            parts.append(f"Quota remaining: {details['remaining']}" + (f"/{lim}" if lim is not None else ""))
        if "remaining_tokens" in details:
            lim = details.get("limit_tokens")
            parts.append(f"Tokens remaining: {details['remaining_tokens']}" + (f"/{lim}" if lim is not None else ""))
        if reset_at:
            parts.append(f"Resets at {reset_at}")
        return "; ".join(parts) if parts else "Quota information unavailable."

    def get_health(self, provider_id: str, *, is_configured: bool = True) -> ProviderHealthRecord:
        all_raw = self._load_all_raw()
        raw = all_raw.get(provider_id)
        if isinstance(raw, dict):
            try:
                rec = ProviderHealthRecord.model_validate(raw)
            except Exception:
                rec = ProviderHealthRecord(provider_id=provider_id)
        else:
            rec = ProviderHealthRecord(provider_id=provider_id)

        if not is_configured:
            rec.status = "unconfigured"
            rec.circuit_open = False
            rec.cooldown_until = None
            return rec

        now = self._utcnow()
        cooldown_dt = self._parse_iso(rec.cooldown_until)
        if cooldown_dt is not None and now >= cooldown_dt:
            # Cooldown expired: allow half-open retry cleanly
            rec.cooldown_until = None
            rec.circuit_open = False
            if rec.status in ("cooldown", "circuit_open", "rate_limited"):
                rec.status = "degraded" if rec.consecutive_failures > 0 else "healthy"
            self._save_record(rec)
        elif rec.status == "unconfigured" and is_configured:
            rec.status = "healthy" if rec.total_failures == 0 else "degraded"
        return rec

    def is_in_cooldown(self, provider_id: str, *, is_configured: bool = True) -> tuple[bool, Optional[str]]:
        rec = self.get_health(provider_id, is_configured=is_configured)
        if rec.status == "auth_error":
            return True, f"{provider_id} requires valid API credentials"
        if rec.error_category == "network_blocked" and rec.cooldown_until:
            dt = self._parse_iso(rec.cooldown_until)
            if dt is not None and self._utcnow() < dt:
                return True, f"{provider_id} network/region access blocked until {rec.cooldown_until}"
        dt = self._parse_iso(rec.cooldown_until)
        if dt is not None and self._utcnow() < dt:
            return True, f"{provider_id} in cooldown until {rec.cooldown_until} ({rec.error_category or rec.status})"
        if rec.circuit_open:
            return True, f"{provider_id} circuit breaker open"
        return False, None

    def record_success(
        self,
        provider_id: str,
        *,
        model: str = "",
        latency_ms: Optional[float] = None,
        rate_limit_details: Optional[dict[str, Any]] = None,
        fallback_used: bool = False,
    ) -> ProviderHealthRecord:
        rec = self.get_health(provider_id, is_configured=True)
        now_iso = utc_now_iso()
        rec.status = "healthy"
        rec.last_success_at = now_iso
        rec.failure_reason = ""
        rec.error_category = None
        rec.http_status = 200
        if latency_ms is not None:
            rec.latency_ms = round(float(latency_ms), 1)
        rec.consecutive_failures = 0
        rec.total_requests += 1
        rec.total_successes += 1
        rec.cooldown_until = None
        rec.circuit_open = False
        if rate_limit_details:
            rec.rate_limit_details = dict(rate_limit_details)
            rec.quota_status = self._format_quota_status(rec.rate_limit_details, None)
        else:
            rec.quota_status = "Quota information unavailable."
        rec.quota_reset_at = None
        rec.recent_outcomes = (
            rec.recent_outcomes
            + [
                RequestOutcome(
                    timestamp=now_iso,
                    model=model,
                    success=True,
                    http_status=200,
                    latency_ms=rec.latency_ms,
                    fallback_used=fallback_used,
                )
            ]
        )[-10:]
        return self._save_record(rec)

    def record_failure(
        self,
        provider_id: str,
        *,
        message: str,
        model: str = "",
        http_status: Optional[int] = None,
        latency_ms: Optional[float] = None,
        error_category: Optional[str] = None,
        rate_limit_reset_seconds: Optional[float] = None,
        rate_limit_details: Optional[dict[str, Any]] = None,
        fallback_used: bool = False,
        consecutive_failure_threshold: Optional[int] = None,
        cooldown_seconds: Optional[float] = None,
    ) -> ProviderHealthRecord:
        rec = self.get_health(provider_id, is_configured=True)
        now = self._utcnow()
        now_iso = now.isoformat()
        clean_msg = redact_text(message)[:400]
        cat = error_category or classify_error_category(http_status, clean_msg)

        rec.last_failure_at = now_iso
        rec.failure_reason = clean_msg
        rec.error_category = cat
        rec.http_status = http_status
        if latency_ms is not None:
            rec.latency_ms = round(float(latency_ms), 1)
        rec.consecutive_failures += 1
        rec.total_requests += 1
        rec.total_failures += 1

        # Extract genuine rate-limit reset duration if present in message or headers
        reset_secs = rate_limit_reset_seconds
        if reset_secs is None:
            details = rate_limit_details or {}
            for k in ("retry_after_seconds", "reset_requests_seconds", "reset_seconds", "reset_tokens_seconds"):
                if isinstance(details.get(k), (int, float)):
                    reset_secs = float(details[k])
                    break
        if reset_secs is None:
            reset_secs = parse_duration_seconds(clean_msg)

        if rate_limit_details:
            rec.rate_limit_details = dict(rate_limit_details)
        elif cat == "rate_limit":
            rec.rate_limit_details = {}

        if cat == "rate_limit":
            rec.rate_limit_events += 1
            cd_secs = min(self.MAX_COOLDOWN_SECONDS, max(self.BASE_COOLDOWN_SECONDS, reset_secs or 60.0))
            cd_until = (now + timedelta(seconds=cd_secs)).isoformat()
            rec.cooldown_until = cd_until
            rec.quota_reset_at = (
                (now + timedelta(seconds=reset_secs)).isoformat() if reset_secs is not None else cd_until
            )
            rec.status = "rate_limited"
            rec.circuit_open = True
            rec.quota_status = self._format_quota_status(rec.rate_limit_details, rec.quota_reset_at)
        elif cat == "auth_error":
            rec.status = "auth_error"
            rec.circuit_open = True
            rec.cooldown_until = (now + timedelta(seconds=300)).isoformat()
            rec.quota_status = "Quota information unavailable."
        elif cat == "network_blocked":
            rec.status = "unreachable"
            rec.circuit_open = True
            rec.cooldown_until = (now + timedelta(seconds=300)).isoformat()
            rec.quota_status = "Quota information unavailable."
        elif cat in ("capacity_unavailable", "timeout", "network", "upstream_error"):
            threshold = max(
                1,
                int(consecutive_failure_threshold)
                if consecutive_failure_threshold is not None
                else self.CIRCUIT_FAILURE_THRESHOLD,
            )
            if rec.consecutive_failures >= threshold:
                if cooldown_seconds is not None:
                    cd_secs = min(self.MAX_COOLDOWN_SECONDS, max(1.0, float(cooldown_seconds)))
                else:
                    cd_secs = min(
                        300.0,
                        max(
                            self.BASE_COOLDOWN_SECONDS * (2 ** min(3, rec.consecutive_failures - threshold)),
                            reset_secs or 0.0,
                        ),
                    )
                rec.cooldown_until = (now + timedelta(seconds=cd_secs)).isoformat()
                rec.circuit_open = True
                rec.status = "cooldown"
            else:
                rec.status = "degraded"
            if reset_secs is not None:
                rec.quota_reset_at = (now + timedelta(seconds=reset_secs)).isoformat()
            rec.quota_status = self._format_quota_status(rec.rate_limit_details, rec.quota_reset_at)
        else:
            rec.status = "degraded"

        rec.recent_outcomes = (
            rec.recent_outcomes
            + [
                RequestOutcome(
                    timestamp=now_iso,
                    model=model,
                    success=False,
                    http_status=http_status,
                    latency_ms=rec.latency_ms,
                    error_category=cat,
                    fallback_used=fallback_used,
                )
            ]
        )[-10:]
        return self._save_record(rec)

    def reset_health(self, provider_id: str, *, is_configured: bool = True) -> ProviderHealthRecord:
        fresh = ProviderHealthRecord(
            provider_id=provider_id,
            status="healthy" if is_configured else "unconfigured",
            quota_status="Quota information unavailable.",
        )
        return self._save_record(fresh)

    @staticmethod
    def build_error(
        provider_id: str,
        message: str,
        *,
        status_code: Optional[int] = None,
        retryable: Optional[bool] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> ProviderRequestError:
        rl_details = parse_rate_limit_headers(headers) if headers else {}
        retry_after = rl_details.get("retry_after_seconds")
        reset_sec = (
            retry_after
            or rl_details.get("reset_requests_seconds")
            or rl_details.get("reset_seconds")
            or parse_duration_seconds(message)
        )
        cat = classify_error_category(status_code, message)
        if retryable is None:
            retryable = (status_code in (408, 429, 500, 502, 503, 504, 529)) and cat not in (
                "auth_error",
                "network_blocked",
            )
            # Don't waste multiple retries on multi-hour daily quota exhaustion
            if cat == "rate_limit" and reset_sec is not None and reset_sec > 120:
                retryable = False
        elif cat == "rate_limit" and reset_sec is not None and reset_sec > 120:
            retryable = False
        return ProviderRequestError(
            provider_id,
            message,
            status_code=status_code,
            retryable=bool(retryable),
            retry_after_seconds=retry_after,
            error_category=cat,
            rate_limit_reset_seconds=reset_sec,
            rate_limit_details=rl_details,
        )
