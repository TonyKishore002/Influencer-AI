from __future__ import annotations


class StaincyError(Exception):
    """Base domain exception for STAINCY."""

    def __init__(self, message: str, code: str = "staincy_error") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class ProviderNotConfiguredError(StaincyError):
    """Raised when an AI or voice provider lacks required credentials or setup."""

    def __init__(self, provider_id: str, reason: str = "API key not configured") -> None:
        super().__init__(
            f"Provider '{provider_id}' is not configured: {reason}",
            code="provider_not_configured",
        )
        self.provider_id = provider_id
        self.reason = reason


class ProviderRequestError(StaincyError):
    """Raised when an external AI provider call fails."""

    def __init__(
        self,
        provider_id: str,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after_seconds: float | None = None,
        error_category: str | None = None,
        rate_limit_reset_seconds: float | None = None,
        rate_limit_details: dict | None = None,
    ) -> None:
        super().__init__(message, code="provider_request_error")
        self.provider_id = provider_id
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds
        self.error_category = error_category
        self.rate_limit_reset_seconds = rate_limit_reset_seconds
        self.rate_limit_details = dict(rate_limit_details or {})


class PermissionDeniedError(StaincyError):
    """Raised when an action or tool execution violates permission policy."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="permission_denied")


class SandboxViolationError(PermissionDeniedError):
    """Raised when a file or path operation escapes permitted directories."""

    def __init__(self, path: str) -> None:
        super().__init__(f"Access denied outside permitted workspace boundary: {path}")
        self.code = "sandbox_violation"


class TaskCancelledError(StaincyError):
    """Raised when a running task is explicitly cancelled."""

    def __init__(self, task_id: str) -> None:
        super().__init__(f"Task '{task_id}' was cancelled.", code="task_cancelled")
        self.task_id = task_id
