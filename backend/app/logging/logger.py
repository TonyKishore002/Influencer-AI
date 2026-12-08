from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Lock
from typing import Iterable, Set


_SECRET_VALUES: Set[str] = set()
_SECRET_LOCK = Lock()

_TOKEN_PATTERNS = [
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(AQ\.[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(gsk_[0-9A-Za-z\-_]{16,})"),
    re.compile(r"(sk-[A-Za-z0-9\-_]{16,})"),
    re.compile(r"(sk-ant-[A-Za-z0-9\-_]{16,})"),
    re.compile(r"(sk-or-v1-[A-Za-z0-9\-_]{16,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9\-_.=]{16,})", re.IGNORECASE),
]


def register_redacted_secret(value: str | None) -> None:
    """Register a raw secret string so logs always mask it."""
    if not value or len(value.strip()) < 6:
        return
    with _SECRET_LOCK:
        _SECRET_VALUES.add(value.strip())


def redact_text(text: str) -> str:
    if not text:
        return text
    masked = text
    with _SECRET_LOCK:
        secrets_snapshot: Iterable[str] = list(_SECRET_VALUES)
    for secret in secrets_snapshot:
        if secret in masked:
            masked = masked.replace(secret, "[REDACTED]")
    for pattern in _TOKEN_PATTERNS:
        masked = pattern.sub("[REDACTED]", masked)
    return masked


class RedactingFilter(logging.Filter):
    """Logging filter that redacts API keys and bearer tokens."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_text(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_text(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def configure_logging(log_dir: Path, level: str = "INFO") -> logging.Logger:
    """Configure application logging with rotating file + console output and redaction."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "staincy.log"

    root = logging.getLogger("staincy")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False

    # Avoid duplicate handlers on repeated startup in tests
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    redactor = RedactingFilter()

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.addFilter(redactor)
    root.addHandler(console)

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redactor)
    root.addHandler(file_handler)

    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"staincy.{name}")
