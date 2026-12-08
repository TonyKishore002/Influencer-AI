from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

from app.core.exceptions import PermissionDeniedError, SandboxViolationError
from app.database import DatabaseManager
from app.logging.logger import RedactingFilter, redact_text, register_redacted_secret
from app.security import PathSandbox, PermissionLevel, PermissionManager, SecretStore, mask_secret


def test_secret_store_encrypts_at_rest_and_never_stores_plaintext(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "sec.db")
    db.initialize()
    store = SecretStore(db, tmp_path / ".vault.key", prefer_dpapi=False)

    raw_secret = "sk-test-super-secret-value-1234567890"
    preview = store.set_secret("provider:openai", raw_secret)
    assert preview == mask_secret(raw_secret)
    assert raw_secret not in preview

    row = db.fetchone("SELECT encrypted_value, masked_preview FROM secrets WHERE key_name = ?", ("provider:openai",))
    assert row is not None
    assert raw_secret.encode("utf-8") not in bytes(row["encrypted_value"])
    assert row["masked_preview"] == preview

    decrypted = store.get_secret("provider:openai", allow_env_fallback=False)
    assert decrypted == raw_secret

    assert store.delete_secret("provider:openai") is True
    assert store.get_secret("provider:openai", allow_env_fallback=False) is None
    db.close()


def test_log_redaction_strips_registered_and_pattern_secrets() -> None:
    register_redacted_secret("my-custom-provider-key-xyz999")
    msg = "Calling API with key my-custom-provider-key-xyz999 and AIzaSyDummySecretKey123456789012345"
    sanitized = redact_text(msg)
    assert "my-custom-provider-key-xyz999" not in sanitized
    assert "AIzaSyDummySecretKey123456789012345" not in sanitized
    assert "[REDACTED]" in sanitized

    rec = logging.LogRecord("staincy", logging.INFO, "x.py", 1, "Token: sk-abcdefghijklmnop12345", None, None)
    assert RedactingFilter().filter(rec) is True
    assert "sk-abcdefghijklmnop12345" not in rec.msg


def test_path_sandbox_blocks_traversal_and_protected_files(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "readme.md").write_text("ok", encoding="utf-8")
    (ws / ".vault.key").write_text("secret", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")

    notes = tmp_path / "data" / "notes"
    sandbox = PathSandbox([ws], notes_root=notes)

    assert sandbox.resolve_read_path("readme.md") == (ws / "readme.md").resolve()

    with pytest.raises(SandboxViolationError):
        sandbox.resolve_read_path("../outside.txt")

    with pytest.raises(PermissionDeniedError):
        sandbox.resolve_read_path(".vault.key")

    note_path = sandbox.resolve_write_note_path("plan.md")
    assert note_path == (notes / "plan.md").resolve()

    with pytest.raises(SandboxViolationError):
        sandbox.resolve_write_note_path("../../evil.txt")


def test_permission_policy_invariants(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "perm.db")
    db.initialize()
    pm = PermissionManager(db)
    policy = pm.get_policy()
    assert policy.microphone_enabled is True
    assert policy.camera_enabled is False
    assert policy.screen_access_enabled is False
    assert policy.allow_shell_execution is False

    updated = pm.update_policy({"camera_enabled": True, "allow_shell_execution": True})
    assert updated.camera_enabled is True
    assert updated.allow_shell_execution is False
    assert pm.requires_approval(PermissionLevel.SYSTEM_SENSITIVE, False) is True
    db.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI user vault test")
def test_secret_store_user_vault_persists_encrypted_across_db_resets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    vault_file = tmp_path / "user_vault" / "vault.dpapi.json"
    raw_secret = "AQ.test-permanent-dpapi-secret-9876543210"

    db1 = DatabaseManager(tmp_path / "first.db")
    db1.initialize()
    store1 = SecretStore(db1, tmp_path / ".vault1.key", prefer_dpapi=True, user_vault_path=vault_file)
    preview = store1.set_secret("provider:gemini", raw_secret)
    assert preview == mask_secret(raw_secret)
    assert vault_file.exists()
    assert raw_secret not in vault_file.read_text(encoding="utf-8")
    assert store1.get_secret_metadata("provider:gemini")["source"] == "vault:dpapi"
    db1.close()

    # Simulate a fresh DB or alternate data directory using the same user DPAPI vault.
    db2 = DatabaseManager(tmp_path / "reset.db")
    db2.initialize()
    store2 = SecretStore(db2, tmp_path / ".vault2.key", prefer_dpapi=True, user_vault_path=vault_file)
    assert store2.get_secret("provider:gemini") == raw_secret
    meta = store2.get_secret_metadata("provider:gemini")
    assert meta["has_key"] is True
    assert meta["source"] == "user_vault:dpapi"
    assert meta["masked_preview"] == preview

    assert store2.delete_secret("provider:gemini") is True
    assert store2.get_secret("provider:gemini") is None
    assert store2.get_secret_metadata("provider:gemini")["source"] == "none"
    db2.close()
