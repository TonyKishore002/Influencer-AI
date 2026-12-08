from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import json
import os
import sys
from pathlib import Path
from typing import Optional

from cryptography.fernet import Fernet, InvalidToken

from app.database import DatabaseManager, utc_now_iso
from app.logging import get_logger, register_redacted_secret

logger = get_logger("security.secrets")


def mask_secret(value: str | None) -> str:
    if not value:
        return ""
    stripped = value.strip()
    if len(stripped) <= 8:
        return "*" * len(stripped)
    return f"{stripped[:4]}...{stripped[-4:]}"


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi_encrypt(plaintext: bytes) -> bytes:
    if sys.platform != "win32":
        raise RuntimeError("DPAPI only available on Windows")
    buf = ctypes.create_string_buffer(plaintext, len(plaintext))
    in_blob = _DATA_BLOB(len(plaintext), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    out_blob = _DATA_BLOB()
    ok = ctypes.windll.crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "STAINCY-Secret",
        None,
        None,
        None,
        0,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError(f"CryptProtectData failed with error {ctypes.GetLastError()}")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(out_blob.pbData)


def _dpapi_decrypt(ciphertext: bytes) -> bytes:
    if sys.platform != "win32":
        raise RuntimeError("DPAPI only available on Windows")
    buf = ctypes.create_string_buffer(ciphertext, len(ciphertext))
    in_blob = _DATA_BLOB(len(ciphertext), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    out_blob = _DATA_BLOB()
    ok = ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        0,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError(f"CryptUnprotectData failed with error {ctypes.GetLastError()}")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(out_blob.pbData)


class SecretStore:
    """Encrypted credential vault backed by SQLite + Windows DPAPI or Fernet keyfile."""

    ENV_FALLBACKS: dict[str, tuple[str, ...]] = {}
    LEGACY_CLOUD_SECRET_KEYS: tuple[str, ...] = (
        "provider:gemini",
        "provider:groq",
        "provider:openrouter",
        "provider:mistral",
        "provider:cloudflare",
        "provider:openai",
        "provider:anthropic",
    )

    def __init__(
        self,
        db: DatabaseManager,
        key_file: Path,
        *,
        prefer_dpapi: bool = True,
        user_vault_path: Optional[Path] = None,
    ) -> None:
        self.db = db
        self.key_file = Path(key_file)
        self.prefer_dpapi = prefer_dpapi and sys.platform == "win32"
        if user_vault_path is not None:
            self.user_vault_path: Optional[Path] = Path(user_vault_path)
        elif self.prefer_dpapi:
            local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
            self.user_vault_path = Path(local_app) / "STAINCY" / "vault.dpapi.json"
        else:
            self.user_vault_path = None

    def _read_user_vault(self) -> dict[str, dict[str, str]]:
        if self.user_vault_path is None:
            return {}
        try:
            if not self.user_vault_path.exists():
                return {}
            data = json.loads(self.user_vault_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_user_vault_entry(self, key_name: str, encrypted: bytes, preview: str, updated_at: str) -> None:
        if self.user_vault_path is None or not self.prefer_dpapi:
            return
        try:
            data = self._read_user_vault()
            data[key_name] = {
                "encrypted_b64": base64.b64encode(encrypted).decode("ascii"),
                "masked_preview": preview,
                "updated_at": updated_at,
            }
            self.user_vault_path.parent.mkdir(parents=True, exist_ok=True)
            self.user_vault_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.debug("User-profile DPAPI vault mirror skipped (%s)", exc)

    def _delete_user_vault_entry(self, key_name: str) -> bool:
        if self.user_vault_path is None:
            return False
        try:
            if not self.user_vault_path.exists():
                return False
            data = self._read_user_vault()
            if key_name not in data:
                return False
            del data[key_name]
            self.user_vault_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return True
        except OSError:
            return False

    def _get_or_create_fernet(self) -> Fernet:
        if self.key_file.exists():
            raw_key = self.key_file.read_bytes().strip()
        else:
            self.key_file.parent.mkdir(parents=True, exist_ok=True)
            raw_key = Fernet.generate_key()
            self.key_file.write_bytes(raw_key)
        return Fernet(raw_key)

    def set_secret(self, key_name: str, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("Secret value cannot be empty")
        register_redacted_secret(clean)
        raw = clean.encode("utf-8")
        preview = mask_secret(clean)

        if self.prefer_dpapi:
            try:
                encrypted = _dpapi_encrypt(raw)
                mode = "dpapi"
            except Exception as exc:
                logger.warning("DPAPI encryption unavailable (%s); falling back to Fernet", exc)
                encrypted = self._get_or_create_fernet().encrypt(raw)
                mode = "fernet"
        else:
            encrypted = self._get_or_create_fernet().encrypt(raw)
            mode = "fernet"

        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO secrets (key_name, encrypted_value, protection_mode, masked_preview, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key_name) DO UPDATE SET
                    encrypted_value = excluded.encrypted_value,
                    protection_mode = excluded.protection_mode,
                    masked_preview = excluded.masked_preview,
                    updated_at = excluded.updated_at
                """,
                (key_name, encrypted, mode, preview, now),
            )
        if mode == "dpapi":
            self._write_user_vault_entry(key_name, encrypted, preview, now)
        return preview

    def get_secret(self, key_name: str, *, allow_env_fallback: bool = True) -> Optional[str]:
        row = self.db.fetchone(
            "SELECT encrypted_value, protection_mode FROM secrets WHERE key_name = ?",
            (key_name,),
        )
        if row is not None:
            blob = bytes(row["encrypted_value"])
            mode = row["protection_mode"]
            try:
                if mode == "dpapi":
                    val = _dpapi_decrypt(blob).decode("utf-8")
                elif mode == "fernet":
                    val = self._get_or_create_fernet().decrypt(blob).decode("utf-8")
                else:
                    logger.error("Unknown secret protection mode '%s' for %s", mode, key_name)
                    return None
                register_redacted_secret(val)
                return val
            except (OSError, InvalidToken) as exc:
                logger.error("Failed to decrypt secret '%s': %s", key_name, exc)
                return None

        if allow_env_fallback and self.prefer_dpapi:
            entry = self._read_user_vault().get(key_name)
            if isinstance(entry, dict) and entry.get("encrypted_b64"):
                try:
                    blob = base64.b64decode(entry["encrypted_b64"])
                    val = _dpapi_decrypt(blob).decode("utf-8")
                    register_redacted_secret(val)
                    return val
                except Exception as exc:
                    logger.warning("Failed to decrypt user vault secret '%s': %s", key_name, exc)

        if allow_env_fallback and key_name in self.ENV_FALLBACKS:
            for env_var in self.ENV_FALLBACKS[key_name]:
                env_val = os.environ.get(env_var, "").strip()
                if env_val:
                    register_redacted_secret(env_val)
                    return env_val
        return None

    def get_secret_metadata(self, key_name: str) -> dict[str, object]:
        row = self.db.fetchone(
            "SELECT protection_mode, masked_preview, updated_at FROM secrets WHERE key_name = ?",
            (key_name,),
        )
        if row is not None:
            return {
                "has_key": True,
                "source": f"vault:{row['protection_mode']}",
                "masked_preview": row["masked_preview"],
                "updated_at": row["updated_at"],
            }
        if self.prefer_dpapi:
            entry = self._read_user_vault().get(key_name)
            if isinstance(entry, dict) and entry.get("encrypted_b64"):
                return {
                    "has_key": True,
                    "source": "user_vault:dpapi",
                    "masked_preview": str(entry.get("masked_preview") or ""),
                    "updated_at": entry.get("updated_at"),
                }
        if key_name in self.ENV_FALLBACKS:
            for env_var in self.ENV_FALLBACKS[key_name]:
                env_val = os.environ.get(env_var, "").strip()
                if env_val:
                    register_redacted_secret(env_val)
                    return {
                        "has_key": True,
                        "source": f"env:{env_var}",
                        "masked_preview": mask_secret(env_val),
                        "updated_at": None,
                    }
        return {
            "has_key": False,
            "source": "none",
            "masked_preview": "",
            "updated_at": None,
        }

    def delete_secret(self, key_name: str) -> bool:
        with self.db.transaction() as conn:
            cur = conn.execute("DELETE FROM secrets WHERE key_name = ?", (key_name,))
            db_deleted = cur.rowcount > 0
        uv_deleted = self._delete_user_vault_entry(key_name)
        return db_deleted or uv_deleted

    def list_legacy_cloud_secret_metadata(self) -> list[dict[str, object]]:
        """List non-sensitive metadata for any preserved legacy cloud credentials."""
        found: list[dict[str, object]] = []
        for k in self.LEGACY_CLOUD_SECRET_KEYS:
            meta = self.get_secret_metadata(k)
            if meta.get("has_key"):
                found.append(
                    {
                        "key_name": k,
                        "source": meta.get("source", "vault"),
                        "masked_preview": meta.get("masked_preview", ""),
                        "updated_at": meta.get("updated_at"),
                    }
                )
        return found

    def purge_legacy_cloud_secrets(self) -> int:
        """Explicitly purge legacy cloud API keys when requested by the user."""
        removed = 0
        for k in self.LEGACY_CLOUD_SECRET_KEYS:
            if self.delete_secret(k):
                removed += 1
        return removed
