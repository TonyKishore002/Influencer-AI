from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import AppSettings
from app.main import create_app


@pytest.fixture
def temp_settings(tmp_path: Path) -> AppSettings:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "sample.txt").write_text("STAINCY test workspace file.", encoding="utf-8")

    data_dir = tmp_path / "data"
    identity_yaml = Path(__file__).resolve().parents[1] / "config" / "identity.yaml"
    return AppSettings(
        environment="test",
        workspace_root=workspace,
        brain_root=tmp_path / "staincy_brain",
        data_dir=data_dir,
        db_path=data_dir / "staincy_test.db",
        log_dir=data_dir / "logs",
        secret_key_path=data_dir / ".vault.key",
        identity_path=identity_yaml,
        permitted_roots=[workspace],
    )


@pytest.fixture
def client(temp_settings: AppSettings) -> TestClient:
    app = create_app(temp_settings, prefer_dpapi=False)
    with TestClient(app) as tc:
        yield tc
