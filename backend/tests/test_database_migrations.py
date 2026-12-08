from __future__ import annotations

from pathlib import Path

from app.database import DatabaseManager


def test_sqlite_migrations_idempotent_and_fts5(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    db = DatabaseManager(db_path)

    applied_first = db.initialize()
    assert "001_initial.sql" in applied_first
    assert "002_task_responding_status.sql" in applied_first
    assert "003_staincy_brain.sql" in applied_first
    assert "004_staincy_brain_v02.sql" in applied_first

    applied_second = db.initialize()
    assert applied_second == []

    tables = {
        row["name"]
        for row in db.fetchall("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")
    }
    expected = {
        "conversations",
        "messages",
        "memories",
        "memories_fts",
        "tasks",
        "task_events",
        "ai_providers",
        "identity_configs",
        "tool_registry",
        "settings",
        "secrets",
        "activity_logs",
        "schema_migrations",
        "brain_datasets",
        "brain_model_versions",
        "brain_experiments",
        "brain_evaluations",
        "brain_inference_logs",
        "proactive_events",
    }
    assert expected.issubset(tables)
    db.close()
