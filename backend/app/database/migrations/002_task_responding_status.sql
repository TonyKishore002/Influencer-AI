-- Add RESPONDING lifecycle status to tasks table safely while preserving existing tasks and task_events.

PRAGMA foreign_keys=OFF;

CREATE TABLE tasks_new (
    id TEXT PRIMARY KEY,
    conversation_id TEXT,
    title TEXT NOT NULL,
    user_request TEXT NOT NULL,
    task_type TEXT NOT NULL DEFAULT 'chat',
    status TEXT NOT NULL CHECK(status IN (
        'RECEIVED', 'ANALYZING', 'PLANNING', 'EXECUTING', 'RESPONDING', 'WAITING', 'COMPLETED', 'FAILED', 'CANCELLED'
    )),
    plan_json TEXT NOT NULL DEFAULT '[]',
    current_step INTEGER NOT NULL DEFAULT 0,
    checkpoint_json TEXT NOT NULL DEFAULT '{}',
    pending_approval_json TEXT,
    result_text TEXT,
    error_message TEXT,
    recoverable INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

INSERT INTO tasks_new (
    id, conversation_id, title, user_request, task_type, status,
    plan_json, current_step, checkpoint_json, pending_approval_json,
    result_text, error_message, recoverable, created_at, updated_at, completed_at
)
SELECT
    id, conversation_id, title, user_request, task_type, status,
    plan_json, current_step, checkpoint_json, pending_approval_json,
    result_text, error_message, recoverable, created_at, updated_at, completed_at
FROM tasks;

DROP TABLE tasks;
ALTER TABLE tasks_new RENAME TO tasks;

CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_tasks_conversation ON tasks(conversation_id, created_at DESC);

PRAGMA foreign_keys=ON;
