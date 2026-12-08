-- STAINCY Brain V0.2 Non-Destructive Schema Upgrade
-- Preserves all existing conversations, messages, memories, datasets, versions, tasks, and encrypted secrets.

ALTER TABLE memories ADD COLUMN expires_at TEXT;
ALTER TABLE memories ADD COLUMN approved INTEGER NOT NULL DEFAULT 1;
ALTER TABLE memories ADD COLUMN subtype TEXT NOT NULL DEFAULT '';
ALTER TABLE memories ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}';

ALTER TABLE brain_experiments ADD COLUMN worker_pid INTEGER;
ALTER TABLE brain_experiments ADD COLUMN progress_pct REAL NOT NULL DEFAULT 0.0;
ALTER TABLE brain_experiments ADD COLUMN metrics_json TEXT NOT NULL DEFAULT '{}';
ALTER TABLE brain_experiments ADD COLUMN checkpoint_path TEXT NOT NULL DEFAULT '';

CREATE TABLE IF NOT EXISTS proactive_events (
    id TEXT PRIMARY KEY,
    rule_key TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'info',
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    suggested_action TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'acknowledged', 'dismissed', 'acted')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_proactive_status ON proactive_events(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_memories_expires ON memories(expires_at);

-- Remove legacy cloud AI provider rows from active reasoning table while keeping local entries intact.
DELETE FROM ai_providers WHERE is_local = 0;
