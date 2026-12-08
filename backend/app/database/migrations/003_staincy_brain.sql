-- STAINCY Brain V0.1 SQLite schema (isolated tables; never alters user chat/memory tables)

CREATE TABLE IF NOT EXISTS brain_datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    stage TEXT NOT NULL CHECK(stage IN ('raw', 'curated', 'training', 'validation', 'evaluation')),
    version TEXT NOT NULL DEFAULT 'v1',
    format TEXT NOT NULL DEFAULT 'messages_jsonl',
    file_path TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    source_label TEXT NOT NULL DEFAULT 'manual',
    record_count INTEGER NOT NULL DEFAULT 0,
    valid_count INTEGER NOT NULL DEFAULT 0,
    invalid_count INTEGER NOT NULL DEFAULT 0,
    duplicate_count INTEGER NOT NULL DEFAULT 0,
    total_chars INTEGER NOT NULL DEFAULT 0,
    estimated_tokens INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS brain_model_versions (
    version_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    base_model TEXT NOT NULL,
    runtime TEXT NOT NULL DEFAULT 'ollama',
    quantization TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK(status IN (
        'Base', 'Experimental', 'Training', 'Trained', 'Evaluated', 'Approved', 'Archived'
    )),
    config_json TEXT NOT NULL DEFAULT '{}',
    dataset_versions_json TEXT NOT NULL DEFAULT '[]',
    training_config_json TEXT NOT NULL DEFAULT '{}',
    evaluation_summary_json TEXT NOT NULL DEFAULT '{}',
    artifact_location TEXT NOT NULL DEFAULT '',
    experiment_id TEXT,
    trained_at TEXT,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS brain_experiments (
    experiment_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    base_model TEXT NOT NULL,
    method TEXT NOT NULL DEFAULT 'qlora',
    status TEXT NOT NULL DEFAULT 'prepared',
    train_dataset_id TEXT,
    val_dataset_id TEXT,
    training_config_json TEXT NOT NULL DEFAULT '{}',
    environment_json TEXT NOT NULL DEFAULT '{}',
    artifact_dir TEXT NOT NULL DEFAULT '',
    logs_json TEXT NOT NULL DEFAULT '[]',
    result_summary_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS brain_evaluations (
    eval_id TEXT PRIMARY KEY,
    model_version_id TEXT,
    model_name TEXT NOT NULL,
    runtime TEXT NOT NULL DEFAULT 'ollama',
    dataset_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    total_cases INTEGER NOT NULL DEFAULT 0,
    passed_cases INTEGER NOT NULL DEFAULT 0,
    failed_cases INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    report_path TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS brain_inference_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    runtime TEXT NOT NULL,
    streaming INTEGER NOT NULL DEFAULT 1,
    tools_requested INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    success INTEGER NOT NULL DEFAULT 1,
    error_category TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_brain_evals_created ON brain_evaluations(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_brain_inf_created ON brain_inference_logs(created_at DESC);
