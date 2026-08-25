PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS library_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS factors (
    factor_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    current_version INTEGER,
    current_status TEXT NOT NULL
        CHECK (current_status IN (
            'candidate', 'validated', 'materializing', 'active',
            'rejected', 'deprecated'
        )),
    source_candidate_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS factor_versions (
    record_id TEXT PRIMARY KEY,
    factor_id TEXT,
    version INTEGER,
    source_candidate_id TEXT NOT NULL UNIQUE,
    parent_factor_id TEXT,
    name TEXT NOT NULL,
    meaning TEXT NOT NULL DEFAULT '',
    formula TEXT NOT NULL,
    source_type TEXT NOT NULL
        CHECK (source_type IN ('manual', 'gp', 'rl', 'ai')),
    expression_hash TEXT NOT NULL,
    raw_data TEXT
        CHECK (raw_data IS NULL OR raw_data IN ('1d', '5m', 'tick')),
    field_batch TEXT,
    label_definition_json TEXT NOT NULL,
    availability TEXT NOT NULL
        CHECK (availability IN ('daily', 'morning')),
    data_lag TEXT NOT NULL,
    data_cutoff_time TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    validated_at TEXT,
    promoted_at TEXT,
    created_at TEXT NOT NULL,
    code_commit TEXT NOT NULL DEFAULT '',
    value_store_path TEXT,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    validation_ic REAL,
    validation_icir REAL,
    validation_missing_rate REAL,
    extra_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL
        CHECK (status IN (
            'candidate', 'validated', 'materializing', 'active',
            'rejected', 'deprecated'
        )),
    CHECK (raw_data IS NOT NULL OR field_batch IS NOT NULL),
    UNIQUE (factor_id, version)
);

CREATE TABLE IF NOT EXISTS factor_set_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS factor_set_members (
    snapshot_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    factor_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    column_name TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, ordinal),
    UNIQUE (snapshot_id, factor_id, version),
    FOREIGN KEY (snapshot_id) REFERENCES factor_set_snapshots(snapshot_id)
);

CREATE TABLE IF NOT EXISTS factor_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_factor_versions_status
    ON factor_versions(status);

CREATE INDEX IF NOT EXISTS idx_factor_versions_source
    ON factor_versions(source_type);

CREATE INDEX IF NOT EXISTS idx_factor_versions_availability
    ON factor_versions(availability);

CREATE INDEX IF NOT EXISTS idx_factor_versions_hash
    ON factor_versions(expression_hash);

CREATE INDEX IF NOT EXISTS idx_factor_events_record
    ON factor_events(record_id, created_at);

INSERT OR IGNORE INTO library_meta(key, value)
VALUES ('schema_version', '5');
