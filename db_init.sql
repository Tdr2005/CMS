CREATE TABLE IF NOT EXISTS suspects (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    unique_id   TEXT UNIQUE NOT NULL,
    name        TEXT NOT NULL,
    role        TEXT NOT NULL DEFAULT 'Suspect',   -- Suspect | Law Enforcer
    face_samples INTEGER DEFAULT 0,
    created_at  TEXT DEFAULT (datetime('now')),
    updated_at  TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT DEFAULT (datetime('now')),
    level       TEXT NOT NULL,       -- Danger | Caution | Warning | Observe
    description TEXT,
    suspect_id  TEXT,
    wd          INTEGER DEFAULT 0,   -- weapon detected flag
    fd          INTEGER DEFAULT 0,   -- face detected flag
    fl          TEXT DEFAULT '',     -- face label: Suspect | Law Enforcer | Unknown
    abd         INTEGER DEFAULT 0,   -- abnormal behaviour / violence flag
    ipeto       INTEGER DEFAULT 0,   -- individuals present except those observed
    image_path  TEXT,
    confidence  REAL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id    INTEGER REFERENCES alerts(id) ON DELETE CASCADE,
    timestamp   TEXT DEFAULT (datetime('now')),
    det_type    TEXT,    -- weapon | violence | face
    label       TEXT,
    confidence  REAL,
    bbox        TEXT     -- JSON [x1,y1,x2,y2]
);

CREATE TABLE IF NOT EXISTS training_jobs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name  TEXT NOT NULL,
    status      TEXT DEFAULT 'queued',  -- queued | running | done | failed
    started_at  TEXT,
    finished_at TEXT,
    log_output  TEXT,
    created_at  TEXT DEFAULT (datetime('now'))
);
