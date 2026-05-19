"""
Crime Monitoring System (CMS)
Database Layer – SQLite with connection pooling and full schema.
Tables: suspects, alerts, detections, training_jobs
"""

import sqlite3
import os
import json
import threading
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "cms.db")
_lock = threading.Lock()


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    """Create all tables if they don't exist."""
    with get_connection() as conn:
        conn.executescript("""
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
        """)
    print("[DB] Database initialized at:", DB_PATH)


# ──────────────────────────── SUSPECTS ────────────────────────────────────────

def add_suspect(unique_id: str, name: str, role: str = "Suspect", face_samples: int = 0) -> int:
    with _lock, get_connection() as conn:
        cur = conn.execute(
            "INSERT OR REPLACE INTO suspects (unique_id, name, role, face_samples, updated_at) "
            "VALUES (?, ?, ?, ?, datetime('now'))",
            (unique_id, name, role, face_samples)
        )
        return cur.lastrowid


def get_suspect_by_id(unique_id: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM suspects WHERE unique_id=?", (unique_id,)).fetchone()
        return dict(row) if row else None


def get_all_suspects() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM suspects ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]


def update_suspect_samples(unique_id: str, count: int):
    with _lock, get_connection() as conn:
        conn.execute(
            "UPDATE suspects SET face_samples=?, updated_at=datetime('now') WHERE unique_id=?",
            (count, unique_id)
        )


def delete_suspect(unique_id: str):
    with _lock, get_connection() as conn:
        conn.execute("DELETE FROM suspects WHERE unique_id=?", (unique_id,))


# ──────────────────────────── ALERTS ──────────────────────────────────────────

def log_alert(
    level: str, description: str, suspect_id: str = "",
    wd: bool = False, fd: bool = False, fl: str = "",
    abd: bool = False, ipeto: bool = False,
    image_path: str = "", confidence: float = 0.0
) -> int:
    with _lock, get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO alerts (level,description,suspect_id,wd,fd,fl,abd,ipeto,image_path,confidence) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (level, description, suspect_id, int(wd), int(fd), fl,
             int(abd), int(ipeto), image_path, confidence)
        )
        return cur.lastrowid


def log_detection(alert_id: int, det_type: str, label: str, confidence: float, bbox: list):
    with _lock, get_connection() as conn:
        conn.execute(
            "INSERT INTO detections (alert_id,det_type,label,confidence,bbox) VALUES (?,?,?,?,?)",
            (alert_id, det_type, label, confidence, json.dumps(bbox))
        )


def get_recent_alerts(limit: int = 50) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def get_alert_stats() -> dict:
    with get_connection() as conn:
        total = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        by_level = dict(conn.execute(
            "SELECT level, COUNT(*) FROM alerts GROUP BY level"
        ).fetchall())
        today = conn.execute(
            "SELECT COUNT(*) FROM alerts WHERE date(timestamp)=date('now')"
        ).fetchone()[0]
        return {"total": total, "by_level": by_level, "today": today}


# ──────────────────────────── TRAINING JOBS ───────────────────────────────────

def create_training_job(model_name: str) -> int:
    with _lock, get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO training_jobs (model_name, status) VALUES (?, 'queued')",
            (model_name,)
        )
        return cur.lastrowid


def update_training_job(job_id: int, status: str, log_output: str = ""):
    ts_field = "started_at" if status == "running" else "finished_at"
    with _lock, get_connection() as conn:
        conn.execute(
            f"UPDATE training_jobs SET status=?, log_output=?, {ts_field}=datetime('now') WHERE id=?",
            (status, log_output, job_id)
        )


def get_training_jobs(limit: int = 20) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM training_jobs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]
