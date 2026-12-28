"""SQLite persistence for accounts and saved tutor progress."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from socratic_tutor.config import DATA_DIR, DB_PATH


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_login TEXT
            );
            CREATE TABLE IF NOT EXISTS progress (
                user_id INTEGER PRIMARY KEY,
                payload TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            );
            """
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_user(username: str, salt: str, password_hash: str, db_path: Path | None = None) -> int:
    init_db(db_path)
    with _connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO users (username, salt, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (username, salt, password_hash, _now()),
        )
        return int(cursor.lastrowid)


def get_user_by_username(username: str, db_path: Path | None = None) -> dict[str, Any] | None:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, salt, password_hash, created_at, last_login FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    return dict(row) if row else None


def touch_login(user_id: int, db_path: Path | None = None) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("UPDATE users SET last_login = ? WHERE id = ?", (_now(), user_id))


def save_progress(user_id: int, payload: dict[str, Any], db_path: Path | None = None) -> None:
    init_db(db_path)
    blob = json.dumps(payload)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO progress (user_id, payload, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET payload = excluded.payload, updated_at = excluded.updated_at
            """,
            (user_id, blob, _now()),
        )


def load_progress(user_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT payload FROM progress WHERE user_id = ?", (user_id,)).fetchone()
    if not row:
        return None
    return json.loads(row["payload"])
