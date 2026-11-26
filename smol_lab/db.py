"""SQLite run log: every request the server handles, with everything needed to inspect it."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            TEXT PRIMARY KEY,
    created_at    REAL NOT NULL,
    endpoint      TEXT NOT NULL,      -- chat.completions | completions
    model         TEXT NOT NULL,
    stream        INTEGER NOT NULL,
    finish_reason TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    preview       TEXT,               -- short text for lists
    data          TEXT NOT NULL       -- full JSON record
);
CREATE INDEX IF NOT EXISTS runs_created ON runs(created_at DESC);
"""


def default_path() -> str:
    return os.environ.get("SMOL_LAB_DB", os.path.expanduser("~/.smol-lab/runs.sqlite3"))


class RunStore:
    def __init__(self, path: str | None = None):
        self.path = path or default_path()
        if self.path != ":memory:":
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:16]

    def save(self, rec: dict):
        rec.setdefault("created_at", time.time())
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                (rec["id"], rec["created_at"], rec["endpoint"], rec["model"], int(rec["stream"]),
                 rec.get("finish_reason"), rec.get("usage", {}).get("prompt_tokens"),
                 rec.get("usage", {}).get("completion_tokens"), rec.get("preview", "")[:200],
                 json.dumps(rec)))
            self.conn.commit()

    def list(self, limit=50, offset=0) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, created_at, endpoint, model, stream, finish_reason, prompt_tokens, "
                "completion_tokens, preview FROM runs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset)).fetchall()
        return [dict(r) for r in rows]

    def get(self, run_id: str) -> dict | None:
        with self.lock:
            row = self.conn.execute("SELECT data FROM runs WHERE id = ?", (run_id,)).fetchone()
        return json.loads(row["data"]) if row else None

    def clear(self) -> int:
        with self.lock:
            n = self.conn.execute("DELETE FROM runs").rowcount
            self.conn.commit()
        return n
