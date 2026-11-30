"""SQLite storage for task attempts and the conditions they ran under."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS run (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS models (
  model TEXT PRIMARY KEY, label TEXT NOT NULL, load_s REAL, info TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS results (
  model TEXT NOT NULL, task_id TEXT NOT NULL, repeat INTEGER NOT NULL,
  category TEXT NOT NULL, split TEXT NOT NULL, status TEXT NOT NULL,
  success INTEGER NOT NULL, grounded_success INTEGER NOT NULL, formatted INTEGER NOT NULL,
  calls INTEGER NOT NULL, valid_calls INTEGER NOT NULL, steps INTEGER NOT NULL,
  seconds REAL NOT NULL, prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL,
  energy_wh REAL, answer TEXT, error TEXT NOT NULL, trace TEXT NOT NULL,
  PRIMARY KEY (model, task_id, repeat));
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def set(self, key: str, value) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO run VALUES (?, ?)", (key, json.dumps(value)))

    def get(self, key: str, default=None):
        row = self.db.execute("SELECT value FROM run WHERE key = ?", (key,)).fetchone()
        return default if row is None else json.loads(row[0])

    def add_model(self, model: str, label: str, load_s: float | None, info: dict) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO models VALUES (?, ?, ?, ?)",
                            (model, label, load_s, json.dumps(info)))

    def models(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM models ORDER BY rowid")]

    def add_result(self, row: dict) -> None:
        columns = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self.db:
            self.db.execute(f"INSERT OR REPLACE INTO results ({columns}) VALUES ({marks})", list(row.values()))

    def done(self) -> set[tuple[str, str, int]]:
        """Attempts that need not be repeated. Transport errors are retried."""
        query = "SELECT model, task_id, repeat FROM results WHERE status != 'error'"
        return {tuple(r) for r in self.db.execute(query)}

    def results(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM results ORDER BY model, task_id, repeat")]

    def close(self) -> None:
        self.db.close()
