from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .models import MemoryRecord


def _utc_text() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    value TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def remember(self, kind: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO memory(kind, value, created_at) VALUES (?, ?, ?)",
                (kind, value, _utc_text()),
            )
            conn.commit()

    def log_event(self, category: str, payload: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO events(category, payload, created_at) VALUES (?, ?, ?)",
                (category, payload, _utc_text()),
            )
            conn.commit()

    def latest_memory(self, kind: str) -> MemoryRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT kind, value, created_at
                FROM memory
                WHERE kind = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (kind,),
            ).fetchone()
        if row is None:
            return None
        return MemoryRecord(kind=row[0], value=row[1], created_at=datetime.fromisoformat(row[2]))

    def recent_events(self, limit: int = 20) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT category, payload, created_at
                FROM events
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {"category": row[0], "payload": row[1], "created_at": row[2]}
            for row in rows
        ]

    def latest_event(self, category: str) -> dict[str, str] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT category, payload, created_at
                FROM events
                WHERE category = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (category,),
            ).fetchone()
        if row is None:
            return None
        return {"category": row[0], "payload": row[1], "created_at": row[2]}
