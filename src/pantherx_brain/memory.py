from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .models import MemoryRecord


def _utc_text() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    utterance: str
    response: str
    tool_name: str | None
    created_at: datetime


class MemoryStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database_path)

    def _init_db(self) -> None:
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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    utterance TEXT NOT NULL,
                    response TEXT NOT NULL,
                    tool_name TEXT,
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

    def set_task(self, task: str) -> None:
        self.remember("last_task", task)

    def last_task(self) -> str | None:
        record = self.latest_memory("last_task")
        return record.value if record is not None else None

    def record_turn(self, utterance: str, response: str, tool_name: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversation(utterance, response, tool_name, created_at) VALUES (?, ?, ?, ?)",
                (utterance, response, tool_name, _utc_text()),
            )
            conn.commit()

    def recent_turns(self, limit: int = 6) -> list[ConversationTurn]:
        if limit <= 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT utterance, response, tool_name, created_at
                FROM conversation
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        turns = [
            ConversationTurn(
                utterance=row[0],
                response=row[1],
                tool_name=row[2],
                created_at=datetime.fromisoformat(row[3]),
            )
            for row in reversed(rows)
        ]
        return turns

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
