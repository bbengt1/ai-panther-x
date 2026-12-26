from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .models import MemoryRecord


def _utc_text() -> str:
    return datetime.now(UTC).isoformat()


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    utterance: str
    response: str
    tool_name: str | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class NoteRecord:
    id: int
    content: str
    tag: str | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class TimerReminderRecord:
    id: int
    kind: str  # "timer" | "reminder"
    label: str
    due_at: datetime
    status: str  # "active" | "fired" | "cancelled"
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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    tag TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS timers_reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    due_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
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

    def clear_conversation(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM conversation")
            conn.commit()

    # --- Notes (Phase 6A) ---

    def save_note(self, content: str, *, tag: str | None = None) -> NoteRecord:
        created_text = _utc_text()
        clean_tag = tag.strip() if isinstance(tag, str) and tag.strip() else None
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO notes(content, tag, created_at) VALUES (?, ?, ?)",
                (content.strip(), clean_tag, created_text),
            )
            conn.commit()
            note_id = int(cursor.lastrowid or 0)
        return NoteRecord(
            id=note_id,
            content=content.strip(),
            tag=clean_tag,
            created_at=datetime.fromisoformat(created_text),
        )

    def list_notes(self, *, limit: int = 10) -> list[NoteRecord]:
        if limit <= 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, content, tag, created_at
                FROM notes
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            NoteRecord(
                id=int(row[0]),
                content=row[1],
                tag=row[2],
                created_at=datetime.fromisoformat(row[3]),
            )
            for row in rows
        ]

    def search_notes(self, query: str, *, limit: int = 10) -> list[NoteRecord]:
        cleaned = query.strip()
        if not cleaned or limit <= 0:
            return self.list_notes(limit=limit)
        pattern = f"%{cleaned.lower()}%"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, content, tag, created_at
                FROM notes
                WHERE LOWER(content) LIKE ? OR LOWER(COALESCE(tag, '')) LIKE ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (pattern, pattern, limit),
            ).fetchall()
        return [
            NoteRecord(
                id=int(row[0]),
                content=row[1],
                tag=row[2],
                created_at=datetime.fromisoformat(row[3]),
            )
            for row in rows
        ]

    def delete_note(self, note_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            conn.commit()
            return cursor.rowcount > 0

    # --- Timers & Reminders (Phase 6A) ---

    def create_timer_or_reminder(
        self,
        *,
        kind: str,
        label: str,
        due_at: datetime,
    ) -> TimerReminderRecord:
        if kind not in {"timer", "reminder"}:
            raise ValueError(f"Unsupported timer/reminder kind: {kind!r}")
        due_utc = _to_utc(due_at)
        created_text = _utc_text()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO timers_reminders(kind, label, due_at, status, created_at)
                VALUES (?, ?, ?, 'active', ?)
                """,
                (kind, label.strip(), due_utc.isoformat(), created_text),
            )
            conn.commit()
            record_id = int(cursor.lastrowid or 0)
        return TimerReminderRecord(
            id=record_id,
            kind=kind,
            label=label.strip(),
            due_at=due_utc,
            status="active",
            created_at=datetime.fromisoformat(created_text),
        )

    def list_timers_reminders(
        self,
        *,
        kind: str | None = None,
        include_inactive: bool = False,
    ) -> list[TimerReminderRecord]:
        clauses: list[str] = []
        params: list[str] = []
        if not include_inactive:
            clauses.append("status = 'active'")
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, kind, label, due_at, status, created_at
                FROM timers_reminders
                {where}
                ORDER BY due_at ASC, id ASC
                """,
                params,
            ).fetchall()
        return [
            TimerReminderRecord(
                id=int(row[0]),
                kind=row[1],
                label=row[2],
                due_at=datetime.fromisoformat(row[3]),
                status=row[4],
                created_at=datetime.fromisoformat(row[5]),
            )
            for row in rows
        ]

    def cancel_timer_or_reminder(
        self,
        *,
        record_id: int | None = None,
        label: str | None = None,
        kind: str | None = None,
    ) -> int:
        clauses = ["status = 'active'"]
        params: list[int | str] = []
        if record_id is not None:
            clauses.append("id = ?")
            params.append(record_id)
        if label is not None and label.strip():
            clauses.append("LOWER(label) LIKE ?")
            params.append(f"%{label.strip().lower()}%")
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        where = " AND ".join(clauses)
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE timers_reminders SET status = 'cancelled' WHERE {where}",
                params,
            )
            conn.commit()
            return int(cursor.rowcount)

    def due_timers_reminders(
        self,
        *,
        now: datetime | None = None,
        mark_fired: bool = True,
    ) -> list[TimerReminderRecord]:
        now_utc = _to_utc(now or datetime.now(UTC))
        active = self.list_timers_reminders(include_inactive=False)
        due = [rec for rec in active if _to_utc(rec.due_at) <= now_utc]
        if due and mark_fired:
            with self._connect() as conn:
                conn.executemany(
                    "UPDATE timers_reminders SET status = 'fired' WHERE id = ?",
                    [(rec.id,) for rec in due],
                )
                conn.commit()
            due = [
                TimerReminderRecord(
                    id=rec.id,
                    kind=rec.kind,
                    label=rec.label,
                    due_at=rec.due_at,
                    status="fired",
                    created_at=rec.created_at,
                )
                for rec in due
            ]
        return due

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
