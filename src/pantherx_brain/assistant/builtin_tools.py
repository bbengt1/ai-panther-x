from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from ..memory import MemoryStore
from .tools import RiskLevel, ToolRegistry, ToolResult


def _default_local_now() -> datetime:
    return datetime.now().astimezone()


def _format_duration(seconds: int) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours} {'hour' if hours == 1 else 'hours'}")
    if minutes:
        parts.append(f"{minutes} {'minute' if minutes == 1 else 'minutes'}")
    if secs or not parts:
        parts.append(f"{secs} {'second' if secs == 1 else 'seconds'}")
    return " and ".join(parts) if len(parts) == 2 else ", ".join(parts)


_NUMBER_WORDS = (
    r"(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|"
    r"forty|forty-five|fifty|sixty|ninety|half|quarter|\d+(?:\.\d+)?)"
)
_GENERIC_TIMER_LABEL_RE = re.compile(
    rf"^(?:(?:a|an|the|my)\s+)?(?:{_NUMBER_WORDS}(?:\s+|-)?)?"
    r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)?\s*(?:timer|countdown)?$",
    re.IGNORECASE,
)


def _clean_timer_label(raw: str) -> str:
    """Return a real custom timer label, or '' when the label is generic/duration-only.

    Small local models sometimes echo the request as the label (e.g. 'one minute timer'),
    which would otherwise be spoken as 'Timer for one minute timer set for 1 minute.'.
    """
    label = " ".join(raw.strip().strip("'\"").split())
    if not label:
        return ""
    if _GENERIC_TIMER_LABEL_RE.match(label):
        return ""
    return label



class CurrentTimeTool:
    name: str = "get_time"
    description: str = "Tell the current local time, date, or day of the week."
    risk_level: RiskLevel = "read"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "description": "What to report: 'time', 'date', 'day', 'tomorrow', or 'both'.",
            }
        },
        "required": [],
        "additionalProperties": False,
    }

    def __init__(self, *, now_fn: Callable[[], datetime] | None = None) -> None:
        self._now_fn = now_fn or _default_local_now

    def is_available(self) -> bool:
        return True

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        now = self._now_fn()
        kind = str(arguments.get("kind", "both")).strip().lower() or "both"
        hour_12 = now.strftime("%I").lstrip("0") or "12"
        time_str = f"{hour_12}:{now.strftime('%M %p')}"
        day_name = now.strftime("%A")
        date_str = f"{now.strftime('%B')} {now.day}, {now.year}"

        if kind == "time":
            spoken = f"It is {time_str}."
        elif kind == "day":
            spoken = f"Today is {day_name}, {date_str}."
        elif kind == "date":
            spoken = f"Today is {day_name}, {date_str}."
        elif kind == "tomorrow":
            tmrw = now + timedelta(days=1)
            tmrw_date = f"{tmrw.strftime('%B')} {tmrw.day}, {tmrw.year}"
            spoken = f"Tomorrow is {tmrw.strftime('%A')}, {tmrw_date}."
        else:
            spoken = f"It is {time_str} on {day_name}, {date_str}."

        return ToolResult(
            ok=True,
            spoken=spoken,
            data={
                "iso": now.isoformat(),
                "time": time_str,
                "day": day_name,
                "date": date_str,
            },
        )


class SetTimerTool:
    name: str = "set_timer"
    description: str = "Set a countdown timer for a number of seconds or minutes, persisted in SQLite."
    risk_level: RiskLevel = "write"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "duration_seconds": {
                "type": "integer",
                "description": "Timer duration in seconds.",
            },
            "minutes": {
                "type": "number",
                "description": "Optional timer duration in minutes (alternative to duration_seconds).",
            },
            "label": {
                "type": "string",
                "description": "Optional label for the timer (e.g. 'pasta', 'coffee').",
            },
        },
        "required": [],
        "additionalProperties": False,
    }

    def __init__(
        self,
        memory: MemoryStore,
        *,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._memory = memory
        self._now_fn = now_fn or (lambda: datetime.now(UTC))

    def is_available(self) -> bool:
        return True

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        total_seconds = 0
        if "duration_seconds" in arguments:
            total_seconds += int(arguments["duration_seconds"])
        if "minutes" in arguments:
            total_seconds += int(round(float(arguments["minutes"]) * 60))

        if total_seconds <= 0:
            return ToolResult(
                ok=False,
                spoken="Please give me a positive duration for the timer.",
                data={"error": "invalid_duration"},
            )

        label = _clean_timer_label(str(arguments.get("label", "")))
        now = self._now_fn()
        due_at = now + timedelta(seconds=total_seconds)
        record = self._memory.create_timer_or_reminder(
            kind="timer",
            label=label or "timer",
            due_at=due_at,
        )
        duration_text = _format_duration(total_seconds)
        if not label:
            spoken = f"Timer set for {duration_text}."
        elif label.lower().endswith("timer"):
            spoken = f"{label[0].upper()}{label[1:]} set for {duration_text}."
        else:
            spoken = f"{label[0].upper()}{label[1:]} timer set for {duration_text}."
        return ToolResult(
            ok=True,
            spoken=spoken,
            data={
                "id": record.id,
                "kind": record.kind,
                "label": record.label,
                "duration_seconds": total_seconds,
                "due_at": record.due_at.isoformat(),
            },
        )


class SetReminderTool:
    name: str = "set_reminder"
    description: str = "Set a persistent reminder in SQLite for a future time."
    risk_level: RiskLevel = "write"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "label": {
                "type": "string",
                "description": "What to remind the user about.",
            },
            "in_minutes": {
                "type": "number",
                "description": "Minutes from now until the reminder is due.",
            },
            "duration_seconds": {
                "type": "integer",
                "description": "Seconds from now until the reminder is due.",
            },
        },
        "required": ["label"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        memory: MemoryStore,
        *,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._memory = memory
        self._now_fn = now_fn or (lambda: datetime.now(UTC))

    def is_available(self) -> bool:
        return True

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        label = str(arguments["label"]).strip()
        total_seconds = 0
        if "duration_seconds" in arguments:
            total_seconds += int(arguments["duration_seconds"])
        if "in_minutes" in arguments:
            total_seconds += int(round(float(arguments["in_minutes"]) * 60))
        if total_seconds <= 0:
            total_seconds = 60  # default 1 minute if caller omits duration

        now = self._now_fn()
        due_at = now + timedelta(seconds=total_seconds)
        record = self._memory.create_timer_or_reminder(
            kind="reminder",
            label=label,
            due_at=due_at,
        )
        duration_text = _format_duration(total_seconds)
        return ToolResult(
            ok=True,
            spoken=f"Reminder set: {label}, in {duration_text}.",
            data={
                "id": record.id,
                "kind": record.kind,
                "label": record.label,
                "due_at": record.due_at.isoformat(),
            },
        )


class ListTimersTool:
    name: str = "list_timers"
    description: str = "List active timers and reminders."
    risk_level: RiskLevel = "read"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "description": "Optional filter: 'timer' or 'reminder'.",
            }
        },
        "required": [],
        "additionalProperties": False,
    }

    def __init__(
        self,
        memory: MemoryStore,
        *,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._memory = memory
        self._now_fn = now_fn or (lambda: datetime.now(UTC))

    def is_available(self) -> bool:
        return True

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        kind_raw = arguments.get("kind")
        kind = str(kind_raw).strip().lower() if isinstance(kind_raw, str) and kind_raw.strip() else None
        if kind not in {None, "timer", "reminder"}:
            kind = None
        records = self._memory.list_timers_reminders(kind=kind, include_inactive=False)
        if not records:
            label = f"{kind}s" if kind else "timers or reminders"
            return ToolResult(
                ok=True,
                spoken=f"You have no active {label}.",
                data={"items": []},
            )

        now = self._now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        else:
            now = now.astimezone(UTC)

        parts: list[str] = []
        items: list[dict[str, Any]] = []
        for rec in records[:5]:
            due = rec.due_at if rec.due_at.tzinfo is not None else rec.due_at.replace(tzinfo=UTC)
            remaining = max(0, int((due - now).total_seconds()))
            rem_text = "due now" if remaining == 0 else f"in {_format_duration(remaining)}"
            parts.append(f"{rec.kind} '{rec.label}' ({rem_text})")
            items.append(
                {
                    "id": rec.id,
                    "kind": rec.kind,
                    "label": rec.label,
                    "remaining_seconds": remaining,
                    "due_at": rec.due_at.isoformat(),
                }
            )
        return ToolResult(
            ok=True,
            spoken=f"Active: {', '.join(parts)}.",
            data={"items": items},
        )


class CancelTimerTool:
    name: str = "cancel_timer"
    description: str = "Cancel an active timer or reminder by label, id, or all active ones."
    risk_level: RiskLevel = "write"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "id": {
                "type": "integer",
                "description": "Optional numeric ID of the timer or reminder.",
            },
            "label": {
                "type": "string",
                "description": "Optional label substring to cancel.",
            },
            "kind": {
                "type": "string",
                "description": "Optional filter: 'timer' or 'reminder'.",
            },
        },
        "required": [],
        "additionalProperties": False,
    }

    def __init__(self, memory: MemoryStore) -> None:
        self._memory = memory

    def is_available(self) -> bool:
        return True

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        record_id = arguments.get("id")
        label = arguments.get("label")
        kind_raw = arguments.get("kind")
        kind = str(kind_raw).strip().lower() if isinstance(kind_raw, str) and kind_raw.strip() else None
        if kind not in {None, "timer", "reminder"}:
            kind = None
        count = self._memory.cancel_timer_or_reminder(
            record_id=int(record_id) if isinstance(record_id, int) else None,
            label=str(label) if isinstance(label, str) else None,
            kind=kind,
        )
        if count == 0:
            return ToolResult(
                ok=True,
                spoken="I did not find any matching active timer or reminder to cancel.",
                data={"cancelled_count": 0},
            )
        noun = "item" if count == 1 else "items"
        return ToolResult(
            ok=True,
            spoken=f"Cancelled {count} {noun}.",
            data={"cancelled_count": count},
        )


class SaveNoteTool:
    name: str = "save_note"
    description: str = "Save a persistent note or fact to remember in SQLite."
    risk_level: RiskLevel = "write"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "The note or fact to remember.",
            },
            "tag": {
                "type": "string",
                "description": "Optional short category tag for the note.",
            },
        },
        "required": ["content"],
        "additionalProperties": False,
    }

    def __init__(self, memory: MemoryStore) -> None:
        self._memory = memory

    def is_available(self) -> bool:
        return True

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        content = str(arguments["content"]).strip()
        tag = arguments.get("tag")
        record = self._memory.save_note(
            content,
            tag=str(tag) if isinstance(tag, str) else None,
        )
        return ToolResult(
            ok=True,
            spoken=f"Got it, I will remember: {record.content}.",
            data={"id": record.id, "content": record.content, "tag": record.tag},
        )


class RecallNotesTool:
    name: str = "recall_notes"
    description: str = "Search or list saved notes and remembered facts from SQLite."
    risk_level: RiskLevel = "read"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Optional keyword to filter notes. Omit to recall recent notes.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of notes to return (default 5).",
            },
        },
        "required": [],
        "additionalProperties": False,
    }

    def __init__(self, memory: MemoryStore) -> None:
        self._memory = memory

    def is_available(self) -> bool:
        return True

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        query_raw = arguments.get("query")
        query = str(query_raw).strip() if isinstance(query_raw, str) else ""
        limit = int(arguments.get("limit", 5))
        limit = max(1, min(limit, 20))
        notes = (
            self._memory.search_notes(query, limit=limit)
            if query
            else self._memory.list_notes(limit=limit)
        )
        if not notes:
            if query:
                return ToolResult(
                    ok=True,
                    spoken=f"I do not have any notes matching {query}.",
                    data={"notes": []},
                )
            return ToolResult(
                ok=True,
                spoken="You have no saved notes yet.",
                data={"notes": []},
            )

        if len(notes) == 1:
            spoken = f"You asked me to remember: {notes[0].content}."
        else:
            joined = "; ".join(n.content for n in notes[:3])
            spoken = f"Here are your recent notes: {joined}."
        return ToolResult(
            ok=True,
            spoken=spoken,
            data={
                "notes": [
                    {
                        "id": n.id,
                        "content": n.content,
                        "tag": n.tag,
                        "created_at": n.created_at.isoformat(),
                    }
                    for n in notes
                ]
            },
        )


def register_builtin_tools(
    registry: ToolRegistry,
    memory: MemoryStore,
    *,
    now_fn: Callable[[], datetime] | None = None,
) -> None:
    """Register all offline Phase 6A built-in assistant tools."""
    registry.register(CurrentTimeTool(now_fn=now_fn))
    registry.register(SetTimerTool(memory, now_fn=now_fn))
    registry.register(SetReminderTool(memory, now_fn=now_fn))
    registry.register(ListTimersTool(memory, now_fn=now_fn))
    registry.register(CancelTimerTool(memory))
    registry.register(SaveNoteTool(memory))
    registry.register(RecallNotesTool(memory))
