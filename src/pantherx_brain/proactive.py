from __future__ import annotations

import itertools
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


def utc_now() -> datetime:
    return datetime.now(UTC)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True, init=False)
class ProactiveEvent:
    """One queued spoken announcement (timer, reminder, greeting, home alert).

    `text` is the canonical spoken message (spec name); `message` is accepted as an
    alias, as are `dedupe_key` / `cooldown_key`. Proactive events never trigger motion
    and never execute tools.
    """

    kind: str
    text: str
    priority: int
    dedupe_key: str | None
    cooldown_seconds: float
    created_at: datetime
    expires_at: datetime | None
    source: str | None
    metadata: Mapping[str, Any]

    def __init__(
        self,
        kind: str,
        text: str | None = None,
        priority: int = 0,
        dedupe_key: str | None = None,
        cooldown_seconds: float = 0.0,
        created_at: datetime | None = None,
        expires_at: datetime | None = None,
        source: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        *,
        message: str | None = None,
        cooldown_key: str | None = None,
    ) -> None:
        spoken = text if text is not None else message
        if spoken is None:
            raise ValueError("ProactiveEvent requires text (or message).")
        key = dedupe_key if dedupe_key is not None else cooldown_key
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "text", str(spoken))
        object.__setattr__(self, "priority", int(priority))
        object.__setattr__(self, "dedupe_key", key)
        object.__setattr__(self, "cooldown_seconds", max(0.0, float(cooldown_seconds)))
        object.__setattr__(self, "created_at", created_at or utc_now())
        object.__setattr__(self, "expires_at", expires_at)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "metadata", dict(metadata or {}))

    @property
    def message(self) -> str:
        return self.text

    @property
    def cooldown_key(self) -> str | None:
        return self.dedupe_key

    def is_expired(self, now: datetime | None = None) -> bool:
        if self.expires_at is None:
            return False
        return _as_utc(self.expires_at) <= _as_utc(now or utc_now())


@dataclass(slots=True)
class _Entry:
    event: ProactiveEvent
    seq: int = field(default=0)


class ProactiveEventQueue:
    """Thread-safe priority/FIFO spoken-event queue with cooldown, dedupe, and stop suppression.

    - Higher `priority` is delivered first; ties are FIFO.
    - An event whose `dedupe_key` is already pending is dropped.
    - An event whose `dedupe_key` was delivered within its `cooldown_seconds` is dropped.
    - Expired events are dropped on publish and skipped on delivery.
    - `suppress()` (emergency stop) clears the queue and drops new publishes until
      `resume()` (the next non-stop user command).
    """

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] = utc_now,
        max_size: int = 64,
    ) -> None:
        self._clock = clock
        self._max_size = max(1, int(max_size))
        self._lock = threading.Lock()
        self._entries: list[_Entry] = []
        self._seq = itertools.count()
        self._last_delivered: dict[str, datetime] = {}
        self._suppressed = False

    # -- state -----------------------------------------------------------
    @property
    def suppressed(self) -> bool:
        with self._lock:
            return self._suppressed

    @property
    def pending_count(self) -> int:
        with self._lock:
            self._drop_expired_locked()
            return len(self._entries)

    def __len__(self) -> int:
        return self.pending_count

    # -- mutation --------------------------------------------------------
    def publish(self, event: ProactiveEvent) -> bool:
        """Enqueue an event. Returns False if dropped (suppressed, expired, dedupe, cooldown, full)."""
        now = self._clock()
        with self._lock:
            if self._suppressed:
                return False
            if event.is_expired(now):
                return False
            self._drop_expired_locked(now)
            key = event.dedupe_key
            if key is not None:
                if any(entry.event.dedupe_key == key for entry in self._entries):
                    return False
                last = self._last_delivered.get(key)
                if last is not None and event.cooldown_seconds > 0:
                    elapsed = (_as_utc(now) - _as_utc(last)).total_seconds()
                    if elapsed < event.cooldown_seconds:
                        return False
            if len(self._entries) >= self._max_size:
                # Drop the lowest-priority, newest entry if the new one outranks it.
                worst = max(self._entries, key=lambda e: (-e.event.priority, e.seq))
                if event.priority <= worst.event.priority:
                    return False
                self._entries.remove(worst)
            self._entries.append(_Entry(event=event, seq=next(self._seq)))
            return True

    def enqueue(self, event: ProactiveEvent) -> bool:
        """Alias for publish()."""
        return self.publish(event)

    def _drop_expired_locked(self, now: datetime | None = None) -> None:
        current = now or self._clock()
        self._entries = [entry for entry in self._entries if not entry.event.is_expired(current)]

    def _ordered_locked(self) -> list[_Entry]:
        return sorted(self._entries, key=lambda e: (-e.event.priority, e.seq))

    def pop_next(self) -> ProactiveEvent | None:
        """Remove and return the next event to speak, or None. Returns None while suppressed."""
        now = self._clock()
        with self._lock:
            if self._suppressed:
                return None
            self._drop_expired_locked(now)
            if not self._entries:
                return None
            entry = self._ordered_locked()[0]
            self._entries.remove(entry)
            if entry.event.dedupe_key is not None:
                self._last_delivered[entry.event.dedupe_key] = now
            return entry.event

    def drain(self) -> list[ProactiveEvent]:
        """Remove and return all pending events in delivery order (empty while suppressed)."""
        drained: list[ProactiveEvent] = []
        while True:
            event = self.pop_next()
            if event is None:
                return drained
            drained.append(event)

    def peek_all(self) -> list[ProactiveEvent]:
        with self._lock:
            self._drop_expired_locked()
            return [entry.event for entry in self._ordered_locked()]

    def clear(self) -> int:
        """Drop all queued events. Returns how many were dropped."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def suppress(self) -> int:
        """Emergency-stop preemption: clear the queue and drop new publishes until resume()."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            self._suppressed = True
            return count

    def resume(self) -> None:
        """Lift stop suppression (called on the next non-stop user command)."""
        with self._lock:
            self._suppressed = False
