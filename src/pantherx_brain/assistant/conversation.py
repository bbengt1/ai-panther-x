from __future__ import annotations

import logging
from collections import deque
from datetime import UTC, datetime

from ..memory import ConversationTurn, MemoryStore

logger = logging.getLogger(__name__)


class ConversationMemory:
    """Sliding-window multi-turn conversation memory backed by SQLite MemoryStore.

    Persistence failures are logged and ignored so memory errors can never block
    a spoken reply or an emergency stop.
    """

    def __init__(
        self,
        store: MemoryStore,
        *,
        window: int = 6,
        max_summary_chars: int = 400,
    ) -> None:
        if window < 1:
            raise ValueError("ConversationMemory window must be >= 1.")
        self._store = store
        self._window = window
        self._max_summary_chars = max(80, max_summary_chars)
        self._buffer: deque[ConversationTurn] = deque(maxlen=window)
        self._overflow_snippets: list[str] = []
        self._load_initial()

    def _load_initial(self) -> None:
        try:
            turns = self._store.recent_turns(limit=self._window)
        except Exception as exc:
            logger.warning("Failed to load initial conversation turns: %s", exc)
            return
        self._buffer.clear()
        self._buffer.extend(turns)

    def add_turn(
        self,
        utterance: str,
        response: str,
        tool_name: str | None = None,
    ) -> None:
        if len(self._buffer) == self._window:
            evicted = self._buffer[0]
            self._append_overflow_summary(evicted)

        turn = ConversationTurn(
            utterance=utterance,
            response=response,
            tool_name=tool_name,
            created_at=datetime.now(UTC),
        )
        self._buffer.append(turn)

        try:
            self._store.record_turn(utterance, response, tool_name=tool_name)
        except Exception as exc:
            logger.warning("Failed to persist conversation turn: %s", exc)

    def _append_overflow_summary(self, evicted: ConversationTurn) -> None:
        u = evicted.utterance.strip()
        r = evicted.response.strip()
        if len(u) > 60:
            u = u[:57] + "..."
        if len(r) > 60:
            r = r[:57] + "..."
        snippet = f"User: {u} -> Panther: {r}"
        self._overflow_snippets.append(snippet)
        joined = " | ".join(self._overflow_snippets)
        while len(joined) > self._max_summary_chars and len(self._overflow_snippets) > 1:
            self._overflow_snippets.pop(0)
            joined = " | ".join(self._overflow_snippets)

    def window(self) -> tuple[ConversationTurn, ...]:
        """Return the latest sliding window of turns, reading from SQLite when available."""
        try:
            persisted = self._store.recent_turns(limit=self._window)
            if persisted:
                self._buffer.clear()
                self._buffer.extend(persisted)
                return tuple(persisted)
        except Exception as exc:
            logger.warning("Failed to read conversation turns from SQLite: %s", exc)
        return tuple(self._buffer)

    def summary(self) -> str | None:
        """Return a compact running summary of turns that aged out of the window."""
        if not self._overflow_snippets:
            return None
        text = " | ".join(self._overflow_snippets)
        if len(text) > self._max_summary_chars:
            return text[-self._max_summary_chars :]
        return text

    def last_turn(self) -> ConversationTurn | None:
        turns = self.window()
        return turns[-1] if turns else None

    def clear(self) -> None:
        self._buffer.clear()
        self._overflow_snippets.clear()
        try:
            self._store.clear_conversation()
        except Exception as exc:
            logger.warning("Failed to clear conversation turns in SQLite: %s", exc)
