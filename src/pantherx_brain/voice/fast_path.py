from __future__ import annotations

import re
from typing import Protocol

from ..models import CommandResult

STOP_KEYWORDS: frozenset[str] = frozenset({"stop", "freeze", "halt"})
_TOKEN_RE = re.compile(r"[a-z]+")


def is_safety_stop(transcript: str) -> bool:
    """Return True if the transcript contains an immediate safety stop keyword."""
    tokens = _TOKEN_RE.findall(transcript.lower())
    return any(token in STOP_KEYWORDS for token in tokens)


class SafetyFastPath(Protocol):
    """Intercepts stop/freeze/halt utterances and halts without waiting for the LLM."""

    def handle_if_stop(self, transcript: str) -> CommandResult | None: ...
