from __future__ import annotations

import logging
import re
from typing import Protocol

from ..models import CommandResult
from ..robot_api import RobotAdapter
from .tts import TextToSpeech

logger = logging.getLogger(__name__)

STOP_KEYWORDS: frozenset[str] = frozenset({"stop", "freeze", "halt"})
_TOKEN_RE = re.compile(r"[a-z]+")


def is_safety_stop(transcript: str) -> bool:
    """Return True if the transcript contains an immediate safety stop keyword."""
    tokens = _TOKEN_RE.findall(transcript.lower())
    return any(token in STOP_KEYWORDS for token in tokens)


class SafetyFastPath(Protocol):
    """Intercepts stop/freeze/halt utterances and halts without waiting for the LLM."""

    def handle_if_stop(self, transcript: str) -> CommandResult | None: ...


class EmergencySafetyFastPath:
    """Concrete fail-safe fast-path that halts the robot directly via emergency_stop()."""

    def __init__(
        self,
        adapter: RobotAdapter,
        *,
        tts: TextToSpeech | None = None,
        confirmation_text: str | None = None,
    ) -> None:
        self.adapter = adapter
        self.tts = tts
        self.confirmation_text = confirmation_text

    def handle_if_stop(self, transcript: str) -> CommandResult | None:
        if not is_safety_stop(transcript):
            return None

        result = self.adapter.emergency_stop()
        reply = self.confirmation_text or result.message or "Stopping."
        if self.tts is not None:
            try:
                self.tts.speak(reply)
            except Exception as exc:
                logger.warning("Fast-path TTS confirmation failed after emergency_stop: %s", exc)
        if reply != result.message:
            return CommandResult(result.accepted, reply, result.state)
        return result
