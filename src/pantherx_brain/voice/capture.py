from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from ..models import utc_now


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """Captured PCM audio window passed to local speech-to-text."""

    pcm_bytes: bytes
    sample_rate_hz: int = 16000
    channels: int = 1
    captured_at: datetime = field(default_factory=utc_now)


class AudioCapture(Protocol):
    def capture_utterance(self) -> AudioFrame: ...
