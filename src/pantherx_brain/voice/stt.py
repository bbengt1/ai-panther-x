from __future__ import annotations

from typing import Protocol

from .capture import AudioFrame


class SpeechToText(Protocol):
    def transcribe(self, audio: AudioFrame) -> str: ...
