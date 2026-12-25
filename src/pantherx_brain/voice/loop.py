from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .capture import AudioCapture, WakeWordGate
from .stt import SpeechToText
from .tts import TextToSpeech

if TYPE_CHECKING:
    from ..brain import BrainResponse, BrainService


@dataclass(slots=True)
class VoiceTurnResult:
    """Outcome of one voice capture -> transcribe -> brain -> speak turn."""

    transcript: str
    ignored: bool = False
    response: BrainResponse | None = None
    spoken_text: str | None = None


class VoiceLoop:
    """Local voice loop connecting AudioCapture, STT, BrainService, and TTS."""

    def __init__(
        self,
        brain: BrainService,
        capture: AudioCapture,
        stt: SpeechToText,
        tts: TextToSpeech,
        *,
        wake_mode: str | None = None,
        wake_word: str | None = None,
    ) -> None:
        self.brain = brain
        self.capture = capture
        self.stt = stt
        self.tts = tts
        self.wake_gate = WakeWordGate(
            wake_mode=wake_mode or brain.config.voice.wake_mode,
            wake_word=wake_word or brain.config.robot_name,
        )

    def process_transcript(self, transcript: str, requested_by: str = "voice") -> VoiceTurnResult:
        cleaned = transcript.strip()
        if not cleaned:
            return VoiceTurnResult(transcript="", ignored=True)

        gated = self.wake_gate.filter_transcript(cleaned)
        if gated is None:
            return VoiceTurnResult(transcript=cleaned, ignored=True)

        response = self.brain.handle_utterance(gated, requested_by=requested_by)
        spoken: str | None = None
        if response.spoken_response.strip():
            self.tts.speak(response.spoken_response)
            spoken = response.spoken_response

        return VoiceTurnResult(
            transcript=cleaned,
            ignored=False,
            response=response,
            spoken_text=spoken,
        )

    def run_once(self, requested_by: str = "voice") -> VoiceTurnResult:
        frame = self.capture.capture_utterance()
        transcript = self.stt.transcribe(frame)
        return self.process_transcript(transcript, requested_by=requested_by)

    def run(
        self,
        *,
        max_turns: int | None = None,
        on_turn: Callable[[VoiceTurnResult], None] | None = None,
    ) -> int:
        turns = 0
        while max_turns is None or turns < max_turns:
            try:
                result = self.run_once()
            except (KeyboardInterrupt, EOFError, StopIteration):
                break
            turns += 1
            if on_turn is not None:
                on_turn(result)
        return 0
