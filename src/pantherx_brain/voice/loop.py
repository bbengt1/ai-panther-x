from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .capture import AudioCapture, WakeWordGate, compute_pcm16_peak_rms, is_silent_audio
from .stt import SpeechToText
from .tts import TextToSpeech

if TYPE_CHECKING:
    from ..brain import BrainResponse, BrainService

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class VoiceTurnResult:
    transcript: str
    ignored: bool
    response: BrainResponse | None = None
    spoken_text: str | None = None


class VoiceLoop:
    """Connects local audio capture -> STT -> BrainService (with safety fast-path) -> TTS."""

    def __init__(
        self,
        brain: BrainService,
        capture: AudioCapture,
        stt: SpeechToText,
        tts: TextToSpeech,
        *,
        wake_mode: str | None = None,
        wake_word: str | None = None,
        debug_audio: bool = False,
    ) -> None:
        self.brain = brain
        self.capture = capture
        self.stt = stt
        self.tts = tts
        self.wake_gate = WakeWordGate(
            wake_mode=wake_mode or brain.config.voice.wake_mode,
            wake_word=wake_word or brain.config.robot_name,
        )
        self.debug_audio = debug_audio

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
            try:
                self.tts.speak(response.spoken_response)
                spoken = response.spoken_response
            except Exception as exc:
                logger.warning("VoiceLoop TTS failed after handling utterance: %s", exc)

        return VoiceTurnResult(
            transcript=cleaned,
            ignored=False,
            response=response,
            spoken_text=spoken,
        )

    def _debug_audio(
        self,
        *,
        peak_rms: float,
        threshold: float,
        gated: bool,
        transcript: str | None,
    ) -> None:
        if not self.debug_audio:
            return
        parts = [
            f"[debug-audio] peak_rms={peak_rms:.5f}",
            f"threshold={threshold:.5f}",
            f"gated={'yes' if gated else 'no'}",
            f"sent_to_stt={'no' if gated else 'yes'}",
        ]
        if transcript is not None:
            parts.append(f"transcript={transcript!r}")
        print(" ".join(parts), flush=True)

    def run_once(self, requested_by: str = "voice") -> VoiceTurnResult:
        frame = self.capture.capture_utterance()
        # Silence/energy gate: never hand silent or near-silent windows to Whisper,
        # which otherwise hallucinates repetition loops on room noise. Peak-chunk RMS
        # keeps brief utterances inside a multi-second window from being diluted.
        voice_config = self.brain.config.voice
        threshold = voice_config.silence_rms_threshold
        sample_rate = frame.sample_rate_hz or voice_config.sample_rate_hz
        peak_rms = compute_pcm16_peak_rms(frame.pcm_bytes, sample_rate=sample_rate)
        gated = bool(frame.pcm_bytes) and is_silent_audio(
            frame, threshold=threshold, sample_rate=sample_rate
        )
        if gated:
            logger.debug("Skipping STT for silent audio frame (threshold=%.4f)", threshold)
            self._debug_audio(
                peak_rms=peak_rms, threshold=threshold, gated=True, transcript=None
            )
            return VoiceTurnResult(transcript="", ignored=True)
        transcript = self.stt.transcribe(frame)
        self._debug_audio(
            peak_rms=peak_rms,
            threshold=threshold,
            gated=False,
            transcript=transcript,
        )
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
