from __future__ import annotations

import logging
import threading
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
        self._busy_lock = threading.Lock()
        self._busy = False
        self._proactive_thread: threading.Thread | None = None
        self._proactive_cancel = threading.Event()
        self._proactive_lock = threading.Lock()
        register = getattr(brain, "set_proactive_preempt_callback", None)
        if callable(register):
            register(self.cancel_proactive_speech)

    def process_transcript(self, transcript: str, requested_by: str = "voice") -> VoiceTurnResult:
        cleaned = transcript.strip()
        if not cleaned:
            return VoiceTurnResult(transcript="", ignored=True)

        gated = self.wake_gate.filter_transcript(cleaned)
        if gated is None:
            return VoiceTurnResult(transcript=cleaned, ignored=True)

        # A user turn takes priority: stop any proactive announcement before replying.
        self.cancel_proactive_speech()
        with self._busy_lock:
            self._busy = True
        try:
            response = self.brain.handle_utterance(gated, requested_by=requested_by)
        finally:
            with self._busy_lock:
                self._busy = False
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
        duration_s: float | None = None,
    ) -> None:
        if not self.debug_audio:
            return
        parts = [
            f"[debug-audio] peak_rms={peak_rms:.5f}",
            f"threshold={threshold:.5f}",
            f"gated={'yes' if gated else 'no'}",
            f"sent_to_stt={'no' if gated else 'yes'}",
        ]
        if duration_s is not None:
            parts.append(f"duration_s={duration_s:.2f}")
        if transcript is not None:
            parts.append(f"transcript={transcript!r}")
        print(" ".join(parts), flush=True)

    def run_once(self, requested_by: str = "voice") -> VoiceTurnResult:
        frame = self.capture.capture_utterance()
        if not frame.pcm_bytes:
            # Silent idle tick from energy-VAD capture (no speech within the idle timeout).
            # Skip STT entirely; the caller polls the proactive queue right after this turn.
            return VoiceTurnResult(transcript="", ignored=True)
        # Silence/energy gate: never hand silent or near-silent windows to Whisper,
        # which otherwise hallucinates repetition loops on room noise. Peak-chunk RMS
        # keeps brief utterances inside a multi-second window from being diluted.
        voice_config = self.brain.config.voice
        threshold = voice_config.silence_rms_threshold
        sample_rate = frame.sample_rate_hz or voice_config.sample_rate_hz
        peak_rms = compute_pcm16_peak_rms(frame.pcm_bytes, sample_rate=sample_rate)
        duration_s = len(frame.pcm_bytes) / (2 * max(1, frame.channels) * max(1, sample_rate))
        gated = bool(frame.pcm_bytes) and is_silent_audio(
            frame, threshold=threshold, sample_rate=sample_rate
        )
        if gated:
            logger.debug("Skipping STT for silent audio frame (threshold=%.4f)", threshold)
            self._debug_audio(
                peak_rms=peak_rms,
                threshold=threshold,
                gated=True,
                transcript=None,
                duration_s=duration_s,
            )
            return VoiceTurnResult(transcript="", ignored=True)
        transcript = self.stt.transcribe(frame)
        self._debug_audio(
            peak_rms=peak_rms,
            threshold=threshold,
            gated=False,
            transcript=transcript,
            duration_s=duration_s,
        )
        return self.process_transcript(transcript, requested_by=requested_by)

    # -- Phase 6C proactive speech arbiter --------------------------------
    def cancel_proactive_speech(self) -> None:
        """Cancel proactive announcements in progress (stop preemption or a new user turn)."""
        self._proactive_cancel.set()
        stop = getattr(self.tts, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("TTS stop failed while cancelling proactive speech: %s", exc)

    def _is_busy(self) -> bool:
        with self._busy_lock:
            return self._busy

    def dispatch_proactive_events(self, *, background: bool = True) -> list[str]:
        """Speak queued proactive events if the loop is idle (no user turn in progress).

        Returns the texts scheduled/spoken. Runs speech on a daemon thread by default so
        microphone capture (and therefore a spoken "stop") is never blocked by announcements.
        """
        poll = getattr(self.brain, "poll_proactive_events", None)
        if poll is None or self._is_busy():
            return []
        with self._proactive_lock:
            thread = self._proactive_thread
            if thread is not None and thread.is_alive():
                return []
            try:
                events = poll()
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Polling proactive events failed: %s", exc)
                return []
            texts = [event.text for event in events if event.text.strip()]
            if not texts:
                return []
            self._proactive_cancel.clear()
            if not background:
                self._speak_proactive(texts)
                return texts
            thread = threading.Thread(
                target=self._speak_proactive,
                args=(texts,),
                name="pantherx-proactive-speech",
                daemon=True,
            )
            self._proactive_thread = thread
            thread.start()
            return texts

    def _speak_proactive(self, texts: list[str]) -> None:
        queue = getattr(self.brain, "proactive_queue", None)
        for index, text in enumerate(texts):
            if self._proactive_cancel.is_set() or self._is_busy():
                self._requeue_unspoken(texts[index:])
                return
            if queue is not None and getattr(queue, "suppressed", False):
                return
            try:
                self.tts.speak(text)
            except Exception as exc:
                logger.warning("Proactive TTS failed: %s", exc)
        if self._proactive_cancel.is_set():
            return

    def _requeue_unspoken(self, texts: list[str]) -> None:
        """Put announcements interrupted by a normal user turn back on the queue (not after stop)."""
        queue = getattr(self.brain, "proactive_queue", None)
        enqueue = getattr(self.brain, "enqueue_proactive_event", None)
        if queue is None or enqueue is None or getattr(queue, "suppressed", False):
            return
        for text in texts:
            try:
                enqueue(kind="deferred", text=text, priority=5, source="voice_loop")
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Could not requeue proactive event: %s", exc)

    def wait_for_proactive_speech(self, timeout: float | None = None) -> None:
        thread = self._proactive_thread
        if thread is not None:
            thread.join(timeout)

    def run(
        self,
        *,
        max_turns: int | None = None,
        on_turn: Callable[[VoiceTurnResult], None] | None = None,
    ) -> int:
        turns = 0
        while max_turns is None or turns < max_turns:
            self.dispatch_proactive_events()
            try:
                result = self.run_once()
            except (KeyboardInterrupt, EOFError, StopIteration):
                break
            turns += 1
            if result.ignored:
                # Idle tick (silence or not addressed): safe moment for due timers/greetings.
                self.dispatch_proactive_events()
            if on_turn is not None:
                on_turn(result)
        return 0
