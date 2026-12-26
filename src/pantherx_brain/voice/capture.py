from __future__ import annotations

import array
import importlib
import math
import re
import sys
import threading
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from ..config import VoiceConfig
from ..models import utc_now
from .fast_path import is_safety_stop


class AudioCaptureError(RuntimeError):
    """Raised when local microphone capture cannot be initialized or executed."""


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """Captured PCM audio window passed to local speech-to-text."""

    pcm_bytes: bytes
    sample_rate_hz: int = 16000
    channels: int = 1
    captured_at: datetime = field(default_factory=utc_now)


class AudioCapture(Protocol):
    def capture_utterance(self) -> AudioFrame: ...



def compute_pcm16_rms(pcm_bytes: bytes) -> float:
    """Return the normalized RMS level in [0.0, 1.0] of 16-bit signed little-endian PCM.

    Uses only the standard library so the default install stays dependency-free.
    Empty input, or input whose length is not a whole number of 16-bit samples,
    returns 0.0.
    """
    if not pcm_bytes or len(pcm_bytes) % 2 != 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(bytes(pcm_bytes))
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0
    total = 0.0
    for sample in samples:
        total += float(sample) * float(sample)
    rms = math.sqrt(total / len(samples)) / 32768.0
    return min(1.0, rms)


def compute_pcm16_peak_rms(
    pcm_bytes: bytes,
    sample_rate: int = 16000,
    chunk_ms: int = 100,
) -> float:
    """Return the maximum normalized RMS across fixed-length chunks of PCM16 audio.

    Splitting the buffer into short chunks (100 ms by default) keeps a brief
    utterance inside a multi-second capture window from being diluted by the
    surrounding silence, which whole-window RMS would do. Buffers shorter than
    one chunk fall back to the whole-buffer RMS. Uses only the standard library.
    """
    if not pcm_bytes or len(pcm_bytes) % 2 != 0:
        return 0.0
    if sample_rate <= 0 or chunk_ms <= 0:
        return compute_pcm16_rms(pcm_bytes)
    samples_per_chunk = max(1, int(sample_rate * chunk_ms / 1000))
    bytes_per_chunk = samples_per_chunk * 2
    if len(pcm_bytes) <= bytes_per_chunk:
        return compute_pcm16_rms(pcm_bytes)
    peak = 0.0
    for start in range(0, len(pcm_bytes), bytes_per_chunk):
        chunk = pcm_bytes[start : start + bytes_per_chunk]
        if len(chunk) < 2:
            continue
        peak = max(peak, compute_pcm16_rms(chunk))
    return peak


def is_silent_audio(
    audio: AudioFrame | bytes,
    threshold: float = 0.005,
    sample_rate: int | None = None,
    chunk_ms: int = 100,
) -> bool:
    """Return True when an audio window's peak-chunk RMS energy is below ``threshold``.

    ``audio`` may be an AudioFrame or raw 16-bit PCM bytes. The peak RMS over
    ``chunk_ms`` chunks is used so short utterances are not diluted by silence.
    When ``sample_rate`` is None, the frame's own sample rate (or 16000 for raw
    bytes) is used. A threshold of 0.0 (or negative) disables silence gating.
    """
    if threshold <= 0.0:
        return False
    if isinstance(audio, AudioFrame):
        pcm_bytes = audio.pcm_bytes
        rate = sample_rate if sample_rate is not None else audio.sample_rate_hz
    else:
        pcm_bytes = bytes(audio)
        rate = sample_rate if sample_rate is not None else 16000
    return compute_pcm16_peak_rms(pcm_bytes, sample_rate=rate, chunk_ms=chunk_ms) < threshold


def resolve_input_device(
    device_query: str | int | None,
    devices: Sequence[Mapping[str, Any]] | None = None,
) -> int | str | None:
    """Resolve a configured audio input device name or index against available devices."""
    if device_query is None:
        return None
    if isinstance(device_query, int):
        return device_query

    cleaned = device_query.strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return int(cleaned)

    if devices is None:
        return cleaned

    needle = cleaned.lower()
    for index, info in enumerate(devices):
        max_inputs = int(info.get("max_input_channels", 0) or 0)
        name = str(info.get("name", ""))
        if max_inputs > 0 and needle in name.lower():
            return int(info.get("index", index))
    return None


def extract_wake_command(transcript: str, wake_word: str = "Panther") -> str | None:
    """Return the command text following the wake word, or None if not addressed.

    Tolerates an STT plural/possessive suffix on the wake word, e.g. "Panthers say hello."
    or "Panther's say hello." for wake word "Panther".
    """
    cleaned = transcript.strip()
    if not cleaned:
        return None

    escaped = re.escape(wake_word.strip())
    if not escaped:
        return cleaned

    pattern = re.compile(
        rf"^(?:(?:hey|ok|okay)\s+)?{escaped}(?:['’]?s)?\b[\s,.:;!?-]*(.*)$",
        re.IGNORECASE,
    )
    match = pattern.match(cleaned)
    if match is None:
        return None
    remainder = match.group(1).strip()
    return remainder or None


class WakeWordGate:
    """Gates transcripts by push-to-talk or additive wake-word mode.

    Safety stop keywords (stop/freeze/halt) always bypass wake-word gating.
    """

    def __init__(self, wake_mode: str = "push_to_talk", wake_word: str = "Panther") -> None:
        normalized_mode = wake_mode.strip().lower()
        if normalized_mode == "ptt":
            normalized_mode = "push_to_talk"
        elif normalized_mode == "wake":
            normalized_mode = "wake_word"
        if normalized_mode not in {"push_to_talk", "wake_word"}:
            raise ValueError(f"Unsupported wake mode: {wake_mode!r}")
        self.wake_mode = normalized_mode
        self.wake_word = wake_word

    def filter_transcript(self, transcript: str) -> str | None:
        cleaned = transcript.strip()
        if not cleaned:
            return None
        if is_safety_stop(cleaned):
            return cleaned
        if self.wake_mode == "push_to_talk":
            return cleaned
        return extract_wake_command(cleaned, wake_word=self.wake_word)


def _seconds_to_chunks(seconds: float, chunk_ms: int) -> int:
    return max(1, round(seconds * 1000 / chunk_ms))


def collect_vad_utterance(
    chunks: Iterable[bytes],
    *,
    threshold: float,
    chunk_ms: int = 100,
    pre_roll_seconds: float = 0.5,
    silence_seconds: float = 0.8,
    max_seconds: float = 10.0,
    idle_timeout_seconds: float = 1.0,
    min_speech_chunks: int = 2,
    stop_event: threading.Event | None = None,
) -> bytes:
    """Collect one spoken utterance from a stream of fixed-length PCM16 chunks.

    Pure standard library energy VAD:

    * Idle: keep a rolling pre-roll buffer of the most recent quiet chunks. The first
      chunk whose RMS is >= ``threshold`` starts an utterance, which begins with the
      pre-roll buffer so the start of the wake word is never clipped. If no speech
      starts within ``idle_timeout_seconds``, return ``b""`` (a silent idle tick).
    * Recording: append chunks until ``silence_seconds`` of consecutive trailing quiet
      has accumulated, or the utterance (including pre-roll) reaches ``max_seconds``.

    If ``chunks`` is exhausted before either condition, whatever was collected is
    returned (``b""`` if speech never started).
    """
    if chunk_ms <= 0:
        raise ValueError("chunk_ms must be positive")
    pre_roll: deque[bytes] = deque(maxlen=_seconds_to_chunks(pre_roll_seconds, chunk_ms))
    idle_limit = _seconds_to_chunks(idle_timeout_seconds, chunk_ms)
    silence_limit = _seconds_to_chunks(silence_seconds, chunk_ms)
    max_chunks = _seconds_to_chunks(max_seconds, chunk_ms)

    required_speech_chunks = max(1, min_speech_chunks)
    idle_chunks = 0
    pending_loud: list[bytes] = []
    utterance: list[bytes] | None = None
    quiet_run = 0

    for chunk in chunks:
        if stop_event is not None and stop_event.is_set():
            return b""
        chunk = bytes(chunk)
        loud = compute_pcm16_rms(chunk) >= threshold
        if utterance is None:
            if loud:
                pending_loud.append(chunk)
                if len(pending_loud) >= required_speech_chunks:
                    utterance = [*pre_roll, *pending_loud]
                    pending_loud.clear()
                    quiet_run = 0
                    if len(utterance) >= max_chunks:
                        break
                continue
            if pending_loud:
                pre_roll.extend(pending_loud)
                idle_chunks += len(pending_loud)
                pending_loud.clear()
            pre_roll.append(chunk)
            idle_chunks += 1
            if idle_chunks >= idle_limit:
                return b""
            continue

        utterance.append(chunk)
        quiet_run = 0 if loud else quiet_run + 1
        if quiet_run >= silence_limit or len(utterance) >= max_chunks:
            break

    if utterance is None:
        return b""
    return b"".join(utterance)


class SoundDeviceAudioCapture:
    """Microphone capture via sounddevice + numpy (lazy-imported for headless Linux CI)."""

    is_live_microphone: bool = True

    def __init__(
        self,
        config: VoiceConfig | None = None,
        *,
        duration_seconds: float = 4.0,
        channels: int = 1,
        wait_for_trigger: Callable[[], None] | None = None,
        input_fn: Callable[[str], str] = input,
        importer: Callable[[str], Any] = importlib.import_module,
        vad_enabled: bool | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive")
        if channels <= 0:
            raise ValueError("channels must be positive")
        self.config = config or VoiceConfig()
        self.duration_seconds = duration_seconds
        self.channels = channels
        self.vad_enabled = self.config.vad_enabled if vad_enabled is None else vad_enabled
        self._wait_for_trigger = wait_for_trigger
        self._input_fn = input_fn
        self._importer = importer
        self._stop_event = stop_event
        self._stream_lock = threading.Lock()
        self._active_stream: Any = None

    def _load_backends(self) -> tuple[Any, Any]:
        try:
            np = self._importer("numpy")
            sd = self._importer("sounddevice")
        except ImportError as exc:
            raise AudioCaptureError(
                "Local microphone capture requires optional voice dependencies "
                "(install with: pip install 'pantherx-brain[voice]')."
            ) from exc
        return np, sd

    def _select_device(self, sd: Any) -> int | str | None:
        query = self.config.input_device
        if query is None:
            return None
        try:
            devices = sd.query_devices()
        except Exception:
            devices = None
        device_list: Sequence[Mapping[str, Any]] | None = None
        if isinstance(devices, Sequence):
            device_list = devices
        return resolve_input_device(query, device_list)

    def abort(self) -> None:
        """Abort any active PortAudio input stream immediately during shutdown."""
        with self._stream_lock:
            stream = self._active_stream
        if stream is None:
            return
        abort_fn = getattr(stream, "abort", None)
        if callable(abort_fn):
            try:
                abort_fn()
            except Exception:  # pragma: no cover - defensive during shutdown
                pass

    def uses_vad(self) -> bool:
        """Energy-VAD utterance capture applies in wake-word mode when enabled and gated."""
        mode = self.config.wake_mode.strip().lower()
        return (
            mode in {"wake_word", "wake"}
            and self.vad_enabled
            and self.config.silence_rms_threshold > 0.0
        )

    def _capture_vad_utterance(self, sd: Any, sample_rate: int, device: int | str | None) -> bytes:
        chunk_ms = self.config.vad_chunk_ms if self.config.vad_chunk_ms > 0 else 100
        chunk_samples = max(1, int(sample_rate * chunk_ms / 1000))

        def _read_chunks(stream: Any) -> Iterable[bytes]:
            while self._stop_event is None or not self._stop_event.is_set():
                data, _overflowed = stream.read(chunk_samples)
                tobytes = getattr(data, "tobytes", None)
                yield tobytes() if callable(tobytes) else bytes(data)

        stream: Any = None
        try:
            stream = sd.RawInputStream(
                samplerate=sample_rate,
                channels=self.channels,
                dtype="int16",
                blocksize=chunk_samples,
                device=device,
            )
            with self._stream_lock:
                self._active_stream = stream
            with stream:
                return collect_vad_utterance(
                    _read_chunks(stream),
                    threshold=self.config.silence_rms_threshold,
                    chunk_ms=chunk_ms,
                    pre_roll_seconds=self.config.vad_pre_roll_seconds,
                    silence_seconds=self.config.vad_silence_seconds,
                    max_seconds=self.config.vad_max_seconds,
                    idle_timeout_seconds=self.config.vad_idle_timeout_seconds,
                    min_speech_chunks=self.config.vad_min_speech_chunks,
                    stop_event=self._stop_event,
                )
        except Exception as exc:
            if self._stop_event is not None and self._stop_event.is_set():
                return b""
            raise AudioCaptureError(f"Failed to capture audio from microphone: {exc}") from exc
        finally:
            with self._stream_lock:
                if self._active_stream is stream:
                    self._active_stream = None

    def capture_utterance(self) -> AudioFrame:
        if self._stop_event is not None and self._stop_event.is_set():
            return AudioFrame(
                pcm_bytes=b"",
                sample_rate_hz=self.config.sample_rate_hz,
                channels=self.channels,
            )
        np, sd = self._load_backends()
        if self.uses_vad():
            sample_rate = self.config.sample_rate_hz
            pcm = self._capture_vad_utterance(sd, sample_rate, self._select_device(sd))
            return AudioFrame(pcm_bytes=pcm, sample_rate_hz=sample_rate, channels=self.channels)
        if self.config.wake_mode in {"push_to_talk", "ptt"}:
            if self._wait_for_trigger is not None:
                self._wait_for_trigger()
            else:
                self._input_fn("Press Enter to speak (Ctrl+C to quit)... ")

        sample_rate = self.config.sample_rate_hz
        frame_count = max(1, int(sample_rate * self.duration_seconds))
        device = self._select_device(sd)

        try:
            recording = sd.rec(
                frame_count,
                samplerate=sample_rate,
                channels=self.channels,
                dtype="int16",
                device=device,
            )
            sd.wait()
        except Exception as exc:
            raise AudioCaptureError(f"Failed to capture audio from microphone: {exc}") from exc

        pcm_array = np.asarray(recording, dtype="int16")
        return AudioFrame(
            pcm_bytes=pcm_array.tobytes(),
            sample_rate_hz=sample_rate,
            channels=self.channels,
        )


class ScriptedAudioCapture:
    """Deterministic AudioCapture backed by an in-memory sequence of AudioFrames."""

    def __init__(self, frames: Sequence[AudioFrame]) -> None:
        self._frames = list(frames)
        self._index = 0

    def capture_utterance(self) -> AudioFrame:
        if self._index >= len(self._frames):
            raise EOFError("No scripted audio frames remaining.")
        frame = self._frames[self._index]
        self._index += 1
        return frame
