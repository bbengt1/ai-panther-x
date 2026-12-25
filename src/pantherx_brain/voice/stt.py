from __future__ import annotations

import importlib
import inspect
import io
import re
import subprocess
import tempfile
import wave
from collections.abc import Callable, Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any, Protocol

from ..config import VoiceConfig
from .capture import AudioFrame


class STTError(RuntimeError):
    """Raised when local speech-to-text transcription fails or is unavailable."""


class SpeechToText(Protocol):
    def transcribe(self, audio: AudioFrame) -> str: ...


def pcm_to_wav_bytes(audio: AudioFrame) -> bytes:
    """Wrap raw 16-bit signed PCM bytes from an AudioFrame in a WAV container."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(audio.channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(audio.sample_rate_hz)
        wav_file.writeframes(audio.pcm_bytes)
    return buffer.getvalue()



NO_SPEECH_PROB_THRESHOLD = 0.85
COMPRESSION_RATIO_THRESHOLD = 2.4
_MIN_REPETITION_RUN = 8
_REPETITION_DOMINANCE = 0.70
_MIN_DOMINANCE_LENGTH = 12


def _max_consecutive_repeats(text: str, unit_size: int) -> int:
    """Return the longest run of a back-to-back repeated ``unit_size``-char unit."""
    best = 1
    n = len(text)
    for offset in range(unit_size):
        run = 1
        index = offset + unit_size
        while index + unit_size <= n:
            if text[index : index + unit_size] == text[index - unit_size : index]:
                run += 1
                best = max(best, run)
            else:
                run = 1
            index += unit_size
    return best


def _dominant_unit_share(text: str, unit_size: int) -> float:
    """Return the fraction of ``text`` covered by its most frequent ``unit_size``-char unit."""
    counts: dict[str, int] = {}
    for index in range(0, len(text) - unit_size + 1):
        unit = text[index : index + unit_size]
        counts[unit] = counts.get(unit, 0) + 1
    if not counts:
        return 0.0
    top = max(counts.values())
    return min(1.0, top * unit_size / len(text))


# Known Whisper silence/noise hallucinations learned from YouTube captions.
# Matched against a normalized transcript (lowercase, punctuation -> spaces).
_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "please subscribe to my channel",
    "please subscribe",
    "subscribe to my channel",
    "thanks for watching",
    "thank you for watching",
    "like and subscribe",
    "hit the bell icon",
    "subtitles by",
    "amara org",
    "to get notified when i upload new videos",
    "get notified when i upload new videos",
)
# Connector/filler words allowed to remain once every boilerplate phrase is removed,
# so the transcript only counts as boilerplate when it is entirely boilerplate.
_BOILERPLATE_FILLER: frozenset[str] = frozenset(
    {
        "and", "to", "the", "a", "please", "for", "my", "channel", "bell", "icon",
        "get", "notified", "when", "i", "upload", "new", "video", "videos",
        "watching", "subscribe", "like", "subtitles", "by", "amara", "org",
        "community", "thanks", "thank", "you", "so", "much", "everyone", "guys",
    }
)
# Never treat a transcript as boilerplate if it addresses the robot or is a safety stop.
_PROTECTED_WORDS: frozenset[str] = frozenset({"panther", "stop", "freeze", "halt"})


def _normalize_transcript(text: str) -> str:
    """Lowercase and replace punctuation with single spaces for phrase matching."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def is_boilerplate_transcript(text: str) -> bool:
    """Return True when the whole transcript is Whisper YouTube-caption boilerplate.

    Examples: "Please subscribe to my channel and hit the bell icon to get notified
    when I upload new videos.", "Thank you for watching.", "Subtitles by Amara.org".
    Transcripts containing the wake word "panther" or a safety keyword
    ("stop", "freeze", "halt") are never flagged, and neither are transcripts with
    any non-boilerplate words left over after removing the known phrases.
    """
    normalized = _normalize_transcript(text)
    if not normalized:
        return False
    words = normalized.split()
    if any(word in _PROTECTED_WORDS for word in words):
        return False
    remaining = f" {normalized} "
    matched = False
    for phrase in sorted(_BOILERPLATE_PHRASES, key=len, reverse=True):
        needle = f" {phrase} "
        while needle in remaining:
            matched = True
            remaining = remaining.replace(needle, " ")
    if not matched:
        return False
    return all(token in _BOILERPLATE_FILLER for token in remaining.split())


def is_hallucinated_transcript(text: str) -> bool:
    """Detect Whisper hallucinations: repetition loops or YouTube-caption boilerplate.

    Repetition loops such as 'වවවව...' or 'ʻɪʰɪʰɪʰ...' are flagged when a 1-3
    character unit repeats back-to-back at least 8 times, or when (for longer
    strings) one such unit dominates more than 70% of the characters. Transcripts
    that are entirely known YouTube-caption boilerplate (see
    is_boilerplate_transcript) are also flagged. Normal English commands are
    never flagged.
    """
    if is_boilerplate_transcript(text):
        return True
    compact = "".join(text.split()).lower()
    if len(compact) < _MIN_REPETITION_RUN:
        return False
    for unit_size in (1, 2, 3):
        if _max_consecutive_repeats(compact, unit_size) >= _MIN_REPETITION_RUN:
            return True
        if (
            len(compact) >= _MIN_DOMINANCE_LENGTH
            and _dominant_unit_share(compact, unit_size) > _REPETITION_DOMINANCE
        ):
            return True
    return False


def _segments_indicate_silence(segments: object) -> bool:
    """Return True when every Whisper segment looks like non-speech or a repetition loop."""
    if not isinstance(segments, Sequence) or isinstance(segments, (str, bytes)) or not segments:
        return False
    for segment in segments:
        if not isinstance(segment, Mapping):
            return False
        no_speech = segment.get("no_speech_prob")
        compression = segment.get("compression_ratio")
        high_no_speech = isinstance(no_speech, Real) and float(no_speech) >= NO_SPEECH_PROB_THRESHOLD
        high_compression = isinstance(compression, Real) and float(compression) >= COMPRESSION_RATIO_THRESHOLD
        if not (high_no_speech or high_compression):
            return False
    return True


def _supported_kwargs(func: Callable[..., Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Drop keyword arguments the callable cannot accept (e.g. narrow test fakes)."""
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return dict(kwargs)
    params = signature.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {
        key: value
        for key, value in kwargs.items()
        if key in params
        and params[key].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


class MlxWhisperSTT:
    """Primary local STT backend using mlx-whisper (lazy-imported for Apple Silicon)."""

    def __init__(
        self,
        model: str = "mlx-community/whisper-small-mlx",
        *,
        language: str | None = "en",
        importer: Callable[[str], Any] = importlib.import_module,
    ) -> None:
        self.model = model
        self.language = language
        self._importer = importer

    def transcribe(self, audio: AudioFrame) -> str:
        if not audio.pcm_bytes:
            return ""
        try:
            mlx_whisper = self._importer("mlx_whisper")
        except ImportError as exc:
            raise STTError(
                "mlx-whisper is not installed (install on Apple Silicon with: "
                "pip install 'pantherx-brain[voice]', or use --stt-backend whisper_cpp)."
            ) from exc

        wav_bytes = pcm_to_wav_bytes(audio)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            tmp.write(wav_bytes)
            tmp.flush()
            decode_kwargs: dict[str, Any] = {
                "condition_on_previous_text": False,
                "no_speech_threshold": NO_SPEECH_PROB_THRESHOLD,
            }
            if self.language:
                decode_kwargs["language"] = self.language
            decode_kwargs = _supported_kwargs(mlx_whisper.transcribe, decode_kwargs)
            try:
                result = mlx_whisper.transcribe(
                    tmp.name,
                    path_or_hf_repo=self.model,
                    **decode_kwargs,
                )
            except TypeError as type_exc:
                if not decode_kwargs:
                    raise STTError(f"mlx-whisper transcription failed: {type_exc}") from type_exc
                try:
                    # Older mlx-whisper builds or narrow fakes may reject the decoding kwargs.
                    result = mlx_whisper.transcribe(tmp.name, path_or_hf_repo=self.model)
                except Exception as exc:
                    raise STTError(f"mlx-whisper transcription failed: {exc}") from exc
            except Exception as exc:
                raise STTError(f"mlx-whisper transcription failed: {exc}") from exc

        if isinstance(result, dict):
            if _segments_indicate_silence(result.get("segments")):
                return ""
            text = str(result.get("text", "")).strip()
        else:
            text = str(result).strip()
        if is_hallucinated_transcript(text):
            return ""
        return text


class WhisperCppSTT:
    """Fallback local STT backend invoking the whisper.cpp CLI subprocess."""

    def __init__(
        self,
        *,
        binary: str = "whisper-cli",
        model_path: str | Path | None = None,
        timeout_seconds: float = 30.0,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.binary = binary
        self.model_path = str(model_path) if model_path is not None else None
        self.timeout_seconds = timeout_seconds
        self._runner = runner

    def transcribe(self, audio: AudioFrame) -> str:
        if not audio.pcm_bytes:
            return ""

        wav_bytes = pcm_to_wav_bytes(audio)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            tmp.write(wav_bytes)
            tmp.flush()
            cmd = [self.binary, "-f", tmp.name, "--no-timestamps"]
            if self.model_path:
                cmd.extend(["-m", self.model_path])

            try:
                completed = self._runner(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=self.timeout_seconds,
                )
            except FileNotFoundError as exc:
                raise STTError(
                    f"whisper.cpp binary {self.binary!r} not found on PATH."
                ) from exc
            except subprocess.SubprocessError as exc:
                raise STTError(f"whisper.cpp execution failed: {exc}") from exc

        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise STTError(f"whisper.cpp exited with code {completed.returncode}: {detail}")
        return completed.stdout.strip()


class FallbackSTT:
    """Tries a primary STT backend and falls back to a secondary backend on STTError."""

    def __init__(self, primary: SpeechToText, fallback: SpeechToText) -> None:
        self.primary = primary
        self.fallback = fallback

    def transcribe(self, audio: AudioFrame) -> str:
        try:
            return self.primary.transcribe(audio)
        except STTError:
            return self.fallback.transcribe(audio)


def create_stt(
    config: VoiceConfig,
    *,
    whisper_cpp_binary: str = "whisper-cli",
    whisper_cpp_model: str | None = None,
) -> SpeechToText:
    """Instantiate the configured local STT backend."""
    backend = config.stt_backend.strip().lower()
    if backend == "mlx_whisper":
        return MlxWhisperSTT(model=config.stt_model, language=config.stt_language)
    if backend == "whisper_cpp":
        return WhisperCppSTT(
            binary=whisper_cpp_binary,
            model_path=whisper_cpp_model or config.stt_model,
        )
    if backend == "auto":
        return FallbackSTT(
            primary=MlxWhisperSTT(model=config.stt_model, language=config.stt_language),
            fallback=WhisperCppSTT(
                binary=whisper_cpp_binary,
                model_path=whisper_cpp_model,
            ),
        )
    raise ValueError(f"Unsupported STT backend: {config.stt_backend!r}")
