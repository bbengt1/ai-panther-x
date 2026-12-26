from __future__ import annotations

import importlib
import logging
import re
import subprocess
import threading
from collections.abc import Callable
from typing import Any, Protocol

from ..config import VoiceConfig

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Split text into concise sentence chunks for lower time-to-first-audio."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    return parts or [cleaned]


class TTSError(RuntimeError):
    """Raised when local text-to-speech synthesis or playback fails."""


class TextToSpeech(Protocol):
    def speak(self, text: str) -> None: ...


class MacOSSayTTS:
    """Day-one local TTS backend backed by macOS 'say'."""

    def __init__(
        self,
        *,
        voice: str | None = None,
        rate_wpm: int | None = None,
        binary: str = "say",
        timeout_seconds: float = 30.0,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.voice = voice
        self.rate_wpm = rate_wpm
        self.binary = binary
        self.timeout_seconds = timeout_seconds
        self._runner = runner
        self._process: subprocess.Popen[str] | None = None
        self._stop_requested = threading.Event()

    def stop(self) -> None:
        """Best-effort immediate cancellation of in-progress speech."""
        self._stop_requested.set()
        proc = self._process
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def speak(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        cmd = [self.binary]
        if self.voice:
            cmd.extend(["-v", self.voice])
        if self.rate_wpm is not None:
            cmd.extend(["-r", str(self.rate_wpm)])
        cmd.append(cleaned)

        self._stop_requested.clear()
        if self._runner is subprocess.run:
            self._speak_cancellable(cmd)
            return
        try:
            completed = self._runner(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=self.timeout_seconds,
            )
        except FileNotFoundError as exc:
            raise TTSError(f"macOS say binary {self.binary!r} is not available on this system.") from exc
        except subprocess.SubprocessError as exc:
            raise TTSError(f"macOS say execution failed: {exc}") from exc

        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise TTSError(f"macOS say exited with code {completed.returncode}: {detail}")

    def _speak_cancellable(self, cmd: list[str]) -> None:
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except FileNotFoundError as exc:
            raise TTSError(f"macOS say binary {self.binary!r} is not available on this system.") from exc
        except OSError as exc:
            raise TTSError(f"macOS say execution failed: {exc}") from exc
        self._process = proc
        try:
            _stdout, stderr = proc.communicate(timeout=self.timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            proc.communicate()
            raise TTSError(f"macOS say execution failed: {exc}") from exc
        finally:
            self._process = None
        if self._stop_requested.is_set():
            return
        if proc.returncode != 0:
            detail = (stderr or _stdout or "").strip()
            raise TTSError(f"macOS say exited with code {proc.returncode}: {detail}")


class KokoroTTS:
    """Local neural TTS backed by Kokoro with sentence chunking and optional fallback."""

    def __init__(
        self,
        *,
        voice: str = "af_heart",
        lang_code: str = "a",
        speed: float = 1.0,
        sample_rate_hz: int = 24000,
        chunk_sentences: bool = True,
        importer: Callable[[str], Any] = importlib.import_module,
        fallback: TextToSpeech | None = None,
    ) -> None:
        self.voice = voice
        self.lang_code = lang_code
        self.speed = speed
        self.sample_rate_hz = sample_rate_hz
        self.chunk_sentences = chunk_sentences
        self._importer = importer
        self._fallback = fallback
        self._pipeline: Any = None
        self._stop_requested = threading.Event()
        self._sd: Any = None

    def stop(self) -> None:
        """Best-effort immediate cancellation of in-progress speech."""
        self._stop_requested.set()
        sd = self._sd
        if sd is not None:
            try:
                sd.stop()
            except Exception:
                pass
        fallback_stop = getattr(self._fallback, "stop", None)
        if callable(fallback_stop):
            try:
                fallback_stop()
            except Exception:
                pass

    def _speak_with_fallback(self, cleaned: str, reason: Exception) -> None:
        if self._fallback is None:
            raise TTSError(str(reason)) from reason
        logger.warning(
            "Kokoro TTS unavailable (%s); falling back to %s",
            reason,
            type(self._fallback).__name__,
        )
        if self._stop_requested.is_set():
            return
        self._fallback.speak(cleaned)

    def speak(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        try:
            kokoro = self._importer("kokoro")
            sd = self._importer("sounddevice")
        except ImportError as exc:
            if self._fallback is not None:
                self._speak_with_fallback(cleaned, exc)
                return
            raise TTSError(
                "Kokoro TTS requires optional 'kokoro' and 'sounddevice' packages."
            ) from exc

        try:
            if self._pipeline is None:
                self._pipeline = kokoro.KPipeline(lang_code=self.lang_code)

            self._sd = sd
            self._stop_requested.clear()
            chunks = split_sentences(cleaned) if self.chunk_sentences else [cleaned]
            for chunk in chunks:
                if self._stop_requested.is_set():
                    return
                try:
                    stream = self._pipeline(chunk, voice=self.voice, speed=self.speed)
                except TypeError:
                    stream = self._pipeline(chunk, voice=self.voice)
                for _graphemes, _phonemes, audio in stream:
                    if self._stop_requested.is_set():
                        return
                    sd.play(audio, samplerate=self.sample_rate_hz)
                    sd.wait()
        except Exception as exc:
            if self._fallback is not None:
                self._speak_with_fallback(cleaned, exc)
                return
            raise TTSError(f"Kokoro TTS playback failed: {exc}") from exc


class PiperTTS:
    """Local neural TTS fallback hook backed by the Piper CLI binary."""

    def __init__(
        self,
        *,
        binary: str = "piper",
        model_path: str | None = None,
        output_file: str | None = None,
        timeout_seconds: float = 30.0,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.binary = binary
        self.model_path = model_path
        self.output_file = output_file
        self.timeout_seconds = timeout_seconds
        self._runner = runner

    def speak(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        cmd = [self.binary]
        if self.model_path:
            cmd.extend(["--model", self.model_path])
        if self.output_file:
            cmd.extend(["--output_file", self.output_file])

        try:
            completed = self._runner(
                cmd,
                input=cleaned,
                capture_output=True,
                text=True,
                check=False,
                timeout=self.timeout_seconds,
            )
        except FileNotFoundError as exc:
            raise TTSError(f"Piper binary {self.binary!r} not found on PATH.") from exc
        except subprocess.SubprocessError as exc:
            raise TTSError(f"Piper execution failed: {exc}") from exc

        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise TTSError(f"Piper exited with code {completed.returncode}: {detail}")


class NullTTS:
    """No-op TTS backend for headless or silent runs."""

    def speak(self, text: str) -> None:
        return None


class RecordingTTS:
    """In-memory TTS backend that records spoken utterances for tests."""

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self.spoken.append(cleaned)


def create_tts(
    config: VoiceConfig,
    *,
    piper_binary: str = "piper",
    piper_model: str | None = None,
    kokoro_fallback: TextToSpeech | None = None,
) -> TextToSpeech:
    """Instantiate the configured local TTS backend."""
    backend = config.tts_backend.strip().lower()
    if backend == "say":
        return MacOSSayTTS(voice=config.tts_voice)
    if backend == "kokoro":
        fallback = (
            kokoro_fallback
            if kokoro_fallback is not None
            else MacOSSayTTS(voice=config.tts_voice)
        )
        return KokoroTTS(voice=config.tts_voice or "af_heart", fallback=fallback)
    if backend == "piper":
        return PiperTTS(binary=piper_binary, model_path=piper_model or config.tts_voice)
    if backend in {"null", "none"}:
        return NullTTS()
    raise ValueError(f"Unsupported TTS backend: {config.tts_backend!r}")
