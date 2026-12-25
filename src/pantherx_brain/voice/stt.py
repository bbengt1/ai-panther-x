from __future__ import annotations

import importlib
import io
import subprocess
import tempfile
import wave
from collections.abc import Callable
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


class MlxWhisperSTT:
    """Primary local STT backend using mlx-whisper (lazy-imported for Apple Silicon)."""

    def __init__(
        self,
        model: str = "mlx-community/whisper-small-mlx",
        *,
        importer: Callable[[str], Any] = importlib.import_module,
    ) -> None:
        self.model = model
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
            try:
                result = mlx_whisper.transcribe(tmp.name, path_or_hf_repo=self.model)
            except Exception as exc:
                raise STTError(f"mlx-whisper transcription failed: {exc}") from exc

        if isinstance(result, dict):
            return str(result.get("text", "")).strip()
        return str(result).strip()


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
        return MlxWhisperSTT(model=config.stt_model)
    if backend == "whisper_cpp":
        return WhisperCppSTT(
            binary=whisper_cpp_binary,
            model_path=whisper_cpp_model or config.stt_model,
        )
    if backend == "auto":
        return FallbackSTT(
            primary=MlxWhisperSTT(model=config.stt_model),
            fallback=WhisperCppSTT(
                binary=whisper_cpp_binary,
                model_path=whisper_cpp_model,
            ),
        )
    raise ValueError(f"Unsupported STT backend: {config.stt_backend!r}")
