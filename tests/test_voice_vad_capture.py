from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pantherx_brain.cli import build_brain
from pantherx_brain.config import BrainConfig, VoiceConfig
from pantherx_brain.voice.capture import (
    AudioFrame,
    SoundDeviceAudioCapture,
    collect_vad_utterance,
)
from pantherx_brain.voice.loop import VoiceLoop
from pantherx_brain.voice.tts import RecordingTTS

RATE = 16000
CHUNK_SAMPLES = 1600  # 100 ms at 16 kHz


def _chunk(amplitude: int, samples: int = CHUNK_SAMPLES) -> bytes:
    return b"".join(
        int(amplitude if i % 2 == 0 else -amplitude).to_bytes(2, "little", signed=True)
        for i in range(samples)
    )


QUIET = _chunk(0)
LOUD = _chunk(3000)
THRESHOLD = 0.005


def _seconds(pcm: bytes) -> float:
    return len(pcm) / 2 / RATE


class _CountingChunks:
    """Iterable of chunks that records how many were consumed."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.consumed = 0

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._chunks:
            self.consumed += 1
            yield chunk


def _collect(chunks: Any, **kwargs: Any) -> bytes:
    params: dict[str, Any] = {
        "threshold": THRESHOLD,
        "chunk_ms": 100,
        "pre_roll_seconds": 0.5,
        "silence_seconds": 0.8,
        "max_seconds": 10.0,
        "idle_timeout_seconds": 1.0,
    }
    params.update(kwargs)
    return collect_vad_utterance(chunks, **params)


# --- config defaults ---------------------------------------------------------


def test_voice_config_vad_defaults() -> None:
    cfg = VoiceConfig()
    assert cfg.vad_enabled is True
    assert cfg.vad_chunk_ms == 100
    assert cfg.vad_pre_roll_seconds == 0.5
    assert cfg.vad_silence_seconds == 0.8
    assert cfg.vad_max_seconds == 10.0
    assert cfg.vad_idle_timeout_seconds == 1.0


# --- collector ---------------------------------------------------------------


def test_pre_roll_preserves_audio_before_trigger() -> None:
    # Distinct quiet pre-roll markers (all below threshold) so we can see which survive.
    markers = [_chunk(100 + i) for i in range(8)]  # 0.8 s of quiet history
    result = _collect([*markers, LOUD, LOUD, *([QUIET] * 8)])
    # Only the last 0.5 s (5 chunks) of pre-roll is kept, then the trigger chunk.
    assert result.startswith(b"".join(markers[3:]))
    assert not result.startswith(b"".join(markers[2:]))
    assert result == b"".join([*markers[3:], LOUD, LOUD, *([QUIET] * 8)])


def test_short_utterance_ends_after_trailing_silence() -> None:
    stream = _CountingChunks([LOUD] * 3 + [QUIET] * 40)  # "stop" ~0.3 s
    result = _collect(stream)
    assert _seconds(result) == pytest.approx(1.1)
    assert stream.consumed == 11  # 3 speech + 8 silence chunks, not a 4 s window


def test_long_sentence_captured_as_one_unbroken_utterance() -> None:
    speech = [LOUD] * 55  # 5.5 s continuous speech
    result = _collect([QUIET] * 5 + speech + [QUIET] * 20)
    assert result == b"".join([QUIET] * 5 + speech + [QUIET] * 8)
    assert _seconds(result) == pytest.approx(6.8)


def test_pause_shorter_than_silence_window_does_not_split_utterance() -> None:
    # 0.5 s pause mid-sentence (< 0.8 s) must not end the utterance.
    result = _collect([LOUD] * 10 + [QUIET] * 5 + [LOUD] * 10 + [QUIET] * 10)
    assert result == b"".join([LOUD] * 10 + [QUIET] * 5 + [LOUD] * 10 + [QUIET] * 8)


def test_max_duration_cap_terminates_continuous_speech() -> None:
    stream = _CountingChunks([LOUD] * 500)
    result = _collect(stream)
    assert _seconds(result) == pytest.approx(10.0)
    assert stream.consumed == 100


def test_idle_timeout_returns_empty_bytes() -> None:
    stream = _CountingChunks([QUIET] * 50)
    assert _collect(stream) == b""
    assert stream.consumed == 10  # 1.0 s of 100 ms chunks


def test_exhausted_stream_without_speech_returns_empty() -> None:
    assert _collect([QUIET] * 3) == b""


# --- SoundDeviceAudioCapture integration (mocked backends) -------------------


class _FakeRawStream:
    def __init__(self, chunks: list[bytes], kwargs: dict[str, Any]) -> None:
        self._chunks = list(chunks)
        self.kwargs = kwargs
        self.reads = 0
        self.closed = False

    def __enter__(self) -> _FakeRawStream:
        return self

    def __exit__(self, *exc: object) -> None:
        self.closed = True

    def read(self, frames: int) -> tuple[bytes, bool]:
        self.reads += 1
        if not self._chunks:
            return QUIET, False
        return self._chunks.pop(0), False


def _fake_backends(chunks: list[bytes]) -> tuple[Any, dict[str, Any]]:
    state: dict[str, Any] = {"rec_calls": 0, "streams": [], "raw_kwargs": []}

    class FakeArray:
        def tobytes(self) -> bytes:
            return b"\x01\x00" * 10

    fake_np = SimpleNamespace(asarray=lambda data, dtype="int16": FakeArray())

    def fake_rec(frames: int, **kwargs: Any) -> list[int]:
        state["rec_calls"] += 1
        state["rec_frames"] = frames
        return [1]

    def fake_raw(**kwargs: Any) -> _FakeRawStream:
        state["raw_kwargs"].append(kwargs)
        stream = _FakeRawStream(chunks, kwargs)
        state["streams"].append(stream)
        return stream

    fake_sd = SimpleNamespace(
        query_devices=lambda: [],
        rec=fake_rec,
        wait=lambda: None,
        RawInputStream=fake_raw,
    )

    def importer(name: str) -> Any:
        return {"numpy": fake_np, "sounddevice": fake_sd}[name]

    return importer, state


def test_wake_word_mode_uses_vad_stream() -> None:
    importer, state = _fake_backends([QUIET] * 2 + [LOUD] * 3 + [QUIET] * 20)
    cfg = VoiceConfig(wake_mode="wake_word")
    capture = SoundDeviceAudioCapture(cfg, importer=importer)
    assert capture.uses_vad() is True
    frame = capture.capture_utterance()
    assert state["rec_calls"] == 0
    assert state["raw_kwargs"][0]["blocksize"] == 1600
    assert state["raw_kwargs"][0]["dtype"] == "int16"
    assert state["raw_kwargs"][0]["samplerate"] == 16000
    assert _seconds(frame.pcm_bytes) == pytest.approx(0.2 + 0.3 + 0.8)
    assert state["streams"][0].closed is True


def test_wake_word_idle_returns_empty_frame() -> None:
    importer, state = _fake_backends([QUIET] * 30)
    capture = SoundDeviceAudioCapture(VoiceConfig(wake_mode="wake_word"), importer=importer)
    frame = capture.capture_utterance()
    assert frame.pcm_bytes == b""
    assert state["streams"][0].reads == 10


@pytest.mark.parametrize(
    ("cfg", "vad_enabled"),
    [
        (VoiceConfig(wake_mode="push_to_talk"), None),
        (VoiceConfig(wake_mode="wake_word", vad_enabled=False), None),
        (VoiceConfig(wake_mode="wake_word"), False),
        (VoiceConfig(wake_mode="wake_word", silence_rms_threshold=0.0), None),
    ],
)
def test_fixed_window_fallback(cfg: VoiceConfig, vad_enabled: bool | None) -> None:
    importer, state = _fake_backends([LOUD] * 5)
    kwargs: dict[str, Any] = {} if vad_enabled is None else {"vad_enabled": vad_enabled}
    capture = SoundDeviceAudioCapture(
        cfg,
        duration_seconds=4.0,
        wait_for_trigger=lambda: None,
        importer=importer,
        **kwargs,
    )
    assert capture.uses_vad() is False
    frame = capture.capture_utterance()
    assert state["rec_calls"] == 1
    assert state["rec_frames"] == 64000
    assert state["raw_kwargs"] == []
    assert frame.pcm_bytes == b"\x01\x00" * 10


# --- VoiceLoop idle ticks ----------------------------------------------------


class _CountingSTT:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, audio: AudioFrame) -> str:
        self.calls += 1
        return "Panther, hello"


def test_empty_idle_frame_skips_stt_and_is_ignored(tmp_path: Path) -> None:
    brain, _ = build_brain(
        config=BrainConfig(
            database_path=tmp_path / "idle.db",
            voice=VoiceConfig(wake_mode="wake_word"),
        )
    )
    stt = _CountingSTT()

    class _EmptyCapture:
        def capture_utterance(self) -> AudioFrame:
            return AudioFrame(pcm_bytes=b"")

    loop = VoiceLoop(brain, _EmptyCapture(), stt, RecordingTTS())
    turn = loop.run_once()
    assert turn.ignored is True
    assert stt.calls == 0


def test_idle_ticks_drain_due_timer_promptly(tmp_path: Path) -> None:
    brain, _ = build_brain(
        config=BrainConfig(
            database_path=tmp_path / "timer.db",
            voice=VoiceConfig(wake_mode="wake_word"),
        )
    )
    importer, _state = _fake_backends([])  # endless quiet -> idle ticks
    capture = SoundDeviceAudioCapture(brain.config.voice, importer=importer)
    tts = RecordingTTS()
    loop = VoiceLoop(brain, capture, _CountingSTT(), tts)
    brain.enqueue_proactive_event(kind="timer_due", text="Your tea timer is done.")
    loop.run(max_turns=1)
    loop.wait_for_proactive_speech(timeout=2.0)
    assert tts.spoken == ["Your tea timer is done."]


def test_debug_audio_reports_utterance_duration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    brain, _ = build_brain(config=BrainConfig(database_path=tmp_path / "dbg.db"))

    class _Capture:
        def capture_utterance(self) -> AudioFrame:
            return AudioFrame(pcm_bytes=LOUD * 15)

    loop = VoiceLoop(brain, _Capture(), _CountingSTT(), RecordingTTS(), debug_audio=True)
    loop.run_once()
    out = capsys.readouterr().out
    assert "[debug-audio]" in out
    assert "duration_s=1.50" in out


# --- zero optional-dependency import leaks -----------------------------------


def test_vad_capture_import_does_not_load_optional_dependencies() -> None:
    code = (
        "import sys\n"
        "import pantherx_brain.voice.capture as c\n"
        "from pantherx_brain.config import VoiceConfig\n"
        "assert c.collect_vad_utterance([], threshold=0.005) == b''\n"
        "cap = c.SoundDeviceAudioCapture(VoiceConfig(wake_mode='wake_word'))\n"
        "assert cap.uses_vad() is True\n"
        "import pantherx_brain.voice.loop\n"
        "import pantherx_brain.poc\n"
        "import pantherx_brain.cli\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'sounddevice' not in sys.modules\n"
        "assert 'mlx_whisper' not in sys.modules\n"
    )
    src = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": src, "PATH": "/usr/bin:/bin"},
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
