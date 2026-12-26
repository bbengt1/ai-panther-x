from __future__ import annotations

import signal
import struct
import threading
from collections.abc import Iterator
from pathlib import Path

from pantherx_brain.cli import build_brain
from pantherx_brain.config import BrainConfig, VoiceConfig
from pantherx_brain.poc import PoCRuntime, run_poc
from pantherx_brain.voice.capture import (
    AudioFrame,
    SoundDeviceAudioCapture,
    collect_vad_utterance,
)
from pantherx_brain.voice.loop import VoiceLoop
from pantherx_brain.voice.tts import RecordingTTS


def test_collect_vad_utterance_exits_immediately_on_stop_event() -> None:
    stop_event = threading.Event()
    loud = struct.pack("<1600h", *([3000] * 1600))
    yielded = 0

    def _infinite_chunks() -> Iterator[bytes]:
        nonlocal yielded
        while True:
            yielded += 1
            if yielded == 3:
                stop_event.set()
            yield loud

    result = collect_vad_utterance(
        _infinite_chunks(),
        threshold=0.005,
        chunk_ms=100,
        max_seconds=10.0,
        stop_event=stop_event,
    )
    assert result == b""
    assert yielded == 3


def test_sounddevice_capture_skips_backend_when_stop_event_is_set() -> None:
    stop_event = threading.Event()
    stop_event.set()
    imported = False

    def _fail_import(name: str) -> object:
        nonlocal imported
        imported = True
        raise AssertionError(f"Should not import {name} after stop_event is set")

    capture = SoundDeviceAudioCapture(
        VoiceConfig(wake_mode="wake_word"),
        importer=_fail_import,
        stop_event=stop_event,
    )
    frame = capture.capture_utterance()
    assert frame.pcm_bytes == b""
    assert imported is False


def test_voice_loop_run_once_exits_immediately_on_stop_event(tmp_path: Path) -> None:
    stop_event = threading.Event()
    stop_event.set()
    cfg = BrainConfig(database_path=tmp_path / "stop_test.db")
    brain, _ = build_brain(config=cfg)

    class _FailCapture:
        def capture_utterance(self) -> AudioFrame:
            raise AssertionError("capture_utterance should not be called when stop_event is set")

    class _FailSTT:
        def transcribe(self, frame: AudioFrame) -> str:
            _ = frame
            raise AssertionError("transcribe should not be called when stop_event is set")

    loop = VoiceLoop(
        brain=brain,
        capture=_FailCapture(),
        stt=_FailSTT(),
        tts=RecordingTTS(),
        stop_event=stop_event,
    )
    result = loop.run_once()
    assert result.ignored is True
    assert result.transcript == ""


def test_poc_runtime_request_stop_halts_run_voice(tmp_path: Path) -> None:
    cfg = BrainConfig(database_path=tmp_path / "poc_stop.db")

    class _BlockingCapture:
        def __init__(self, runtime_ref: list[PoCRuntime]) -> None:
            self._runtime_ref = runtime_ref

        def capture_utterance(self) -> AudioFrame:
            self._runtime_ref[0].request_stop()
            return AudioFrame(pcm_bytes=b"", sample_rate_hz=16000)

    class _NoopSTT:
        def transcribe(self, frame: AudioFrame) -> str:
            _ = frame
            return ""

    ref: list[PoCRuntime] = []
    runtime = PoCRuntime(
        config=cfg,
        sim_vision=True,
        enable_dashboard=False,
        audio_capture=_BlockingCapture(ref),
        stt=_NoopSTT(),
        tts=RecordingTTS(),
    )
    ref.append(runtime)
    with runtime:
        code = runtime.run_voice()
    assert code == 0


def test_run_poc_restores_signal_handlers(tmp_path: Path) -> None:
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    cfg = BrainConfig(database_path=tmp_path / "poc_signals.db")
    code = run_poc(
        config=cfg,
        sim_vision=True,
        enable_dashboard=False,
        max_turns=0,
    )
    assert code == 0
    assert signal.getsignal(signal.SIGINT) == prev_sigint
    assert signal.getsignal(signal.SIGTERM) == prev_sigterm


def test_sounddevice_capture_abort_calls_active_stream_abort() -> None:
    aborted = threading.Event()
    started = threading.Event()
    stop_event = threading.Event()

    class _FakeStream:
        def __enter__(self) -> _FakeStream:
            started.set()
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self, _frames: int) -> tuple[bytes, bool]:
            aborted.wait(timeout=2.0)
            raise RuntimeError("stream aborted")

        def abort(self) -> None:
            aborted.set()

    class _FakeSD:
        def query_devices(self) -> list[dict[str, object]]:
            return []

        def RawInputStream(self, **_kwargs: object) -> _FakeStream:  # noqa: N802
            return _FakeStream()

    def _fake_import(name: str) -> object:
        if name == "sounddevice":
            return _FakeSD()
        return object()

    capture = SoundDeviceAudioCapture(
        VoiceConfig(wake_mode="wake_word", silence_rms_threshold=0.005),
        importer=_fake_import,
        stop_event=stop_event,
    )
    results: list[AudioFrame] = []
    t = threading.Thread(target=lambda: results.append(capture.capture_utterance()), daemon=True)
    t.start()
    assert started.wait(timeout=1.0)
    stop_event.set()
    capture.abort()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert aborted.is_set()
    assert len(results) == 1
    assert results[0].pcm_bytes == b""
