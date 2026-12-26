from __future__ import annotations

import struct
import threading
from pathlib import Path

import pytest

from pantherx_brain.brain import BrainService
from pantherx_brain.cli import build_brain
from pantherx_brain.config import BrainConfig, VoiceConfig
from pantherx_brain.models import RobotMode
from pantherx_brain.voice.capture import AudioFrame
from pantherx_brain.voice.loop import VoiceLoop, is_likely_self_echo
from pantherx_brain.voice.tts import RecordingTTS


def _loud_pcm(duration_s: float = 0.2, sample_rate: int = 16000, amplitude: int = 4000) -> bytes:
    samples = int(duration_s * sample_rate)
    return struct.pack(f"<{samples}h", *([amplitude] * samples))


class _SeqCapture:
    def __init__(self, frames: list[AudioFrame]) -> None:
        self._frames = list(frames)

    def capture_utterance(self) -> AudioFrame:
        return self._frames.pop(0)


class _LiveSeqCapture(_SeqCapture):
    is_live_microphone: bool = True


class _SeqSTT:
    def __init__(self, transcripts: list[str]) -> None:
        self._transcripts = list(transcripts)

    def transcribe(self, frame: AudioFrame) -> str:
        _ = frame
        return self._transcripts.pop(0)


def _make_brain(tmp_path: Path, **voice_kwargs: object) -> BrainService:
    voice_cfg = VoiceConfig(wake_mode="wake_word", silence_rms_threshold=0.005, **voice_kwargs)  # type: ignore[arg-type]
    cfg = BrainConfig(
        robot_name="Panther",
        database_path=tmp_path / "echo_test.db",
        voice=voice_cfg,
    )
    brain, _ = build_brain(config=cfg)
    return brain


def test_is_likely_self_echo_catches_whisper_mangled_timer_announcement() -> None:
    spoken = ["Your 1 minute timer is done."]
    # Real MacBook trace where Whisper heard "one-hook" instead of "1 minute".
    assert is_likely_self_echo("Your one-hook timer timer is done.", spoken) is True
    assert is_likely_self_echo("timer is done", spoken) is True


def test_is_likely_self_echo_never_blocks_safety_stop() -> None:
    spoken = ["Emergency stop executed.", "Stop and freeze right now."]
    assert is_likely_self_echo("stop", spoken) is False
    assert is_likely_self_echo("Panther stop", spoken) is False
    assert is_likely_self_echo("freeze", spoken) is False
    assert is_likely_self_echo("halt", spoken) is False


def test_is_likely_self_echo_allows_distinct_user_command() -> None:
    spoken = ["Your 1 minute timer is done."]
    assert is_likely_self_echo("Panther, shake paw", spoken) is False
    assert is_likely_self_echo("Panther, what time is it?", spoken) is False


def test_voice_loop_drops_self_echo_even_with_wake_word(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    now = [100.0]
    brain = _make_brain(tmp_path, echo_guard_seconds=1.5)
    tts = RecordingTTS()
    pcm = _loud_pcm()
    capture = _SeqCapture([AudioFrame(pcm_bytes=pcm, sample_rate_hz=16000)])
    # Panther says its own name proactively; mic hears it back 0.2s later.
    stt = _SeqSTT(["Panther is ready and watching."])
    loop = VoiceLoop(
        brain=brain,
        capture=capture,
        stt=stt,
        tts=tts,
        debug_audio=True,
        clock=lambda: now[0],
    )

    brain.enqueue_proactive_event(
        kind="greeting",
        text="Panther is ready and watching.",
        source="test",
    )
    loop.dispatch_proactive_events(background=False)
    now[0] += 0.2

    result = loop.run_once()
    assert result.ignored is True
    assert result.response is None
    assert len(tts.spoken) == 1  # Did not reply to itself!
    captured = capsys.readouterr()
    assert "echo=yes" in captured.out


def test_voice_loop_allows_stop_barge_in_during_active_proactive_tts(tmp_path: Path) -> None:
    brain = _make_brain(tmp_path, echo_guard_seconds=2.0)
    started = threading.Event()
    release = threading.Event()

    class BlockingTTS(RecordingTTS):
        def speak(self, text: str) -> None:
            self.spoken.append(text)
            started.set()
            release.wait(timeout=2.0)

        def stop(self) -> None:
            release.set()

    tts = BlockingTTS()
    capture = _SeqCapture([AudioFrame(pcm_bytes=_loud_pcm(), sample_rate_hz=16000)])
    stt = _SeqSTT(["stop"])
    loop = VoiceLoop(brain=brain, capture=capture, stt=stt, tts=tts)

    brain.enqueue_proactive_event(
        kind="timer",
        text="Your 1 minute timer is done. Stop and check it.",
        source="test",
    )
    loop.dispatch_proactive_events(background=True)
    assert started.wait(timeout=1.0)

    result = loop.run_once()
    loop.wait_for_proactive_speech(timeout=1.0)
    assert result.ignored is False
    assert result.response is not None
    assert result.response.state.mode == RobotMode.STOPPED


def test_voice_loop_expires_echo_guard_after_window(tmp_path: Path) -> None:
    now = [10.0]
    brain = _make_brain(tmp_path, echo_guard_seconds=1.0)
    tts = RecordingTTS()
    capture = _SeqCapture([AudioFrame(pcm_bytes=_loud_pcm(), sample_rate_hz=16000)])
    stt = _SeqSTT(["Panther, standing by."])
    loop = VoiceLoop(
        brain=brain,
        capture=capture,
        stt=stt,
        tts=tts,
        clock=lambda: now[0],
    )

    brain.enqueue_proactive_event(
        kind="status",
        text="Panther, standing by.",
        source="test",
    )
    loop.dispatch_proactive_events(background=False)
    # Advance past the 1.0s echo guard window.
    now[0] += 2.0

    result = loop.run_once()
    assert result.ignored is False
    assert result.response is not None


def test_post_tts_cooldown_only_applies_to_live_microphones(tmp_path: Path) -> None:
    now = [50.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    brain = _make_brain(tmp_path, post_tts_cooldown_seconds=0.35)
    tts = RecordingTTS()
    live_cap = _LiveSeqCapture([AudioFrame(pcm_bytes=b"", sample_rate_hz=16000)])
    loop_live = VoiceLoop(
        brain=brain,
        capture=live_cap,
        stt=_SeqSTT([]),
        tts=tts,
        clock=lambda: now[0],
        sleep=fake_sleep,
    )
    brain.enqueue_proactive_event(kind="timer", text="Timer done.", source="test")
    loop_live.dispatch_proactive_events(background=False)
    now[0] += 0.10
    loop_live.run_once()
    assert len(sleeps) == 1
    assert abs(sleeps[0] - 0.25) < 1e-6

    # Non-live captures never sleep.
    sleeps.clear()
    mock_cap = _SeqCapture([AudioFrame(pcm_bytes=b"", sample_rate_hz=16000)])
    loop_mock = VoiceLoop(
        brain=brain,
        capture=mock_cap,
        stt=_SeqSTT([]),
        tts=tts,
        clock=lambda: now[0],
        sleep=fake_sleep,
    )
    brain.enqueue_proactive_event(kind="timer", text="Timer done again.", source="test")
    loop_mock.dispatch_proactive_events(background=False)
    loop_mock.run_once()
    assert sleeps == []
