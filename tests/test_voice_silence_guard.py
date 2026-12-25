from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pantherx_brain.cli import build_brain
from pantherx_brain.config import VoiceConfig
from pantherx_brain.voice import (
    AudioFrame,
    MlxWhisperSTT,
    RecordingTTS,
    ScriptedAudioCapture,
    VoiceLoop,
    compute_pcm16_peak_rms,
    compute_pcm16_rms,
    create_stt,
    is_silent_audio,
)
from pantherx_brain.voice.stt import is_hallucinated_transcript


def _pcm16(samples: list[int]) -> bytes:
    return b"".join(int(s).to_bytes(2, "little", signed=True) for s in samples)


def _tone(amplitude: int, count: int = 1600) -> bytes:
    return _pcm16([amplitude if i % 2 == 0 else -amplitude for i in range(count)])


class _CountingSTT:
    def __init__(self, transcript: str) -> None:
        self.transcript = transcript
        self.calls = 0

    def transcribe(self, audio: AudioFrame) -> str:
        self.calls += 1
        return self.transcript


# --- RMS helpers -----------------------------------------------------------


def test_compute_pcm16_rms_silence_noise_and_speech() -> None:
    assert compute_pcm16_rms(b"") == 0.0
    assert compute_pcm16_rms(b"\x01") == 0.0  # odd byte length
    assert compute_pcm16_rms(b"\x00\x00" * 1600) == 0.0

    room_noise = compute_pcm16_rms(_tone(60))  # ~0.0018
    assert 0.0 < room_noise < 0.008

    speech = compute_pcm16_rms(_tone(3000))  # ~0.09
    assert 0.05 < speech < 0.2

    assert compute_pcm16_rms(_pcm16([-32768])) == pytest.approx(1.0)
    assert compute_pcm16_rms(b"\x01\x02") == pytest.approx(513 / 32768)


def test_is_silent_audio_threshold_behavior() -> None:
    silent = AudioFrame(pcm_bytes=b"\x00\x00" * 1600)
    noise = AudioFrame(pcm_bytes=_tone(60))
    speech = AudioFrame(pcm_bytes=_tone(3000))

    assert is_silent_audio(silent) is True
    assert is_silent_audio(noise) is True
    assert is_silent_audio(speech) is False
    # threshold 0.0 disables gating
    assert is_silent_audio(silent, threshold=0.0) is False
    # synthetic non-zero fixtures stay above the default gate
    assert is_silent_audio(AudioFrame(pcm_bytes=b"\x01\x02")) is False
    assert is_silent_audio(AudioFrame(pcm_bytes=b"\x00\x01\x02\x03" * 40)) is False


def test_voice_config_silence_and_language_defaults() -> None:
    cfg = VoiceConfig()
    assert cfg.silence_rms_threshold == 0.005
    assert cfg.stt_language == "en"
    stt = create_stt(VoiceConfig(stt_backend="mlx_whisper", stt_language="en"))
    assert isinstance(stt, MlxWhisperSTT)
    assert stt.language == "en"


# --- VoiceLoop gate --------------------------------------------------------


def test_voice_loop_skips_stt_on_silent_frames(tmp_path: Path) -> None:
    brain, _ = build_brain(database_path=tmp_path / "silent.db")
    stt = _CountingSTT("Panther, stand")
    loop = VoiceLoop(
        brain=brain,
        capture=ScriptedAudioCapture(
            [
                AudioFrame(pcm_bytes=b"\x00\x00" * 1600),
                AudioFrame(pcm_bytes=_tone(60)),
                AudioFrame(pcm_bytes=_tone(3000)),
            ]
        ),
        stt=stt,
        tts=RecordingTTS(),
    )

    t1 = loop.run_once()
    assert t1.ignored is True and t1.transcript == ""
    t2 = loop.run_once()
    assert t2.ignored is True and t2.transcript == ""
    assert stt.calls == 0

    t3 = loop.run_once()
    assert stt.calls == 1
    assert t3.ignored is False


def test_voice_loop_silence_gate_can_be_disabled(tmp_path: Path) -> None:
    brain, _ = build_brain(database_path=tmp_path / "nogate.db")
    brain.config.voice.silence_rms_threshold = 0.0
    stt = _CountingSTT("Panther, stand")
    loop = VoiceLoop(
        brain=brain,
        capture=ScriptedAudioCapture([AudioFrame(pcm_bytes=b"\x00\x00" * 1600)]),
        stt=stt,
        tts=RecordingTTS(),
    )
    turn = loop.run_once()
    assert stt.calls == 1
    assert turn.ignored is False


# --- MlxWhisperSTT guards --------------------------------------------------


def _mlx_with(fake: Any) -> MlxWhisperSTT:
    return MlxWhisperSTT(importer=lambda _name: SimpleNamespace(transcribe=fake))


def test_mlx_whisper_passes_language_and_decoding_guards() -> None:
    seen: dict[str, Any] = {}

    def fake_transcribe(path: str, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"text": "Panther, stand", "segments": [{"no_speech_prob": 0.01, "compression_ratio": 1.2}]}

    stt = _mlx_with(fake_transcribe)
    assert stt.transcribe(AudioFrame(pcm_bytes=_tone(3000))) == "Panther, stand"
    assert seen["language"] == "en"
    assert seen["condition_on_previous_text"] is False
    assert seen["no_speech_threshold"] == 0.85
    assert seen["path_or_hf_repo"] == "mlx-community/whisper-small-mlx"


def test_mlx_whisper_works_with_narrow_fake_signature() -> None:
    def fake_transcribe(path: str, *, path_or_hf_repo: str) -> dict[str, str]:
        return {"text": "stop"}

    assert _mlx_with(fake_transcribe).transcribe(AudioFrame(pcm_bytes=_tone(3000))) == "stop"


def test_mlx_whisper_language_none_allows_auto_detect() -> None:
    seen: dict[str, Any] = {}

    def fake_transcribe(path: str, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"text": "hello"}

    stt = MlxWhisperSTT(language=None, importer=lambda _n: SimpleNamespace(transcribe=fake_transcribe))
    assert stt.transcribe(AudioFrame(pcm_bytes=_tone(3000))) == "hello"
    assert "language" not in seen


@pytest.mark.parametrize(
    "segments",
    [
        [{"no_speech_prob": 0.91, "compression_ratio": 1.0}],
        [{"no_speech_prob": 0.1, "compression_ratio": 2.9}],
        [
            {"no_speech_prob": 0.9, "compression_ratio": 1.1},
            {"no_speech_prob": 0.2, "compression_ratio": 2.5},
        ],
    ],
)
def test_mlx_whisper_filters_no_speech_and_compression_segments(segments: list[dict[str, float]]) -> None:
    def fake_transcribe(path: str, **kwargs: Any) -> dict[str, Any]:
        return {"text": "Thank you.", "segments": segments}

    assert _mlx_with(fake_transcribe).transcribe(AudioFrame(pcm_bytes=_tone(3000))) == ""


def test_mlx_whisper_keeps_speech_when_some_segment_is_confident() -> None:
    def fake_transcribe(path: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "text": "Panther, sit",
            "segments": [
                {"no_speech_prob": 0.8, "compression_ratio": 1.0},
                {"no_speech_prob": 0.05, "compression_ratio": 1.3},
            ],
        }

    assert _mlx_with(fake_transcribe).transcribe(AudioFrame(pcm_bytes=_tone(3000))) == "Panther, sit"


@pytest.mark.parametrize("text", ["ව" * 40, "ʻɪʰ" * 30, "Thank you. " + "ha" * 20])
def test_mlx_whisper_filters_repetition_hallucinations(text: str) -> None:
    def fake_transcribe(path: str, **kwargs: Any) -> dict[str, Any]:
        return {"text": text}

    assert is_hallucinated_transcript(text) is True
    assert _mlx_with(fake_transcribe).transcribe(AudioFrame(pcm_bytes=_tone(3000))) == ""


@pytest.mark.parametrize(
    "text",
    ["Panther, stand", "stop", "what do you see?", "Panther, follow me to the kitchen", "freeze"],
)
def test_hallucination_filter_allows_normal_english(text: str) -> None:
    def fake_transcribe(path: str, **kwargs: Any) -> dict[str, Any]:
        return {"text": text}

    assert is_hallucinated_transcript(text) is False
    assert _mlx_with(fake_transcribe).transcribe(AudioFrame(pcm_bytes=_tone(3000))) == text


# --- CLI output ------------------------------------------------------------


def test_cli_voice_does_not_print_ignored_for_empty_transcript(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from pantherx_brain.cli import run_voice

    class _Scripted:
        def __init__(self, items: list[str]) -> None:
            self.items = list(items)

        def transcribe(self, audio: AudioFrame) -> str:
            return self.items.pop(0)

    from pantherx_brain.config import BrainConfig

    brain, _ = build_brain(
        config=BrainConfig(
            database_path=tmp_path / "cli.db",
            voice=VoiceConfig(wake_mode="wake_word"),
        )
    )
    run_voice(
        brain,
        capture=ScriptedAudioCapture([AudioFrame(pcm_bytes=_tone(3000))] * 2),
        stt=_Scripted(["", "background chatter"]),
        tts=RecordingTTS(),
        max_turns=2,
    )
    out = capsys.readouterr().out
    assert "[ignored] \n" not in out
    assert out.count("[ignored]") == 1
    assert "[ignored] background chatter" in out


# --- zero-dependency import ------------------------------------------------


def test_voice_silence_helpers_import_without_numpy() -> None:
    code = (
        "import sys\n"
        "import pantherx_brain.voice as v\n"
        "assert v.compute_pcm16_rms(b'\\x00\\x00') == 0.0\n"
        "from pantherx_brain.voice.stt import is_hallucinated_transcript\n"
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


# --- peak-chunk RMS gate (PR #13 regression) --------------------------------


def _window_with_burst(
    *,
    burst_amplitude: int,
    burst_seconds: float,
    window_seconds: float = 4.0,
    sample_rate: int = 16000,
    floor_amplitude: int = 0,
) -> bytes:
    total = int(window_seconds * sample_rate)
    burst = int(burst_seconds * sample_rate)
    start = (total - burst) // 2
    samples: list[int] = []
    for i in range(total):
        amplitude = burst_amplitude if start <= i < start + burst else floor_amplitude
        samples.append(amplitude if i % 2 == 0 else -amplitude)
    return _pcm16(samples)


def test_short_burst_in_long_silent_window_passes_peak_gate() -> None:
    # Quiet 0.2 s burst (~0.004 RMS) surrounded by silence in a 4 s window.
    pcm = _window_with_burst(burst_amplitude=131, burst_seconds=0.2)
    whole = compute_pcm16_rms(pcm)
    peak = compute_pcm16_peak_rms(pcm, sample_rate=16000, chunk_ms=100)
    assert whole < 0.002, whole
    assert peak > 0.002, peak
    assert is_silent_audio(pcm, threshold=0.002, sample_rate=16000) is False
    assert is_silent_audio(AudioFrame(pcm_bytes=pcm), threshold=0.002) is False


def test_peak_rms_falls_back_to_whole_buffer_when_shorter_than_chunk() -> None:
    pcm = _tone(3000, count=400)  # 25 ms at 16 kHz, shorter than a 100 ms chunk
    assert compute_pcm16_peak_rms(pcm) == pytest.approx(compute_pcm16_rms(pcm))
    assert compute_pcm16_peak_rms(b"") == 0.0
    assert compute_pcm16_peak_rms(b"\x01") == 0.0


def test_quiet_desk_speech_passes_default_threshold_but_floor_noise_is_gated() -> None:
    # Live Studio Display trace: desk bump ~0.0036 is gated at the 0.005 default,
    # real speech (~0.014-0.028) passes, room floor ~0.001 is gated.
    desk_bump = AudioFrame(pcm_bytes=_tone(118))  # ~0.0036
    speech = AudioFrame(pcm_bytes=_tone(460))  # ~0.014
    floor_noise = AudioFrame(pcm_bytes=_tone(33))  # ~0.001
    assert 0.003 < compute_pcm16_rms(desk_bump.pcm_bytes) < 0.005
    assert 0.012 < compute_pcm16_rms(speech.pcm_bytes) < 0.016
    assert compute_pcm16_rms(floor_noise.pcm_bytes) < 0.002
    assert is_silent_audio(desk_bump) is True
    assert is_silent_audio(speech) is False
    assert is_silent_audio(floor_noise) is True
    assert is_silent_audio(AudioFrame(pcm_bytes=b"\x00\x00" * 64000)) is True


def test_voice_config_default_silence_threshold_is_0_005() -> None:
    assert VoiceConfig().silence_rms_threshold == 0.005


def test_voice_loop_sends_short_quiet_burst_to_stt(tmp_path: Path) -> None:
    brain, _ = build_brain(database_path=tmp_path / "burst.db")
    stt = _CountingSTT("stop")
    # Short 0.3 s burst at speech level (~0.014 peak) inside a 4 s window.
    pcm = _window_with_burst(burst_amplitude=460, burst_seconds=0.3)
    assert compute_pcm16_rms(pcm) < VoiceConfig().silence_rms_threshold
    loop = VoiceLoop(
        brain=brain,
        capture=ScriptedAudioCapture([AudioFrame(pcm_bytes=pcm)]),
        stt=stt,
        tts=RecordingTTS(),
    )
    turn = loop.run_once()
    assert stt.calls == 1
    assert turn.transcript == "stop"


def test_mlx_whisper_no_speech_prob_0_7_passes_and_0_9_is_filtered() -> None:
    def fake_07(path: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "text": "Panther, what do you see?",
            "segments": [{"no_speech_prob": 0.7, "compression_ratio": 1.2}],
        }

    def fake_09(path: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "text": "Thank you.",
            "segments": [{"no_speech_prob": 0.9, "compression_ratio": 1.2}],
        }

    frame = AudioFrame(pcm_bytes=_tone(3000))
    assert _mlx_with(fake_07).transcribe(frame) == "Panther, what do you see?"
    assert _mlx_with(fake_09).transcribe(frame) == ""


def test_cli_silence_threshold_and_debug_audio_flags() -> None:
    from pantherx_brain.cli import build_parser, build_poc_config_from_args, build_voice_config_from_args

    parser = build_parser()
    for command in ("poc", "voice"):
        default_args = parser.parse_args([command])
        assert default_args.silence_threshold is None
        assert default_args.debug_audio is False
        builder = build_poc_config_from_args if command == "poc" else build_voice_config_from_args
        assert builder(default_args).voice.silence_rms_threshold == 0.005

        zero_args = parser.parse_args([command, "--silence-threshold", "0", "--debug-audio"])
        assert zero_args.silence_threshold == 0.0
        assert zero_args.debug_audio is True
        assert builder(zero_args).voice.silence_rms_threshold == 0.0


def test_cli_silence_threshold_zero_disables_gating_and_debug_audio_prints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from pantherx_brain.cli import build_parser, build_voice_config_from_args, run_voice
    from pantherx_brain.config import BrainConfig

    parser = build_parser()
    args = parser.parse_args(["voice", "--silence-threshold", "0", "--debug-audio"])
    config = build_voice_config_from_args(args)
    config = BrainConfig(
        database_path=tmp_path / "cli-gate.db",
        voice=config.voice,
    )
    brain, _ = build_brain(config=config)
    stt = _CountingSTT("Panther, stand")
    run_voice(
        brain,
        capture=ScriptedAudioCapture([AudioFrame(pcm_bytes=b"\x00\x00" * 1600)]),
        stt=stt,
        tts=RecordingTTS(),
        max_turns=1,
        debug_audio=True,
    )
    out = capsys.readouterr().out
    assert stt.calls == 1
    assert "[debug-audio]" in out
    assert "peak_rms=" in out
    assert "gated=no" in out
    assert "sent_to_stt=yes" in out


def test_debug_audio_reports_gated_frames(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    brain, _ = build_brain(database_path=tmp_path / "debug-gated.db")
    stt = _CountingSTT("should not run")
    loop = VoiceLoop(
        brain=brain,
        capture=ScriptedAudioCapture([AudioFrame(pcm_bytes=b"\x00\x00" * 1600)]),
        stt=stt,
        tts=RecordingTTS(),
        debug_audio=True,
    )
    turn = loop.run_once()
    out = capsys.readouterr().out
    assert turn.ignored is True
    assert stt.calls == 0
    assert "[debug-audio]" in out
    assert "peak_rms=" in out
    assert "gated=yes" in out
    assert "sent_to_stt=no" in out


# --- Whisper YouTube-caption boilerplate guard -----------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Please subscribe to my channel and hit the bell icon to get notified when I upload new videos.",
        "Thank you for watching.",
        "Thanks for watching!",
        "THANKS FOR WATCHING",
        "Like and subscribe!",
        "Subtitles by the Amara.org community",
        "Please subscribe to my channel.",
    ],
)
def test_hallucination_filter_blocks_youtube_boilerplate(text: str) -> None:
    def fake_transcribe(path: str, **kwargs: Any) -> dict[str, Any]:
        return {"text": text}

    assert is_hallucinated_transcript(text) is True
    assert _mlx_with(fake_transcribe).transcribe(AudioFrame(pcm_bytes=_tone(3000))) == ""


@pytest.mark.parametrize(
    "text",
    [
        "Panther, stop",
        "Panther, what do you see?",
        "Panther, thanks for watching",
        "stop",
        "freeze",
        "halt",
        "Panther, stand",
        "Panther, patrol",
        "go to the cup",
        "find the person",
        "hello",
        "Thank you.",
        "Thanks for watching the cup, Panther",
    ],
)
def test_hallucination_filter_never_blocks_real_commands(text: str) -> None:
    def fake_transcribe(path: str, **kwargs: Any) -> dict[str, Any]:
        return {"text": text}

    assert is_hallucinated_transcript(text) is False
    assert _mlx_with(fake_transcribe).transcribe(AudioFrame(pcm_bytes=_tone(3000))) == text
