from __future__ import annotations

import io
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pantherx_brain.adapters.sim_adapter import SimRobotAdapter
from pantherx_brain.brain import BrainService
from pantherx_brain.cli import (
    build_brain,
    build_parser,
    build_voice_config_from_args,
    run_demo,
    run_voice,
)
from pantherx_brain.config import BrainConfig, VoiceConfig
from pantherx_brain.memory import MemoryStore
from pantherx_brain.models import PlannedAction, RobotMode
from pantherx_brain.voice import (
    AudioCaptureError,
    AudioFrame,
    EmergencySafetyFastPath,
    FallbackSTT,
    KokoroTTS,
    MacOSSayTTS,
    MlxWhisperSTT,
    NullTTS,
    PiperTTS,
    RecordingTTS,
    ScriptedAudioCapture,
    SoundDeviceAudioCapture,
    STTError,
    TTSError,
    VoiceLoop,
    WakeWordGate,
    WhisperCppSTT,
    create_stt,
    create_tts,
    extract_wake_command,
    is_safety_stop,
    pcm_to_wav_bytes,
    resolve_input_device,
)


class ScriptedSTT:
    """Fake STT returning predetermined transcripts for headless integration tests."""

    def __init__(self, transcripts: list[str]) -> None:
        self._transcripts = list(transcripts)
        self._index = 0

    def transcribe(self, audio: AudioFrame) -> str:
        assert audio.sample_rate_hz > 0
        if self._index >= len(self._transcripts):
            return ""
        text = self._transcripts[self._index]
        self._index += 1
        return text


class SpyBrainService(BrainService):
    """BrainService subclass that counts planner calls to prove fast-path bypass."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.plan_calls = 0

    def plan_utterance(self, utterance: str, requested_by: str) -> PlannedAction | None:
        self.plan_calls += 1
        return super().plan_utterance(utterance, requested_by)


def _dummy_frame() -> AudioFrame:
    return AudioFrame(pcm_bytes=b"\x00\x01\x02\x03" * 40, sample_rate_hz=16000, channels=1)


# --- Phase 1 Exit Criterion 1: Spoken "Panther, stand" -> executed -> spoken reply ---


def test_voice_loop_spoken_panther_stand_executes_and_speaks(tmp_path: Path) -> None:
    brain, adapter = build_brain(database_path=tmp_path / "voice.db")
    capture = ScriptedAudioCapture([_dummy_frame()])
    stt = ScriptedSTT(["Panther, stand."])
    tts = RecordingTTS()

    loop = VoiceLoop(brain=brain, capture=capture, stt=stt, tts=tts)
    turn = loop.run_once()

    assert turn.ignored is False
    assert turn.response is not None
    assert turn.response.ok is True
    assert adapter.get_state().mode == RobotMode.STANDING
    assert tts.spoken == ["Standing by."]


# --- Phase 1 Exit Criterion 2: Safety fast-path ("stop"/"freeze"/"halt") ---


@pytest.mark.parametrize(
    "utterance",
    [
        "stop",
        "freeze",
        "halt",
        "Panther, please stop right now!",
        "FREEZE!",
        "hey panther, halt immediately.",
    ],
)
def test_safety_fast_path_halts_bypassing_planner_with_llm_disabled(
    tmp_path: Path,
    utterance: str,
) -> None:
    config = BrainConfig(database_path=tmp_path / "stop.db")
    assert config.llm.enabled is False
    adapter = SimRobotAdapter()
    memory = MemoryStore(config.database_path)
    brain = SpyBrainService(config=config, adapter=adapter, memory=memory)

    # Put robot into active motion first
    move_resp = brain.handle_utterance("Panther, patrol")
    assert move_resp.ok is True
    assert adapter.get_state().mode == RobotMode.PATROLLING
    prior_plan_calls = brain.plan_calls

    tts = RecordingTTS()
    loop = VoiceLoop(
        brain=brain,
        capture=ScriptedAudioCapture([_dummy_frame()]),
        stt=ScriptedSTT([utterance]),
        tts=tts,
    )
    turn = loop.run_once()

    assert turn.ignored is False
    assert turn.response is not None
    assert turn.response.ok is True
    assert adapter.get_state().mode == RobotMode.STOPPED
    assert adapter.get_state().active_behavior is None
    assert brain.plan_calls == prior_plan_calls  # Planner/LLM completely bypassed
    assert len(tts.spoken) == 1
    assert "stop" in tts.spoken[0].lower()


@pytest.mark.parametrize("condition", ["low_battery", "fault", "manual_override"])
def test_safety_fast_path_halts_even_under_safety_blocks(
    tmp_path: Path,
    condition: str,
) -> None:
    brain, adapter = build_brain(database_path=tmp_path / f"{condition}.db")
    brain.handle_utterance("Panther, follow me")
    assert adapter.get_state().mode == RobotMode.FOLLOWING

    if condition == "low_battery":
        adapter.set_battery_percent(5.0)
    elif condition == "fault":
        adapter.inject_fault("simulated motor fault")
    elif condition == "manual_override":
        adapter.set_manual_override(True)

    tts = RecordingTTS()
    loop = VoiceLoop(
        brain=brain,
        capture=ScriptedAudioCapture([_dummy_frame()]),
        stt=ScriptedSTT(["freeze"]),
        tts=tts,
    )
    turn = loop.run_once()

    assert turn.response is not None
    assert turn.response.ok is True
    assert adapter.get_state().mode == RobotMode.STOPPED
    assert adapter.get_state().active_behavior is None
    assert len(tts.spoken) == 1


@pytest.mark.parametrize("phrase", ["nonstop", "desktop", "stopping soon", "Panther, stand up"])
def test_safety_fast_path_avoids_false_positives(phrase: str) -> None:
    assert is_safety_stop(phrase) is False
    adapter = SimRobotAdapter()
    tts = RecordingTTS()
    fast_path = EmergencySafetyFastPath(adapter, tts=tts)

    assert fast_path.handle_if_stop(phrase) is None
    assert adapter.get_state().mode == RobotMode.SITTING
    assert tts.spoken == []


def test_standalone_emergency_safety_fast_path_speaks_confirmation() -> None:
    adapter = SimRobotAdapter()
    tts = RecordingTTS()
    fast_path = EmergencySafetyFastPath(adapter, tts=tts, confirmation_text="Stopping now.")

    result = fast_path.handle_if_stop("Panther, STOP!")

    assert result is not None
    assert result.accepted is True
    assert result.message == "Stopping now."
    assert adapter.get_state().mode == RobotMode.STOPPED
    assert tts.spoken == ["Stopping now."]


# --- Phase 1 Exit Criterion 3: Typed demo fallback & rejected spoken commands ---


def test_rejected_command_speaks_rejection_message(tmp_path: Path) -> None:
    brain, adapter = build_brain(database_path=tmp_path / "reject.db")
    adapter.set_battery_percent(8.0)
    tts = RecordingTTS()
    loop = VoiceLoop(
        brain=brain,
        capture=ScriptedAudioCapture([_dummy_frame()]),
        stt=ScriptedSTT(["Panther, follow me"]),
        tts=tts,
    )

    turn = loop.run_once()

    assert turn.response is not None
    assert turn.response.ok is False
    assert tts.spoken == ["Command rejected: battery below minimum threshold"]


def test_typed_demo_fallback_still_works(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    brain, adapter = build_brain(database_path=tmp_path / "demo.db")
    inputs = iter(["Panther, stand", "stop", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    exit_code = run_demo(brain, adapter)
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "Standing by." in out
    assert "Emergency stop executed." in out
    assert adapter.get_state().mode == RobotMode.STOPPED


# --- PTT vs Additive Wake-Word ("Panther") Mode ---


def test_wake_word_mode_ignores_unaddressed_utterances_but_honors_safety_stop(tmp_path: Path) -> None:
    config = BrainConfig(
        database_path=tmp_path / "wake.db",
        voice=VoiceConfig(wake_mode="wake_word"),
    )
    brain, adapter = build_brain(config=config)
    tts = RecordingTTS()
    loop = VoiceLoop(
        brain=brain,
        capture=ScriptedAudioCapture([_dummy_frame(), _dummy_frame(), _dummy_frame()]),
        stt=ScriptedSTT(["stand", "Panther, stand", "freeze"]),
        tts=tts,
    )

    # 1) Unaddressed command is ignored in wake-word mode
    t1 = loop.run_once()
    assert t1.ignored is True
    assert adapter.get_state().mode == RobotMode.SITTING
    assert tts.spoken == []

    # 2) Wake-word addressed command executes and speaks
    t2 = loop.run_once()
    assert t2.ignored is False
    assert adapter.get_state().mode == RobotMode.STANDING
    assert tts.spoken == ["Standing by."]

    # 3) Safety stop without wake word STILL halts immediately
    t3 = loop.run_once()
    assert t3.ignored is False
    assert adapter.get_state().mode == RobotMode.STOPPED
    assert len(tts.spoken) == 2


def test_wake_word_helpers() -> None:
    assert extract_wake_command("Panther, sit down", "Panther") == "sit down"
    assert extract_wake_command("Hey Panther stand", "Panther") == "stand"
    assert extract_wake_command("Panther", "Panther") is None
    assert extract_wake_command("sit down", "Panther") is None

    gate_ptt = WakeWordGate("ptt", "Panther")
    assert gate_ptt.filter_transcript("stand") == "stand"

    gate_wake = WakeWordGate("wake", "Panther")
    assert gate_wake.filter_transcript("stand") is None
    assert gate_wake.filter_transcript("Panther, stand") == "stand"
    assert gate_wake.filter_transcript("halt") == "halt"

    with pytest.raises(ValueError):
        WakeWordGate("invalid_mode")


# --- Audio Capture Tests ---


def test_resolve_input_device_matches_studio_display_and_indices() -> None:
    devices = [
        {"index": 0, "name": "MacBook Pro Microphone", "max_input_channels": 1},
        {"index": 1, "name": "Studio Display Speakers", "max_input_channels": 0},
        {"index": 2, "name": "Studio Display Microphone", "max_input_channels": 1},
    ]
    assert resolve_input_device(None, devices) is None
    assert resolve_input_device(2, devices) == 2
    assert resolve_input_device("2", devices) == 2
    assert resolve_input_device("Studio Display", devices) == 2
    assert resolve_input_device("Nonexistent Mic", devices) is None


def test_sounddevice_capture_lazy_import_missing_raises_clean_error() -> None:
    def _missing(name: str) -> Any:
        raise ImportError(f"No module named {name!r}")

    capture = SoundDeviceAudioCapture(importer=_missing)
    with pytest.raises(AudioCaptureError, match=r"pantherx-brain\[voice\]"):
        capture.capture_utterance()


def test_sounddevice_capture_records_frame_with_mocked_backends() -> None:
    triggered = {"count": 0}
    recorded_kwargs: dict[str, Any] = {}

    class FakeArray:
        def tobytes(self) -> bytes:
            return b"\x01\x00\x02\x00"

    fake_np = SimpleNamespace(asarray=lambda data, dtype="int16": FakeArray())

    def fake_rec(frames: int, **kwargs: Any) -> list[int]:
        recorded_kwargs["frames"] = frames
        recorded_kwargs.update(kwargs)
        return [1, 2]

    fake_sd = SimpleNamespace(
        query_devices=lambda: [{"index": 3, "name": "Studio Display Microphone", "max_input_channels": 1}],
        rec=fake_rec,
        wait=lambda: None,
    )

    def _importer(name: str) -> Any:
        return {"numpy": fake_np, "sounddevice": fake_sd}[name]

    cfg = VoiceConfig(input_device="Studio Display", wake_mode="push_to_talk", sample_rate_hz=16000)
    capture = SoundDeviceAudioCapture(
        cfg,
        duration_seconds=0.5,
        wait_for_trigger=lambda: triggered.__setitem__("count", triggered["count"] + 1),
        importer=_importer,
    )
    frame = capture.capture_utterance()

    assert triggered["count"] == 1
    assert recorded_kwargs["frames"] == 8000
    assert recorded_kwargs["device"] == 3
    assert frame.pcm_bytes == b"\x01\x00\x02\x00"
    assert frame.sample_rate_hz == 16000


# --- STT Backend Tests ---


def test_pcm_to_wav_bytes_produces_valid_wav() -> None:
    frame = _dummy_frame()
    wav_data = pcm_to_wav_bytes(frame)
    with wave.open(io.BytesIO(wav_data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.readframes(wf.getnframes()) == frame.pcm_bytes


def test_mlx_whisper_stt_mocked_and_missing() -> None:
    seen: dict[str, Any] = {}

    def fake_transcribe(path: str, *, path_or_hf_repo: str) -> dict[str, str]:
        seen["path"] = path
        seen["model"] = path_or_hf_repo
        return {"text": "  Panther, stand  "}

    stt = MlxWhisperSTT(
        model="mlx-community/whisper-small-mlx",
        importer=lambda _name: SimpleNamespace(transcribe=fake_transcribe),
    )
    assert stt.transcribe(_dummy_frame()) == "Panther, stand"
    assert seen["model"] == "mlx-community/whisper-small-mlx"

    missing_stt = MlxWhisperSTT(importer=lambda name: (_ for _ in ()).throw(ImportError(name)))
    with pytest.raises(STTError, match="mlx-whisper is not installed"):
        missing_stt.transcribe(_dummy_frame())


def test_whisper_cpp_stt_and_fallback() -> None:
    captured_cmd: list[str] = []

    def fake_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmd.extend(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="Panther, sit\n", stderr="")

    cpp = WhisperCppSTT(binary="whisper-cli", model_path="/models/ggml-small.bin", runner=fake_runner)
    assert cpp.transcribe(_dummy_frame()) == "Panther, sit"
    assert captured_cmd[0] == "whisper-cli"
    assert "-m" in captured_cmd
    assert "/models/ggml-small.bin" in captured_cmd

    # FallbackSTT falls back to WhisperCppSTT when MlxWhisperSTT fails
    missing_mlx = MlxWhisperSTT(importer=lambda name: (_ for _ in ()).throw(ImportError(name)))
    fallback = FallbackSTT(primary=missing_mlx, fallback=cpp)
    assert fallback.transcribe(_dummy_frame()) == "Panther, sit"

    # Missing binary raises STTError
    def missing_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError(cmd[0])

    broken = WhisperCppSTT(binary="missing-whisper", runner=missing_runner)
    with pytest.raises(STTError, match="not found"):
        broken.transcribe(_dummy_frame())


def test_create_stt_factory() -> None:
    assert isinstance(create_stt(VoiceConfig(stt_backend="mlx_whisper")), MlxWhisperSTT)
    assert isinstance(create_stt(VoiceConfig(stt_backend="whisper_cpp")), WhisperCppSTT)
    assert isinstance(create_stt(VoiceConfig(stt_backend="auto")), FallbackSTT)
    with pytest.raises(ValueError):
        create_stt(VoiceConfig(stt_backend="unknown"))


# --- TTS Backend Tests ---


def test_macos_say_tts_mocked_and_errors() -> None:
    calls: list[list[str]] = []

    def fake_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    tts = MacOSSayTTS(voice="Samantha", rate_wpm=190, runner=fake_runner)
    tts.speak("   ")  # empty ignored
    tts.speak("Standing by.")
    assert calls == [["say", "-v", "Samantha", "-r", "190", "Standing by."]]

    def missing_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError(cmd[0])

    with pytest.raises(TTSError, match="not available"):
        MacOSSayTTS(runner=missing_runner).speak("Hello")


def test_kokoro_and_piper_tts_hooks() -> None:
    played: list[tuple[Any, int]] = []

    class FakeKPipeline:
        def __init__(self, lang_code: str) -> None:
            self.lang_code = lang_code

        def __call__(self, text: str, voice: str) -> list[tuple[str, str, list[float]]]:
            return [(text, voice, [0.1, 0.2])]

    fake_kokoro = SimpleNamespace(KPipeline=FakeKPipeline)
    fake_sd = SimpleNamespace(
        play=lambda audio, samplerate: played.append((audio, samplerate)),
        wait=lambda: None,
    )
    kokoro = KokoroTTS(
        voice="af_heart",
        importer=lambda name: {"kokoro": fake_kokoro, "sounddevice": fake_sd}[name],
    )
    kokoro.speak("Hello")
    assert played == [([0.1, 0.2], 24000)]

    missing_kokoro = KokoroTTS(importer=lambda name: (_ for _ in ()).throw(ImportError(name)))
    with pytest.raises(TTSError, match="Kokoro TTS"):
        missing_kokoro.speak("Hello")

    piper_calls: list[tuple[list[str], str]] = []

    def fake_piper(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        piper_calls.append((cmd, str(kwargs.get("input", ""))))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    piper = PiperTTS(binary="piper", model_path="/models/en_US.onnx", runner=fake_piper)
    piper.speak("Patrol started.")
    assert piper_calls == [(["piper", "--model", "/models/en_US.onnx"], "Patrol started.")]


def test_create_tts_factory() -> None:
    assert isinstance(create_tts(VoiceConfig(tts_backend="say")), MacOSSayTTS)
    assert isinstance(create_tts(VoiceConfig(tts_backend="kokoro")), KokoroTTS)
    assert isinstance(create_tts(VoiceConfig(tts_backend="piper")), PiperTTS)
    assert isinstance(create_tts(VoiceConfig(tts_backend="null")), NullTTS)
    with pytest.raises(ValueError):
        create_tts(VoiceConfig(tts_backend="unknown"))


# --- CLI Voice Subcommand Tests ---


def test_cli_voice_parser_and_runner(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "voice",
            "--mode",
            "wake",
            "--wake-word",
            "Panther",
            "--audio-device",
            "Studio Display",
            "--stt-backend",
            "whisper_cpp",
            "--tts-backend",
            "piper",
            "--offline",
            "--db",
            str(tmp_path / "cli.db"),
            "--max-turns",
            "2",
        ]
    )
    cfg = build_voice_config_from_args(args)
    assert cfg.robot_name == "Panther"
    assert cfg.cloud_available is False
    assert cfg.voice.wake_mode == "wake_word"
    assert cfg.voice.input_device == "Studio Display"
    assert cfg.voice.stt_backend == "whisper_cpp"
    assert cfg.voice.tts_backend == "piper"

    brain, adapter = build_brain(config=cfg)
    tts = RecordingTTS()
    rc = run_voice(
        brain,
        capture=ScriptedAudioCapture([_dummy_frame(), _dummy_frame()]),
        stt=ScriptedSTT(["Panther, stand", "stop"]),
        tts=tts,
        max_turns=2,
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert adapter.get_state().mode == RobotMode.STOPPED
    assert tts.spoken == ["Standing by.", "Emergency stop executed."]
    assert "Standing by." in out
    assert "Emergency stop executed." in out
