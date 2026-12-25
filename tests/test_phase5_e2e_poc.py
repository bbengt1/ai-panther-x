from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from pantherx_brain import (
    BrainConfig,
    PoCRuntime,
    SimulatedCameraSource,
    SimulatedObjectDetector,
    default_sim_detections,
)
from pantherx_brain.cli import build_parser, build_poc_config_from_args
from pantherx_brain.config import LLMConfig, VisionConfig, VoiceConfig
from pantherx_brain.llm import PlannerContext, PlannerDecision, PlannerError
from pantherx_brain.models import RobotMode, ToolCall, ToolName
from pantherx_brain.navigation import LocalNavigator, NavigationStatus
from pantherx_brain.perception import Bearing, BoundingBox, Detection, Proximity
from pantherx_brain.vision.camera import CameraFrame, FakeCameraSource
from pantherx_brain.voice.capture import AudioFrame


class _ScriptedAudioCapture:
    """Headless AudioCapture yielding deterministic dummy frames for each scripted turn."""

    def __init__(self, count: int) -> None:
        self._remaining = count
        self.captures = 0

    def capture_utterance(self) -> AudioFrame:
        if self._remaining <= 0:
            raise StopIteration
        self._remaining -= 1
        self.captures += 1
        return AudioFrame(pcm_bytes=b"\x00\x01\x02\x03" * 80, sample_rate_hz=16000)


class _ScriptedSTT:
    """Headless SpeechToText returning scripted transcripts in order."""

    def __init__(self, transcripts: list[str]) -> None:
        self._transcripts = list(transcripts)
        self._index = 0

    def transcribe(self, frame: AudioFrame) -> str:
        del frame
        if self._index >= len(self._transcripts):
            raise StopIteration
        text = self._transcripts[self._index]
        self._index += 1
        return text


class _RecordingTTS:
    """Headless TextToSpeech recording every spoken reply."""

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str) -> None:
        self.spoken.append(text)


class _ScriptedPlanner:
    """Deterministic local BrainPlanner mapping demo utterances to typed ToolCalls."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def plan(self, context: PlannerContext) -> PlannerDecision:
        self.calls.append(context.utterance)
        lowered = context.utterance.lower()
        if "what do you see" in lowered:
            return PlannerDecision(
                tool_call=ToolCall(
                    name=ToolName.DESCRIBE_SCENE,
                    arguments={"prompt": context.utterance},
                )
            )
        if "go to" in lowered:
            target = lowered.split("go to", 1)[1].strip()
            for article in ("the ", "a ", "an "):
                if target.startswith(article):
                    target = target[len(article) :].strip()
            return PlannerDecision(
                tool_call=ToolCall(
                    name=ToolName.NAVIGATE_TO,
                    arguments={"target": target or "person"},
                )
            )
        return PlannerDecision(
            tool_call=ToolCall(
                name=ToolName.SPEAK,
                arguments={"text": "Ready for commands."},
            )
        )


class _OfflineFailingPlanner:
    """Simulates an unreachable local Ollama server."""

    def plan(self, context: PlannerContext) -> PlannerDecision:
        del context
        raise PlannerError("Ollama server unreachable (simulated offline)")


def _wait_until(predicate: Any, *, timeout: float = 3.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _http_get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=3.0) as resp:
        assert resp.status == 200
        return dict(json.loads(resp.read().decode("utf-8")))


def _http_get_text(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=3.0) as resp:
        return int(resp.status), resp.read().decode("utf-8")


def _pantherx_thread_names() -> set[str]:
    return {
        t.name
        for t in threading.enumerate()
        if t.name.startswith("pantherx-") and t.is_alive()
    }


def test_phase5_e2e_poc_full_voice_vision_nav_visualizer_and_stop(tmp_path: Path) -> None:
    """Full headless E2E verification of the Phase 5 MacBook PoC operator script."""
    detections = [
        Detection(
            label="person",
            confidence=0.94,
            bbox=BoundingBox(0.40, 0.22, 0.60, 0.64),
            bearing=Bearing.CENTER,
            proximity=Proximity.MEDIUM,
        ),
        Detection(
            label="cup",
            confidence=0.86,
            bbox=BoundingBox(0.12, 0.45, 0.24, 0.62),
            bearing=Bearing.LEFT,
            proximity=Proximity.FAR,
        ),
    ]
    camera = FakeCameraSource(
        [CameraFrame(data=b"frame-1", width=640, height=480)],
        repeat_last=True,
    )
    detector = SimulatedObjectDetector(detections)
    capture = _ScriptedAudioCapture(4)
    stt = _ScriptedSTT(
        [
            "Panther, what do you see?",
            "Panther, go to the person",
            "stop",
            "Panther, what were you doing?",
        ]
    )
    tts = _RecordingTTS()
    planner = _ScriptedPlanner()

    config = BrainConfig(
        database_path=tmp_path / "poc_e2e.db",
        voice=VoiceConfig(wake_mode="wake_word", tts_backend="null"),
        vision=VisionConfig(target_fps=30.0),
        llm=LLMConfig(enabled=True),
    )

    runtime = PoCRuntime(
        config=config,
        enable_dashboard=True,
        dashboard_host="127.0.0.1",
        dashboard_port=0,
        nav_tick_hz=40.0,
        camera=camera,
        detector=detector,
        planner=planner,
        audio_capture=capture,
        stt=stt,
        tts=tts,
    )

    runtime.start()
    try:
        assert runtime.is_running is True
        assert runtime.dashboard_url is not None
        assert runtime.visualizer_url is not None

        # 1. Camera frame -> LiveScenePublisher -> SceneStateStore populated.
        assert _wait_until(lambda: len(runtime.scene_store.latest_scene().detections) == 2)
        scene = runtime.scene_store.latest_scene()
        assert {d.label for d in scene.detections} == {"person", "cup"}

        # Dashboard and 2D visualizer routes serve HTTP 200.
        status_code, html_body = _http_get_text(runtime.visualizer_url)
        assert status_code == 200
        assert "<canvas" in html_body

        # 2. Spoken "Panther, what do you see?" -> spoken scene description.
        turn1 = runtime.run_voice_turn()
        assert turn1.ignored is False
        assert turn1.response is not None
        assert turn1.response.ok is True
        assert "person" in turn1.response.spoken_response.lower()
        assert "cup" in turn1.response.spoken_response.lower()
        assert len(tts.spoken) == 1
        assert "person" in tts.spoken[0].lower()

        # 3. Spoken "Panther, go to the person" -> simulated robot moves on /api/visualizer.
        initial_viz = _http_get_json(f"{runtime.dashboard_url}/api/visualizer")
        start_x = float(initial_viz["pose"]["x"])
        start_y = float(initial_viz["pose"]["y"])

        turn2 = runtime.run_voice_turn()
        assert turn2.ignored is False
        assert turn2.response is not None
        assert turn2.response.ok is True
        assert isinstance(runtime.navigator, LocalNavigator)

        # Wait for background nav tick to advance pose and verify via live HTTP /api/visualizer.
        def _robot_moved() -> bool:
            snap = _http_get_json(f"{runtime.dashboard_url}/api/visualizer")
            dx = float(snap["pose"]["x"]) - start_x
            dy = float(snap["pose"]["y"]) - start_y
            return (dx * dx + dy * dy) > 0.01

        assert _wait_until(_robot_moved, timeout=3.0)
        moving_viz = _http_get_json(f"{runtime.dashboard_url}/api/visualizer")
        assert moving_viz["pose"]["x"] > start_x
        assert moving_viz["status"] in {"navigating", "arrived"}
        assert len(moving_viz["detections"]) == 2

        # 4. Spoken "stop" (no wake word required) -> fast-path halts adapter + navigator promptly.
        t0 = time.perf_counter()
        turn3 = runtime.run_voice_turn()
        stop_elapsed = time.perf_counter() - t0
        assert stop_elapsed < 0.5
        assert turn3.ignored is False
        assert turn3.response is not None
        assert turn3.response.ok is True
        assert turn3.response.state.mode == RobotMode.STOPPED
        assert runtime.navigator.status == NavigationStatus.STOPPED
        # Planner was NOT called for "stop" — fast-path bypassed it.
        assert len(planner.calls) == 2

        stopped_viz = _http_get_json(f"{runtime.dashboard_url}/api/visualizer")
        assert stopped_viz["status"] == "stopped"
        assert stopped_viz["velocity"]["linear_mps"] == 0.0
        assert stopped_viz["velocity"]["angular_dps"] == 0.0

        # 5. Spoken "Panther, what were you doing?" -> SQLite memory recall.
        turn4 = runtime.run_voice_turn()
        assert turn4.ignored is False
        assert turn4.response is not None
        assert turn4.response.ok is True
        assert "stopping" in turn4.response.spoken_response.lower()
        assert len(tts.spoken) == 4

        dashboard_url_before_stop = runtime.dashboard_url
    finally:
        runtime.stop()

    # 6. Graceful shutdown: no leaked pantherx threads and HTTP server is closed.
    assert runtime.is_running is False
    assert camera.closed is True
    assert _pantherx_thread_names() == set()
    try:
        urllib.request.urlopen(f"{dashboard_url_before_stop}/api/state", timeout=0.5)
    except (urllib.error.URLError, OSError):
        pass
    else:
        raise AssertionError("Dashboard HTTP server should be closed after runtime.stop()")


def test_phase5_e2e_sim_vision_and_llm_offline_fallback(tmp_path: Path) -> None:
    """--sim-vision + offline LLM fallback still completes describe -> navigate -> freeze."""
    capture = _ScriptedAudioCapture(4)
    stt = _ScriptedSTT(
        [
            "background chatter without wake word",
            "Panther, what do you see?",
            "Panther, go to the person",
            "freeze",
        ]
    )
    tts = _RecordingTTS()

    config = BrainConfig(
        database_path=tmp_path / "poc_fallback.db",
        voice=VoiceConfig(wake_mode="wake_word", tts_backend="null"),
        vision=VisionConfig(target_fps=30.0),
        llm=LLMConfig(enabled=True),
    )

    with PoCRuntime(
        config=config,
        sim_vision=True,
        enable_dashboard=True,
        dashboard_host="127.0.0.1",
        dashboard_port=0,
        nav_tick_hz=40.0,
        planner=_OfflineFailingPlanner(),
        audio_capture=capture,
        stt=stt,
        tts=tts,
    ) as runtime:
        assert isinstance(runtime.camera, SimulatedCameraSource)
        assert isinstance(runtime.detector, SimulatedObjectDetector)
        assert _wait_until(
            lambda: len(runtime.scene_store.latest_scene().detections) == len(default_sim_detections())
        )

        # Turn 0: ignored because no wake word.
        ignored_turn = runtime.run_voice_turn()
        assert ignored_turn.ignored is True
        assert tts.spoken == []

        # Turn 1: scene query succeeds via fallback.
        see_turn = runtime.run_voice_turn()
        assert see_turn.response is not None and see_turn.response.ok is True
        assert "person" in see_turn.response.spoken_response.lower()

        # Turn 2: "go to the person" succeeds via fallback and moves simulated robot.
        nav_turn = runtime.run_voice_turn()
        assert nav_turn.response is not None and nav_turn.response.ok is True
        assert _wait_until(lambda: runtime.adapter.get_state().pose.x > 0.05)

        # Turn 3: bare "freeze" bypasses wake word AND offline LLM to halt immediately.
        freeze_turn = runtime.run_voice_turn()
        assert freeze_turn.ignored is False
        assert freeze_turn.response is not None
        assert freeze_turn.response.state.mode == RobotMode.STOPPED
        assert isinstance(runtime.navigator, LocalNavigator)
        assert runtime.navigator.status == NavigationStatus.STOPPED

    assert _pantherx_thread_names() == set()


def test_phase5_poc_cli_parser_and_config_wiring(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "poc",
            "--mode",
            "wake",
            "--wake-word",
            "Panther",
            "--audio-device",
            "Studio Display",
            "--camera-device",
            "Studio Display",
            "--sim-vision",
            "--llm",
            "--llm-backend",
            "ollama",
            "--llm-model",
            "qwen2.5:3b",
            "--ollama-url",
            "http://127.0.0.1:11434",
            "--stt-backend",
            "whisper_cpp",
            "--tts-backend",
            "null",
            "--host",
            "127.0.0.1",
            "--port",
            "9001",
            "--no-dashboard",
            "--offline",
            "--db",
            str(tmp_path / "cli_poc.db"),
            "--max-turns",
            "3",
        ]
    )
    config = build_poc_config_from_args(args)
    assert args.command == "poc"
    assert args.sim_vision is True
    assert args.no_dashboard is True
    assert args.port == 9001
    assert args.max_turns == 3
    assert config.robot_name == "Panther"
    assert config.cloud_available is False
    assert config.voice.wake_mode == "wake_word"
    assert config.voice.input_device == "Studio Display"
    assert config.voice.stt_backend == "whisper_cpp"
    assert config.voice.tts_backend == "null"
    assert config.vision.camera_device == "Studio Display"
    assert config.llm.enabled is True
    assert config.llm.backend == "ollama"
    assert config.llm.model == "qwen2.5:3b"

    # Numeric camera-device string converts to int.
    args_num = parser.parse_args(["poc", "--camera-device", "0"])
    cfg_num = build_poc_config_from_args(args_num)
    assert cfg_num.vision.camera_device == 0


def test_phase5_poc_zero_optional_dependency_imports(tmp_path: Path) -> None:
    """Instantiating PoCRuntime in --sim-vision mode must not import optional heavy deps."""
    optional_modules = (
        "cv2",
        "ultralytics",
        "sounddevice",
        "numpy",
        "mlx_whisper",
        "mlx_lm",
        "kokoro",
        "torch",
    )
    preloaded = {m for m in optional_modules if m in sys.modules}

    runtime = PoCRuntime(
        config=BrainConfig(
            database_path=tmp_path / "zero_dep.db",
            voice=VoiceConfig(tts_backend="null"),
        ),
        sim_vision=True,
        enable_dashboard=False,
        audio_capture=_ScriptedAudioCapture(0),
        stt=_ScriptedSTT([]),
        tts=_RecordingTTS(),
    )
    assert runtime.run(max_turns=0) == 0

    newly_loaded = {m for m in optional_modules if m in sys.modules} - preloaded
    assert newly_loaded == set()
