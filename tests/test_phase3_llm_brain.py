from __future__ import annotations

import json
import sqlite3
import sys
import threading
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from pantherx_brain.adapters.sim_adapter import SimRobotAdapter
from pantherx_brain.brain import BrainService
from pantherx_brain.cli import (
    build_brain,
    build_demo_config_from_args,
    build_parser,
    build_voice_config_from_args,
)
from pantherx_brain.config import BrainConfig, LLMConfig, VisionConfig
from pantherx_brain.llm import (
    InvalidToolCallError,
    MlxPlanner,
    OllamaPlanner,
    PlannerContext,
    PlannerDecision,
    PlannerError,
    create_planner,
    get_tool_schemas,
    summarize_scene,
    validate_tool_call,
)
from pantherx_brain.memory import MemoryStore
from pantherx_brain.models import (
    CommandName,
    CommandResult,
    RobotCommand,
    RobotMode,
    ToolCall,
    ToolName,
    utc_now,
)
from pantherx_brain.perception import (
    Bearing,
    BoundingBox,
    Detection,
    Proximity,
    SceneState,
)
from pantherx_brain.safety import SafetyPolicy
from pantherx_brain.vision import (
    CameraFrame,
    SceneDescriptionError,
    SceneStateStore,
)
from pantherx_brain.voice import (
    AudioFrame,
    EmergencySafetyFastPath,
    VoiceLoop,
    is_safety_stop,
)


def _ollama_tool_response(name: str, arguments: dict[str, Any] | str) -> bytes:
    payload = {
        "model": "qwen2.5:3b",
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": name,
                        "arguments": arguments,
                    }
                }
            ],
        },
        "done": True,
    }
    return json.dumps(payload).encode("utf-8")


def _sample_scene() -> SceneState:
    return SceneState(
        detections=(
            Detection(
                label="person",
                confidence=0.94,
                bbox=BoundingBox(0.05, 0.1, 0.35, 0.9),
                bearing=Bearing.LEFT,
                proximity=Proximity.NEAR,
            ),
            Detection(
                label="mug",
                confidence=0.81,
                bbox=BoundingBox(0.45, 0.4, 0.58, 0.6),
                bearing=Bearing.CENTER,
                proximity=Proximity.FAR,
            ),
        ),
        frame_width=1280,
        frame_height=720,
    )


class _SpyAdapter(SimRobotAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.executed: list[RobotCommand] = []
        self.emergency_stop_calls: int = 0

    def execute(self, command: RobotCommand) -> CommandResult:
        self.executed.append(command)
        return super().execute(command)

    def emergency_stop(self) -> CommandResult:
        self.emergency_stop_calls += 1
        return super().emergency_stop()


class _RecordingDescriber:
    def __init__(self, reply: str | None = None, *, error: Exception | None = None) -> None:
        self.reply = reply
        self.error = error
        self.calls: list[tuple[CameraFrame, str]] = []

    def describe(self, frame: CameraFrame, prompt: str = "What do you see?") -> str:
        self.calls.append((frame, prompt))
        if self.error is not None:
            raise self.error
        return self.reply or ""


class _RaisingTTS:
    def __init__(self) -> None:
        self.attempts: list[str] = []

    def speak(self, text: str) -> None:
        self.attempts.append(text)
        raise RuntimeError("audio output device disconnected")


class _StubCapture:
    def capture_utterance(self) -> AudioFrame:
        return AudioFrame(pcm_bytes=b"\x00\x00")


class _StubSTT:
    def transcribe(self, frame: AudioFrame) -> str:
        return "stop"


# --- 1. Tool schemas, factory, and strict validation ---


def test_tool_schemas_cover_all_six_tools() -> None:
    schemas = get_tool_schemas()
    names = {s["function"]["name"] for s in schemas}
    assert names == {t.value for t in ToolName}
    assert len(schemas) == 6


def test_create_planner_gating_and_backends() -> None:
    assert create_planner(LLMConfig(enabled=False)) is None
    ollama = create_planner(LLMConfig(enabled=True, backend="ollama"))
    assert isinstance(ollama, OllamaPlanner)
    mlx = create_planner(LLMConfig(enabled=True, backend="mlx"))
    assert isinstance(mlx, MlxPlanner)
    with pytest.raises(ValueError, match="Unsupported LLM backend"):
        create_planner(LLMConfig(enabled=True, backend="unknown"))


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("move_motors", {"left": 1.0, "right": 1.0}),
        ("set_joint_angles", {"hip": 0.5}),
        ("", {}),
        ("speak", {}),
        ("speak", {"text": "   "}),
        ("speak", {"text": 123}),
        ("speak", {"text": "hi", "extra": "nope"}),
        ("look_for", {}),
        ("look_for", {"object": ""}),
        ("navigate_to", {"target": 42}),
        ("patrol", {"area": 99}),
        ("stop", {"force": True}),
        ("describe_scene", {"prompt": ["bad"]}),
        ("speak", "not-json"),
    ],
)
def test_validate_tool_call_rejects_unknown_and_invalid_args(name: Any, args: Any) -> None:
    with pytest.raises(InvalidToolCallError):
        validate_tool_call(name, args)


# --- 2. Mocked Ollama HTTP planner for all 6 tools ---


def test_ollama_planner_all_six_tools_via_brain_service(tmp_path: Path) -> None:
    captured_requests: list[tuple[str, dict[str, Any], float]] = []
    responses: list[bytes] = [
        _ollama_tool_response("speak", {"text": "Hello Brent!"}),
        _ollama_tool_response("look_for", {"object": "person"}),
        _ollama_tool_response("navigate_to", {"target": "kitchen"}),
        _ollama_tool_response("patrol", {"area": "living room"}),
        _ollama_tool_response("describe_scene", {"prompt": "What do you see?"}),
        _ollama_tool_response("stop", {}),
    ]

    def fake_transport(url: str, body: bytes, timeout: float) -> bytes:
        captured_requests.append((url, json.loads(body.decode("utf-8")), timeout))
        return responses.pop(0)

    cfg = BrainConfig(
        database_path=tmp_path / "phase3.db",
        llm=LLMConfig(
            enabled=True,
            backend="ollama",
            model="qwen2.5:3b",
            base_url="http://127.0.0.1:11434",
            timeout_seconds=12.0,
            max_tokens=128,
        ),
    )
    planner = OllamaPlanner(cfg.llm, transport=fake_transport)
    store = SceneStateStore()
    store.update(_sample_scene())
    adapter = _SpyAdapter()
    brain = BrainService(
        config=cfg,
        adapter=adapter,
        memory=MemoryStore(cfg.database_path),
        planner=planner,
        scene_store=store,
    )

    # 1) speak (no robot motion)
    r1 = brain.handle_utterance("Say hello to me")
    assert r1.ok is True
    assert r1.spoken_response == "Hello Brent!"
    assert adapter.executed == []

    # 2) look_for (reads SceneStateStore, reports bearing & proximity)
    r2 = brain.handle_utterance("Can you find a person?")
    assert r2.ok is True
    assert "person" in r2.spoken_response.lower()
    assert "left" in r2.spoken_response.lower()
    assert "near" in r2.spoken_response.lower()
    assert adapter.executed == []

    # 3) navigate_to (executes GO_TO_WAYPOINT)
    r3 = brain.handle_utterance("Head over to the kitchen")
    assert r3.ok is True
    assert r3.state.mode == RobotMode.NAVIGATING
    assert adapter.executed[-1].name == CommandName.GO_TO_WAYPOINT
    assert adapter.executed[-1].value == "kitchen"

    # 4) patrol (executes PATROL)
    r4 = brain.handle_utterance("Sweep the living room")
    assert r4.ok is True
    assert r4.state.mode == RobotMode.PATROLLING
    assert adapter.executed[-1].name == CommandName.PATROL

    # 5) describe_scene (falls back to structured SceneState summary when VLM disabled)
    r5 = brain.handle_utterance("What do you see right now?")
    assert r5.ok is True
    assert "person" in r5.spoken_response.lower()
    assert "mug" in r5.spoken_response.lower()

    # 6) stop (tool-initiated emergency_stop; utterance avoids fast-path keyword)
    r6 = brain.handle_utterance("Cease all motion please")
    assert r6.ok is True
    assert r6.state.mode == RobotMode.STOPPED
    assert adapter.emergency_stop_calls == 1

    # Verify HTTP request payload structure
    assert len(captured_requests) == 6
    url, body, timeout = captured_requests[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert timeout == 12.0
    assert body["model"] == "qwen2.5:3b"
    assert body["stream"] is False
    assert body["options"]["num_predict"] == 128
    assert len(body["tools"]) == 6


# --- 3. Invalid tool calls, malformed JSON, offline/timeout fallback ---


def test_invalid_tool_call_never_moves_robot(tmp_path: Path) -> None:
    def bad_tool_transport(url: str, body: bytes, timeout: float) -> bytes:
        return _ollama_tool_response("move_motors", {"left": 1.0, "right": -1.0})

    cfg = BrainConfig(
        database_path=tmp_path / "invalid.db",
        llm=LLMConfig(enabled=True, backend="ollama"),
    )
    adapter = _SpyAdapter()
    brain = BrainService(
        config=cfg,
        adapter=adapter,
        memory=MemoryStore(cfg.database_path),
        planner=OllamaPlanner(cfg.llm, transport=bad_tool_transport),
    )

    initial_mode = adapter.get_state().mode
    response = brain.handle_utterance("Do a backflip across the room")
    assert response.ok is False
    assert "invalid tool call" in response.spoken_response.lower()
    assert adapter.executed == []
    assert adapter.get_state().mode == initial_mode


def test_malformed_json_and_offline_ollama_fall_back_to_fixed_commands(tmp_path: Path) -> None:
    def broken_json_transport(url: str, body: bytes, timeout: float) -> bytes:
        return b"{not valid json"

    cfg = BrainConfig(
        database_path=tmp_path / "fallback1.db",
        llm=LLMConfig(enabled=True, backend="ollama"),
    )
    adapter = _SpyAdapter()
    brain = BrainService(
        config=cfg,
        adapter=adapter,
        memory=MemoryStore(cfg.database_path),
        planner=OllamaPlanner(cfg.llm, transport=broken_json_transport),
    )

    # Fixed command still succeeds via deterministic fallback
    r_stand = brain.handle_utterance("Panther, stand")
    assert r_stand.ok is True
    assert r_stand.state.mode == RobotMode.STANDING

    # Timeout/offline error also falls back cleanly
    def timeout_transport(url: str, body: bytes, timeout: float) -> bytes:
        raise PlannerError("Connection refused")

    brain.planner = OllamaPlanner(cfg.llm, transport=timeout_transport)
    r_sit = brain.handle_utterance("Panther, sit")
    assert r_sit.ok is True
    assert r_sit.state.mode == RobotMode.SITTING

    # Unrecognized phrase with offline planner does not move robot
    before_count = len(adapter.executed)
    r_unknown = brain.handle_utterance("Tell me a bedtime story")
    assert r_unknown.ok is False
    assert len(adapter.executed) == before_count


def test_mlx_planner_parses_json_and_lazy_imports_mlx_lm() -> None:
    assert "mlx_lm" not in sys.modules

    planner = MlxPlanner(
        LLMConfig(enabled=True, backend="mlx"),
        generator=lambda prompt, max_tokens: '{"name": "look_for", "arguments": {"object": "dog"}}',
    )
    ctx = PlannerContext(utterance="Find the dog", robot_state=SimRobotAdapter().get_state())
    decision = planner.plan(ctx)
    assert decision.tool_call == ToolCall(name=ToolName.LOOK_FOR, arguments={"object": "dog"})
    assert decision.backend == "mlx"
    assert "mlx_lm" not in sys.modules

    # Without generator and without mlx_lm installed, raises clean PlannerError
    real_mlx = MlxPlanner(LLMConfig(enabled=True, backend="mlx"))
    with pytest.raises(PlannerError, match="mlx-lm"):
        real_mlx.plan(ctx)


# --- 4. look_for and on-demand describe_scene ---


def test_look_for_not_seen_and_multiple_matches(tmp_path: Path) -> None:
    store = SceneStateStore()
    store.update(_sample_scene())
    cfg = BrainConfig(database_path=tmp_path / "look.db")
    brain, _adapter = build_brain(config=cfg, scene_store=store)

    r_missing = brain.handle_utterance("Panther, look for a dog")
    assert r_missing.ok is True
    assert "do not see" in r_missing.spoken_response.lower()

    r_found = brain.handle_utterance("Panther, look for mug")
    assert r_found.ok is True
    assert "mug" in r_found.spoken_response.lower()
    assert "center" in r_found.spoken_response.lower()
    assert "far" in r_found.spoken_response.lower()


def test_describe_scene_invokes_vlm_strictly_on_demand_and_falls_back(tmp_path: Path) -> None:
    store = SceneStateStore()
    store.update(_sample_scene())
    frame = CameraFrame(data=b"fake-jpeg-bytes", width=1280, height=720)
    describer = _RecordingDescriber(reply="A person is standing near the desk next to a coffee mug.")

    cfg = BrainConfig(
        database_path=tmp_path / "vlm.db",
        vision=VisionConfig(vlm_enabled=True),
    )
    brain = BrainService(
        config=cfg,
        adapter=SimRobotAdapter(),
        memory=MemoryStore(cfg.database_path),
        scene_store=store,
        scene_describer=describer,
        frame_provider=lambda: frame,
    )

    # Unrelated command must NOT invoke VLM
    brain.handle_utterance("Panther, stand")
    assert describer.calls == []

    # describe_scene invokes VLM on demand
    r_vlm = brain.handle_utterance("Panther, what do you see?")
    assert r_vlm.ok is True
    assert r_vlm.spoken_response == "A person is standing near the desk next to a coffee mug."
    assert len(describer.calls) == 1

    # When VLM fails, falls back cleanly to structured SceneState summary
    failing_describer = _RecordingDescriber(error=SceneDescriptionError("Ollama offline"))
    brain.scene_describer = failing_describer
    r_fallback = brain.handle_utterance("Panther, describe the scene")
    assert r_fallback.ok is True
    assert r_fallback.spoken_response == summarize_scene(_sample_scene())
    assert len(failing_describer.calls) == 1


# --- 5. SQLite MemoryStore conversation history & task recall ---


def test_memory_store_conversation_history_and_task_recall(tmp_path: Path) -> None:
    captured_contexts: list[PlannerContext] = []

    class _CapturingPlanner:
        def plan(self, context: PlannerContext) -> PlannerDecision:
            captured_contexts.append(context)
            return PlannerDecision(
                tool_call=ToolCall(name=ToolName.LOOK_FOR, arguments={"object": "mug"}),
                backend="stub",
            )

    store = SceneStateStore()
    store.update(_sample_scene())
    cfg = BrainConfig(database_path=tmp_path / "conv.db")
    memory = MemoryStore(cfg.database_path)
    brain = BrainService(
        config=cfg,
        adapter=SimRobotAdapter(),
        memory=memory,
        planner=_CapturingPlanner(),
        scene_store=store,
    )

    brain.handle_utterance("Find the mug")
    recall = brain.handle_utterance("Panther, what were you doing?")
    assert recall.ok is True
    assert recall.spoken_response == "I was last looking for mug."

    brain.handle_utterance("Look again please")
    assert len(captured_contexts) == 2
    assert len(captured_contexts[1].recent_turns) == 2
    assert captured_contexts[1].recent_turns[0].utterance == "Find the mug"
    assert captured_contexts[1].recent_turns[0].tool_name == "look_for"
    assert captured_contexts[1].last_task == "looking for mug"


# --- 6. SafetyPolicy gating on motion tools ---


@pytest.mark.parametrize(
    ("tool_name", "tool_args"),
    [
        ("navigate_to", {"target": "kitchen"}),
        ("patrol", {"area": "hallway"}),
    ],
)
@pytest.mark.parametrize(
    ("condition", "expected_fragment"),
    [
        ("low_battery", "battery below minimum threshold"),
        ("fault", "robot faulted"),
        ("manual_override", "manual override is active"),
        ("stale_heartbeat", "heartbeat timeout exceeded"),
    ],
)
def test_motion_tools_enforce_safety_policy(
    tmp_path: Path,
    tool_name: str,
    tool_args: dict[str, Any],
    condition: str,
    expected_fragment: str,
) -> None:
    cfg = BrainConfig(
        database_path=tmp_path / f"safety_{tool_name}_{condition}.db",
        llm=LLMConfig(enabled=True, backend="ollama"),
    )
    adapter = _SpyAdapter()

    if condition == "low_battery":
        adapter.set_battery_percent(10.0)
    elif condition == "fault":
        adapter.inject_fault("motor overtemp")
    elif condition == "manual_override":
        adapter.set_manual_override(True)

    def transport(url: str, body: bytes, timeout: float) -> bytes:
        if condition == "stale_heartbeat":
            # Make heartbeat stale right before SafetyPolicy.validate runs
            adapter._state.last_heartbeat_at = utc_now() - timedelta(seconds=10.0)
        return _ollama_tool_response(tool_name, tool_args)

    brain = BrainService(
        config=cfg,
        adapter=adapter,
        memory=MemoryStore(cfg.database_path),
        safety=SafetyPolicy(cfg.safety),
        planner=OllamaPlanner(cfg.llm, transport=transport),
    )

    response = brain.handle_utterance("Please move now")
    assert response.ok is False
    assert response.spoken_response.startswith("Command rejected:")
    assert expected_fragment in response.spoken_response
    assert adapter.executed == []


# --- 7. QA Phase 1 fast-path hardening follow-ups ---


def test_stop_epoch_aborts_slow_inflight_planner_after_fast_path_stop(tmp_path: Path) -> None:
    planner_entered = threading.Event()
    release_planner = threading.Event()

    class _SlowPlanner:
        def plan(self, context: PlannerContext) -> PlannerDecision:
            planner_entered.set()
            assert release_planner.wait(timeout=5.0)
            return PlannerDecision(
                tool_call=ToolCall(name=ToolName.NAVIGATE_TO, arguments={"target": "kitchen"}),
                backend="slow",
            )

    cfg = BrainConfig(database_path=tmp_path / "epoch.db")
    adapter = _SpyAdapter()
    brain = BrainService(
        config=cfg,
        adapter=adapter,
        memory=MemoryStore(cfg.database_path),
        planner=_SlowPlanner(),
    )

    slow_result: list[Any] = []

    def _run_slow() -> None:
        slow_result.append(brain.handle_utterance("Head over to the kitchen"))

    t = threading.Thread(target=_run_slow)
    t.start()
    assert planner_entered.wait(timeout=5.0)

    # Concurrent fast-path stop executes immediately while planner is blocked
    stop_resp = brain.handle_utterance("STOP!")
    assert stop_resp.ok is True
    assert stop_resp.state.mode == RobotMode.STOPPED
    assert adapter.emergency_stop_calls == 1

    # Now let the slow planner finish — stop epoch MUST abort motion execution
    release_planner.set()
    t.join(timeout=5.0)

    assert len(slow_result) == 1
    assert slow_result[0].ok is False
    assert "aborted" in slow_result[0].spoken_response.lower()
    assert adapter.executed == []
    assert adapter.get_state().mode == RobotMode.STOPPED


def test_broken_memory_log_event_does_not_block_fast_path_emergency_stop(tmp_path: Path) -> None:
    class _BrokenMemoryStore(MemoryStore):
        def log_event(self, category: str, payload: str) -> None:
            raise sqlite3.OperationalError("database is locked")

    cfg = BrainConfig(database_path=tmp_path / "broken_mem.db")
    adapter = _SpyAdapter()
    adapter.execute(RobotCommand(CommandName.PATROL))
    assert adapter.get_state().mode == RobotMode.PATROLLING

    brain = BrainService(
        config=cfg,
        adapter=adapter,
        memory=_BrokenMemoryStore(cfg.database_path),
    )

    response = brain.handle_utterance("Panther, stop!")
    assert response.ok is True
    assert response.state.mode == RobotMode.STOPPED
    assert adapter.emergency_stop_calls == 1


@pytest.mark.parametrize("phrase", ["bus stop", "freeze frame", "don't stop"])
def test_failsafe_stop_phrases_halt_immediately(tmp_path: Path, phrase: str) -> None:
    assert is_safety_stop(phrase) is True
    cfg = BrainConfig(database_path=tmp_path / "failsafe.db")
    adapter = _SpyAdapter()
    adapter.execute(RobotCommand(CommandName.FOLLOW_ME))
    brain = BrainService(config=cfg, adapter=adapter, memory=MemoryStore(cfg.database_path))

    response = brain.handle_utterance(phrase)
    assert response.ok is True
    assert response.state.mode == RobotMode.STOPPED
    assert adapter.emergency_stop_calls == 1


def test_tts_exception_after_emergency_stop_preserves_stopped_state(tmp_path: Path) -> None:
    # 1) Direct EmergencySafetyFastPath with raising TTS
    adapter1 = _SpyAdapter()
    raising_tts1 = _RaisingTTS()
    fast_path = EmergencySafetyFastPath(adapter1, tts=raising_tts1)
    result = fast_path.handle_if_stop("freeze!")
    assert result is not None
    assert result.accepted is True
    assert adapter1.get_state().mode == RobotMode.STOPPED
    assert adapter1.emergency_stop_calls == 1
    assert len(raising_tts1.attempts) == 1

    # 2) VoiceLoop with raising TTS
    cfg = BrainConfig(database_path=tmp_path / "tts_err.db")
    adapter2 = _SpyAdapter()
    brain = BrainService(config=cfg, adapter=adapter2, memory=MemoryStore(cfg.database_path))
    raising_tts2 = _RaisingTTS()
    loop = VoiceLoop(brain=brain, capture=_StubCapture(), stt=_StubSTT(), tts=raising_tts2)

    turn = loop.process_transcript("stop")
    assert turn.ignored is False
    assert turn.response is not None
    assert turn.response.ok is True
    assert adapter2.get_state().mode == RobotMode.STOPPED
    assert adapter2.emergency_stop_calls == 1
    assert turn.spoken_text is None
    assert len(raising_tts2.attempts) == 1


# --- 8. CLI LLM flags ---


def test_cli_llm_flags_on_demo_and_voice() -> None:
    parser = build_parser()

    demo_default = build_demo_config_from_args(parser.parse_args(["demo"]))
    assert demo_default.llm.enabled is False
    assert demo_default.llm.backend == "ollama"

    demo_enabled = build_demo_config_from_args(
        parser.parse_args(
            [
                "demo",
                "--llm",
                "--llm-backend",
                "mlx",
                "--llm-model",
                "mlx-community/Qwen2.5-3B-Instruct-4bit",
                "--ollama-url",
                "http://localhost:11435",
            ]
        )
    )
    assert demo_enabled.llm.enabled is True
    assert demo_enabled.llm.backend == "mlx"
    assert demo_enabled.llm.model == "mlx-community/Qwen2.5-3B-Instruct-4bit"
    assert demo_enabled.llm.base_url == "http://localhost:11435"

    voice_enabled = build_voice_config_from_args(
        parser.parse_args(["voice", "--llm", "--llm-model", "llama3.2:3b"])
    )
    assert voice_enabled.llm.enabled is True
    assert voice_enabled.llm.model == "llama3.2:3b"

    voice_disabled = build_voice_config_from_args(parser.parse_args(["voice", "--no-llm"]))
    assert voice_disabled.llm.enabled is False


# --- qwen2.5:3b content-JSON tool calls (live trace regression) ---


def _ollama_content_response(content: str) -> bytes:
    payload = {
        "model": "qwen2.5:3b",
        "message": {"role": "assistant", "content": content},
        "done": True,
    }
    return json.dumps(payload).encode("utf-8")


def _plan_with_content(content: str, utterance: str = "Panther, what do you see?") -> PlannerDecision:
    planner = OllamaPlanner(
        LLMConfig(enabled=True, backend="ollama", model="qwen2.5:3b"),
        transport=lambda url, body, timeout: _ollama_content_response(content),
    )
    ctx = PlannerContext(utterance=utterance, robot_state=SimRobotAdapter().get_state())
    return planner.plan(ctx)


_DESCRIBE = ToolCall(name=ToolName.DESCRIBE_SCENE, arguments={})


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (
            '<tool_call>\n{"name": "describe_scene", "arguments": {}}\n</tool_call>',
            _DESCRIBE,
        ),
        (
            '<tool_call>{"name": "look_for", "arguments": {"object": "cup"}}</tool_call>',
            ToolCall(name=ToolName.LOOK_FOR, arguments={"object": "cup"}),
        ),
        (
            '```json\n{"name": "describe_scene", "arguments": {}}\n```',
            _DESCRIBE,
        ),
        (
            'Sure!\n```\n{"tool": "navigate_to", "args": {"target": "cup"}}\n```\n',
            ToolCall(name=ToolName.NAVIGATE_TO, arguments={"target": "cup"}),
        ),
        ('{"name": "describe_scene", "arguments": {}}', _DESCRIBE),
        ('{"tool": "patrol", "args": {"area": "living room"}}', ToolCall(name=ToolName.PATROL, arguments={"area": "living room"})),
        (
            '{"function": {"name": "stop", "arguments": {}}}',
            ToolCall(name=ToolName.STOP, arguments={}),
        ),
        (
            'I will check the scene. {"name": "describe_scene", "arguments": {"prompt": "What do you see?"}}',
            ToolCall(name=ToolName.DESCRIBE_SCENE, arguments={"prompt": "What do you see?"}),
        ),
        (
            '[{"name": "describe_scene", "arguments": {}}]',
            _DESCRIBE,
        ),
        (
            '<tool_call>{"name": "speak", "arguments": "{\\"text\\": \\"Hello!\\"}"}</tool_call>',
            ToolCall(name=ToolName.SPEAK, arguments={"text": "Hello!"}),
        ),
    ],
)
def test_ollama_planner_extracts_tool_call_from_content(content: str, expected: ToolCall) -> None:
    decision = _plan_with_content(content)
    assert decision.tool_call == expected
    assert decision.backend == "ollama"
    assert decision.raw_text == content


def test_ollama_planner_prefers_structured_tool_calls_over_content() -> None:
    payload = {
        "message": {
            "role": "assistant",
            "content": '{"name": "patrol", "arguments": {}}',
            "tool_calls": [{"function": {"name": "describe_scene", "arguments": {}}}],
        }
    }
    planner = OllamaPlanner(
        LLMConfig(enabled=True),
        transport=lambda url, body, timeout: json.dumps(payload).encode("utf-8"),
    )
    ctx = PlannerContext(utterance="what do you see", robot_state=SimRobotAdapter().get_state())
    assert planner.plan(ctx).tool_call == _DESCRIBE


def test_ollama_planner_empty_tool_calls_falls_back_to_content() -> None:
    payload = {
        "message": {
            "role": "assistant",
            "content": '<tool_call>{"name": "describe_scene", "arguments": {}}</tool_call>',
            "tool_calls": [],
        }
    }
    planner = OllamaPlanner(
        LLMConfig(enabled=True),
        transport=lambda url, body, timeout: json.dumps(payload).encode("utf-8"),
    )
    ctx = PlannerContext(utterance="what do you see", robot_state=SimRobotAdapter().get_state())
    assert planner.plan(ctx).tool_call == _DESCRIBE


@pytest.mark.parametrize(
    "content",
    [
        '<tool_call>{"name": "move_motors", "arguments": {"left": 1}}</tool_call>',
        '```json\n{"name": "speak", "arguments": {"text": "hi", "extra": 1}}\n```',
        '{"tool": "look_for", "args": {}}',
        '{"name": "stop", "arguments": {"force": true}}',
    ],
)
def test_ollama_planner_content_tool_calls_stay_strictly_validated(content: str) -> None:
    with pytest.raises(InvalidToolCallError):
        _plan_with_content(content)


@pytest.mark.parametrize(
    "content",
    [
        "I see a person in the center, near the camera.",
        "",
        '{"unrelated": {"key": "value"}}',
        "Here is {not json",
    ],
)
def test_ollama_planner_plain_text_content_is_invalid_tool_call(content: str) -> None:
    with pytest.raises(InvalidToolCallError, match="did not contain a valid tool call"):
        _plan_with_content(content)


def test_ollama_plain_text_what_do_you_see_uses_deterministic_fallback(tmp_path: Path) -> None:
    cfg = BrainConfig(
        database_path=tmp_path / "content-fallback.db",
        llm=LLMConfig(enabled=True, backend="ollama"),
    )
    store = SceneStateStore()
    store.update(_sample_scene())
    adapter = _SpyAdapter()
    brain = BrainService(
        config=cfg,
        adapter=adapter,
        memory=MemoryStore(cfg.database_path),
        planner=OllamaPlanner(
            cfg.llm,
            transport=lambda url, body, timeout: _ollama_content_response(
                "I see a person and a mug."
            ),
        ),
        scene_store=store,
    )
    response = brain.handle_utterance("Panther, what do you see?")
    assert response.ok is True
    assert "person" in response.spoken_response.lower()
    assert adapter.executed == []


def test_ollama_content_json_describe_scene_runs_tool_path(tmp_path: Path) -> None:
    cfg = BrainConfig(
        database_path=tmp_path / "content-tool.db",
        llm=LLMConfig(enabled=True, backend="ollama"),
    )
    store = SceneStateStore()
    store.update(_sample_scene())
    brain = BrainService(
        config=cfg,
        adapter=_SpyAdapter(),
        memory=MemoryStore(cfg.database_path),
        planner=OllamaPlanner(
            cfg.llm,
            transport=lambda url, body, timeout: _ollama_content_response(
                '<tool_call>{"name": "describe_scene", "arguments": {}}</tool_call>'
            ),
        ),
        scene_store=store,
    )
    response = brain.handle_utterance("Panther, what do you see?")
    assert response.ok is True
    assert "person" in response.spoken_response.lower()
    events = [row for row in brain.memory.recent_events()] if hasattr(brain.memory, "recent_events") else []
    assert all("planner_invalid_tool" not in str(e) for e in events)


def test_planner_system_prompt_has_tool_selection_guide() -> None:
    from pantherx_brain.llm import build_planner_messages

    ctx = PlannerContext(utterance="Panther, what do you see?", robot_state=SimRobotAdapter().get_state())
    system = build_planner_messages(ctx)[0]["content"]
    assert "describe_scene" in system
    assert "what do you see" in system
    assert "look_for" in system
    assert "navigate_to" in system
    assert "patrol" in system
    assert "stop" in system
    assert "speak" in system
