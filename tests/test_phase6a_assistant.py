from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pantherx_brain.adapters.sim_adapter import SimRobotAdapter
from pantherx_brain.assistant import (
    ArgusAIClient,
    ArgusAISummaryTool,
    ConversationMemory,
    CurrentTimeTool,
    HomeAssistantActionTool,
    HomeAssistantClient,
    HomeAssistantReadTool,
    ToolRegistry,
    ToolResult,
    WledClient,
    WledControlTool,
    WledStatusTool,
    register_argusai_tools,
    register_builtin_tools,
    register_home_assistant_tools,
    register_wled_tools,
)
from pantherx_brain.assistant.connectors._http import ConnectorHttpError
from pantherx_brain.brain import BrainService
from pantherx_brain.config import AssistantConfig, BrainConfig, LLMConfig, VoiceConfig
from pantherx_brain.llm import (
    AssistantToolCall,
    InvalidToolCallError,
    MlxPlanner,
    OllamaPlanner,
    PlannerContext,
    build_planner_messages,
    validate_any_tool_call,
)
from pantherx_brain.memory import MemoryStore
from pantherx_brain.models import RobotMode, RobotState
from pantherx_brain.voice.tts import (
    KokoroTTS,
    MacOSSayTTS,
    RecordingTTS,
    create_tts,
    split_sentences,
)


class _ManualClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _DummyConfirmTool:
    name = "open_garage"
    description = "Open the garage door."
    risk_level = "confirm"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "door": {"type": "string", "description": "Door name"},
        },
        "required": ["door"],
        "additionalProperties": False,
    }

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.calls: list[dict[str, Any]] = []

    def is_available(self) -> bool:
        return self.available

    def confirmation_summary(self, arguments: dict[str, Any]) -> str:
        return f"Open the {arguments['door']} garage door"

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        self.calls.append(dict(arguments))
        return ToolResult(ok=True, spoken=f"Opening {arguments['door']} garage door.", data=arguments)


# ---------------------------------------------------------------------------
# 1. ConversationMemory (sliding window, SQLite persistence, error resilience)
# ---------------------------------------------------------------------------


def test_conversation_memory_persists_and_summarizes_overflow(tmp_path: Path) -> None:
    db = tmp_path / "conv.db"
    store = MemoryStore(db)
    conv = ConversationMemory(store, window=2)

    conv.add_turn("Turn 1", "Reply 1", tool_name="speak")
    conv.add_turn("Turn 2", "Reply 2", tool_name="get_time")
    assert conv.summary() is None
    assert [t.utterance for t in conv.window()] == ["Turn 1", "Turn 2"]

    conv.add_turn("Turn 3", "Reply 3", tool_name="save_note")
    assert [t.utterance for t in conv.window()] == ["Turn 2", "Turn 3"]
    summary = conv.summary()
    assert summary is not None
    assert "Turn 1" in summary

    # Restart simulation: new MemoryStore + ConversationMemory on the same SQLite file
    restarted = ConversationMemory(MemoryStore(db), window=2)
    assert [t.utterance for t in restarted.window()] == ["Turn 2", "Turn 3"]

    restarted.clear()
    assert restarted.window() == ()
    assert restarted.summary() is None


def test_conversation_memory_ignores_sqlite_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryStore(tmp_path / "broken.db")
    conv = ConversationMemory(store, window=3)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(store, "record_turn", _boom)
    monkeypatch.setattr(store, "recent_turns", _boom)

    # Must never raise
    conv.add_turn("Hello", "Hi there")
    turns = conv.window()
    assert len(turns) == 1
    assert turns[0].utterance == "Hello"


# ---------------------------------------------------------------------------
# 2. Jarvis Persona & Kokoro TTS polish
# ---------------------------------------------------------------------------


def test_jarvis_persona_prompt_and_extra_tools() -> None:
    reg = ToolRegistry()
    reg.register(CurrentTimeTool())
    ctx = PlannerContext(
        utterance="What time is it?",
        robot_state=RobotState(),
        extra_tool_schemas=tuple(reg.schemas()),
        conversation_summary="User: Hi -> Panther: Hello!",
        persona_style="jarvis",
    )
    messages = build_planner_messages(ctx)
    system = messages[0]["content"]
    assert "Jarvis" in system
    assert "four legs" in system
    assert "get_time" in system
    assert "Earlier conversation summary" in system


def test_kokoro_tts_sentence_chunking_and_fallback() -> None:
    assert split_sentences("Hello Brent. Ready to roll! Any orders?") == [
        "Hello Brent.",
        "Ready to roll!",
        "Any orders?",
    ]

    # Mocked Kokoro + sounddevice verifies sentence chunking
    seen_chunks: list[str] = []
    played: list[tuple[Any, int]] = []

    def fake_pipeline(chunk: str, voice: str = "af_heart", speed: float = 1.0) -> list[tuple[str, str, str]]:
        seen_chunks.append(chunk)
        return [(chunk, "", f"audio:{voice}:{speed}:{chunk}")]

    fake_kokoro = SimpleNamespace(KPipeline=lambda lang_code="a": fake_pipeline)
    fake_sd = SimpleNamespace(
        play=lambda audio, samplerate: played.append((audio, samplerate)),
        wait=lambda: None,
    )

    def fake_importer(name: str) -> Any:
        if name == "kokoro":
            return fake_kokoro
        if name == "sounddevice":
            return fake_sd
        raise ImportError(name)

    tts = KokoroTTS(voice="af_bella", speed=1.1, importer=fake_importer)
    tts.speak("First sentence. Second sentence!")
    assert seen_chunks == ["First sentence.", "Second sentence!"]
    assert len(played) == 2

    # Missing Kokoro automatically falls back when fallback is configured
    fallback = RecordingTTS()
    missing_tts = KokoroTTS(
        importer=lambda name: (_ for _ in ()).throw(ImportError(name)),
        fallback=fallback,
    )
    missing_tts.speak("Fallback works cleanly.")
    assert fallback.spoken == ["Fallback works cleanly."]

    # create_tts("kokoro") wires MacOSSayTTS fallback by default
    created = create_tts(VoiceConfig(tts_backend="kokoro", tts_voice="af_heart"))
    assert isinstance(created, KokoroTTS)
    assert isinstance(created._fallback, MacOSSayTTS)


# ---------------------------------------------------------------------------
# 3. ToolRegistry & 15-second spoken confirmation gate + safety fast-path
# ---------------------------------------------------------------------------


def test_tool_registry_rejects_core_tool_collision() -> None:
    class _BadTool:
        name = "stop"
        description = "Collision"
        risk_level = "read"
        parameters: dict[str, Any] = {"type": "object", "properties": {}, "required": []}

        def is_available(self) -> bool:
            return True

        def run(self, arguments: dict[str, Any]) -> ToolResult:
            return ToolResult(ok=True, spoken="nope")

    reg = ToolRegistry()
    with pytest.raises(ValueError, match="conflicts"):
        reg.register(_BadTool())  # type: ignore[arg-type]


def test_confirmation_gate_approve_deny_timeout_unrelated_and_stop(tmp_path: Path) -> None:
    clock = _ManualClock(1000.0)
    reg = ToolRegistry(confirmation_timeout_seconds=15.0, clock=clock)
    garage = _DummyConfirmTool()
    reg.register(garage)  # type: ignore[arg-type]

    # 1) Approve within 15s
    r1 = reg.invoke("open_garage", {"door": "main"})
    assert r1.ok is True
    assert "Say yes to confirm" in r1.spoken
    assert garage.calls == []
    assert reg.pending_confirmation() is not None

    clock.advance(5.0)
    r2 = reg.handle_confirmation_reply("Yes")
    assert r2 is not None and r2.ok is True
    assert garage.calls == [{"door": "main"}]
    assert reg.pending_confirmation() is None

    # 2) Deny with "no"
    reg.invoke("open_garage", {"door": "side"})
    r3 = reg.handle_confirmation_reply("no")
    assert r3 is not None and r3.data.get("cancelled") is True
    assert len(garage.calls) == 1

    # 3) Timeout expiry (> 15s) clears pending confirmation
    reg.invoke("open_garage", {"door": "side"})
    clock.advance(16.0)
    assert reg.pending_confirmation() is None
    assert reg.handle_confirmation_reply("yes") is None
    assert len(garage.calls) == 1

    # 4) Unrelated utterance clears pending confirmation and never carries over
    reg.invoke("open_garage", {"door": "side"})
    assert reg.handle_confirmation_reply("what time is it") is None
    assert reg.pending_confirmation() is None
    assert reg.handle_confirmation_reply("yes") is None
    assert len(garage.calls) == 1

    # 5) Emergency stop fast-path in BrainService immediately cancels pending confirmation
    cfg = BrainConfig(database_path=tmp_path / "stop_confirm.db")
    brain = BrainService(
        config=cfg,
        adapter=SimRobotAdapter(),
        memory=MemoryStore(cfg.database_path),
        tool_registry=reg,
    )
    reg.invoke("open_garage", {"door": "main"})
    assert reg.pending_confirmation() is not None

    stop_resp = brain.handle_utterance("Panther, stop!")
    assert stop_resp.state.mode == RobotMode.STOPPED
    assert reg.pending_confirmation() is None

    # Follow-up "yes" must NOT execute the cancelled garage action
    brain.handle_utterance("yes")
    assert len(garage.calls) == 1


# ---------------------------------------------------------------------------
# 4. Offline built-in tools (time/date, timers/reminders, notes/recall)
# ---------------------------------------------------------------------------


def test_offline_multi_turn_time_notes_and_timers_survive_restart(tmp_path: Path) -> None:
    db = tmp_path / "jarvis.db"
    fixed_now = datetime(2026, 12, 25, 14, 30, 0, tzinfo=UTC)

    def _build_brain() -> BrainService:
        cfg = BrainConfig(
            database_path=db,
            assistant=AssistantConfig(enable_builtin_tools=False, enable_connectors=False),
        )
        mem = MemoryStore(db)
        reg = ToolRegistry(robot_name=cfg.robot_name)
        register_builtin_tools(reg, mem, now_fn=lambda: fixed_now)
        return BrainService(config=cfg, adapter=SimRobotAdapter(), memory=mem, tool_registry=reg)

    brain = _build_brain()

    # Multi-turn time/day/tomorrow + "what did I just ask?"
    r_time = brain.handle_utterance("Panther, what time is it?")
    assert r_time.ok is True
    assert "2:30 PM" in r_time.spoken_response

    r_day = brain.handle_utterance("and what day is it?")
    assert r_day.ok is True
    assert "Friday" in r_day.spoken_response
    assert "December 25, 2026" in r_day.spoken_response

    r_tmrw = brain.handle_utterance("and tomorrow?")
    assert r_tmrw.ok is True
    assert "Saturday" in r_tmrw.spoken_response

    r_prev = brain.handle_utterance("what did I just ask?")
    assert r_prev.ok is True
    assert "and tomorrow?" in r_prev.spoken_response

    # Save note + set timer + set reminder
    r_note = brain.handle_utterance("Panther, remember that the gate code is 4242")
    assert r_note.ok is True
    assert "4242" in r_note.spoken_response

    r_timer = brain.handle_utterance("Panther, set a timer for 2 minutes for pasta")
    assert r_timer.ok is True
    assert "2 minutes" in r_timer.spoken_response

    r_rem = brain.handle_utterance("Panther, remind me in 10 minutes to check the oven")
    assert r_rem.ok is True
    assert "check the oven" in r_rem.spoken_response

    # Restart BrainService against the same SQLite DB
    restarted = _build_brain()

    r_recall = restarted.handle_utterance("what did I ask you to remember?")
    assert r_recall.ok is True
    assert "gate code is 4242" in r_recall.spoken_response

    r_list = restarted.handle_utterance("list timers")
    assert r_list.ok is True
    assert "pasta" in r_list.spoken_response

    # Due timer firing check (marks fired so it does not double-fire)
    assert restarted.check_due_timers(now=fixed_now + timedelta(seconds=60)) == []
    due = restarted.check_due_timers(now=fixed_now + timedelta(minutes=3))
    assert len(due) == 1
    assert due[0].label == "pasta"
    assert due[0].status == "fired"
    assert restarted.check_due_timers(now=fixed_now + timedelta(minutes=4)) == []

    # Cancel remaining reminder
    r_cancel = restarted.handle_utterance("cancel reminder")
    assert r_cancel.ok is True
    assert "Cancelled 1" in r_cancel.spoken_response


# ---------------------------------------------------------------------------
# 5. Fail-closed Home Integration Adapters (HA, WLED, read-only ArgusAI)
# ---------------------------------------------------------------------------


def test_connectors_fail_closed_when_unconfigured() -> None:
    http_calls: list[tuple[str, str]] = []

    def spy_requester(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> tuple[int, bytes]:
        http_calls.append((method, url))
        return 200, b"{}"

    reg = ToolRegistry()
    register_home_assistant_tools(reg, env={}, requester=spy_requester)
    register_wled_tools(reg, env={}, requester=spy_requester)
    register_argusai_tools(reg, env={}, requester=spy_requester)

    # None of the unconfigured connectors are offered to the planner
    assert reg.schemas() == []

    # Direct invocation fails closed with zero HTTP calls
    cases: list[tuple[str, dict[str, Any]]] = [
        ("home_assistant_read", {"entity_id": "light.kitchen"}),
        ("home_assistant_action", {"entity_id": "light.kitchen", "service": "turn_on"}),
        ("wled_status", {}),
        ("wled_control", {"on": True}),
        ("argusai_summary", {}),
    ]
    for name, args in cases:
        res = reg.invoke(name, args)
        assert res.ok is False
        assert "not configured" in res.spoken.lower()
    assert http_calls == []


def test_home_assistant_read_and_confirm_action_mocked_http() -> None:
    requests_seen: list[tuple[str, str, dict[str, str], bytes | None]] = []

    def fake_requester(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> tuple[int, bytes]:
        requests_seen.append((method, url, headers, body))
        if method == "GET" and url.endswith("/api/states/sensor.office_temp"):
            payload = {
                "entity_id": "sensor.office_temp",
                "state": "71",
                "attributes": {"friendly_name": "Office Temp", "unit_of_measurement": "F"},
            }
            return 200, json.dumps(payload).encode("utf-8")
        if method == "POST" and url.endswith("/api/services/cover/open_cover"):
            return 200, b"[]"
        raise ConnectorHttpError("unreachable")

    reg = ToolRegistry()
    register_home_assistant_tools(
        reg,
        env={"HA_URL": "http://ha.local:8123", "HA_TOKEN": "secret-token-xyz"},
        requester=fake_requester,
    )

    # Read executes immediately
    r_read = reg.invoke("home_assistant_read", {"entity_id": "sensor.office_temp"})
    assert r_read.ok is True
    assert "Office Temp is 71 F" in r_read.spoken
    assert requests_seen[0][2]["Authorization"] == "Bearer secret-token-xyz"

    # Path traversal entity_id rejected before HTTP
    r_bad = reg.invoke("home_assistant_read", {"entity_id": "../config"})
    assert r_bad.ok is False
    assert len(requests_seen) == 1

    # Action requires confirmation gate (risk_level="confirm")
    r_act = reg.invoke(
        "home_assistant_action",
        {"entity_id": "cover.garage_door", "service": "open_cover"},
    )
    assert r_act.ok is True
    assert "Say yes to confirm" in r_act.spoken
    assert len(requests_seen) == 1  # no POST yet!

    r_yes = reg.handle_confirmation_reply("yes")
    assert r_yes is not None and r_yes.ok is True
    assert len(requests_seen) == 2
    assert requests_seen[1][0] == "POST"
    assert requests_seen[1][1] == "http://ha.local:8123/api/services/cover/open_cover"


def test_wled_allowlist_and_sensitive_confirm_mocked_http() -> None:
    calls: list[tuple[str, str, bytes | None]] = []

    def fake_requester(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> tuple[int, bytes]:
        calls.append((method, url, body))
        if method == "GET":
            return 200, json.dumps({"on": True, "bri": 128, "ps": 2}).encode("utf-8")
        return 200, json.dumps({"success": True}).encode("utf-8")

    # Standard WLED allowlist -> control is risk_level="write"
    reg = ToolRegistry()
    register_wled_tools(
        reg,
        env={"PANTHERX_WLED_HOSTS": "desk=192.168.1.50"},
        requester=fake_requester,
    )
    assert reg.get("wled_control") is not None
    assert reg.get("wled_control").risk_level == "write"  # type: ignore[union-attr]

    r_stat = reg.invoke("wled_status", {"host": "desk"})
    assert r_stat.ok is True
    assert "50% brightness" in r_stat.spoken

    # Non-allowlisted host is rejected with zero HTTP calls
    r_blocked = reg.invoke("wled_control", {"host": "10.0.0.99", "on": False})
    assert r_blocked.ok is False
    assert "allowlist" in r_blocked.spoken.lower()
    assert len(calls) == 1

    # Allowlisted host updates immediately
    r_set = reg.invoke("wled_control", {"host": "desk", "on": True, "brightness": 200, "color": [255, 100, 0]})
    assert r_set.ok is True
    assert len(calls) == 2
    assert calls[1][0] == "POST"
    assert calls[1][1] == "http://192.168.1.50/json/state"

    # Sensitive WLED host -> risk_level="confirm"
    reg_sens = ToolRegistry()
    register_wled_tools(
        reg_sens,
        env={
            "PANTHERX_WLED_HOSTS": "porch=192.168.1.60",
            "PANTHERX_WLED_SENSITIVE_HOSTS": "porch",
        },
        requester=fake_requester,
    )
    assert reg_sens.get("wled_control").risk_level == "confirm"  # type: ignore[union-attr]


def test_argusai_strictly_read_only_mocked_http() -> None:
    methods_seen: list[str] = []

    def fake_requester(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> tuple[int, bytes]:
        methods_seen.append(method)
        assert headers["X-API-Key"] == "op-key-123"
        payload = {
            "events": [
                {"camera": "front_porch", "summary": "package delivered"},
                {"camera": "driveway", "summary": "car arrived"},
            ]
        }
        return 200, json.dumps(payload).encode("utf-8")

    reg = ToolRegistry()
    register_argusai_tools(
        reg,
        env={"PANTHERX_ARGUSAI_URL": "http://argus.local:8080", "ARGUSAI_OPERATOR_KEY": "op-key-123"},
        requester=fake_requester,
    )
    tools = reg.list_tools(available_only=False)
    assert len(tools) == 1
    assert tools[0].name == "argusai_summary"
    assert tools[0].risk_level == "read"

    res = reg.invoke("argusai_summary", {"limit": 2})
    assert res.ok is True
    assert "front_porch: package delivered" in res.spoken
    assert methods_seen == ["GET"]


# ---------------------------------------------------------------------------
# 6. Planner (OllamaPlanner + MlxPlanner) integration with AssistantTools
# ---------------------------------------------------------------------------


def test_ollama_and_mlx_planners_dispatch_assistant_tools_and_confirm_gate(tmp_path: Path) -> None:
    reg = ToolRegistry()
    garage = _DummyConfirmTool()
    reg.register(garage)  # type: ignore[arg-type]
    fixed_now = datetime(2026, 12, 25, 9, 15, 0, tzinfo=UTC)
    reg.register(CurrentTimeTool(now_fn=lambda: fixed_now))

    # Validate strict assistant tool validation
    core, asst = validate_any_tool_call("get_time", {"kind": "time"}, reg.schemas())
    assert core is None
    assert asst == AssistantToolCall(name="get_time", arguments={"kind": "time"})

    with pytest.raises(InvalidToolCallError):
        validate_any_tool_call("get_time", {"unexpected": "x"}, reg.schemas())

    with pytest.raises(InvalidToolCallError):
        validate_any_tool_call("nonexistent_tool", {}, reg.schemas())

    # OllamaPlanner returning an assistant tool call -> routed through confirmation gate in BrainService
    def fake_ollama_transport(url: str, body: bytes, timeout: float) -> bytes:
        req = json.loads(body.decode("utf-8"))
        tool_names = [t["function"]["name"] for t in req["tools"]]
        assert "open_garage" in tool_names
        assert "get_time" in tool_names
        resp = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "open_garage", "arguments": {"door": "main"}}}
                ],
            }
        }
        return json.dumps(resp).encode("utf-8")

    cfg = BrainConfig(
        database_path=tmp_path / "ollama_asst.db",
        llm=LLMConfig(enabled=True, backend="ollama"),
    )
    planner = OllamaPlanner(cfg.llm, transport=fake_ollama_transport)
    brain = BrainService(
        config=cfg,
        adapter=SimRobotAdapter(),
        memory=MemoryStore(cfg.database_path),
        planner=planner,
        tool_registry=reg,
    )

    r1 = brain.handle_utterance("Please open the main garage door")
    assert r1.ok is True
    assert "Say yes to confirm" in r1.spoken_response
    assert garage.calls == []

    r2 = brain.handle_utterance("confirm")
    assert r2.ok is True
    assert "Opening main garage door" in r2.spoken_response
    assert garage.calls == [{"door": "main"}]

    # MlxPlanner JSON extraction for assistant tool
    mlx = MlxPlanner(
        LLMConfig(enabled=True, backend="mlx"),
        generator=lambda _prompt, _max: '{"name": "get_time", "arguments": {"kind": "time"}}',
    )
    dec = mlx.plan(
        PlannerContext(
            utterance="What time is it?",
            robot_state=RobotState(),
            extra_tool_schemas=tuple(reg.schemas()),
        )
    )
    assert dec.tool_call is None
    assert dec.assistant_tool_call == AssistantToolCall(name="get_time", arguments={"kind": "time"})


def test_connectors_handle_network_errors_gracefully() -> None:
    def failing_requester(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> tuple[int, bytes]:
        raise ConnectorHttpError("connection refused")

    ha = HomeAssistantReadTool(
        HomeAssistantClient(base_url="http://ha.local", token="t", requester=failing_requester)
    )
    assert ha.run({"entity_id": "light.kitchen"}).ok is False

    ha_act = HomeAssistantActionTool(
        HomeAssistantClient(base_url="http://ha.local", token="t", requester=failing_requester)
    )
    assert ha_act.run({"entity_id": "light.kitchen", "service": "turn_on"}).ok is False

    wled = WledStatusTool(WledClient(hosts={"desk": "192.168.1.50"}, requester=failing_requester))
    assert wled.run({"host": "desk"}).ok is False

    wled_ctrl = WledControlTool(WledClient(hosts={"desk": "192.168.1.50"}, requester=failing_requester))
    assert wled_ctrl.run({"host": "desk", "on": True}).ok is False

    argus = ArgusAISummaryTool(
        ArgusAIClient(base_url="http://argus.local", operator_key="k", requester=failing_requester)
    )
    assert argus.run({}).ok is False
