from __future__ import annotations

import json
import logging
import threading
import time
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from pantherx_brain.adapters.sim_adapter import SimRobotAdapter
from pantherx_brain.assistant.builtin_tools import SetTimerTool
from pantherx_brain.assistant.escalation import (
    CloudLLMClient,
    EscalatingPlanner,
    explicit_cloud_request,
    resolve_cloud_settings,
)
from pantherx_brain.assistant.tools import RiskLevel, ToolRegistry, ToolResult
from pantherx_brain.brain import BrainService
from pantherx_brain.cli import build_parser
from pantherx_brain.config import AssistantConfig, BrainConfig
from pantherx_brain.llm import PlannerContext, PlannerDecision, PlannerError
from pantherx_brain.memory import MemoryStore
from pantherx_brain.models import ToolCall, ToolName
from pantherx_brain.proactive import ProactiveEvent, ProactiveEventQueue
from pantherx_brain.safety import SafetyPolicy
from pantherx_brain.voice.capture import WakeWordGate, extract_wake_command
from pantherx_brain.voice.loop import VoiceLoop
from pantherx_brain.voice.tts import RecordingTTS


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("real network call attempted in tests")

    monkeypatch.setattr(urllib.request, "urlopen", _blocked)
    for name in ("PANTHERX_CLOUD_LLM_API_KEY", "OPENAI_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def _brain(tmp_path: Path, *, assistant: AssistantConfig | None = None, planner: Any = None) -> BrainService:
    config = BrainConfig(database_path=tmp_path / "brain.db", assistant=assistant or AssistantConfig())
    adapter = SimRobotAdapter()
    return BrainService(
        config=config,
        adapter=adapter,
        memory=MemoryStore(config.database_path),
        safety=SafetyPolicy(config.safety),
        planner=planner,
    )


class _MutableClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


# -- ProactiveEventQueue ------------------------------------------------------


def test_proactive_event_accepts_spec_and_alias_fields() -> None:
    spec = ProactiveEvent(kind="timer_due", text="Your timer is done.")
    alias = ProactiveEvent(kind="greeting", message="Hello!", cooldown_key="greet", source="companion")
    assert spec.text == spec.message == "Your timer is done."
    assert alias.text == "Hello!"
    assert alias.dedupe_key == alias.cooldown_key == "greet"
    assert alias.source == "companion"


def test_queue_priority_then_fifo_ordering() -> None:
    q = ProactiveEventQueue()
    q.publish(ProactiveEvent(kind="greeting", text="low-1", priority=0))
    q.publish(ProactiveEvent(kind="timer_due", text="high", priority=5))
    q.publish(ProactiveEvent(kind="greeting", text="low-2", priority=0))
    q.publish(ProactiveEvent(kind="home_alert", text="top", priority=9))
    assert q.pending_count == 4
    assert [e.text for e in q.drain()] == ["top", "high", "low-1", "low-2"]
    assert q.pending_count == 0
    assert q.pop_next() is None


def test_queue_cooldown_and_dedupe() -> None:
    clock = _MutableClock()
    q = ProactiveEventQueue(clock=clock)
    greet = ProactiveEvent(kind="greeting", text="Hi!", dedupe_key="greet:person", cooldown_seconds=30)
    assert q.publish(greet) is True
    assert q.publish(greet) is False  # duplicate while pending
    assert q.pop_next() is not None
    clock.advance(10)
    assert q.publish(greet) is False  # within cooldown after delivery
    clock.advance(25)
    assert q.enqueue(greet) is True
    assert len(q) == 1


def test_queue_expiry() -> None:
    clock = _MutableClock()
    q = ProactiveEventQueue(clock=clock)
    assert q.publish(ProactiveEvent(kind="home_alert", text="old", expires_at=clock.now - timedelta(seconds=1))) is False
    assert q.publish(ProactiveEvent(kind="home_alert", text="soon", expires_at=clock.now + timedelta(seconds=5)))
    assert q.publish(ProactiveEvent(kind="home_alert", text="forever"))
    clock.advance(6)
    assert q.pending_count == 1
    event = q.pop_next()
    assert event is not None and event.text == "forever"


def test_queue_thread_safety() -> None:
    q = ProactiveEventQueue(max_size=10_000)
    per_thread = 200

    def producer(idx: int) -> None:
        for i in range(per_thread):
            q.publish(ProactiveEvent(kind="greeting", text=f"{idx}-{i}", priority=i % 3))

    threads = [threading.Thread(target=producer, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert q.pending_count == 8 * per_thread
    drained = q.drain()
    priorities = [e.priority for e in drained]
    assert priorities == sorted(priorities, reverse=True)
    assert len({e.text for e in drained}) == 8 * per_thread


def test_queue_suppress_drops_until_resume() -> None:
    q = ProactiveEventQueue()
    q.publish(ProactiveEvent(kind="timer_due", text="timer"))
    assert q.suppress() == 1
    assert q.suppressed
    assert q.publish(ProactiveEvent(kind="greeting", text="hi")) is False
    assert q.pop_next() is None
    q.resume()
    assert q.publish(ProactiveEvent(kind="greeting", text="hi")) is True


# -- BrainService due timers / stop preemption --------------------------------


def _set_due_timer(brain: BrainService, *, kind: str = "timer", label: str = "timer") -> None:
    brain.memory.create_timer_or_reminder(
        kind=kind,
        label=label,
        due_at=datetime.now(UTC) - timedelta(seconds=1),
    )


def test_due_timer_and_reminder_enqueued_and_drained(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    _set_due_timer(brain)
    _set_due_timer(brain, kind="reminder", label="call mom")
    events = brain.poll_proactive_events()
    assert [e.kind for e in events] == ["reminder_due", "timer_due"]
    assert events[0].text == "Reminder: call mom."
    assert events[1].text == "Your timer is done."
    assert brain.poll_proactive_events() == []  # marked fired, not repeated


def test_enqueue_proactive_event_hook_for_companion(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    assert brain.enqueue_proactive_event(kind="greeting", text="Welcome back!", dedupe_key="greet", cooldown_seconds=60)
    assert not brain.enqueue_proactive_event(kind="greeting", text="Welcome back!", dedupe_key="greet", cooldown_seconds=60)
    assert brain.proactive_queue.pending_count == 1
    assert [e.text for e in brain.drain_proactive_events()] == ["Welcome back!"]


@pytest.mark.parametrize("stop_word", ["stop", "Panther, freeze", "halt"])
def test_emergency_stop_clears_proactive_queue(tmp_path: Path, stop_word: str) -> None:
    brain = _brain(tmp_path)
    brain.enqueue_proactive_event(kind="greeting", text="Hello there")
    _set_due_timer(brain)
    cancelled: list[bool] = []
    brain.set_proactive_preempt_callback(lambda: cancelled.append(True))
    brain.handle_utterance(stop_word)
    assert cancelled == [True]
    assert brain.proactive_queue.pending_count == 0
    assert brain.proactive_queue.suppressed
    # Suppressed: due timers are not consumed/spoken until the next user command.
    assert brain.poll_proactive_events() == []
    assert not brain.enqueue_proactive_event(kind="greeting", text="hi again")
    brain.handle_utterance("status")
    assert not brain.proactive_queue.suppressed
    assert [e.kind for e in brain.poll_proactive_events()] == ["timer_due"]


def test_planner_stop_tool_clears_queue(tmp_path: Path) -> None:
    class StopPlanner:
        def plan(self, context: PlannerContext) -> PlannerDecision:
            return PlannerDecision(tool_call=ToolCall(name=ToolName.STOP, arguments={}))

    brain = _brain(tmp_path, planner=StopPlanner())
    brain.enqueue_proactive_event(kind="greeting", text="Hello")
    brain.handle_utterance("please stop moving")
    assert brain.proactive_queue.pending_count == 0
    assert brain.proactive_queue.suppressed


class _NullCapture:
    def capture_utterance(self) -> Any:
        raise EOFError


class _NullSTT:
    def transcribe(self, frame: Any) -> str:
        return ""


def test_voice_loop_idle_dispatch_speaks_due_timer(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    _set_due_timer(brain, label="tea")
    tts = RecordingTTS()
    loop = VoiceLoop(brain, _NullCapture(), _NullSTT(), tts)
    assert loop.dispatch_proactive_events() == ["Your tea timer is done."]
    loop.wait_for_proactive_speech(timeout=2.0)
    assert tts.spoken == ["Your tea timer is done."]


def test_voice_loop_run_dispatches_on_idle_and_stop_silences(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    started = threading.Event()
    release = threading.Event()

    class BlockingTTS(RecordingTTS):
        def __init__(self) -> None:
            super().__init__()
            self.stopped = False

        def speak(self, text: str) -> None:
            started.set()
            release.wait(2.0)
            if not self.stopped:
                super().speak(text)

        def stop(self) -> None:
            self.stopped = True
            release.set()

    tts = BlockingTTS()
    loop = VoiceLoop(brain, _NullCapture(), _NullSTT(), tts)
    brain.enqueue_proactive_event(kind="timer_due", text="Your timer is done.")
    brain.enqueue_proactive_event(kind="greeting", text="Queued greeting")
    loop.dispatch_proactive_events()
    assert started.wait(2.0)
    # Stop arrives while proactive speech is playing.
    loop.process_transcript("stop")
    loop.wait_for_proactive_speech(timeout=2.0)
    assert tts.stopped
    assert "Queued greeting" not in tts.spoken
    assert brain.proactive_queue.pending_count == 0
    assert brain.proactive_queue.suppressed
    assert loop.dispatch_proactive_events() == []


def test_voice_loop_does_not_dispatch_during_user_turn(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    tts = RecordingTTS()
    loop = VoiceLoop(brain, _NullCapture(), _NullSTT(), tts)
    with loop._busy_lock:
        loop._busy = True
    brain.enqueue_proactive_event(kind="greeting", text="hi")
    assert loop.dispatch_proactive_events(background=False) == []
    assert brain.proactive_queue.pending_count == 1


# -- Cloud escalation ---------------------------------------------------------


class _LocalPlanner:
    def __init__(self, decision: PlannerDecision | None = None, error: Exception | None = None) -> None:
        self.decision = decision
        self.error = error
        self.calls = 0

    def plan(self, context: PlannerContext) -> PlannerDecision:
        self.calls += 1
        if self.error is not None:
            raise self.error
        assert self.decision is not None
        return self.decision


def _cloud_response(text: str) -> bytes:
    return json.dumps({"choices": [{"message": {"content": text}}]}).encode()


def test_cloud_escalation_disabled_by_default_no_http(tmp_path: Path) -> None:
    assert AssistantConfig().allow_cloud_escalation is False
    local = _LocalPlanner(PlannerDecision(tool_call=ToolCall(name=ToolName.SPEAK, arguments={"text": "local"})))
    brain = _brain(tmp_path, planner=local)
    assert brain.planner is local
    # urlopen is blocked by fixture; any HTTP attempt would raise.
    response = brain.handle_utterance("ask the cloud why the sky is blue")
    assert response.spoken_response == "local"


def test_cloud_settings_env_precedence() -> None:
    settings = resolve_cloud_settings({"OPENAI_API_KEY": "o", "PANTHERX_CLOUD_LLM_API_KEY": "p"})
    assert settings.key_source == "PANTHERX_CLOUD_LLM_API_KEY"
    xai = resolve_cloud_settings({"XAI_API_KEY": "x"})
    assert xai.key_source == "XAI_API_KEY" and "x.ai" in xai.base_url
    assert resolve_cloud_settings({}).configured is False


def test_cloud_enabled_without_key_fails_closed_to_local(tmp_path: Path) -> None:
    local = _LocalPlanner(PlannerDecision(tool_call=ToolCall(name=ToolName.SPEAK, arguments={"text": "local answer"})))
    brain = _brain(tmp_path, assistant=AssistantConfig(allow_cloud_escalation=True), planner=local)
    assert isinstance(brain.planner, EscalatingPlanner)
    response = brain.handle_utterance("ask the cloud why the sky is blue")
    assert response.spoken_response == "local answer"
    assert local.calls == 1


def test_cloud_timeout_falls_back_and_never_logs_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "sk-super-secret-value"
    monkeypatch.setenv("PANTHERX_CLOUD_LLM_API_KEY", secret)
    calls: list[str] = []

    def timeout_transport(url: str, headers: Any, body: bytes, timeout: float) -> bytes:
        calls.append(url)
        raise TimeoutError("timed out")

    monkeypatch.setattr("pantherx_brain.assistant.escalation.stdlib_cloud_transport", timeout_transport)
    local = _LocalPlanner(error=PlannerError("local down"))
    brain = _brain(tmp_path, assistant=AssistantConfig(allow_cloud_escalation=True), planner=local)
    with caplog.at_level(logging.DEBUG):
        start = time.monotonic()
        response = brain.handle_utterance("why is the sky blue?")
        assert time.monotonic() - start < 5
    assert calls and calls[0].endswith("/chat/completions")
    assert response.spoken_response  # polite local fallback, no crash
    assert secret not in caplog.text
    assert secret not in response.spoken_response


def test_cloud_http_error_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = resolve_cloud_settings({"OPENAI_API_KEY": "k"})

    def bad_transport(url: str, headers: Any, body: bytes, timeout: float) -> bytes:
        return b"not json"

    client = CloudLLMClient(settings, transport=bad_transport)
    local = _LocalPlanner(PlannerDecision(tool_call=ToolCall(name=ToolName.SPEAK, arguments={"text": "local"})))
    planner = EscalatingPlanner(local, client, enabled=True)
    
    ctx = PlannerContext(utterance="ask the cloud explain quantum entanglement", robot_state=SimRobotAdapter().get_state())
    decision = planner.plan(ctx)
    assert decision.tool_call is not None and decision.tool_call.arguments == {"text": "local"}
    assert local.calls == 1


def test_cloud_success_explicit_request_speaks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    seen: list[dict[str, Any]] = []

    def ok_transport(url: str, headers: Any, body: bytes, timeout: float) -> bytes:
        seen.append({"url": url, "auth": headers.get("Authorization"), "body": json.loads(body)})
        return _cloud_response("The sky is blue because of Rayleigh scattering.")

    monkeypatch.setattr("pantherx_brain.assistant.escalation.stdlib_cloud_transport", ok_transport)
    local = _LocalPlanner(PlannerDecision(tool_call=ToolCall(name=ToolName.SPEAK, arguments={"text": "local"})))
    brain = _brain(tmp_path, assistant=AssistantConfig(allow_cloud_escalation=True), planner=local)
    response = brain.handle_utterance("ask the cloud why is the sky blue")
    assert response.spoken_response == "The sky is blue because of Rayleigh scattering."
    assert local.calls == 0
    assert seen[0]["auth"] == "Bearer k"
    assert explicit_cloud_request("ask the cloud why is the sky blue") == "why is the sky blue"


def test_cloud_general_knowledge_after_local_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setattr(
        "pantherx_brain.assistant.escalation.stdlib_cloud_transport",
        lambda url, headers, body, timeout: _cloud_response("Because of Rayleigh scattering."),
    )
    local = _LocalPlanner(error=PlannerError("offline"))
    brain = _brain(tmp_path, assistant=AssistantConfig(allow_cloud_escalation=True), planner=local)
    assert brain.handle_utterance("why is the sky blue?").spoken_response == "Because of Rayleigh scattering."


def _cloud_tool_response(name: str, arguments: dict[str, Any]) -> bytes:
    return json.dumps(
        {"choices": [{"message": {"content": None, "tool_calls": [{"function": {"name": name, "arguments": json.dumps(arguments)}}]}}]}
    ).encode()


def test_cloud_cannot_drive_robot_motion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setattr(
        "pantherx_brain.assistant.escalation.stdlib_cloud_transport",
        lambda url, headers, body, timeout: _cloud_tool_response("navigate_to", {"target": "kitchen"}),
    )
    local = _LocalPlanner(PlannerDecision(tool_call=ToolCall(name=ToolName.SPEAK, arguments={"text": "local"})))
    brain = _brain(tmp_path, assistant=AssistantConfig(allow_cloud_escalation=True), planner=local)
    before = brain.get_state().pose
    response = brain.handle_utterance("ask the cloud to go somewhere")
    assert response.spoken_response == "local"
    assert brain.get_state().pose == before


def test_cloud_assistant_tool_respects_confirm_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setattr(
        "pantherx_brain.assistant.escalation.stdlib_cloud_transport",
        lambda url, headers, body, timeout: _cloud_tool_response("open_garage", {}),
    )
    executed: list[bool] = []

    class GarageTool:
        name = "open_garage"
        description = "Open the garage door"
        parameters: dict[str, Any] = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
        risk_level: RiskLevel = "confirm"

        def is_available(self) -> bool:
            return True

        def run(self, arguments: dict[str, Any]) -> ToolResult:
            executed.append(True)
            return ToolResult(ok=True, spoken="Garage opened.")

    registry = ToolRegistry()
    registry.register(GarageTool())
    config = BrainConfig(
        database_path=tmp_path / "b.db",
        assistant=AssistantConfig(allow_cloud_escalation=True),
    )
    local = _LocalPlanner(PlannerDecision(tool_call=ToolCall(name=ToolName.SPEAK, arguments={"text": "local"})))
    brain = BrainService(
        config=config,
        adapter=SimRobotAdapter(),
        memory=MemoryStore(config.database_path),
        planner=local,
        tool_registry=registry,
    )
    response = brain.handle_utterance("ask the cloud to open the garage")
    assert "confirm" in response.spoken_response.lower()
    assert executed == []
    assert registry.pending_confirmation() is not None
    brain.handle_utterance("stop")
    assert executed == []
    assert registry.pending_confirmation() is None


def test_stop_never_escalates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    calls: list[str] = []

    def transport(url: str, headers: Any, body: bytes, timeout: float) -> bytes:
        calls.append(url)
        return _cloud_response("nope")

    monkeypatch.setattr("pantherx_brain.assistant.escalation.stdlib_cloud_transport", transport)
    brain = _brain(tmp_path, assistant=AssistantConfig(allow_cloud_escalation=True))
    brain.handle_utterance("stop")
    assert calls == []


# -- CLI ----------------------------------------------------------------------


@pytest.mark.parametrize("command", [["demo"], ["voice"], ["poc"]])
def test_cli_allow_cloud_llm_flag(command: list[str]) -> None:
    parser = build_parser()
    assert parser.parse_args(command).allow_cloud_llm is False
    assert parser.parse_args([*command, "--allow-cloud-llm"]).allow_cloud_llm is True


def test_cli_config_builders_propagate_flag(tmp_path: Path) -> None:
    from pantherx_brain.cli import (
        build_demo_config_from_args,
        build_poc_config_from_args,
        build_voice_config_from_args,
    )

    parser = build_parser()
    db = str(tmp_path / "x.db")
    assert build_demo_config_from_args(parser.parse_args(["demo", "--db", db])).assistant.allow_cloud_escalation is False
    assert build_demo_config_from_args(
        parser.parse_args(["demo", "--db", db, "--allow-cloud-llm"])
    ).assistant.allow_cloud_escalation is True
    assert build_voice_config_from_args(
        parser.parse_args(["voice", "--db", db, "--allow-cloud-llm"])
    ).assistant.allow_cloud_escalation is True
    assert build_poc_config_from_args(
        parser.parse_args(["poc", "--db", db, "--allow-cloud-llm"])
    ).assistant.allow_cloud_escalation is True


# -- Live-test polish ---------------------------------------------------------


@pytest.mark.parametrize(
    ("transcript", "expected"),
    [
        ("Panthers say hello.", "say hello."),
        ("Panther's say hello.", "say hello."),
        ("Panther\u2019s say hello", "say hello"),
        ("Hey Panthers, sit", "sit"),
        ("Panther, say hello", "say hello"),
        ("Panthersay hello", None),
        ("sit down", None),
    ],
)
def test_wake_word_tolerates_plural_or_possessive(transcript: str, expected: str | None) -> None:
    assert extract_wake_command(transcript, "Panther") == expected


def test_wake_gate_plural_wake_word() -> None:
    gate = WakeWordGate(wake_mode="wake_word", wake_word="Panther")
    assert gate.filter_transcript("Panthers say hello.") == "say hello."
    assert gate.filter_transcript("stop") == "stop"


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        (None, "Timer set for 1 minute."),
        ("timer", "Timer set for 1 minute."),
        ("one minute timer", "Timer set for 1 minute."),
        ("1 minute", "Timer set for 1 minute."),
        ("tea", "Tea timer set for 1 minute."),
        ("pasta", "Pasta timer set for 1 minute."),
    ],
)
def test_set_timer_spoken_phrasing(tmp_path: Path, label: str | None, expected: str) -> None:
    tool = SetTimerTool(MemoryStore(tmp_path / "t.db"))
    args: dict[str, Any] = {"duration_seconds": 60}
    if label is not None:
        args["label"] = label
    assert tool.run(args).spoken == expected


def test_brain_timer_fallback_phrasing(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    assert brain.handle_utterance("Panther, set a timer for 1 minute").spoken_response == "Timer set for 1 minute."
