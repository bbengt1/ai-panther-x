from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from .assistant.builtin_tools import register_builtin_tools
from .assistant.connectors import register_default_connectors
from .assistant.conversation import ConversationMemory
from .assistant.escalation import EscalatingPlanner, wrap_planner_with_escalation
from .assistant.tools import ToolRegistry, ToolResult
from .companion import CompanionBehavior, CompanionMode, DogEmote, EmoteController
from .config import BrainConfig
from .llm import (
    AssistantToolCall,
    BrainPlanner,
    InvalidToolCallError,
    PlannerContext,
    PlannerError,
    create_planner,
    summarize_scene,
)
from .memory import MemoryStore, TimerReminderRecord
from .models import (
    CommandName,
    CommandResult,
    PlannedAction,
    RobotCommand,
    RobotState,
    ToolCall,
    ToolName,
)
from .navigation.controller import RobotController, SimulatedRobotController
from .navigation.navigator import LocalNavigator, Navigator, VelocityCommand
from .navigation.visualizer import VisualizerSnapshot
from .perception import Bearing, NullPerceptionProvider, PerceptionProvider
from .proactive import ProactiveEvent, ProactiveEventQueue
from .robot_api import RobotAdapter
from .safety import SafetyError, SafetyPolicy
from .vision.camera import CameraFrame
from .vision.scene import SceneStateStore
from .vision.vlm import SceneDescriber, SceneDescriptionError, create_scene_describer
from .voice.fast_path import EmergencySafetyFastPath, SafetyFastPath

logger = logging.getLogger(__name__)

_TIMER_FOR_RE = re.compile(
    r"^(?:set|start)\s+(?:a\s+)?timer\s+for\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)(?:\s+(?:for|called|named|labeled)\s+(.+))?$"
)
_TIMER_PREFIX_RE = re.compile(
    r"^(?:set|start)\s+(?:a\s+)?(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)\s+timer(?:\s+(?:for|called|named|labeled)\s+(.+))?$"
)
_REMINDER_RE = re.compile(
    r"^(?:remind\s+me|set\s+(?:a\s+)?reminder)\s+in\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)\s+(?:to\s+)?(.+)$"
)

def _duration_to_seconds(amount_str: str, unit: str) -> int:
    amount = float(amount_str)
    u = unit.lower()
    if u.startswith("h"):
        return max(1, int(round(amount * 3600)))
    if u.startswith("m"):
        return max(1, int(round(amount * 60)))
    return max(1, int(round(amount)))


@dataclass(slots=True)
class BrainResponse:
    ok: bool
    transcript: str
    spoken_response: str
    state: RobotState


def _bearing_phrase(bearing: Bearing) -> str:
    if bearing == Bearing.CENTER:
        return "in the center"
    return f"to the {bearing.value}"


class BrainService:
    def __init__(
        self,
        config: BrainConfig,
        adapter: RobotAdapter,
        memory: MemoryStore,
        safety: SafetyPolicy | None = None,
        fast_path: SafetyFastPath | None = None,
        planner: BrainPlanner | None = None,
        scene_store: PerceptionProvider | SceneStateStore | None = None,
        scene_describer: SceneDescriber | None = None,
        frame_provider: Callable[[], CameraFrame | None] | None = None,
        controller: RobotController | None = None,
        navigator: Navigator | None = None,
        tool_registry: ToolRegistry | None = None,
        conversation_memory: ConversationMemory | None = None,
        companion: CompanionBehavior | None = None,
    ) -> None:
        self.config = config
        self.adapter = adapter
        self.memory = memory
        self.safety = safety or SafetyPolicy(config.safety)
        self.fast_path: SafetyFastPath = fast_path or EmergencySafetyFastPath(adapter)
        self.planner: BrainPlanner | None = (
            planner if planner is not None else create_planner(config.llm)
        )
        self.scene_store: PerceptionProvider = (
            scene_store if scene_store is not None else NullPerceptionProvider()
        )
        self.scene_describer: SceneDescriber | None = scene_describer
        self._frame_provider = frame_provider
        self.navigator: Navigator | None = navigator
        if controller is not None:
            self.controller: RobotController | None = controller
        elif isinstance(navigator, LocalNavigator):
            self.controller = navigator.controller
        else:
            self.controller = None
        self.conversation_memory: ConversationMemory = (
            conversation_memory
            if conversation_memory is not None
            else ConversationMemory(
                self.memory,
                window=config.assistant.conversation_window,
            )
        )
        if tool_registry is not None:
            self.tool_registry: ToolRegistry = tool_registry
            self._expose_tools_to_planner = True
        else:
            self.tool_registry = ToolRegistry(
                confirmation_timeout_seconds=config.assistant.confirmation_timeout_seconds,
                robot_name=config.robot_name,
            )
            if config.assistant.enable_builtin_tools:
                register_builtin_tools(self.tool_registry, self.memory)
            if config.assistant.enable_connectors:
                register_default_connectors(self.tool_registry)
            self._expose_tools_to_planner = config.assistant.expose_tools_to_planner
        self.proactive_queue = ProactiveEventQueue()
        if companion is not None:
            self.companion: CompanionBehavior | None = companion
            if not self.companion.has_greeting_callback:
                self.companion.set_greeting_callback(self._enqueue_companion_greeting)
        elif self.controller is not None:
            self.companion = CompanionBehavior(
                controller=self.controller,
                perception=self.scene_store,
                safety=self.safety,
                navigator=self.navigator if isinstance(self.navigator, LocalNavigator) else None,
                on_greeting=self._enqueue_companion_greeting,
            )
        else:
            self.companion = None
        self._stop_lock = threading.Lock()
        self._stop_epoch: int = 0
        self._proactive_preempt_callback: Callable[[], None] | None = None
        if config.assistant.allow_cloud_escalation and not isinstance(self.planner, EscalatingPlanner):
            self.planner = wrap_planner_with_escalation(
                self.planner,
                enabled=True,
                timeout_seconds=config.assistant.cloud_llm_timeout_seconds,
                base_url=config.assistant.cloud_llm_base_url,
                model=config.assistant.cloud_llm_model,
            )

    def _current_stop_epoch(self) -> int:
        with self._stop_lock:
            return self._stop_epoch

    def _bump_stop_epoch(self) -> int:
        with self._stop_lock:
            self._stop_epoch += 1
            return self._stop_epoch

    def _execute_if_not_stopped(
        self,
        command: RobotCommand,
        stop_epoch: int,
    ) -> CommandResult | None:
        """Execute a robot command only if no emergency stop occurred since stop_epoch."""
        with self._stop_lock:
            if self._stop_epoch != stop_epoch:
                return None
            return self.adapter.execute(command)

    def _safe_log_fast_path_stop(self, transcript: str, fast_stop: CommandResult) -> None:
        """Persist fast-path stop telemetry without ever allowing memory errors to block stop."""
        try:
            self.memory.log_event("transcript", transcript)
            self.memory.log_event("fast_path_stop", transcript)
            self.memory.log_event("command", CommandName.STOP.value)
            self.memory.set_task("stopping")
            self.memory.log_event("response", fast_stop.message)
            self.conversation_memory.add_turn(transcript, fast_stop.message, tool_name=ToolName.STOP.value)
            self._log_state_snapshot(fast_stop.state)
        except Exception as exc:
            logger.warning("Memory logging failed during fast-path stop: %s", exc)

    def _stop_navigator(self) -> None:
        if self.companion is not None:
            try:
                self.companion.emergency_stop()
            except Exception as exc:
                logger.warning("Companion stop failed during halt: %s", exc)
        try:
            if isinstance(self.navigator, LocalNavigator):
                self.navigator.emergency_stop(notify_adapter=False)
            elif self.navigator is not None:
                self.navigator.stop()
            elif isinstance(self.controller, SimulatedRobotController):
                self.controller.emergency_stop(notify_adapter=False)
            elif self.controller is not None:
                self.controller.stop()
        except Exception as exc:
            logger.warning("Navigator stop failed during halt: %s", exc)

    def _sync_navigation_for_command(self, command: RobotCommand) -> None:
        if command.name == CommandName.STOP:
            self.tool_registry.clear_pending_confirmation()
            self._preempt_proactive_speech()
            self._stop_navigator()
            return
        if self.companion is not None and command.name in {
            CommandName.PATROL,
            CommandName.GO_TO_WAYPOINT,
            CommandName.RETURN_HOME,
            CommandName.FOLLOW_ME,
        }:
            self.companion.pause_or_exit(f"navigation:{command.name.value}")
        if command.name == CommandName.STAND:
            if self.controller is not None:
                self.controller.stand()
            return
        if command.name == CommandName.SIT:
            if self.controller is not None:
                self.controller.sit()
            return
        if command.name == CommandName.GO_TO_WAYPOINT and self.navigator is not None:
            self.navigator.navigate_to(command.value or "waypoint")
            return
        if command.name == CommandName.RETURN_HOME and self.navigator is not None:
            self.navigator.navigate_to(self.config.home_waypoint_name)
            return
        if command.name == CommandName.PATROL and isinstance(self.navigator, LocalNavigator):
            self.navigator.start_patrol(area=command.value)

    # -- Phase 6C proactive spoken events --------------------------------
    def _preempt_proactive_speech(self) -> None:
        """Emergency stop: drop queued proactive announcements and suppress new ones until the next command."""
        try:
            self.proactive_queue.suppress()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not clear proactive queue during stop: %s", exc)
        callback = self._proactive_preempt_callback
        if callback is not None:
            try:
                callback()
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Proactive speech cancel callback failed: %s", exc)

    def _enqueue_companion_greeting(self, text: str) -> None:
        """Route CompanionBehavior person-entry greetings through the proactive speech queue."""
        cooldown = (
            self.companion.greeting_cooldown_s
            if self.companion is not None
            else 60.0
        )
        self.enqueue_proactive_event(
            kind="greeting",
            text=text,
            priority=1,
            dedupe_key="companion:person_greeting",
            cooldown_seconds=cooldown,
            source="companion",
        )

    def set_proactive_preempt_callback(self, callback: Callable[[], None] | None) -> None:
        """Register a callback (e.g. VoiceLoop speech cancel) invoked on every emergency stop."""
        self._proactive_preempt_callback = callback

    def enqueue_proactive_event(
        self,
        event: ProactiveEvent | None = None,
        *,
        kind: str = "greeting",
        text: str | None = None,
        priority: int = 0,
        dedupe_key: str | None = None,
        cooldown_seconds: float = 0.0,
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Phase 6B/connector hook: enqueue a proactive spoken event (greeting, home alert, ...)."""
        if event is None:
            if text is None or not text.strip():
                return False
            event = ProactiveEvent(
                kind=kind,
                text=text.strip(),
                priority=priority,
                dedupe_key=dedupe_key,
                cooldown_seconds=cooldown_seconds,
                source=source,
                metadata=metadata,
            )
        return self.proactive_queue.publish(event)

    def poll_proactive_events(
        self,
        *,
        now: datetime | None = None,
        max_events: int | None = None,
    ) -> list[ProactiveEvent]:
        """Enqueue due SQLite timers/reminders, then pop pending proactive events for speech.

        Returns an empty list while proactive speech is suppressed after an emergency stop.
        Never raises: SQLite failures are logged and ignored.
        """
        if self.proactive_queue.suppressed:
            return []
        try:
            due = self.check_due_timers(now=now, mark_fired=True)
        except Exception as exc:
            logger.warning("Could not check due timers for proactive speech: %s", exc)
            due = []
        for record in due:
            label = (record.label or "").strip()
            if record.kind == "reminder":
                text = f"Reminder: {label}." if label else "You have a reminder."
                self.proactive_queue.publish(
                    ProactiveEvent(
                        kind="reminder_due",
                        text=text,
                        priority=6,
                        dedupe_key=f"reminder:{record.id}",
                        source="timers",
                        metadata={"id": record.id},
                    )
                )
            else:
                generic = not label or label.lower() == "timer"
                text = "Your timer is done." if generic else f"Your {label} timer is done."
                self.proactive_queue.publish(
                    ProactiveEvent(
                        kind="timer_due",
                        text=text,
                        priority=5,
                        dedupe_key=f"timer:{record.id}",
                        source="timers",
                        metadata={"id": record.id},
                    )
                )
        events: list[ProactiveEvent] = []
        while max_events is None or len(events) < max_events:
            event = self.proactive_queue.pop_next()
            if event is None:
                break
            events.append(event)
        return events

    def drain_proactive_events(self, *, now: datetime | None = None) -> list[ProactiveEvent]:
        """Alias for poll_proactive_events()."""
        return self.poll_proactive_events(now=now)

    def check_due_timers(
        self,
        *,
        now: datetime | None = None,
        mark_fired: bool = True,
    ) -> list[TimerReminderRecord]:
        """Return any active timers/reminders that are due (optionally marking them fired)."""
        return self.memory.due_timers_reminders(now=now, mark_fired=mark_fired)

    def visualizer_snapshot(self) -> VisualizerSnapshot:
        """Return the current 2D top-down visualizer snapshot for the operator dashboard."""
        state = self.get_state()
        latest_response = self.memory.latest_event("response")
        last_spoken = state.last_spoken_text or (
            latest_response["payload"] if latest_response is not None else None
        )
        companion_mode = self.companion.mode.value if self.companion is not None else "off"
        companion_mood = (
            self.companion.mood.value
            if self.companion is not None and self.companion.mode != CompanionMode.OFF
            else (
                self.controller.mood.value
                if isinstance(self.controller, SimulatedRobotController)
                else "calm"
            )
        )
        active_emote = (
            self.controller.active_emote.value
            if isinstance(self.controller, SimulatedRobotController)
            and self.controller.active_emote is not None
            else None
        )
        frame = self._latest_frame()
        scene = self.scene_store.latest_scene()
        camera_available = frame is not None
        frame_width = frame.width if frame is not None and frame.width > 0 else scene.frame_width
        frame_height = (
            frame.height if frame is not None and frame.height > 0 else scene.frame_height
        )
        if isinstance(self.navigator, LocalNavigator):
            snap = self.navigator.snapshot(
                last_spoken=last_spoken,
                last_command=state.last_command,
                companion_mode=companion_mode,
                companion_mood=companion_mood,
            )
            return replace(
                snap,
                camera_available=camera_available,
                frame_width=frame_width,
                frame_height=frame_height,
            )
        return VisualizerSnapshot(
            pose=state.pose,
            obstacles=scene.obstacles,
            targets=scene.targets,
            planned_path=(),
            velocity=VelocityCommand(),
            detections=scene.detections,
            status=state.mode.value,
            active_target=state.active_behavior,
            last_command=state.last_command,
            last_spoken=last_spoken,
            gait_state=state.mode.value,
            collision_detected=False,
            active_emote=active_emote,
            companion_mode=companion_mode,
            companion_mood=companion_mood,
            camera_available=camera_available,
            frame_width=frame_width,
            frame_height=frame_height,
        )

    def latest_camera_frame(self) -> CameraFrame | None:
        """Return the latest captured camera frame if a frame provider is wired."""
        return self._latest_frame()

    def get_state(self) -> RobotState:
        return self.adapter.get_state()

    def heartbeat(self) -> None:
        self.adapter.heartbeat()

    def recall_last_task(self) -> str:
        last_task = self.memory.last_task()
        if last_task is None:
            return "I have not performed a task yet."
        return f"I was last {last_task}."

    def handle_utterance(self, utterance: str, requested_by: str = "operator") -> BrainResponse:
        transcript = utterance.strip()

        # Run safety fast-path BEFORE any memory logging, confirmation, or planner work
        # so a SQLite failure or slow LLM call can never delay or block emergency_stop().
        if transcript:
            fast_stop = self.fast_path.handle_if_stop(transcript)
            if fast_stop is not None:
                self._bump_stop_epoch()
                self.tool_registry.clear_pending_confirmation()
                self._preempt_proactive_speech()
                self._stop_navigator()
                self._safe_log_fast_path_stop(transcript, fast_stop)
                return BrainResponse(fast_stop.accepted, transcript, fast_stop.message, fast_stop.state)

        # A real (non-stop) user command lifts the post-stop proactive-speech suppression.
        if transcript:
            self.proactive_queue.resume()

        self.memory.log_event("transcript", transcript)

        if not transcript:
            self.adapter.heartbeat()
            return self._respond(False, transcript, "I did not hear anything.")

        stop_epoch = self._current_stop_epoch()
        self.adapter.heartbeat()

        # Check pending confirmation gate before planner or deterministic routing.
        confirmation_result = self.tool_registry.handle_confirmation_reply(transcript)
        if confirmation_result is not None:
            return self._respond_tool_result(
                confirmation_result,
                transcript=transcript,
                tool_name=str(confirmation_result.data.get("tool", "confirmation")),
            )

        normalized = self._normalize_utterance(transcript)
        if normalized in {"status", "state"}:
            return self._respond(True, transcript, self._status_summary(self.get_state()))
        if "what were you doing" in normalized or "last task" in normalized:
            return self._respond(True, transcript, self.recall_last_task())

        companion_response = self._handle_companion_or_emote(
            normalized=normalized,
            transcript=transcript,
            requested_by=requested_by,
            stop_epoch=stop_epoch,
        )
        if companion_response is not None:
            return companion_response

        invalid_tool_error: InvalidToolCallError | None = None
        if self.planner is not None:
            context = PlannerContext(
                utterance=transcript,
                robot_state=self.get_state(),
                scene=self.scene_store.latest_scene(),
                recent_turns=self.conversation_memory.window(),
                last_task=self.memory.last_task(),
                robot_name=self.config.robot_name,
                extra_tool_schemas=(
                    tuple(self.tool_registry.schemas()) if self._expose_tools_to_planner else ()
                ),
                conversation_summary=self.conversation_memory.summary(),
                persona_style=self.config.assistant.persona_style,
            )
            try:
                decision = self.planner.plan(context)
            except InvalidToolCallError as exc:
                invalid_tool_error = exc
                self.memory.log_event("planner_invalid_tool", str(exc))
                logger.warning("Local planner returned invalid tool call: %s", exc)
            except PlannerError as exc:
                self.memory.log_event("planner_fallback", str(exc))
                logger.warning("Local planner unavailable, falling back to fixed command set: %s", exc)
            else:
                if decision.assistant_tool_call is not None:
                    return self._execute_assistant_tool_call(
                        decision.assistant_tool_call,
                        transcript=transcript,
                    )
                if decision.tool_call is not None:
                    return self._execute_tool_call(
                        decision.tool_call,
                        transcript=transcript,
                        requested_by=requested_by,
                        stop_epoch=stop_epoch,
                    )

        deterministic_tool = self._plan_scene_query(transcript)
        if deterministic_tool is not None:
            return self._execute_tool_call(
                deterministic_tool,
                transcript=transcript,
                requested_by=requested_by,
                stop_epoch=stop_epoch,
            )

        assistant_fallback = self._plan_assistant_fallback(transcript)
        if assistant_fallback is not None:
            if isinstance(assistant_fallback, str):
                return self._respond(True, transcript, assistant_fallback, tool_name="conversation_memory")
            return self._execute_assistant_tool_call(assistant_fallback, transcript=transcript)

        planned = self.plan_utterance(transcript, requested_by=requested_by)
        if planned is None:
            if invalid_tool_error is not None:
                return self._respond(
                    False,
                    transcript,
                    "I received an invalid tool call and did not move the robot.",
                )
            return self._respond(False, transcript, "I can only handle the MVP command set right now.")

        try:
            self.safety.validate(self.get_state(), planned.command)
        except SafetyError as exc:
            self.memory.log_event("safety_rejection", str(exc))
            return self._respond(False, transcript, f"Command rejected: {exc}")

        result = self._execute_if_not_stopped(planned.command, stop_epoch)
        if result is None:
            self.memory.log_event("stop_epoch_abort", planned.command.name.value)
            return self._respond(
                False,
                transcript,
                "Command aborted because emergency stop was triggered.",
            )

        self._sync_navigation_for_command(planned.command)
        state = self.get_state()
        self.memory.log_event("command", planned.command.name.value)
        self.memory.set_task(planned.rationale)
        if planned.command.name == CommandName.SPEAK and planned.command.value:
            self.memory.remember("last_spoken_text", planned.command.value)
        self.memory.log_event("response", result.message)
        self.conversation_memory.add_turn(transcript, result.message, tool_name=planned.command.name.value)
        self._log_state_snapshot(state)
        return BrainResponse(result.accepted, transcript, result.message, state)

    def _execute_assistant_tool_call(
        self,
        call: AssistantToolCall,
        *,
        transcript: str,
    ) -> BrainResponse:
        result = self.tool_registry.invoke(call.name, call.arguments)
        return self._respond_tool_result(result, transcript=transcript, tool_name=call.name)

    def _respond_tool_result(
        self,
        result: ToolResult,
        *,
        transcript: str,
        tool_name: str,
    ) -> BrainResponse:
        self.memory.log_event("assistant_tool", tool_name)
        self.memory.set_task(f"running {tool_name}")
        return self._respond(result.ok, transcript, result.spoken, tool_name=tool_name)

    def _plan_assistant_fallback(self, utterance: str) -> AssistantToolCall | str | None:
        """Deterministic offline fallback for Phase 6A assistant queries."""
        normalized = self._normalize_utterance(utterance)

        # Multi-turn recall of previous question
        if normalized in {
            "what did i just ask",
            "what did i just say",
            "what was my last question",
            "repeat my last question",
        }:
            last = self.conversation_memory.last_turn()
            if last is None:
                return "We have not had an earlier turn yet."
            return f"You just asked: {last.utterance}"

        # Time / date / day / tomorrow (including follow-ups like "and what day is it?")
        if self.tool_registry.get("get_time") is not None:
            if normalized in {"what time is it", "what's the time", "whats the time", "current time", "tell me the time"}:
                return AssistantToolCall(name="get_time", arguments={"kind": "time"})
            if normalized in {
                "what day is it",
                "and what day is it",
                "what day is today",
                "what is today's date",
                "whats the date",
                "what's the date",
                "what is the date",
                "and the date",
            }:
                return AssistantToolCall(name="get_time", arguments={"kind": "day"})
            if normalized in {"and tomorrow", "what day is tomorrow", "whats tomorrow", "what's tomorrow"}:
                return AssistantToolCall(name="get_time", arguments={"kind": "tomorrow"})

        # Timers
        if self.tool_registry.get("set_timer") is not None:
            match = _TIMER_FOR_RE.match(normalized) or _TIMER_PREFIX_RE.match(normalized)
            if match is not None:
                seconds = _duration_to_seconds(match.group(1), match.group(2))
                label = (match.group(3) or "").strip()
                args: dict[str, Any] = {"duration_seconds": seconds}
                if label:
                    args["label"] = label
                return AssistantToolCall(name="set_timer", arguments=args)

        # Reminders
        if self.tool_registry.get("set_reminder") is not None:
            rem_match = _REMINDER_RE.match(normalized)
            if rem_match is not None:
                seconds = _duration_to_seconds(rem_match.group(1), rem_match.group(2))
                label = rem_match.group(3).strip()
                return AssistantToolCall(
                    name="set_reminder",
                    arguments={"label": label, "duration_seconds": seconds},
                )

        # List timers / reminders
        if self.tool_registry.get("list_timers") is not None:
            if normalized in {
                "list timers",
                "what timers are set",
                "active timers",
                "show timers",
                "list reminders",
                "what reminders do i have",
                "active reminders",
            }:
                kind = "reminder" if "reminder" in normalized else None
                args = {"kind": kind} if kind else {}
                return AssistantToolCall(name="list_timers", arguments=args)

        # Cancel timers / reminders
        if self.tool_registry.get("cancel_timer") is not None:
            if normalized in {"cancel timer", "cancel timers", "cancel all timers", "clear timers"}:
                return AssistantToolCall(name="cancel_timer", arguments={"kind": "timer"})
            if normalized in {"cancel reminder", "cancel reminders", "cancel all reminders"}:
                return AssistantToolCall(name="cancel_timer", arguments={"kind": "reminder"})
            for prefix in ("cancel timer for ", "cancel the timer for ", "cancel timer "):
                if normalized.startswith(prefix):
                    label = normalized[len(prefix) :].strip()
                    if label:
                        return AssistantToolCall(
                            name="cancel_timer",
                            arguments={"kind": "timer", "label": label},
                        )

        # Save notes
        if self.tool_registry.get("save_note") is not None:
            raw_stripped = utterance.strip()
            for prefix in (
                "remember that ",
                "remember to ",
                "remember ",
                "save a note that ",
                "save a note ",
                "save note ",
                "take a note that ",
                "take a note ",
                "note that ",
            ):
                if normalized.startswith(prefix):
                    idx = raw_stripped.lower().find(prefix)
                    content = (
                        raw_stripped[idx + len(prefix) :].strip().rstrip(".!?").strip()
                        if idx != -1
                        else normalized[len(prefix) :].strip()
                    )
                    if content:
                        return AssistantToolCall(name="save_note", arguments={"content": content})

        # Recall notes
        if self.tool_registry.get("recall_notes") is not None:
            if normalized in {
                "what did i ask you to remember",
                "what did you remember",
                "recall notes",
                "recall my notes",
                "list notes",
                "list my notes",
                "show my notes",
                "what are my notes",
            }:
                return AssistantToolCall(name="recall_notes", arguments={})
            for prefix in ("search notes for ", "recall notes about ", "find note about ", "find notes about "):
                if normalized.startswith(prefix):
                    query = normalized[len(prefix) :].strip()
                    if query:
                        return AssistantToolCall(name="recall_notes", arguments={"query": query})

        return None

    def _execute_tool_call(
        self,
        tool_call: ToolCall,
        *,
        transcript: str,
        requested_by: str,
        stop_epoch: int,
    ) -> BrainResponse:
        if tool_call.name == ToolName.STOP:
            self._bump_stop_epoch()
            self.tool_registry.clear_pending_confirmation()
            self._preempt_proactive_speech()
            result = self.adapter.emergency_stop()
            self._stop_navigator()
            state = self.get_state()
            self.memory.log_event("tool", ToolName.STOP.value)
            self.memory.log_event("command", CommandName.STOP.value)
            self.memory.set_task("stopping")
            self.memory.log_event("response", result.message)
            self.conversation_memory.add_turn(transcript, result.message, tool_name=ToolName.STOP.value)
            self._log_state_snapshot(state)
            return BrainResponse(result.accepted, transcript, result.message, state)

        if tool_call.name == ToolName.SPEAK:
            text = str(tool_call.arguments["text"]).strip()
            self.memory.log_event("tool", ToolName.SPEAK.value)
            self.memory.remember("last_spoken_text", text)
            self.memory.set_task(f'speaking "{text}"')
            return self._respond(True, transcript, text, tool_name=ToolName.SPEAK.value)

        if tool_call.name == ToolName.LOOK_FOR:
            query = str(tool_call.arguments["object"]).strip()
            self.memory.log_event("tool", ToolName.LOOK_FOR.value)
            self.memory.set_task(f"looking for {query}")
            if isinstance(self.navigator, LocalNavigator):
                self.navigator.look_for(query)
            reply = self._handle_look_for(query)
            return self._respond(True, transcript, reply, tool_name=ToolName.LOOK_FOR.value)

        if tool_call.name == ToolName.DESCRIBE_SCENE:
            prompt = str(tool_call.arguments.get("prompt", "")).strip() or "What do you see?"
            self.memory.log_event("tool", ToolName.DESCRIBE_SCENE.value)
            self.memory.set_task("describing the scene")
            reply = self._handle_describe_scene(prompt)
            return self._respond(True, transcript, reply, tool_name=ToolName.DESCRIBE_SCENE.value)

        if tool_call.name == ToolName.NAVIGATE_TO:
            target = str(tool_call.arguments["target"]).strip()
            command = RobotCommand(
                CommandName.GO_TO_WAYPOINT,
                value=target,
                requested_by=requested_by,
            )
            return self._execute_motion_tool(
                tool_name=ToolName.NAVIGATE_TO,
                command=command,
                rationale=f"navigating to {target}",
                transcript=transcript,
                stop_epoch=stop_epoch,
            )

        if tool_call.name == ToolName.PATROL:
            area_raw = tool_call.arguments.get("area")
            area = str(area_raw).strip() if isinstance(area_raw, str) and area_raw.strip() else None
            command = RobotCommand(
                CommandName.PATROL,
                value=area,
                requested_by=requested_by,
            )
            rationale = f"patrolling {area}" if area else "patrolling"
            return self._execute_motion_tool(
                tool_name=ToolName.PATROL,
                command=command,
                rationale=rationale,
                transcript=transcript,
                stop_epoch=stop_epoch,
            )

        return self._respond(
            False,
            transcript,
            "I received an invalid tool call and did not move the robot.",
        )

    def _execute_motion_tool(
        self,
        *,
        tool_name: ToolName,
        command: RobotCommand,
        rationale: str,
        transcript: str,
        stop_epoch: int,
    ) -> BrainResponse:
        try:
            self.safety.validate(self.get_state(), command)
        except SafetyError as exc:
            self.memory.log_event("safety_rejection", str(exc))
            return self._respond(
                False,
                transcript,
                f"Command rejected: {exc}",
                tool_name=tool_name.value,
            )

        result = self._execute_if_not_stopped(command, stop_epoch)
        if result is None:
            self.memory.log_event("stop_epoch_abort", tool_name.value)
            return self._respond(
                False,
                transcript,
                "Command aborted because emergency stop was triggered.",
                tool_name=tool_name.value,
            )

        self._sync_navigation_for_command(command)
        state = self.get_state()
        self.memory.log_event("tool", tool_name.value)
        self.memory.log_event("command", command.name.value)
        self.memory.set_task(rationale)
        self.memory.log_event("response", result.message)
        self.conversation_memory.add_turn(transcript, result.message, tool_name=tool_name.value)
        self._log_state_snapshot(state)
        return BrainResponse(result.accepted, transcript, result.message, state)

    def _handle_look_for(self, query: str) -> str:
        scene = self.scene_store.latest_scene()
        needle = query.lower()
        matches = [
            det
            for det in scene.detections
            if needle in det.label.lower() or det.label.lower() in needle
        ]
        if not matches:
            return f"I do not see a {query} in the current scene."
        matches.sort(key=lambda det: det.confidence, reverse=True)
        if len(matches) == 1:
            det = matches[0]
            return (
                f"I found a {det.label} {_bearing_phrase(det.bearing)} "
                f"({det.proximity.value}, {det.confidence:.0%} confidence)."
            )
        summary = ", ".join(
            f"{det.label} ({det.bearing.value}, {det.proximity.value})"
            for det in matches[:3]
        )
        return f"I found {len(matches)} {query} detections: {summary}."

    def _latest_frame(self) -> CameraFrame | None:
        if self._frame_provider is not None:
            return self._frame_provider()
        getter = getattr(self.scene_store, "latest_frame", None)
        if callable(getter):
            frame = getter()
            if isinstance(frame, CameraFrame):
                return frame
        return None

    def _handle_describe_scene(self, prompt: str) -> str:
        scene = self.scene_store.latest_scene()
        describer: SceneDescriber | None = self.scene_describer
        if describer is None and self.config.vision.vlm_enabled:
            describer = create_scene_describer(
                self.config.vision,
                base_url=self.config.llm.base_url,
            )

        if describer is not None:
            frame = self._latest_frame()
            if frame is not None:
                try:
                    description = describer.describe(frame, prompt=prompt).strip()
                    if description:
                        return description
                except (SceneDescriptionError, Exception) as exc:
                    self.memory.log_event("vlm_fallback", str(exc))
                    logger.warning("On-demand VLM failed, falling back to SceneState summary: %s", exc)

        return summarize_scene(scene)

    def _plan_scene_query(self, utterance: str) -> ToolCall | None:
        normalized = self._normalize_utterance(utterance)
        if normalized in {"what do you see", "describe scene", "describe the scene"}:
            return ToolCall(name=ToolName.DESCRIBE_SCENE, arguments={"prompt": utterance.strip()})
        for prefix in ("look for a ", "look for an ", "look for the ", "look for "):
            if normalized.startswith(prefix):
                target = normalized[len(prefix) :].strip()
                if target:
                    return ToolCall(name=ToolName.LOOK_FOR, arguments={"object": target})
        return None

    def _normalize_utterance(self, utterance: str) -> str:
        normalized = utterance.strip().lower()
        wake = f"{self.config.robot_name.lower()},"
        if normalized.startswith(wake):
            normalized = normalized[len(wake) :].strip()
        elif normalized.startswith(self.config.robot_name.lower()):
            normalized = normalized[len(self.config.robot_name) :].strip(" ,")
        return normalized.rstrip(".!?").strip()

    def plan_utterance(self, utterance: str, requested_by: str) -> PlannedAction | None:
        normalized = self._normalize_utterance(utterance)

        if normalized in {"stand", "stand up"}:
            return PlannedAction(RobotCommand(CommandName.STAND, requested_by=requested_by), "standing by")
        if normalized in {"sit", "sit down"}:
            return PlannedAction(RobotCommand(CommandName.SIT, requested_by=requested_by), "sitting")
        if normalized in {"stop", "halt", "freeze"}:
            return PlannedAction(RobotCommand(CommandName.STOP, requested_by=requested_by), "stopping")
        if normalized in {"follow me", "come with me"}:
            return PlannedAction(RobotCommand(CommandName.FOLLOW_ME, requested_by=requested_by), "following you")
        if normalized in {"return home", "go home", "return to dock"}:
            return PlannedAction(RobotCommand(CommandName.RETURN_HOME, requested_by=requested_by), "returning home")
        if normalized in {"patrol", "start patrol"}:
            return PlannedAction(RobotCommand(CommandName.PATROL, requested_by=requested_by), "patrolling")
        if normalized in {"snapshot", "capture snapshot", "take a picture"}:
            return PlannedAction(RobotCommand(CommandName.CAPTURE_SNAPSHOT, requested_by=requested_by), "capturing a snapshot")
        if normalized.startswith("say "):
            raw = utterance.strip()
            say_idx = raw.lower().find("say ")
            text = raw[say_idx + 4 :].strip()
            return PlannedAction(
                RobotCommand(CommandName.SPEAK, value=text, requested_by=requested_by),
                f'speaking "{text}"',
            )

        if self.config.cloud_available:
            if "waypoint" in normalized or "kitchen" in normalized:
                target = "kitchen" if "kitchen" in normalized else "waypoint"
                return PlannedAction(
                    RobotCommand(CommandName.GO_TO_WAYPOINT, value=target, requested_by=requested_by),
                    f"navigating to {target}",
                )
            for prefix in (
                "go to the ",
                "go to a ",
                "go to an ",
                "go to ",
                "navigate to the ",
                "navigate to a ",
                "navigate to an ",
                "navigate to ",
            ):
                if normalized.startswith(prefix):
                    target = normalized[len(prefix) :].strip()
                    if target:
                        return PlannedAction(
                            RobotCommand(
                                CommandName.GO_TO_WAYPOINT,
                                value=target,
                                requested_by=requested_by,
                            ),
                            f"navigating to {target}",
                        )
            if "introduce yourself" in normalized:
                text = "I am Panther X, your simulation-first companion robot."
                return PlannedAction(
                    RobotCommand(CommandName.SPEAK, value=text, requested_by=requested_by),
                    "introducing myself",
                )
        return None

    def _respond(
        self,
        ok: bool,
        transcript: str,
        spoken_response: str,
        *,
        tool_name: str | None = None,
    ) -> BrainResponse:
        state = self.get_state()
        self.memory.log_event("response", spoken_response)
        if transcript:
            self.conversation_memory.add_turn(transcript, spoken_response, tool_name=tool_name)
        self._log_state_snapshot(state)
        return BrainResponse(ok, transcript, spoken_response, state)

    def _handle_companion_or_emote(
        self,
        *,
        normalized: str,
        transcript: str,
        requested_by: str,
        stop_epoch: int,
    ) -> BrainResponse | None:
        """Handle Phase 6B spoken companion-mode and dog-emote triggers safely."""
        mode_triggers: dict[str, CompanionMode] = {
            "hang out": CompanionMode.HANG_OUT,
            "hangout": CompanionMode.HANG_OUT,
            "companion mode": CompanionMode.HANG_OUT,
            "heel": CompanionMode.HEEL,
            "chill": CompanionMode.CHILL,
            "chill mode": CompanionMode.CHILL,
            "companion off": CompanionMode.OFF,
            "stop hanging out": CompanionMode.OFF,
            "stop companion": CompanionMode.OFF,
        }
        if normalized in mode_triggers:
            target_mode = mode_triggers[normalized]
            if self.companion is None:
                return self._respond(
                    False,
                    transcript,
                    "Companion mode requires a robot controller.",
                )
            if self._current_stop_epoch() != stop_epoch:
                return self._respond(
                    False,
                    transcript,
                    "Command aborted because emergency stop was triggered.",
                )
            try:
                reply = self.companion.set_mode(target_mode, requested_by=requested_by)
            except SafetyError as exc:
                self.memory.log_event("safety_rejection", str(exc))
                return self._respond(False, transcript, f"Command rejected: {exc}")
            self.memory.log_event("companion_mode", target_mode.value)
            self.memory.set_task(f"companion:{target_mode.value}")
            return self._respond(True, transcript, reply)

        emote_triggers: dict[str, DogEmote] = {
            "lie down": DogEmote.LIE_DOWN,
            "lay down": DogEmote.LIE_DOWN,
            "shake": DogEmote.SHAKE_PAW,
            "shake paw": DogEmote.SHAKE_PAW,
            "give me your paw": DogEmote.SHAKE_PAW,
            "bow": DogEmote.PLAY_BOW,
            "play bow": DogEmote.PLAY_BOW,
            "wiggle": DogEmote.HAPPY_WIGGLE,
            "happy wiggle": DogEmote.HAPPY_WIGGLE,
            "greet": DogEmote.GREET,
            "say hi": DogEmote.GREET,
            "rest": DogEmote.IDLE_REST,
            "take a nap": DogEmote.IDLE_REST,
        }
        if normalized not in emote_triggers:
            return None

        emote = emote_triggers[normalized]
        emote_target: EmoteController | None = None
        if isinstance(self.controller, EmoteController):
            emote_target = self.controller
        elif isinstance(self.adapter, EmoteController):
            emote_target = self.adapter

        if emote_target is None:
            return self._respond(
                False,
                transcript,
                "This robot controller does not support dog emotes.",
            )

        safety_cmd = RobotCommand(
            CommandName.SIT if emote == DogEmote.SIT else CommandName.STAND,
            requested_by=requested_by,
        )
        try:
            self.safety.validate(self.get_state(), safety_cmd)
        except SafetyError as exc:
            self.memory.log_event("safety_rejection", str(exc))
            return self._respond(False, transcript, f"Command rejected: {exc}")

        with self._stop_lock:
            if self._stop_epoch != stop_epoch:
                self.memory.log_event("stop_epoch_abort", f"emote:{emote.value}")
                return self._respond(
                    False,
                    transcript,
                    "Command aborted because emergency stop was triggered.",
                )
            result = emote_target.perform_emote(emote)

        self.memory.log_event("emote", emote.value)
        self.memory.set_task(f"emote:{emote.value}")
        state = self.get_state()
        self.memory.log_event("response", result.message)
        self.memory.record_turn(transcript, result.message)
        self.conversation_memory.add_turn(transcript, result.message)
        self._log_state_snapshot(state)
        return BrainResponse(result.accepted, transcript, result.message, state)

    def _status_summary(self, state: RobotState) -> str:
        fault = state.fault_state or "none"
        return (
            f"Mode={state.mode.value}, battery={state.battery_percent:.1f}%, "
            f"fault={fault}, behavior={state.active_behavior or 'none'}."
        )

    def _log_state_snapshot(self, state: RobotState) -> None:
        payload = json.dumps(
            {
                "mode": state.mode.value,
                "battery_percent": state.battery_percent,
                "fault_state": state.fault_state,
                "last_command": state.last_command,
                "active_behavior": state.active_behavior,
                "pose": {
                    "x": state.pose.x,
                    "y": state.pose.y,
                    "heading_deg": state.pose.heading_deg,
                },
            }
        )
        self.memory.log_event("state", payload)
