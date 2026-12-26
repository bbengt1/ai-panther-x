from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass

from .config import BrainConfig
from .llm import (
    BrainPlanner,
    InvalidToolCallError,
    PlannerContext,
    PlannerError,
    create_planner,
    summarize_scene,
)
from .memory import MemoryStore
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
from .robot_api import RobotAdapter
from .safety import SafetyError, SafetyPolicy
from .vision.camera import CameraFrame
from .vision.scene import SceneStateStore
from .vision.vlm import SceneDescriber, SceneDescriptionError, create_scene_describer
from .voice.fast_path import EmergencySafetyFastPath, SafetyFastPath

logger = logging.getLogger(__name__)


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
        self._stop_lock = threading.Lock()
        self._stop_epoch: int = 0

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
            self.memory.record_turn(transcript, fast_stop.message, tool_name=ToolName.STOP.value)
            self._log_state_snapshot(fast_stop.state)
        except Exception as exc:
            logger.warning("Memory logging failed during fast-path stop: %s", exc)

    def _stop_navigator(self) -> None:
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
            self._stop_navigator()
            return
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

    def visualizer_snapshot(self) -> VisualizerSnapshot:
        """Return the current 2D top-down visualizer snapshot for the operator dashboard."""
        state = self.get_state()
        latest_response = self.memory.latest_event("response")
        last_spoken = state.last_spoken_text or (
            latest_response["payload"] if latest_response is not None else None
        )
        if isinstance(self.navigator, LocalNavigator):
            return self.navigator.snapshot(
                last_spoken=last_spoken,
                last_command=state.last_command,
            )
        scene = self.scene_store.latest_scene()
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
        )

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

        # Run safety fast-path BEFORE any memory logging or planner work so a
        # SQLite failure or slow LLM call can never delay or block emergency_stop().
        if transcript:
            fast_stop = self.fast_path.handle_if_stop(transcript)
            if fast_stop is not None:
                self._bump_stop_epoch()
                self._stop_navigator()
                self._safe_log_fast_path_stop(transcript, fast_stop)
                return BrainResponse(fast_stop.accepted, transcript, fast_stop.message, fast_stop.state)

        self.memory.log_event("transcript", transcript)

        if not transcript:
            self.adapter.heartbeat()
            return self._respond(False, transcript, "I did not hear anything.")

        stop_epoch = self._current_stop_epoch()
        self.adapter.heartbeat()

        normalized = self._normalize_utterance(transcript)
        if normalized in {"status", "state"}:
            return self._respond(True, transcript, self._status_summary(self.get_state()))
        if "what were you doing" in normalized or "last task" in normalized:
            return self._respond(True, transcript, self.recall_last_task())

        invalid_tool_error: InvalidToolCallError | None = None
        if self.planner is not None:
            context = PlannerContext(
                utterance=transcript,
                robot_state=self.get_state(),
                scene=self.scene_store.latest_scene(),
                recent_turns=tuple(self.memory.recent_turns(limit=6)),
                last_task=self.memory.last_task(),
                robot_name=self.config.robot_name,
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
        self.memory.record_turn(transcript, result.message, tool_name=planned.command.name.value)
        self._log_state_snapshot(state)
        return BrainResponse(result.accepted, transcript, result.message, state)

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
            result = self.adapter.emergency_stop()
            self._stop_navigator()
            state = self.get_state()
            self.memory.log_event("tool", ToolName.STOP.value)
            self.memory.log_event("command", CommandName.STOP.value)
            self.memory.set_task("stopping")
            self.memory.log_event("response", result.message)
            self.memory.record_turn(transcript, result.message, tool_name=ToolName.STOP.value)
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
        self.memory.record_turn(transcript, result.message, tool_name=tool_name.value)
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
            normalized = normalized[len(wake):].strip()
        elif normalized.startswith(self.config.robot_name.lower()):
            normalized = normalized[len(self.config.robot_name):].strip(" ,")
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
            self.memory.record_turn(transcript, spoken_response, tool_name=tool_name)
        self._log_state_snapshot(state)
        return BrainResponse(ok, transcript, spoken_response, state)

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
