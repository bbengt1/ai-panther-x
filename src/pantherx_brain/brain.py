from __future__ import annotations

import json
from dataclasses import dataclass

from .config import BrainConfig
from .memory import MemoryStore
from .models import CommandName, PlannedAction, RobotCommand, RobotState
from .robot_api import RobotAdapter
from .safety import SafetyError, SafetyPolicy
from .voice.fast_path import EmergencySafetyFastPath, SafetyFastPath


@dataclass(slots=True)
class BrainResponse:
    ok: bool
    transcript: str
    spoken_response: str
    state: RobotState


class BrainService:
    def __init__(
        self,
        config: BrainConfig,
        adapter: RobotAdapter,
        memory: MemoryStore,
        safety: SafetyPolicy | None = None,
        fast_path: SafetyFastPath | None = None,
    ) -> None:
        self.config = config
        self.adapter = adapter
        self.memory = memory
        self.safety = safety or SafetyPolicy(config.safety)
        self.fast_path: SafetyFastPath = fast_path or EmergencySafetyFastPath(adapter)

    def get_state(self) -> RobotState:
        return self.adapter.get_state()

    def heartbeat(self) -> None:
        self.adapter.heartbeat()

    def recall_last_task(self) -> str:
        last_task = self.memory.latest_memory("last_task")
        if last_task is None:
            return "I have not performed a task yet."
        return f"I was last {last_task.value}."

    def handle_utterance(self, utterance: str, requested_by: str = "operator") -> BrainResponse:
        transcript = utterance.strip()
        self.memory.log_event("transcript", transcript)

        if not transcript:
            self.adapter.heartbeat()
            return self._respond(False, transcript, "I did not hear anything.")

        fast_stop = self.fast_path.handle_if_stop(transcript)
        if fast_stop is not None:
            self.memory.log_event("fast_path_stop", transcript)
            self.memory.log_event("command", CommandName.STOP.value)
            self.memory.remember("last_task", "stopping")
            self.memory.log_event("response", fast_stop.message)
            self._log_state_snapshot(fast_stop.state)
            return BrainResponse(fast_stop.accepted, transcript, fast_stop.message, fast_stop.state)

        self.adapter.heartbeat()

        normalized = self._normalize_utterance(transcript)
        if normalized in {"status", "state"}:
            return self._respond(True, transcript, self._status_summary(self.get_state()))
        if "what were you doing" in normalized or "last task" in normalized:
            return self._respond(True, transcript, self.recall_last_task())

        planned = self.plan_utterance(transcript, requested_by=requested_by)
        if planned is None:
            return self._respond(False, transcript, "I can only handle the MVP command set right now.")

        try:
            self.safety.validate(self.get_state(), planned.command)
        except SafetyError as exc:
            self.memory.log_event("safety_rejection", str(exc))
            return self._respond(False, transcript, f"Command rejected: {exc}")

        result = self.adapter.execute(planned.command)
        self.memory.log_event("command", planned.command.name.value)
        self.memory.remember("last_task", planned.rationale)
        if planned.command.name == CommandName.SPEAK and planned.command.value:
            self.memory.remember("last_spoken_text", planned.command.value)
        self._log_state_snapshot(result.state)
        return BrainResponse(result.accepted, transcript, result.message, result.state)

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
            if "introduce yourself" in normalized:
                text = "I am Panther X, your simulation-first companion robot."
                return PlannedAction(
                    RobotCommand(CommandName.SPEAK, value=text, requested_by=requested_by),
                    "introducing myself",
                )
        return None

    def _respond(self, ok: bool, transcript: str, spoken_response: str) -> BrainResponse:
        state = self.get_state()
        self.memory.log_event("response", spoken_response)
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
            }
        )
        self.memory.log_event("state", payload)
