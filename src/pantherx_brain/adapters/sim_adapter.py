from __future__ import annotations

from dataclasses import replace

from ..models import (
    CommandName,
    CommandResult,
    RobotCommand,
    RobotMode,
    RobotPose,
    RobotState,
    utc_now,
)
from ..robot_api import RobotAdapter


class SimRobotAdapter(RobotAdapter):
    def __init__(self, *, external_pose_control: bool = False) -> None:
        self._state = RobotState(mode=RobotMode.SITTING)
        self._external_pose_control = external_pose_control

    def set_external_pose_control(self, enabled: bool) -> None:
        """Delegate pose updates to an attached RobotController instead of discrete jumps."""
        self._external_pose_control = enabled

    def get_state(self) -> RobotState:
        self._state.updated_at = utc_now()
        return replace(self._state)

    def heartbeat(self) -> None:
        self._state.last_heartbeat_at = utc_now()
        self._state.updated_at = utc_now()

    def sync_pose(self, pose: RobotPose) -> None:
        """Synchronize the simulated adapter pose with a RobotController."""
        self._state.pose = RobotPose(x=pose.x, y=pose.y, heading_deg=pose.heading_deg)
        self._state.updated_at = utc_now()

    def set_emote(self, emote_name: str | None) -> None:
        """Record an active emote in ``active_behavior`` without moving the robot pose."""
        self._state.active_behavior = f"emote:{emote_name}" if emote_name else None
        self._state.updated_at = utc_now()

    def emergency_stop(self) -> CommandResult:
        self._state.mode = RobotMode.STOPPED
        self._state.active_behavior = None
        self._state.last_command = CommandName.STOP.value
        self._state.updated_at = utc_now()
        return CommandResult(True, "Emergency stop executed.", self.get_state())

    def execute(self, command: RobotCommand) -> CommandResult:
        self.heartbeat()
        self._state.last_command = command.name.value
        message = self._apply(command)
        self._state.updated_at = utc_now()
        return CommandResult(True, message, self.get_state())

    def inject_fault(self, fault_state: str | None) -> None:
        self._state.fault_state = fault_state
        self._state.mode = RobotMode.FAULT if fault_state else RobotMode.IDLE
        self._state.updated_at = utc_now()

    def set_manual_override(self, enabled: bool) -> None:
        self._state.manual_override = enabled
        self._state.mode = RobotMode.MANUAL_OVERRIDE if enabled else RobotMode.IDLE
        self._state.updated_at = utc_now()

    def set_battery_percent(self, battery_percent: float) -> None:
        self._state.battery_percent = battery_percent
        self._state.updated_at = utc_now()

    def _apply(self, command: RobotCommand) -> str:
        if command.name == CommandName.STAND:
            self._state.mode = RobotMode.STANDING
            self._state.active_behavior = None
            return "Standing by."
        if command.name == CommandName.SIT:
            self._state.mode = RobotMode.SITTING
            self._state.active_behavior = None
            return "Sitting."
        if command.name == CommandName.FOLLOW_ME:
            self._state.mode = RobotMode.FOLLOWING
            self._state.active_behavior = "follow_me"
            if not self._external_pose_control:
                self._state.pose = RobotPose(
                    x=self._state.pose.x + 0.5,
                    y=self._state.pose.y + 0.5,
                    heading_deg=15.0,
                )
            self._state.battery_percent = max(0.0, self._state.battery_percent - 1.5)
            return "Following target in simulation."
        if command.name == CommandName.GO_TO_WAYPOINT:
            target = command.value or "waypoint"
            self._state.mode = RobotMode.NAVIGATING
            self._state.active_behavior = f"go_to:{target}"
            if not self._external_pose_control:
                if target == "dock":
                    self._state.pose = RobotPose()
                else:
                    self._state.pose = RobotPose(x=2.0, y=1.0, heading_deg=90.0)
            self._state.battery_percent = max(0.0, self._state.battery_percent - 1.0)
            return f"Navigating to {target}."
        if command.name == CommandName.PATROL:
            self._state.mode = RobotMode.PATROLLING
            self._state.active_behavior = "patrol"
            if not self._external_pose_control:
                self._state.pose = RobotPose(x=1.0, y=1.0, heading_deg=180.0)
            self._state.battery_percent = max(0.0, self._state.battery_percent - 2.0)
            return "Patrol started."
        if command.name == CommandName.RETURN_HOME:
            self._state.mode = RobotMode.NAVIGATING
            self._state.active_behavior = "return_home"
            if not self._external_pose_control:
                self._state.pose = RobotPose()
            return "Returning home."
        if command.name == CommandName.STOP:
            self._state.mode = RobotMode.STOPPED
            self._state.active_behavior = None
            return "Stopping current action."
        if command.name == CommandName.SPEAK:
            self._state.last_spoken_text = command.value or ""
            return self._state.last_spoken_text
        if command.name == CommandName.CAPTURE_SNAPSHOT:
            return "Snapshot captured from simulated front camera."
        raise ValueError(f"Unsupported command: {command.name}")
