from __future__ import annotations

from .config import SafetyConfig
from .models import CommandName, RobotCommand, RobotMode, RobotState, utc_now


class SafetyError(RuntimeError):
    pass


class SafetyPolicy:
    def __init__(self, config: SafetyConfig) -> None:
        self.config = config

    def validate(self, state: RobotState, command: RobotCommand) -> None:
        if state.manual_override:
            raise SafetyError("manual override is active")
        if state.fault_state:
            raise SafetyError(f"robot faulted: {state.fault_state}")
        if command.name != CommandName.STOP and state.battery_percent < self.config.minimum_battery_percent:
            raise SafetyError("battery below minimum threshold")
        if command.name not in {CommandName.STOP, CommandName.SPEAK}:
            age_seconds = (utc_now() - state.last_heartbeat_at).total_seconds()
            if age_seconds > self.config.heartbeat_timeout_seconds:
                raise SafetyError("heartbeat timeout exceeded")
