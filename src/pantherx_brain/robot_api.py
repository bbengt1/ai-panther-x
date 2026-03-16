from __future__ import annotations

from typing import Protocol

from .models import CommandResult, RobotCommand, RobotState


class RobotAdapter(Protocol):
    def get_state(self) -> RobotState: ...

    def heartbeat(self) -> None: ...

    def emergency_stop(self) -> CommandResult: ...

    def execute(self, command: RobotCommand) -> CommandResult: ...
