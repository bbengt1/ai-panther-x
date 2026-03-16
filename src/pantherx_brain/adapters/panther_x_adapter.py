from __future__ import annotations

from ..models import CommandResult, RobotCommand, RobotState
from ..robot_api import RobotAdapter


class PantherXAdapter(RobotAdapter):
    """
    Placeholder for future Panther X integration.

    The brain service talks only to the RobotAdapter interface so this class can
    later wrap a vendor SDK, app bridge, serial transport, or network API.
    """

    def get_state(self) -> RobotState:
        raise NotImplementedError("Panther X hardware adapter is not implemented yet.")

    def heartbeat(self) -> None:
        raise NotImplementedError("Panther X hardware adapter is not implemented yet.")

    def emergency_stop(self) -> CommandResult:
        raise NotImplementedError("Panther X hardware adapter is not implemented yet.")

    def execute(self, command: RobotCommand) -> CommandResult:
        raise NotImplementedError("Panther X hardware adapter is not implemented yet.")
