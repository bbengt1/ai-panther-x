from __future__ import annotations

from typing import Protocol

from ..models import RobotPose


class RobotController(Protocol):
    """Low-level motion interface used by the navigation layer."""

    def move(self, linear_mps: float) -> None: ...

    def turn(self, angular_dps: float) -> None: ...

    def stop(self) -> None: ...

    def stand(self) -> None: ...

    def sit(self) -> None: ...

    def get_pose(self) -> RobotPose: ...
