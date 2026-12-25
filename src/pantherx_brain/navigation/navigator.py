from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..models import RobotPose


@dataclass(frozen=True, slots=True)
class VelocityCommand:
    linear_mps: float = 0.0
    angular_dps: float = 0.0


@dataclass(frozen=True, slots=True)
class NavigationPlan:
    target_name: str
    waypoints: tuple[RobotPose, ...] = field(default_factory=tuple)


class Navigator(Protocol):
    def navigate_to(self, target_name: str) -> NavigationPlan: ...

    def stop(self) -> None: ...
