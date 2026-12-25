from __future__ import annotations

from dataclasses import dataclass, field

from ..models import RobotPose
from ..perception import Obstacle, Target
from .navigator import VelocityCommand


@dataclass(frozen=True, slots=True)
class VisualizerSnapshot:
    """2D top-down state rendered on the local operator dashboard (Phase 4)."""

    pose: RobotPose = field(default_factory=RobotPose)
    obstacles: tuple[Obstacle, ...] = ()
    targets: tuple[Target, ...] = ()
    planned_path: tuple[RobotPose, ...] = ()
    velocity: VelocityCommand = field(default_factory=VelocityCommand)
