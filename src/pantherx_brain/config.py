from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class SafetyConfig:
    minimum_battery_percent: float = 15.0
    heartbeat_timeout_seconds: float = 2.0
    max_velocity_mps: float = 1.25
    command_timeout_seconds: float = 30.0


@dataclass(slots=True)
class BrainConfig:
    robot_name: str = "Panther"
    cloud_available: bool = True
    embodiment: str = "sim"
    database_path: Path = field(default_factory=lambda: Path("pantherx_brain.db"))
    home_waypoint_name: str = "dock"
    safety: SafetyConfig = field(default_factory=SafetyConfig)
