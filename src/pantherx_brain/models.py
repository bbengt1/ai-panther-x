from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RobotMode(str, Enum):
    IDLE = "idle"
    STANDING = "standing"
    SITTING = "sitting"
    FOLLOWING = "following"
    PATROLLING = "patrolling"
    NAVIGATING = "navigating"
    STOPPED = "stopped"
    FAULT = "fault"
    MANUAL_OVERRIDE = "manual_override"


class CommandName(str, Enum):
    STAND = "stand"
    SIT = "sit"
    FOLLOW_ME = "follow_me"
    GO_TO_WAYPOINT = "go_to_waypoint"
    PATROL = "patrol"
    STOP = "stop"
    RETURN_HOME = "return_home"
    SPEAK = "speak"
    CAPTURE_SNAPSHOT = "capture_snapshot"


@dataclass(slots=True)
class RobotPose:
    x: float = 0.0
    y: float = 0.0
    heading_deg: float = 0.0


@dataclass(slots=True)
class RobotState:
    pose: RobotPose = field(default_factory=RobotPose)
    battery_percent: float = 100.0
    mode: RobotMode = RobotMode.IDLE
    fault_state: str | None = None
    camera_stream_handle: str = "sim://front-camera"
    microphone_input: str = "sim://microphone"
    manual_override: bool = False
    last_command: str | None = None
    last_spoken_text: str | None = None
    active_behavior: str | None = None
    last_heartbeat_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class RobotCommand:
    name: CommandName
    value: str | None = None
    requested_by: str = "operator"
    issued_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class CommandResult:
    accepted: bool
    message: str
    state: RobotState


@dataclass(slots=True)
class PlannedAction:
    command: RobotCommand
    rationale: str


@dataclass(slots=True)
class MemoryRecord:
    kind: str
    value: str
    created_at: datetime
