from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


def utc_now() -> datetime:
    return datetime.now(UTC)


class RobotMode(StrEnum):
    IDLE = "idle"
    STANDING = "standing"
    SITTING = "sitting"
    FOLLOWING = "following"
    PATROLLING = "patrolling"
    NAVIGATING = "navigating"
    STOPPED = "stopped"
    FAULT = "fault"
    MANUAL_OVERRIDE = "manual_override"


class CommandName(StrEnum):
    STAND = "stand"
    SIT = "sit"
    FOLLOW_ME = "follow_me"
    GO_TO_WAYPOINT = "go_to_waypoint"
    PATROL = "patrol"
    STOP = "stop"
    RETURN_HOME = "return_home"
    SPEAK = "speak"
    CAPTURE_SNAPSHOT = "capture_snapshot"


class ToolName(StrEnum):
    """Structured tools exposed to the local LLM planner (Phase 3)."""

    SPEAK = "speak"
    LOOK_FOR = "look_for"
    NAVIGATE_TO = "navigate_to"
    PATROL = "patrol"
    STOP = "stop"
    DESCRIBE_SCENE = "describe_scene"


@dataclass(slots=True)
class ToolCall:
    name: ToolName
    arguments: dict[str, Any] = field(default_factory=dict)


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
