from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from .models import utc_now


class Bearing(StrEnum):
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


class Proximity(StrEnum):
    NEAR = "near"
    MEDIUM = "medium"
    FAR = "far"


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Bounding box in normalized [0.0, 1.0] or pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0


@dataclass(frozen=True, slots=True)
class Detection:
    label: str
    confidence: float
    bbox: BoundingBox
    bearing: Bearing
    proximity: Proximity


@dataclass(frozen=True, slots=True)
class Obstacle:
    x: float
    y: float
    radius: float
    label: str = "obstacle"


@dataclass(frozen=True, slots=True)
class Target:
    name: str
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class SceneState:
    detections: tuple[Detection, ...] = ()
    obstacles: tuple[Obstacle, ...] = ()
    targets: tuple[Target, ...] = ()
    frame_width: int = 0
    frame_height: int = 0
    captured_at: datetime = field(default_factory=utc_now)


class PerceptionProvider(Protocol):
    def latest_scene(self) -> SceneState: ...


class NullPerceptionProvider:
    """Headless default perception provider returning an empty scene."""

    def latest_scene(self) -> SceneState:
        return SceneState()
