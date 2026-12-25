from __future__ import annotations

from typing import Protocol

from ..perception import Detection
from .camera import CameraFrame


class ObjectDetector(Protocol):
    def detect(self, frame: CameraFrame) -> list[Detection]: ...
