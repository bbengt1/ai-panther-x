from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from ..models import utc_now


@dataclass(frozen=True, slots=True)
class CameraFrame:
    """Single video frame captured from a camera source or recorded test fixture."""

    data: Any
    width: int
    height: int
    captured_at: datetime = field(default_factory=utc_now)


class CameraSource(Protocol):
    def read_frame(self) -> CameraFrame | None: ...

    def close(self) -> None: ...
