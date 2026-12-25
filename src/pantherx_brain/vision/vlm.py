from __future__ import annotations

from typing import Protocol

from .camera import CameraFrame


class SceneDescriber(Protocol):
    """Optional on-demand local vision-language model interface (e.g., Qwen2.5-VL)."""

    def describe(self, frame: CameraFrame, prompt: str = "What do you see?") -> str: ...
