from __future__ import annotations

from threading import Lock

from ..perception import PerceptionProvider, SceneState


class SceneStateStore(PerceptionProvider):
    """Thread-safe holder for the most recent structured scene state."""

    def __init__(self, initial: SceneState | None = None) -> None:
        self._lock = Lock()
        self._scene = initial or SceneState()

    def update(self, scene: SceneState) -> None:
        with self._lock:
            self._scene = scene

    def latest_scene(self) -> SceneState:
        with self._lock:
            return self._scene
