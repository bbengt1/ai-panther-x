from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from threading import Event, Lock, Thread
from types import TracebackType

from ..config import VisionConfig
from ..perception import PerceptionProvider, SceneState
from .camera import CameraFrame, CameraSource
from .detector import ObjectDetector

logger = logging.getLogger(__name__)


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


class LiveScenePublisher:
    """Background detection loop that keeps a SceneStateStore fresh from camera frames.

    Runs independently of the voice loop, so the scene keeps updating while voice is idle.
    Transient camera or detector errors are recorded and the loop keeps running.
    """

    def __init__(
        self,
        camera: CameraSource,
        detector: ObjectDetector,
        store: SceneStateStore | None = None,
        config: VisionConfig | None = None,
        *,
        target_fps: float | None = None,
        close_camera_on_stop: bool = False,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self.config = config or VisionConfig()
        fps = target_fps if target_fps is not None else self.config.target_fps
        if fps <= 0:
            raise ValueError("target_fps must be positive")
        self.camera = camera
        self.detector = detector
        self.store = store if store is not None else SceneStateStore()
        self.target_fps = fps
        self.close_camera_on_stop = close_camera_on_stop
        self._on_error = on_error

        self._state_lock = Lock()
        self._lifecycle_lock = Lock()
        self._latest_frame: CameraFrame | None = None
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._frames_processed = 0
        self._error_count = 0
        self._last_error: str | None = None

    # -- lifecycle -----------------------------------------------------
    def start(self) -> None:
        """Start the background loop (idempotent)."""
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                if not self._stop_event.is_set():
                    return
                # A previous stop() timed out; wait for that thread to exit first.
                self._thread.join(5.0)
                if self._thread.is_alive():
                    return
            self._stop_event.clear()
            self._thread = Thread(target=self._run, name="pantherx-scene-publisher", daemon=True)
            self._thread.start()

    def stop(self, timeout: float | None = 5.0) -> None:
        """Stop the background loop and join it (idempotent)."""
        with self._lifecycle_lock:
            self._stop_event.set()
            thread = self._thread
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout)
            # Keep the reference if the thread outlived the join timeout so start()
            # cannot spawn a second loop alongside it.
            if thread is not None and thread.is_alive():
                return
            self._thread = None
            if self.close_camera_on_stop:
                try:
                    self.camera.close()
                except Exception as exc:  # pragma: no cover - defensive
                    self._record_error(exc)

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive() and not self._stop_event.is_set()

    def __enter__(self) -> LiveScenePublisher:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    # -- processing ----------------------------------------------------
    def step_once(self) -> SceneState | None:
        """Capture one frame, run detection, and publish the scene. Returns None if skipped."""
        try:
            frame = self.camera.read_frame()
        except Exception as exc:
            self._record_error(exc)
            return None
        if frame is None:
            return None

        with self._state_lock:
            self._latest_frame = frame

        try:
            detections = self.detector.detect(frame)
        except Exception as exc:
            self._record_error(exc)
            return None

        scene = SceneState(
            detections=tuple(detections),
            frame_width=frame.width,
            frame_height=frame.height,
            captured_at=frame.captured_at,
        )
        self.store.update(scene)
        with self._state_lock:
            self._frames_processed += 1
        return scene

    def _run(self) -> None:
        interval = 1.0 / self.target_fps
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                self.step_once()
            except Exception as exc:  # pragma: no cover - step_once already guards
                self._record_error(exc)
            elapsed = time.monotonic() - started
            self._stop_event.wait(max(0.0, interval - elapsed))

    def _record_error(self, exc: Exception) -> None:
        with self._state_lock:
            self._error_count += 1
            self._last_error = f"{type(exc).__name__}: {exc}"
        logger.warning("Live scene publisher error: %s", exc)
        if self._on_error is not None:
            try:
                self._on_error(exc)
            except Exception:  # pragma: no cover - defensive
                pass

    # -- access --------------------------------------------------------
    def latest_scene(self) -> SceneState:
        return self.store.latest_scene()

    def latest_frame(self) -> CameraFrame | None:
        with self._state_lock:
            return self._latest_frame

    @property
    def frames_processed(self) -> int:
        with self._state_lock:
            return self._frames_processed

    @property
    def error_count(self) -> int:
        with self._state_lock:
            return self._error_count

    @property
    def last_error(self) -> str | None:
        with self._state_lock:
            return self._last_error
