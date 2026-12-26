from __future__ import annotations

import logging
import os
import signal
import threading
from collections.abc import Callable, Sequence
from http.server import ThreadingHTTPServer
from threading import Event, Lock, Thread
from types import TracebackType
from typing import Any

from .adapters.sim_adapter import SimRobotAdapter
from .brain import BrainService
from .config import BrainConfig
from .dashboard import make_handler
from .llm import BrainPlanner
from .memory import MemoryStore
from .navigation import (
    LocalNavigator,
    NavigationStatus,
    Navigator,
    RobotController,
    SimulatedRobotController,
)
from .perception import Bearing, BoundingBox, Detection, Proximity
from .safety import SafetyPolicy
from .vision.camera import CameraFrame, CameraSource, OpenCVCameraSource
from .vision.detector import ObjectDetector, YOLO11Detector
from .vision.scene import LiveScenePublisher, SceneStateStore
from .vision.vlm import SceneDescriber, create_scene_describer
from .voice import (
    AudioCapture,
    SoundDeviceAudioCapture,
    SpeechToText,
    TextToSpeech,
    VoiceLoop,
    VoiceTurnResult,
    create_stt,
    create_tts,
)

logger = logging.getLogger(__name__)


def default_sim_detections() -> tuple[Detection, ...]:
    """Deterministic zero-dependency detections used by `--sim-vision` mode."""
    return (
        Detection(
            label="person",
            confidence=0.92,
            bbox=BoundingBox(0.38, 0.20, 0.62, 0.65),
            bearing=Bearing.CENTER,
            proximity=Proximity.MEDIUM,
        ),
        Detection(
            label="chair",
            confidence=0.81,
            bbox=BoundingBox(0.75, 0.45, 0.90, 0.70),
            bearing=Bearing.RIGHT,
            proximity=Proximity.FAR,
        ),
    )


class SimulatedCameraSource:
    """Zero-dependency CameraSource generating synthetic frames for `--sim-vision`."""

    def __init__(self, *, width: int = 640, height: int = 480) -> None:
        self.width = width
        self.height = height
        self._sequence = 0
        self._closed = False
        self._lock = Lock()

    def read_frame(self) -> CameraFrame | None:
        with self._lock:
            if self._closed:
                return None
            self._sequence += 1
            return CameraFrame(
                data=f"sim-frame-{self._sequence}".encode("ascii"),
                width=self.width,
                height=self.height,
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True


class SimulatedObjectDetector:
    """Zero-dependency ObjectDetector returning deterministic detections for `--sim-vision`."""

    def __init__(self, detections: Sequence[Detection] | None = None) -> None:
        self._detections: tuple[Detection, ...] = (
            tuple(detections) if detections is not None else default_sim_detections()
        )
        self._lock = Lock()

    def set_detections(self, detections: Sequence[Detection]) -> None:
        with self._lock:
            self._detections = tuple(detections)

    def detect(self, frame: CameraFrame) -> list[Detection]:
        del frame
        with self._lock:
            return list(self._detections)


class _DaemonThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class PoCRuntime:
    """Unified MacBook PoC runtime wiring vision, brain, navigation, dashboard, and voice."""

    def __init__(
        self,
        config: BrainConfig | None = None,
        *,
        sim_vision: bool = False,
        enable_dashboard: bool = True,
        dashboard_host: str = "127.0.0.1",
        dashboard_port: int = 8765,
        nav_tick_hz: float = 10.0,
        audio_duration_seconds: float = 4.0,
        whisper_cpp_binary: str = "whisper-cli",
        whisper_cpp_model: str | None = None,
        piper_binary: str = "piper",
        piper_model: str | None = None,
        debug_audio: bool = False,
        camera: CameraSource | None = None,
        detector: ObjectDetector | None = None,
        scene_store: SceneStateStore | None = None,
        scene_describer: SceneDescriber | None = None,
        planner: BrainPlanner | None = None,
        audio_capture: AudioCapture | None = None,
        stt: SpeechToText | None = None,
        tts: TextToSpeech | None = None,
        controller: RobotController | None = None,
        navigator: Navigator | None = None,
        sim_detections: Sequence[Detection] | None = None,
    ) -> None:
        if nav_tick_hz <= 0:
            raise ValueError("nav_tick_hz must be positive")

        self.config = config or BrainConfig()
        self.sim_vision = sim_vision
        self.enable_dashboard = enable_dashboard
        self.dashboard_host = dashboard_host
        self.dashboard_port = dashboard_port
        self.nav_tick_hz = nav_tick_hz

        self.scene_store = scene_store if scene_store is not None else SceneStateStore()

        if camera is not None:
            self.camera: CameraSource = camera
        elif sim_vision:
            self.camera = SimulatedCameraSource()
        else:
            self.camera = OpenCVCameraSource(self.config.vision)

        if detector is not None:
            self.detector: ObjectDetector = detector
        elif sim_vision:
            self.detector = SimulatedObjectDetector(sim_detections)
        else:
            self.detector = YOLO11Detector(self.config.vision)

        self.scene_publisher = LiveScenePublisher(
            camera=self.camera,
            detector=self.detector,
            store=self.scene_store,
            config=self.config.vision,
            close_camera_on_stop=True,
        )

        resolved_describer: SceneDescriber | None = scene_describer
        if resolved_describer is None and self.config.vision.vlm_enabled:
            resolved_describer = create_scene_describer(
                self.config.vision,
                base_url=self.config.llm.base_url,
            )

        self.adapter = SimRobotAdapter()
        self.memory = MemoryStore(self.config.database_path)
        self.safety = SafetyPolicy(self.config.safety)
        self.controller: RobotController = (
            controller
            if controller is not None
            else SimulatedRobotController(adapter=self.adapter, safety=self.safety)
        )
        self.navigator: Navigator = (
            navigator
            if navigator is not None
            else LocalNavigator(
                controller=self.controller,
                perception=self.scene_store,
                safety=self.safety,
            )
        )

        self.brain = BrainService(
            config=self.config,
            adapter=self.adapter,
            memory=self.memory,
            safety=self.safety,
            planner=planner,
            scene_store=self.scene_store,
            scene_describer=resolved_describer,
            frame_provider=self.scene_publisher.latest_frame,
            controller=self.controller,
            navigator=self.navigator,
        )

        self._lifecycle_lock = Lock()
        self._stop_event = Event()
        self.audio_capture: AudioCapture = (
            audio_capture
            if audio_capture is not None
            else SoundDeviceAudioCapture(
                self.config.voice,
                duration_seconds=audio_duration_seconds,
                stop_event=self._stop_event,
            )
        )
        self.stt: SpeechToText = (
            stt
            if stt is not None
            else create_stt(
                self.config.voice,
                whisper_cpp_binary=whisper_cpp_binary,
                whisper_cpp_model=whisper_cpp_model,
            )
        )
        self.tts: TextToSpeech = (
            tts
            if tts is not None
            else create_tts(
                self.config.voice,
                piper_binary=piper_binary,
                piper_model=piper_model,
            )
        )
        self.voice_loop = VoiceLoop(
            brain=self.brain,
            capture=self.audio_capture,
            stt=self.stt,
            tts=self.tts,
            debug_audio=debug_audio,
            stop_event=self._stop_event,
        )
        self._nav_thread: Thread | None = None
        self._http_server: ThreadingHTTPServer | None = None
        self._http_thread: Thread | None = None
        self._running = False
        self._nav_ticks = 0

    # -- properties ----------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def nav_ticks(self) -> int:
        return self._nav_ticks

    @property
    def dashboard_url(self) -> str | None:
        server = self._http_server
        if server is None:
            return None
        host, port = server.server_address[:2]
        host_str = host.decode("utf-8") if isinstance(host, bytes) else str(host)
        return f"http://{host_str}:{port}"

    @property
    def visualizer_url(self) -> str | None:
        base = self.dashboard_url
        return f"{base}/visualizer" if base is not None else None

    # -- lifecycle -----------------------------------------------------
    def start(self) -> PoCRuntime:
        """Start vision publisher, navigation tick loop, and optional dashboard server."""
        with self._lifecycle_lock:
            if self._running:
                return self
            self._stop_event.clear()

            try:
                self.scene_publisher.start()

                self._nav_thread = Thread(
                    target=self._run_nav_loop,
                    name="pantherx-nav-tick",
                    daemon=True,
                )
                self._nav_thread.start()

                if self.enable_dashboard:
                    server = _DaemonThreadingHTTPServer(
                        (self.dashboard_host, self.dashboard_port),
                        make_handler(self.brain),
                    )
                    self._http_server = server
                    self._http_thread = Thread(
                        target=server.serve_forever,
                        kwargs={"poll_interval": 0.1},
                        name="pantherx-dashboard-http",
                        daemon=True,
                    )
                    self._http_thread.start()

                self._running = True
            except Exception:
                self._running = False
                self._shutdown_unlocked(timeout=5.0)
                raise

        return self

    def stop(self, timeout: float = 5.0) -> None:
        """Gracefully stop voice loop, nav tick thread, scene publisher, and HTTP server."""
        with self._lifecycle_lock:
            self._shutdown_unlocked(timeout=timeout)

    @staticmethod
    def _safe_server_shutdown(server: ThreadingHTTPServer) -> None:
        try:
            server.shutdown()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Dashboard HTTP shutdown warning: %s", exc)

    def request_stop(self) -> None:
        """Signal all loops (voice, nav, vision, proactive TTS) to stop immediately."""
        self._stop_event.set()
        abort_capture = getattr(self.audio_capture, "abort", None)
        if callable(abort_capture):
            abort_capture()
        self.voice_loop.cancel_proactive_speech()
        publisher_stop_event = getattr(self.scene_publisher, "_stop_event", None)
        if isinstance(publisher_stop_event, Event):
            publisher_stop_event.set()

    def _shutdown_unlocked(self, timeout: float) -> None:
        self._stop_event.set()
        self._running = False

        nav_thread = self._nav_thread
        if nav_thread is not None and nav_thread.is_alive() and nav_thread is not threading.current_thread():
            nav_thread.join(timeout)
        if nav_thread is None or not nav_thread.is_alive():
            self._nav_thread = None

        self.scene_publisher.stop(timeout=timeout)

        server = self._http_server
        http_thread = self._http_thread
        if server is not None:
            shutdown_thread = Thread(
                target=self._safe_server_shutdown,
                args=(server,),
                name="pantherx-http-shutdown",
                daemon=True,
            )
            shutdown_thread.start()
            shutdown_thread.join(min(timeout, 2.0))
            try:
                server.server_close()
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Dashboard HTTP close warning: %s", exc)
        if http_thread is not None and http_thread.is_alive() and http_thread is not threading.current_thread():
            http_thread.join(timeout)
        if http_thread is None or not http_thread.is_alive():
            self._http_thread = None
            self._http_server = None

    def __enter__(self) -> PoCRuntime:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    # -- background navigation loop ------------------------------------
    def _run_nav_loop(self) -> None:
        interval = 1.0 / self.nav_tick_hz
        while not self._stop_event.is_set():
            try:
                if (
                    isinstance(self.navigator, LocalNavigator)
                    and self.navigator.status in {NavigationStatus.NAVIGATING, NavigationStatus.PATROLLING}
                ):
                    self.navigator.step(dt=interval)
                    self._nav_ticks += 1
                elif self.brain.companion is not None:
                    self.brain.companion.step(dt=interval)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Navigation tick error: %s", exc)
            self._stop_event.wait(interval)

    # -- voice loop execution ------------------------------------------
    def run_voice_turn(self, requested_by: str = "voice") -> VoiceTurnResult:
        """Capture, transcribe, handle, and speak a single voice turn."""
        return self.voice_loop.run_once(requested_by=requested_by)

    def run_voice(
        self,
        *,
        max_turns: int | None = None,
        on_turn: Callable[[VoiceTurnResult], None] | None = None,
    ) -> int:
        """Run the voice loop until stopped, max_turns is reached, or input ends."""
        turns = 0
        while not self._stop_event.is_set() and (max_turns is None or turns < max_turns):
            self.voice_loop.dispatch_proactive_events()
            try:
                result = self.run_voice_turn()
            except (KeyboardInterrupt, EOFError, StopIteration):
                break
            turns += 1
            if result.ignored:
                # Idle tick (silence or not addressed): safe moment for due timers/greetings.
                self.voice_loop.dispatch_proactive_events()
            if on_turn is not None:
                on_turn(result)
        self.voice_loop.cancel_proactive_speech()
        return 0

    def run(
        self,
        *,
        max_turns: int | None = None,
        on_turn: Callable[[VoiceTurnResult], None] | None = None,
    ) -> int:
        """Start all subsystems, run the voice loop, and gracefully shut down."""
        with self:
            return self.run_voice(max_turns=max_turns, on_turn=on_turn)


def _print_poc_turn(turn: VoiceTurnResult) -> None:
    if turn.ignored:
        if turn.transcript:
            print(f"[ignored] {turn.transcript}")
        return
    print(f"Heard: {turn.transcript}")
    if turn.response is not None:
        state = turn.response.state
        print(turn.response.spoken_response)
        print(
            f"[mode={state.mode.value} pose=({state.pose.x:.2f},{state.pose.y:.2f}) "
            f"battery={state.battery_percent:.1f}% behavior={state.active_behavior or 'none'} "
            f"fault={state.fault_state or 'none'}]"
        )


def run_poc(
    config: BrainConfig | None = None,
    *,
    sim_vision: bool = False,
    enable_dashboard: bool = True,
    dashboard_host: str = "127.0.0.1",
    dashboard_port: int = 8765,
    nav_tick_hz: float = 10.0,
    audio_duration_seconds: float = 4.0,
    whisper_cpp_binary: str = "whisper-cli",
    whisper_cpp_model: str | None = None,
    piper_binary: str = "piper",
    piper_model: str | None = None,
    max_turns: int | None = None,
    on_turn: Callable[[VoiceTurnResult], None] | None = None,
    debug_audio: bool = False,
) -> int:
    """Launch the unified MacBook PoC runtime from the CLI or scripts."""
    runtime = PoCRuntime(
        config=config,
        sim_vision=sim_vision,
        enable_dashboard=enable_dashboard,
        dashboard_host=dashboard_host,
        dashboard_port=dashboard_port,
        nav_tick_hz=nav_tick_hz,
        audio_duration_seconds=audio_duration_seconds,
        whisper_cpp_binary=whisper_cpp_binary,
        whisper_cpp_model=whisper_cpp_model,
        piper_binary=piper_binary,
        piper_model=piper_model,
        debug_audio=debug_audio,
    )
    is_main_thread = threading.current_thread() is threading.main_thread()
    previous_handlers: dict[signal.Signals, Any] = {}
    interrupt_count = 0

    def _handle_stop_signal(signum: int, _frame: Any) -> None:
        nonlocal interrupt_count
        interrupt_count += 1
        runtime.request_stop()
        if interrupt_count == 1:
            print("\nStopping Panther X PoC (press Ctrl+C again to force quit)...", flush=True)
            raise KeyboardInterrupt
        os._exit(128 + signum)

    try:
        with runtime:
            if is_main_thread:
                for sig in (signal.SIGINT, signal.SIGTERM):
                    try:
                        previous_handlers[sig] = signal.getsignal(sig)
                        signal.signal(sig, _handle_stop_signal)
                    except (OSError, ValueError):  # pragma: no cover - non-POSIX/embedded
                        pass
            vision_label = "sim" if sim_vision else f"camera({runtime.config.vision.camera_device})"
            print(
                f"Panther X MacBook PoC running "
                f"[mode={runtime.config.voice.wake_mode} vision={vision_label} "
                f"stt={runtime.config.voice.stt_backend} tts={runtime.config.voice.tts_backend} "
                f"llm={'on' if runtime.config.llm.enabled else 'off'}]"
            )
            if runtime.dashboard_url is not None:
                print(f"Dashboard:  {runtime.dashboard_url}")
                print(f"Visualizer: {runtime.visualizer_url}")
            try:
                return runtime.run_voice(
                    max_turns=max_turns,
                    on_turn=on_turn if on_turn is not None else _print_poc_turn,
                )
            except KeyboardInterrupt:
                return 0
    finally:
        for sig, prev in previous_handlers.items():
            try:
                signal.signal(sig, prev)
            except (OSError, ValueError):  # pragma: no cover
                pass
