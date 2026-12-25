from __future__ import annotations

import base64
import json
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pantherx_brain.config import VisionConfig
from pantherx_brain.perception import Bearing, BoundingBox, Detection, PerceptionProvider, Proximity
from pantherx_brain.vision import (
    CameraError,
    CameraFrame,
    CameraSource,
    DetectorError,
    DisabledSceneDescriber,
    FakeCameraSource,
    LiveScenePublisher,
    OllamaSceneDescriber,
    OpenCVCameraSource,
    RawDetection,
    RecordedFrameSource,
    SceneDescriptionError,
    SceneStateStore,
    UltralyticsBackend,
    YOLO11Detector,
    bearing_from_bbox,
    bearing_from_center_x,
    create_scene_describer,
    list_system_camera_names,
    normalize_bbox,
    proximity_from_area,
    resolve_camera_device,
    select_inference_device,
)

FRAME_W = 640
FRAME_H = 480


def _frame(tag: bytes = b"frame", width: int = FRAME_W, height: int = FRAME_H) -> CameraFrame:
    return CameraFrame(data=tag, width=width, height=height)


class ScriptedBackend:
    """Mock YOLO backend returning predetermined raw pixel detections per call."""

    def __init__(self, script: Sequence[Sequence[RawDetection] | Exception]) -> None:
        self._script = list(script)
        self.calls = 0

    def predict(self, frame: CameraFrame) -> Sequence[RawDetection]:
        self.calls += 1
        if not self._script:
            return []
        item = self._script.pop(0) if len(self._script) > 1 else self._script[0]
        if isinstance(item, Exception):
            raise item
        return item


def _pixel_box(label: str, conf: float, cx_frac: float, area_frac: float) -> RawDetection:
    """Build a square pixel box centered horizontally at cx_frac with given normalized area."""
    side_w = (area_frac**0.5) * FRAME_W
    side_h = (area_frac**0.5) * FRAME_H
    cx = cx_frac * FRAME_W
    cy = FRAME_H / 2
    return RawDetection(label, conf, cx - side_w / 2, cy - side_h / 2, cx + side_w / 2, cy + side_h / 2)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------


def test_resolve_camera_device_index_and_numeric_string() -> None:
    assert resolve_camera_device(None) == 0
    assert resolve_camera_device(0) == 0
    assert resolve_camera_device(2) == 2
    assert resolve_camera_device("1") == 1
    assert resolve_camera_device("  ") == 0
    with pytest.raises(CameraError):
        resolve_camera_device(-1)


def test_resolve_camera_device_by_name() -> None:
    devices = ["FaceTime HD Camera", "Studio Display Camera"]
    assert resolve_camera_device("Studio Display Camera", devices) == 1
    assert resolve_camera_device("studio display", devices) == 1
    assert resolve_camera_device("facetime hd camera", devices) == 0
    assert resolve_camera_device("Studio Display Camera", None) == "Studio Display Camera"
    assert resolve_camera_device("Studio Display Camera", {0: "FaceTime HD Camera", 2: "Studio Display"}) == 2
    # Unknown name is returned unchanged so the caller can fall back.
    assert resolve_camera_device("Unknown Cam", devices) == "Unknown Cam"
    assert resolve_camera_device("Studio Display Camera") == "Studio Display Camera"


def test_list_system_camera_names_macos_and_other() -> None:
    payload = json.dumps(
        {"SPCameraDataType": [{"_name": "FaceTime HD Camera"}, {"_name": "Studio Display Camera"}]}
    )

    def runner(*args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(stdout=payload)

    assert list_system_camera_names(sys_platform="darwin", runner=runner) == [
        "FaceTime HD Camera",
        "Studio Display Camera",
    ]
    assert list_system_camera_names(sys_platform="linux", runner=runner) == []

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise OSError("nope")

    assert list_system_camera_names(sys_platform="darwin", runner=broken) == []


class _FakeCapture:
    def __init__(self, opened: bool, frames: list[Any]) -> None:
        self._opened = opened
        self._frames = frames
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, Any]:
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def release(self) -> None:
        self.released = True


class _FakeCv2:
    def __init__(self, opened: bool = True, frames: list[Any] | None = None) -> None:
        self.opened = opened
        self.frames = frames or []
        self.requested: list[Any] = []
        self.captures: list[_FakeCapture] = []

    def VideoCapture(self, index: Any) -> _FakeCapture:
        self.requested.append(index)
        cap = _FakeCapture(self.opened, list(self.frames))
        self.captures.append(cap)
        return cap


def _importer_for(modules: dict[str, Any]) -> Any:
    def importer(name: str) -> Any:
        if name in modules:
            return modules[name]
        raise ImportError(name)

    return importer


def test_opencv_camera_resolves_studio_display_name_and_reads_frames() -> None:
    image = SimpleNamespace(shape=(720, 1280, 3))
    cv2 = _FakeCv2(frames=[image])
    source = OpenCVCameraSource(
        VisionConfig(camera_device="Studio Display Camera"),
        importer=_importer_for({"cv2": cv2}),
        device_lister=lambda: ["FaceTime HD Camera", "Studio Display Camera"],
    )
    assert isinstance(source, object)
    frame = source.read_frame()
    assert frame is not None
    assert (frame.width, frame.height) == (1280, 720)
    assert cv2.requested == [1]
    assert source.resolved_device == 1
    assert source.used_fallback is False
    assert source.read_frame() is None  # capture exhausted
    source.close()
    assert cv2.captures[0].released is True


def test_opencv_camera_name_falls_back_to_default_index() -> None:
    cv2 = _FakeCv2(frames=[SimpleNamespace(shape=(480, 640, 3))])
    source = OpenCVCameraSource(
        VisionConfig(camera_device="Studio Display Camera"),
        importer=_importer_for({"cv2": cv2}),
        device_lister=lambda: [],
    )
    with source:
        assert source.read_frame() is not None
    assert cv2.requested == [0]
    assert source.used_fallback is True
    assert cv2.captures[0].released is True


def test_opencv_camera_unresolved_name_without_fallback_raises() -> None:
    source = OpenCVCameraSource(
        device="Studio Display Camera",
        fallback_index=None,
        importer=_importer_for({"cv2": _FakeCv2()}),
        device_lister=lambda: [],
    )
    with pytest.raises(CameraError, match="Could not resolve camera"):
        source.read_frame()


def test_opencv_camera_reports_missing_cv2_clearly() -> None:
    source = OpenCVCameraSource(importer=_importer_for({}))
    with pytest.raises(CameraError, match=r"pantherx-brain\[vision\]"):
        source.read_frame()


def test_opencv_camera_reports_open_failure() -> None:
    cv2 = _FakeCv2(opened=False)
    source = OpenCVCameraSource(VisionConfig(camera_device=3), importer=_importer_for({"cv2": cv2}))
    with pytest.raises(CameraError, match="Could not open camera 3"):
        source.read_frame()
    assert cv2.captures[0].released is True


def test_fake_camera_source_sequence_loop_and_close() -> None:
    a, b = _frame(b"a"), _frame(b"b")
    source: CameraSource = FakeCameraSource([a, b])
    assert source.read_frame() is a
    assert source.read_frame() is b
    assert source.read_frame() is None

    looping = FakeCameraSource([a, b], loop=True)
    assert [looping.read_frame() for _ in range(5)] == [a, b, a, b, a]

    repeat = FakeCameraSource([a, b], repeat_last=True)
    assert [repeat.read_frame() for _ in range(4)] == [a, b, b, b]

    repeat.close()
    assert repeat.read_frame() is None


def test_recorded_frame_source_reads_files(tmp_path: Path) -> None:
    p1 = tmp_path / "f1.jpg"
    p2 = tmp_path / "f2.jpg"
    p1.write_bytes(b"\xff\xd8one")
    p2.write_bytes(b"\xff\xd8two")
    source = RecordedFrameSource([p1, p2], sizes=[(320, 240), (640, 480)])
    first = source.read_frame()
    second = source.read_frame()
    assert first is not None and first.data == b"\xff\xd8one" and (first.width, first.height) == (320, 240)
    assert second is not None and (second.width, second.height) == (640, 480)
    assert source.read_frame() is None

    # Without sizes and without OpenCV, dimensions default to 0 rather than failing.
    unsized = RecordedFrameSource([p1], importer=_importer_for({}))
    frame = unsized.read_frame()
    assert frame is not None and (frame.width, frame.height) == (0, 0)

    missing = RecordedFrameSource([tmp_path / "missing.jpg"])
    with pytest.raises(CameraError, match="recorded frame"):
        missing.read_frame()

    with pytest.raises(ValueError):
        RecordedFrameSource([p1, p2], sizes=[(1, 1)])


def test_vision_modules_import_without_optional_dependencies() -> None:
    code = (
        "import sys\n"
        "import pantherx_brain.vision as v\n"
        "heavy = {'cv2', 'ultralytics', 'numpy', 'torch'}\n"
        "assert not heavy & set(sys.modules), heavy & set(sys.modules)\n"
        "print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


# ---------------------------------------------------------------------------
# Detector: bearing, proximity, confidence, device selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("center_x", "expected"),
    [
        (0.0, Bearing.LEFT),
        (0.2, Bearing.LEFT),
        (0.3332, Bearing.LEFT),
        (1.0 / 3.0, Bearing.CENTER),
        (0.5, Bearing.CENTER),
        (2.0 / 3.0, Bearing.CENTER),
        (0.6668, Bearing.RIGHT),
        (0.9, Bearing.RIGHT),
        (1.0, Bearing.RIGHT),
    ],
)
def test_bearing_from_center_x_boundaries(center_x: float, expected: Bearing) -> None:
    assert bearing_from_center_x(center_x) is expected


def test_bearing_from_bbox_uses_horizontal_center() -> None:
    assert bearing_from_bbox(BoundingBox(0.0, 0.1, 0.2, 0.9)) is Bearing.LEFT
    assert bearing_from_bbox(BoundingBox(0.4, 0.1, 0.6, 0.9)) is Bearing.CENTER
    assert bearing_from_bbox(BoundingBox(0.75, 0.1, 0.95, 0.9)) is Bearing.RIGHT


@pytest.mark.parametrize(
    ("area", "expected"),
    [
        (0.0, Proximity.FAR),
        (0.049, Proximity.FAR),
        (0.05, Proximity.MEDIUM),
        (0.1, Proximity.MEDIUM),
        (0.2499, Proximity.MEDIUM),
        (0.25, Proximity.NEAR),
        (0.8, Proximity.NEAR),
    ],
)
def test_proximity_from_area_boundaries(area: float, expected: Proximity) -> None:
    assert proximity_from_area(area) is expected


def test_normalize_bbox_clamps_and_orders() -> None:
    box = normalize_bbox(BoundingBox(-10, 500, 320, 100), 640, 480)
    assert box == BoundingBox(0.0, 100 / 480, 0.5, 1.0)
    with pytest.raises(ValueError):
        normalize_bbox(BoundingBox(0, 0, 1, 1), 0, 480)


def test_detector_reports_known_class_bearing_and_proximity() -> None:
    backend = ScriptedBackend(
        [
            [
                _pixel_box("person", 0.91, cx_frac=0.15, area_frac=0.40),
                _pixel_box("cup", 0.80, cx_frac=0.50, area_frac=0.10),
                _pixel_box("chair", 0.60, cx_frac=0.85, area_frac=0.01),
            ]
        ]
    )
    detector = YOLO11Detector(VisionConfig(), backend=backend)
    detections = detector.detect(_frame())
    by_label = {d.label: d for d in detections}
    assert set(by_label) == {"person", "cup", "chair"}
    assert by_label["person"].bearing is Bearing.LEFT
    assert by_label["person"].proximity is Proximity.NEAR
    assert by_label["cup"].bearing is Bearing.CENTER
    assert by_label["cup"].proximity is Proximity.MEDIUM
    assert by_label["chair"].bearing is Bearing.RIGHT
    assert by_label["chair"].proximity is Proximity.FAR
    assert by_label["person"].confidence == pytest.approx(0.91)
    assert by_label["cup"].bbox.area == pytest.approx(0.10, rel=1e-6)
    assert all(0.0 <= v <= 1.0 for d in detections for v in (d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))
    # Sorted by confidence descending.
    assert [d.label for d in detections] == ["person", "cup", "chair"]


def test_detector_filters_below_min_confidence_and_degenerate_boxes() -> None:
    backend = ScriptedBackend(
        [
            [
                _pixel_box("dog", 0.90, 0.5, 0.1),
                _pixel_box("cat", 0.35, 0.5, 0.1),
                _pixel_box("bird", 0.34, 0.5, 0.1),
                RawDetection("zero", 0.99, 10, 10, 10, 50),
            ]
        ]
    )
    detections = YOLO11Detector(VisionConfig(min_confidence=0.35), backend=backend).detect(_frame())
    assert [d.label for d in detections] == ["dog", "cat"]

    strict = YOLO11Detector(VisionConfig(min_confidence=0.5), backend=ScriptedBackend(
        [[_pixel_box("dog", 0.90, 0.5, 0.1), _pixel_box("cat", 0.35, 0.5, 0.1)]]
    )).detect(_frame())
    assert [d.label for d in strict] == ["dog"]


def test_select_inference_device() -> None:
    assert select_inference_device("auto", sys_platform="darwin", machine="arm64") == "mps"
    assert select_inference_device(None, sys_platform="darwin", machine="arm64") == "mps"
    assert select_inference_device("auto", sys_platform="linux", machine="x86_64") == "cpu"
    assert select_inference_device("auto", sys_platform="darwin", machine="x86_64") == "cpu"
    assert select_inference_device("auto", model_path="yolo11n.mlpackage", sys_platform="linux", machine="x86_64") == (
        "coreml"
    )
    assert select_inference_device("cpu", sys_platform="darwin", machine="arm64") == "cpu"
    assert select_inference_device("MPS", sys_platform="linux", machine="x86_64") == "mps"
    with pytest.raises(ValueError):
        select_inference_device("tpu")


class _FakeTensor:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def tolist(self) -> list[Any]:
        return list(self._rows)


def test_ultralytics_backend_parses_results_and_lazy_loads() -> None:
    calls: dict[str, Any] = {}

    class FakeYOLO:
        def __init__(self, path: str) -> None:
            calls["path"] = path

        def predict(self, data: Any, **kwargs: Any) -> list[Any]:
            calls["kwargs"] = kwargs
            boxes = SimpleNamespace(
                xyxy=_FakeTensor([[10, 20, 110, 220], [300, 0, 400, 100]]),
                conf=_FakeTensor([0.88, 0.42]),
                cls=_FakeTensor([0, 16]),
            )
            return [SimpleNamespace(boxes=boxes, names={0: "person", 16: "dog"})]

    backend = UltralyticsBackend(
        "yolo11n.pt",
        device="cpu",
        min_confidence=0.35,
        importer=_importer_for({"ultralytics": SimpleNamespace(YOLO=FakeYOLO)}),
    )
    raw = backend.predict(_frame())
    assert raw == [
        RawDetection("person", 0.88, 10.0, 20.0, 110.0, 220.0),
        RawDetection("dog", 0.42, 300.0, 0.0, 400.0, 100.0),
    ]
    assert calls["path"] == "yolo11n.pt"
    assert calls["kwargs"]["device"] == "cpu"
    assert calls["kwargs"]["conf"] == pytest.approx(0.35)

    detections = YOLO11Detector(VisionConfig(), backend=backend).detect(_frame())
    assert [d.label for d in detections] == ["person", "dog"]


def test_ultralytics_backend_missing_dependency_raises_clear_error() -> None:
    backend = UltralyticsBackend(importer=_importer_for({}))
    with pytest.raises(DetectorError, match=r"pantherx-brain\[vision\]"):
        backend.predict(_frame())


# ---------------------------------------------------------------------------
# Live scene publisher
# ---------------------------------------------------------------------------


def _wait_until(predicate: Any, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def test_step_once_updates_store_and_latest_frame() -> None:
    store = SceneStateStore()
    frame = _frame(b"one")
    detector = YOLO11Detector(backend=ScriptedBackend([[_pixel_box("person", 0.9, 0.85, 0.3)]]))
    publisher = LiveScenePublisher(FakeCameraSource([frame]), detector, store)
    provider: PerceptionProvider = publisher
    assert provider.latest_scene().detections == ()
    assert publisher.latest_frame() is None

    scene = publisher.step_once()
    assert scene is not None
    assert store.latest_scene() is scene
    assert publisher.latest_scene().detections[0].label == "person"
    assert publisher.latest_scene().detections[0].bearing is Bearing.RIGHT
    assert (scene.frame_width, scene.frame_height) == (FRAME_W, FRAME_H)
    assert scene.captured_at == frame.captured_at
    assert publisher.latest_frame() is frame
    assert publisher.frames_processed == 1

    # Camera exhausted: nothing new published, previous scene retained.
    assert publisher.step_once() is None
    assert store.latest_scene() is scene


def test_background_loop_updates_continuously_while_voice_loop_idle() -> None:
    frames = [_frame(f"f{i}".encode()) for i in range(3)]
    camera = FakeCameraSource(frames, loop=True)
    backend = ScriptedBackend(
        [
            [_pixel_box("cup", 0.8, 0.2, 0.1)],
            [_pixel_box("cup", 0.8, 0.5, 0.1)],
            [_pixel_box("cup", 0.8, 0.8, 0.1)],
        ]
    )
    store = SceneStateStore()
    publisher = LiveScenePublisher(camera, YOLO11Detector(backend=backend), store, target_fps=200.0)

    publisher.start()
    publisher.start()  # idempotent
    try:
        assert publisher.is_running
        # Simulate the voice loop being idle: this thread just waits.
        assert _wait_until(lambda: publisher.frames_processed >= 6)
        assert backend.calls >= 6
        assert publisher.latest_frame() is not None
        assert store.latest_scene().detections[0].label == "cup"
    finally:
        publisher.stop()
    publisher.stop()  # idempotent
    assert not publisher.is_running
    processed = publisher.frames_processed
    time.sleep(0.05)
    assert publisher.frames_processed == processed

    # Restartable after stop.
    publisher.start()
    assert _wait_until(lambda: publisher.frames_processed > processed)
    publisher.stop()


def test_context_manager_starts_and_stops() -> None:
    publisher = LiveScenePublisher(
        FakeCameraSource([_frame()], repeat_last=True),
        YOLO11Detector(backend=ScriptedBackend([[]])),
        target_fps=100.0,
    )
    with publisher as running:
        assert running is publisher
        assert _wait_until(lambda: publisher.frames_processed >= 2)
    assert not publisher.is_running


def test_transient_errors_do_not_crash_loop() -> None:
    class FlakyCamera:
        def __init__(self) -> None:
            self.calls = 0

        def read_frame(self) -> CameraFrame | None:
            self.calls += 1
            if self.calls == 1:
                raise CameraError("transient read failure")
            return _frame()

        def close(self) -> None:
            pass

    class FlakyDetector:
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, frame: CameraFrame) -> list[Detection]:
            self.calls += 1
            if self.calls == 1:
                raise DetectorError("transient inference failure")
            return []

    errors: list[Exception] = []
    publisher = LiveScenePublisher(
        FlakyCamera(),
        FlakyDetector(),
        target_fps=200.0,
        on_error=errors.append,
    )
    publisher.start()
    try:
        assert _wait_until(lambda: publisher.frames_processed >= 3)
    finally:
        publisher.stop()
    assert publisher.error_count >= 2
    assert publisher.last_error is not None
    assert len(errors) >= 2
    assert not any(t.name == "pantherx-scene-publisher" and t.is_alive() for t in threading.enumerate())


def test_publisher_rejects_non_positive_fps() -> None:
    with pytest.raises(ValueError):
        LiveScenePublisher(FakeCameraSource([]), YOLO11Detector(backend=ScriptedBackend([[]])), target_fps=0)


def test_stop_can_close_camera() -> None:
    camera = FakeCameraSource([_frame()])
    publisher = LiveScenePublisher(
        camera, YOLO11Detector(backend=ScriptedBackend([[]])), close_camera_on_stop=True
    )
    publisher.start()
    publisher.stop()
    assert camera.closed is True


# ---------------------------------------------------------------------------
# Optional VLM
# ---------------------------------------------------------------------------


def test_detection_pipeline_runs_with_vlm_disabled() -> None:
    config = VisionConfig(vlm_enabled=False)
    assert config.vlm_enabled is False
    store = SceneStateStore()
    publisher = LiveScenePublisher(
        FakeCameraSource([_frame()], repeat_last=True),
        YOLO11Detector(config, backend=ScriptedBackend([[_pixel_box("laptop", 0.77, 0.5, 0.3)]])),
        store,
        config,
    )
    scene = publisher.step_once()
    assert scene is not None
    assert scene.detections[0].label == "laptop"
    assert scene.detections[0].proximity is Proximity.NEAR

    describer = create_scene_describer(config)
    assert isinstance(describer, DisabledSceneDescriber)
    with pytest.raises(SceneDescriptionError, match="disabled"):
        describer.describe(_frame())

    ollama = OllamaSceneDescriber(config, transport=lambda url, body, timeout: b"{}")
    assert ollama.enabled is False
    with pytest.raises(SceneDescriptionError, match="disabled"):
        ollama.describe(_frame())


def test_on_demand_vlm_describes_frame_via_mocked_ollama() -> None:
    requests: list[tuple[str, dict[str, Any], float]] = []

    def transport(url: str, body: bytes, timeout: float) -> bytes:
        requests.append((url, json.loads(body), timeout))
        return json.dumps({"response": "  A person is sitting at a desk with a laptop.  "}).encode()

    config = VisionConfig(vlm_enabled=True)
    describer = create_scene_describer(config, base_url="http://127.0.0.1:11434/", transport=transport)
    assert isinstance(describer, OllamaSceneDescriber)
    image = b"\xff\xd8fake-jpeg"
    text = describer.describe(_frame(image), prompt="What do you see?")
    assert text == "A person is sitting at a desk with a laptop."

    url, payload, _ = requests[0]
    assert url == "http://127.0.0.1:11434/api/generate"
    assert payload["model"] == "qwen2.5vl:3b"
    assert payload["prompt"] == "What do you see?"
    assert payload["stream"] is False
    assert base64.b64decode(payload["images"][0]) == image


def test_vlm_error_responses_are_reported() -> None:
    config = VisionConfig(vlm_enabled=True)
    err = OllamaSceneDescriber(config, transport=lambda u, b, t: b'{"error": "model not found"}')
    with pytest.raises(SceneDescriptionError, match="model not found"):
        err.describe(_frame(b"img"))

    bad = OllamaSceneDescriber(config, transport=lambda u, b, t: b"not json")
    with pytest.raises(SceneDescriptionError, match="Invalid JSON"):
        bad.describe(_frame(b"img"))

    with pytest.raises(SceneDescriptionError, match="no image data"):
        OllamaSceneDescriber(config, transport=lambda u, b, t: b"{}").describe(CameraFrame(None, 0, 0))


def test_vlm_is_not_invoked_by_detection_loop() -> None:
    calls = 0

    def transport(url: str, body: bytes, timeout: float) -> bytes:
        nonlocal calls
        calls += 1
        return b'{"response": "x"}'

    OllamaSceneDescriber(VisionConfig(vlm_enabled=True), transport=transport)
    publisher = LiveScenePublisher(
        FakeCameraSource([_frame()], repeat_last=True),
        YOLO11Detector(backend=ScriptedBackend([[]])),
    )
    for _ in range(3):
        publisher.step_once()
    assert publisher.frames_processed == 3
    assert calls == 0
