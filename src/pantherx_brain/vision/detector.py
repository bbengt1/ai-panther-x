from __future__ import annotations

import importlib
import platform
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ..config import VisionConfig
from ..perception import Bearing, BoundingBox, Detection, Proximity
from .camera import CameraFrame


class DetectorError(RuntimeError):
    """Raised when the object detector cannot be initialized or executed."""


class ObjectDetector(Protocol):
    def detect(self, frame: CameraFrame) -> list[Detection]: ...


@dataclass(frozen=True, slots=True)
class RawDetection:
    """Backend-agnostic detection in pixel coordinates of the source frame."""

    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionBackend(Protocol):
    """Injectable inference backend returning raw pixel-space detections."""

    def predict(self, frame: CameraFrame) -> Sequence[RawDetection]: ...


# Horizontal thirds of the frame: center_x < 1/3 -> LEFT, > 2/3 -> RIGHT, else CENTER.
LEFT_BOUNDARY = 1.0 / 3.0
RIGHT_BOUNDARY = 2.0 / 3.0

# Normalized bbox area thresholds: >= NEAR -> NEAR, >= MEDIUM -> MEDIUM, else FAR.
NEAR_AREA_THRESHOLD = 0.25
MEDIUM_AREA_THRESHOLD = 0.05


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


def normalize_bbox(bbox: BoundingBox, frame_width: int, frame_height: int) -> BoundingBox:
    """Convert a pixel-space bbox to normalized [0, 1] coordinates, clamped to the frame."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame dimensions must be positive to normalize a bounding box")
    x1 = _clamp01(min(bbox.x1, bbox.x2) / frame_width)
    x2 = _clamp01(max(bbox.x1, bbox.x2) / frame_width)
    y1 = _clamp01(min(bbox.y1, bbox.y2) / frame_height)
    y2 = _clamp01(max(bbox.y1, bbox.y2) / frame_height)
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def bearing_from_center_x(center_x: float) -> Bearing:
    """Map a normalized horizontal center in [0, 1] to LEFT / CENTER / RIGHT."""
    if center_x < LEFT_BOUNDARY:
        return Bearing.LEFT
    if center_x > RIGHT_BOUNDARY:
        return Bearing.RIGHT
    return Bearing.CENTER


def bearing_from_bbox(bbox: BoundingBox) -> Bearing:
    """Bearing from the horizontal center of a normalized bounding box."""
    return bearing_from_center_x(bbox.center_x)


def proximity_from_area(area: float) -> Proximity:
    """Map a normalized bbox area (fraction of frame area) to NEAR / MEDIUM / FAR."""
    if area >= NEAR_AREA_THRESHOLD:
        return Proximity.NEAR
    if area >= MEDIUM_AREA_THRESHOLD:
        return Proximity.MEDIUM
    return Proximity.FAR


def proximity_from_bbox(bbox: BoundingBox) -> Proximity:
    """Rough proximity from the area of a normalized bounding box."""
    return proximity_from_area(bbox.area)


def select_inference_device(
    requested: str | None = "auto",
    *,
    model_path: str = "",
    sys_platform: str | None = None,
    machine: str | None = None,
) -> str:
    """Choose the YOLO inference device: explicit request, CoreML model, MPS on Apple Silicon, else CPU."""
    choice = (requested or "auto").strip().lower()
    if choice not in {"", "auto"}:
        if choice not in {"cpu", "mps", "coreml", "cuda"}:
            raise ValueError(f"Unsupported inference device: {requested!r}")
        return choice
    lowered = model_path.lower()
    if lowered.endswith(".mlpackage") or lowered.endswith(".mlmodel"):
        return "coreml"
    plat = sys_platform if sys_platform is not None else sys.platform
    mach = (machine if machine is not None else platform.machine()).lower()
    if plat == "darwin" and mach in {"arm64", "aarch64"}:
        return "mps"
    return "cpu"


def _to_float_list(value: Any) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [float(v) for v in value]


class UltralyticsBackend:
    """YOLO11n inference through ultralytics (lazy-imported; CoreML/MPS on Apple Silicon)."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        *,
        device: str | None = "auto",
        min_confidence: float = 0.0,
        importer: Callable[[str], Any] = importlib.import_module,
    ) -> None:
        self.model_path = model_path
        self.device = select_inference_device(device, model_path=model_path)
        self.min_confidence = min_confidence
        self._importer = importer
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            ultralytics = self._importer("ultralytics")
        except ImportError as exc:
            raise DetectorError(
                "Object detection requires optional vision dependencies "
                "(install with: pip install 'pantherx-brain[vision]')."
            ) from exc
        try:
            self._model = ultralytics.YOLO(self.model_path)
        except Exception as exc:
            raise DetectorError(f"Failed to load detector model {self.model_path!r}: {exc}") from exc
        return self._model

    def predict(self, frame: CameraFrame) -> list[RawDetection]:
        model = self._load_model()
        kwargs: dict[str, Any] = {"verbose": False, "conf": self.min_confidence}
        # CoreML models select their own compute units; ultralytics ignores/rejects device there.
        if self.device != "coreml":
            kwargs["device"] = self.device
        try:
            results = model.predict(frame.data, **kwargs)
        except Exception as exc:
            raise DetectorError(f"Detector inference failed: {exc}") from exc
        return self._parse_results(results)

    @staticmethod
    def _parse_results(results: Any) -> list[RawDetection]:
        parsed: list[RawDetection] = []
        for result in results or []:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            names = getattr(result, "names", {}) or {}
            xyxy = getattr(boxes, "xyxy", None)
            if xyxy is None:
                continue
            coords = xyxy.tolist() if hasattr(xyxy, "tolist") else list(xyxy)
            confs = _to_float_list(getattr(boxes, "conf", []))
            classes = _to_float_list(getattr(boxes, "cls", []))
            for i, row in enumerate(coords):
                x1, y1, x2, y2 = (float(v) for v in list(row)[:4])
                cls_id = int(classes[i]) if i < len(classes) else -1
                if isinstance(names, dict):
                    label = str(names.get(cls_id, cls_id))
                elif isinstance(names, Sequence) and 0 <= cls_id < len(names):
                    label = str(names[cls_id])
                else:
                    label = str(cls_id)
                confidence = confs[i] if i < len(confs) else 0.0
                parsed.append(RawDetection(label, confidence, x1, y1, x2, y2))
        return parsed


class YOLO11Detector:
    """ObjectDetector producing Detection(label, confidence, normalized bbox, bearing, proximity)."""

    def __init__(
        self,
        config: VisionConfig | None = None,
        *,
        backend: DetectionBackend | None = None,
        device: str | None = "auto",
        importer: Callable[[str], Any] = importlib.import_module,
    ) -> None:
        self.config = config or VisionConfig()
        self.backend: DetectionBackend = backend or UltralyticsBackend(
            self.config.detector_model,
            device=device,
            min_confidence=self.config.min_confidence,
            importer=importer,
        )

    def detect(self, frame: CameraFrame) -> list[Detection]:
        raw = self.backend.predict(frame)
        width, height = frame.width, frame.height
        detections: list[Detection] = []
        for item in raw:
            if item.confidence < self.config.min_confidence:
                continue
            pixel_box = BoundingBox(item.x1, item.y1, item.x2, item.y2)
            if width > 0 and height > 0:
                bbox = normalize_bbox(pixel_box, width, height)
            else:
                bbox = BoundingBox(
                    _clamp01(pixel_box.x1),
                    _clamp01(pixel_box.y1),
                    _clamp01(pixel_box.x2),
                    _clamp01(pixel_box.y2),
                )
            if bbox.area <= 0.0:
                continue
            detections.append(
                Detection(
                    label=item.label,
                    confidence=float(item.confidence),
                    bbox=bbox,
                    bearing=bearing_from_bbox(bbox),
                    proximity=proximity_from_bbox(bbox),
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections
