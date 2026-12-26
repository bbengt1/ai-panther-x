from __future__ import annotations

import importlib
import json
import platform
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from ..config import VisionConfig
from ..models import utc_now


class CameraError(RuntimeError):
    """Raised when a camera source cannot be initialized or read."""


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


STUDIO_DISPLAY_CAMERA_NAME = "Studio Display Camera"

DeviceLister = Callable[[], Sequence[str]]


def _normalize_names(names: Sequence[str] | Mapping[int, str]) -> list[tuple[int, str]]:
    if isinstance(names, Mapping):
        return [(int(index), str(name)) for index, name in names.items()]
    return [(index, str(name)) for index, name in enumerate(names)]


def resolve_camera_device(
    device: str | int | None,
    available_devices: Sequence[str] | Mapping[int, str] | None = None,
) -> int | str:
    """Resolve a configured camera index or name to an OpenCV capture index.

    - `None` or an empty string selects the default camera (index 0).
    - Integer indexes (or numeric strings such as `"1"`) are returned as ints.
    - Names are matched case-insensitively (exact match first, then substring)
      against `available_devices` when that list is known.
    - If the name cannot be matched, or no device list is available, the name is
      returned unchanged so the caller can decide on a fallback.
    """
    if device is None:
        return 0
    if isinstance(device, bool):
        raise CameraError(f"Invalid camera device: {device!r}")
    if isinstance(device, int):
        if device < 0:
            raise CameraError(f"Camera index must be non-negative, got {device}")
        return device

    cleaned = device.strip()
    if not cleaned:
        return 0
    if cleaned.isdigit():
        return int(cleaned)
    if available_devices is None:
        return cleaned

    needle = cleaned.casefold()
    entries = _normalize_names(available_devices)
    for index, name in entries:
        if name.strip().casefold() == needle:
            return index
    for index, name in entries:
        if needle in name.casefold():
            return index
    for index, name in entries:
        candidate = name.strip().casefold()
        if candidate and candidate in needle:
            return index
    return cleaned


def list_system_camera_names(
    *,
    sys_platform: str | None = None,
    runner: Callable[..., Any] = subprocess.run,
) -> list[str]:
    """Best-effort list of camera names in system order (macOS via system_profiler).

    Returns an empty list on non-macOS platforms or if enumeration fails.
    """
    plat = sys_platform if sys_platform is not None else platform.system().lower()
    if plat != "darwin":
        return []
    try:
        completed = runner(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        payload = json.loads(completed.stdout or "{}")
    except Exception:
        return []
    cameras = payload.get("SPCameraDataType", []) if isinstance(payload, Mapping) else []
    names: list[str] = []
    if isinstance(cameras, Sequence):
        for entry in cameras:
            if isinstance(entry, Mapping):
                name = entry.get("_name")
                if isinstance(name, str) and name.strip():
                    names.append(name.strip())
    return names


def _frame_dimensions(data: Any) -> tuple[int, int] | None:
    shape = getattr(data, "shape", None)
    if shape is not None and len(shape) >= 2:
        return int(shape[1]), int(shape[0])
    return None


class OpenCVCameraSource:
    """Studio Display (or other) camera capture via OpenCV, lazy-imported for headless CI."""

    def __init__(
        self,
        config: VisionConfig | None = None,
        *,
        device: str | int | None = None,
        fallback_index: int | None = 0,
        importer: Callable[[str], Any] = importlib.import_module,
        device_lister: DeviceLister | None = None,
    ) -> None:
        self.config = config or VisionConfig()
        self.device = device if device is not None else self.config.camera_device
        self.fallback_index = fallback_index
        self._importer = importer
        self._device_lister = device_lister or list_system_camera_names
        self._capture: Any | None = None
        self._cv2: Any | None = None
        self.resolved_device: int | str | None = None
        self.used_fallback = False

    def _load_cv2(self) -> Any:
        try:
            return self._importer("cv2")
        except ImportError as exc:
            raise CameraError(
                "Camera capture requires optional vision dependencies "
                "(install with: pip install 'pantherx-brain[vision]')."
            ) from exc

    def _resolve(self) -> int | str:
        resolved = resolve_camera_device(self.device)
        if isinstance(resolved, str):
            try:
                names = list(self._device_lister())
            except Exception:
                names = []
            resolved = resolve_camera_device(self.device, names or None)
        if isinstance(resolved, str) and self.fallback_index is not None:
            self.used_fallback = True
            return self.fallback_index
        return resolved

    def open(self) -> None:
        if self._capture is not None:
            return
        cv2 = self._load_cv2()
        target = self._resolve()
        if isinstance(target, str):
            raise CameraError(
                f"Could not resolve camera {self.device!r} to a capture index and no fallback is configured."
            )
        try:
            capture = cv2.VideoCapture(target)
            opened = bool(capture.isOpened())
        except Exception as exc:
            raise CameraError(f"Failed to open camera {self.device!r} (index {target}): {exc}") from exc
        if not opened:
            try:
                capture.release()
            except Exception:
                pass
            raise CameraError(
                f"Could not open camera {self.device!r} (index {target}). "
                "Check that the camera is connected and camera permission is granted."
            )
        self._cv2 = cv2
        self._capture = capture
        self.resolved_device = target

    def read_frame(self) -> CameraFrame | None:
        self.open()
        capture = self._capture
        if capture is None:
            raise CameraError(f"Camera {self.device!r} is not open.")
        try:
            ok, data = capture.read()
        except Exception as exc:
            raise CameraError(f"Failed to read frame from camera {self.device!r}: {exc}") from exc
        if not ok or data is None:
            return None
        dims = _frame_dimensions(data)
        width, height = dims if dims is not None else (0, 0)
        return CameraFrame(data=data, width=width, height=height)

    def close(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass

    def __enter__(self) -> OpenCVCameraSource:
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class FakeCameraSource:
    """Deterministic CameraSource backed by in-memory frames for headless tests."""

    def __init__(
        self,
        frames: Sequence[CameraFrame],
        *,
        loop: bool = False,
        repeat_last: bool = False,
    ) -> None:
        self._frames = list(frames)
        self._loop = loop
        self._repeat_last = repeat_last
        self._index = 0
        self.closed = False
        self.reads = 0

    def read_frame(self) -> CameraFrame | None:
        self.reads += 1
        if self.closed or not self._frames:
            return None
        if self._index < len(self._frames):
            frame = self._frames[self._index]
            self._index += 1
            return frame
        if self._loop:
            self._index = 1
            return self._frames[0]
        if self._repeat_last:
            return self._frames[-1]
        return None

    def close(self) -> None:
        self.closed = True


class RecordedFrameSource:
    """Replays recorded image files (raw bytes) as CameraFrames for headless tests.

    Dimensions come from explicit `sizes`, or from a lazy OpenCV decode when
    OpenCV is installed; otherwise they default to 0.
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        *,
        sizes: Sequence[tuple[int, int]] | None = None,
        loop: bool = False,
        importer: Callable[[str], Any] = importlib.import_module,
    ) -> None:
        self._paths = [Path(p) for p in paths]
        if sizes is not None and len(sizes) != len(self._paths):
            raise ValueError("sizes must have one (width, height) entry per path")
        self._sizes = list(sizes) if sizes is not None else None
        self._loop = loop
        self._importer = importer
        self._index = 0
        self.closed = False

    def _decode_size(self, data: bytes) -> tuple[int, int]:
        try:
            cv2 = self._importer("cv2")
            np = self._importer("numpy")
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return (0, 0)
        dims = _frame_dimensions(image) if image is not None else None
        return dims if dims is not None else (0, 0)

    def read_frame(self) -> CameraFrame | None:
        if self.closed or not self._paths:
            return None
        if self._index >= len(self._paths):
            if not self._loop:
                return None
            self._index = 0
        position = self._index
        path = self._paths[position]
        self._index += 1
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise CameraError(f"Could not read recorded frame {path}: {exc}") from exc
        if self._sizes is not None:
            width, height = self._sizes[position]
        else:
            width, height = self._decode_size(data)
        return CameraFrame(data=data, width=width, height=height)

    def close(self) -> None:
        self.closed = True


_JPEG_SOI = b"\xff\xd8\xff"


def encode_frame_jpeg(
    frame: CameraFrame | None,
    *,
    max_width: int = 640,
    quality: int = 75,
) -> bytes | None:
    """Lazily encode a CameraFrame to a downscaled JPEG for the live dashboard feed.

    Returns ``None`` when no encodable image is available (e.g. ``--sim-vision``
    synthetic frames or missing optional OpenCV dependencies) so callers can
    degrade gracefully without raising.
    """
    if frame is None or frame.data is None:
        return None
    if max_width <= 0:
        raise ValueError("max_width must be positive")
    clamped_quality = max(1, min(100, int(quality)))
    data = frame.data

    if isinstance(data, bytes | bytearray | memoryview):
        raw = bytes(data)
        return raw if raw.startswith(_JPEG_SOI) else None

    if isinstance(data, str | Path):
        path = Path(data)
        if not path.is_file():
            return None
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        return raw if raw.startswith(_JPEG_SOI) else None

    dims = _frame_dimensions(data)
    if dims is None or dims[0] <= 0 or dims[1] <= 0:
        return None
    width, height = dims

    try:
        cv2 = importlib.import_module("cv2")
        image = data
        if width > max_width:
            scale = max_width / float(width)
            new_height = max(1, round(height * scale))
            image = cv2.resize(data, (max_width, new_height), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(
            ".jpg",
            image,
            [int(cv2.IMWRITE_JPEG_QUALITY), clamped_quality],
        )
    except Exception:
        return None
    if not ok:
        return None
    tobytes = getattr(encoded, "tobytes", None)
    if callable(tobytes):
        return bytes(tobytes())
    return bytes(encoded)
