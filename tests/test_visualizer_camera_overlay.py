from __future__ import annotations

import json
import sys
import threading
import types
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from pantherx_brain.adapters.sim_adapter import SimRobotAdapter
from pantherx_brain.brain import BrainService
from pantherx_brain.config import BrainConfig
from pantherx_brain.dashboard import make_handler
from pantherx_brain.memory import MemoryStore
from pantherx_brain.navigation import LocalNavigator, SimulatedRobotController
from pantherx_brain.navigation.visualizer import (
    VisualizerSnapshot,
    render_visualizer_html,
    snapshot_to_dict,
)
from pantherx_brain.perception import Bearing, BoundingBox, Detection, Proximity, SceneState
from pantherx_brain.safety import SafetyPolicy
from pantherx_brain.vision import CameraFrame, SceneStateStore, encode_frame_jpeg

_MINIMAL_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


class _FakeArray:
    """Minimal 3D array stub with `.shape` so tests run headless without numpy/cv2."""

    def __init__(self, height: int, width: int, channels: int = 3) -> None:
        self.shape = (height, width, channels)


class _EncodedBuffer:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def tobytes(self) -> bytes:
        return self._payload


def _make_brain(
    tmp_path: Path,
    *,
    frame: CameraFrame | None = None,
    with_navigator: bool = True,
) -> BrainService:
    config = BrainConfig(database_path=tmp_path / "brain.db")
    adapter = SimRobotAdapter()
    memory = MemoryStore(config.database_path)
    safety = SafetyPolicy(config.safety)
    scene_store = SceneStateStore()
    scene_store.update(
        SceneState(
            detections=(
                Detection(
                    label="person",
                    confidence=0.92,
                    bbox=BoundingBox(0.25, 0.15, 0.65, 0.85),
                    bearing=Bearing.CENTER,
                    proximity=Proximity.NEAR,
                ),
            ),
            frame_width=1280,
            frame_height=720,
        )
    )
    controller = SimulatedRobotController(adapter=adapter, safety=safety)
    navigator = (
        LocalNavigator(controller=controller, perception=scene_store, safety=safety)
        if with_navigator
        else None
    )
    return BrainService(
        config=config,
        adapter=adapter,
        memory=memory,
        safety=safety,
        scene_store=scene_store,
        frame_provider=(lambda: frame) if frame is not None else None,
        controller=controller,
        navigator=navigator,
    )


def test_snapshot_to_dict_includes_normalized_bbox_and_camera_metadata() -> None:
    snap = VisualizerSnapshot(
        detections=(
            Detection(
                label="person",
                confidence=0.9134,
                bbox=BoundingBox(0.12345, 0.2, 0.67891, 0.8),
                bearing=Bearing.CENTER,
                proximity=Proximity.NEAR,
            ),
        ),
        camera_available=True,
        frame_width=1280,
        frame_height=720,
    )
    payload = snapshot_to_dict(snap)
    assert payload["camera_available"] is True
    assert payload["frame_width"] == 1280
    assert payload["frame_height"] == 720
    assert len(payload["detections"]) == 1
    det = payload["detections"][0]
    assert det["label"] == "person"
    assert det["bbox"] == {"x1": 0.1235, "y1": 0.2, "x2": 0.6789, "y2": 0.8}


def test_encode_frame_jpeg_handles_bytes_paths_and_synthetic_frames(tmp_path: Path) -> None:
    assert encode_frame_jpeg(None) is None
    assert encode_frame_jpeg(CameraFrame(data=None, width=640, height=480)) is None
    assert encode_frame_jpeg(CameraFrame(data=b"sim-frame-1", width=640, height=480)) is None

    jpeg_frame = CameraFrame(data=_MINIMAL_JPEG, width=640, height=360)
    assert encode_frame_jpeg(jpeg_frame) == _MINIMAL_JPEG

    jpg_file = tmp_path / "snap.jpg"
    jpg_file.write_bytes(_MINIMAL_JPEG)
    assert encode_frame_jpeg(CameraFrame(data=jpg_file, width=640, height=360)) == _MINIMAL_JPEG

    bad_file = tmp_path / "not_jpeg.bin"
    bad_file.write_bytes(b"plain-text")
    assert encode_frame_jpeg(CameraFrame(data=bad_file, width=640, height=360)) is None
    assert encode_frame_jpeg(CameraFrame(data=tmp_path / "missing.jpg", width=640, height=360)) is None

    with pytest.raises(ValueError, match="max_width"):
        encode_frame_jpeg(jpeg_frame, max_width=0)


def test_encode_frame_jpeg_resizes_and_encodes_arrays_via_cv2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resize_calls: list[tuple[tuple[int, int], int]] = []
    encode_calls: list[tuple[str, tuple[int, int, int], list[int]]] = []

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.INTER_AREA = 3  # type: ignore[attr-defined]
    fake_cv2.IMWRITE_JPEG_QUALITY = 1  # type: ignore[attr-defined]

    def _resize(img: _FakeArray, size: tuple[int, int], interpolation: int = 0) -> _FakeArray:
        resize_calls.append((size, interpolation))
        return _FakeArray(height=size[1], width=size[0])

    def _imencode(
        ext: str,
        img: _FakeArray,
        params: list[int],
    ) -> tuple[bool, _EncodedBuffer]:
        encode_calls.append((ext, img.shape, params))
        return True, _EncodedBuffer(_MINIMAL_JPEG)

    fake_cv2.resize = _resize  # type: ignore[attr-defined]
    fake_cv2.imencode = _imencode  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    # Larger than max_width=640 -> downscaled proportionally to 640x360.
    hd_frame = CameraFrame(data=_FakeArray(height=720, width=1280), width=1280, height=720)
    out = encode_frame_jpeg(hd_frame, max_width=640, quality=72)
    assert out == _MINIMAL_JPEG
    assert resize_calls == [((640, 360), 3)]
    assert encode_calls[-1] == (".jpg", (360, 640, 3), [1, 72])

    # Already <= max_width -> skips resize.
    resize_calls.clear()
    sd_frame = CameraFrame(data=_FakeArray(height=360, width=640), width=640, height=360)
    out_sd = encode_frame_jpeg(sd_frame, max_width=640, quality=80)
    assert out_sd == _MINIMAL_JPEG
    assert resize_calls == []
    assert encode_calls[-1] == (".jpg", (360, 640, 3), [1, 80])


def test_dashboard_camera_frame_and_visualizer_endpoints(tmp_path: Path) -> None:
    jpeg_frame = CameraFrame(data=_MINIMAL_JPEG, width=1280, height=720)
    brain = _make_brain(tmp_path, frame=jpeg_frame, with_navigator=True)

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(brain))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/camera/frame.jpg", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/jpeg"
            assert resp.headers.get("Cache-Control") == "no-store"
            assert resp.read() == _MINIMAL_JPEG

        with urllib.request.urlopen(f"{base}/api/visualizer", timeout=5) as resp:
            assert resp.status == 200
            data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            assert data["camera_available"] is True
            assert data["frame_width"] == 1280
            assert data["frame_height"] == 720
            assert data["detections"][0]["bbox"] == {
                "x1": 0.25,
                "y1": 0.15,
                "x2": 0.65,
                "y2": 0.85,
            }

        with urllib.request.urlopen(f"{base}/visualizer", timeout=5) as resp:
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
            assert 'id="camera"' in html_body
            assert 'id="toggle-boxes"' in html_body
            assert 'id="toggle-feed"' in html_body
            assert "/api/camera/frame.jpg" in html_body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_dashboard_camera_frame_returns_204_when_no_jpeg_available(tmp_path: Path) -> None:
    sim_frame = CameraFrame(data=b"sim-frame-1", width=640, height=480)
    brain = _make_brain(tmp_path, frame=sim_frame, with_navigator=False)

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(brain))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/camera/frame.jpg", timeout=5) as resp:
            assert resp.status == 204
            assert resp.headers.get("Cache-Control") == "no-store"
            assert resp.read() == b""
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_render_visualizer_html_preserves_existing_dom_hooks() -> None:
    html_body = render_visualizer_html()
    for hook in (
        'id="map"',
        'id="camera"',
        'id="toggle-boxes"',
        'id="toggle-feed"',
        'id="camera-status"',
        'id="status-badge"',
        'id="mood-badge"',
        'id="det-list"',
    ):
        assert hook in html_body
