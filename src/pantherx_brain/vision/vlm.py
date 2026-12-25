from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from ..config import VisionConfig
from .camera import CameraFrame


class SceneDescriptionError(RuntimeError):
    """Raised when an on-demand scene description cannot be produced."""


class SceneDescriber(Protocol):
    """Optional on-demand local vision-language model interface (e.g., Qwen2.5-VL)."""

    def describe(self, frame: CameraFrame, prompt: str = "What do you see?") -> str: ...


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"

# Transport signature: (url, json_body_bytes, timeout_seconds) -> response bytes.
HttpTransport = Callable[[str, bytes, float], bytes]


def urllib_transport(url: str, body: bytes, timeout: float) -> bytes:
    """Default stdlib HTTP transport (no third-party dependencies)."""
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data: bytes = response.read()
            return data
    except urllib.error.HTTPError as exc:
        raise SceneDescriptionError(f"Ollama returned HTTP {exc.code} for {url}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SceneDescriptionError(f"Could not reach local Ollama at {url}: {exc}") from exc


def encode_frame_image(frame: CameraFrame) -> str:
    """Return base64-encoded image bytes for a frame (bytes, encoded arrays, or file path)."""
    data = frame.data
    if isinstance(data, bytes | bytearray | memoryview):
        return base64.b64encode(bytes(data)).decode("ascii")
    if isinstance(data, str | Path):
        path = Path(data)
        if path.is_file():
            return base64.b64encode(path.read_bytes()).decode("ascii")
        raise SceneDescriptionError(f"Frame image path does not exist: {path}")
    if data is None:
        raise SceneDescriptionError("Frame has no image data to describe.")
    # numpy array (e.g., from OpenCV): encode to JPEG with lazy-imported cv2.
    try:
        import importlib

        cv2 = importlib.import_module("cv2")
        ok, encoded = cv2.imencode(".jpg", data)
    except ImportError as exc:
        raise SceneDescriptionError(
            "Encoding camera arrays for the VLM requires optional vision dependencies "
            "(install with: pip install 'pantherx-brain[vision]')."
        ) from exc
    except Exception as exc:
        raise SceneDescriptionError(f"Failed to encode frame for VLM: {exc}") from exc
    if not ok:
        raise SceneDescriptionError("Failed to encode frame for VLM.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


class OllamaSceneDescriber:
    """On-demand Qwen2.5-VL scene describer via local Ollama HTTP (/api/generate).

    Strictly on-demand: nothing here runs unless describe() is called, and the
    continuous detection loop never depends on it.
    """

    def __init__(
        self,
        config: VisionConfig | None = None,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout_seconds: float = 60.0,
        transport: HttpTransport | None = None,
    ) -> None:
        self.config = config or VisionConfig()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._transport = transport or urllib_transport

    @property
    def enabled(self) -> bool:
        return bool(self.config.vlm_enabled)

    def describe(self, frame: CameraFrame, prompt: str = "What do you see?") -> str:
        if not self.enabled:
            raise SceneDescriptionError(
                "Vision-language scene description is disabled (VisionConfig.vlm_enabled is False)."
            )
        payload: dict[str, Any] = {
            "model": self.config.vlm_model,
            "prompt": prompt,
            "images": [encode_frame_image(frame)],
            "stream": False,
        }
        url = f"{self.base_url}/api/generate"
        raw = self._transport(url, json.dumps(payload).encode("utf-8"), self.timeout_seconds)
        try:
            parsed = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise SceneDescriptionError(f"Invalid JSON response from Ollama: {exc}") from exc
        if not isinstance(parsed, dict):
            raise SceneDescriptionError("Unexpected response shape from Ollama.")
        if "error" in parsed:
            raise SceneDescriptionError(f"Ollama error: {parsed['error']}")
        text = parsed.get("response")
        if not isinstance(text, str):
            message = parsed.get("message")
            text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str):
            raise SceneDescriptionError("Ollama response did not include a description.")
        return text.strip()


class DisabledSceneDescriber:
    """SceneDescriber used when the VLM is disabled; always reports a clear status."""

    def describe(self, frame: CameraFrame, prompt: str = "What do you see?") -> str:
        raise SceneDescriptionError(
            "Vision-language scene description is disabled (VisionConfig.vlm_enabled is False)."
        )


def create_scene_describer(
    config: VisionConfig | None = None,
    *,
    base_url: str = DEFAULT_OLLAMA_URL,
    transport: HttpTransport | None = None,
) -> SceneDescriber:
    cfg = config or VisionConfig()
    if not cfg.vlm_enabled:
        return DisabledSceneDescriber()
    return OllamaSceneDescriber(cfg, base_url=base_url, transport=transport)
