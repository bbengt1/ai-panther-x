from __future__ import annotations

import pytest

from pantherx_brain.config import BrainConfig
from pantherx_brain.models import RobotPose, ToolCall, ToolName
from pantherx_brain.navigation import NavigationPlan, RobotController, VelocityCommand, VisualizerSnapshot
from pantherx_brain.perception import (
    Bearing,
    BoundingBox,
    Detection,
    NullPerceptionProvider,
    Obstacle,
    PerceptionProvider,
    Proximity,
    SceneState,
    Target,
)
from pantherx_brain.vision import CameraFrame, SceneStateStore
from pantherx_brain.voice import AudioFrame, is_safety_stop


def test_brain_config_preserves_mvp_defaults() -> None:
    cfg = BrainConfig()
    assert cfg.robot_name == "Panther"
    assert cfg.embodiment == "sim"
    assert cfg.llm.enabled is False
    assert cfg.voice.wake_mode == "push_to_talk"
    assert cfg.voice.tts_backend == "say"
    assert cfg.vision.detector_model == "yolo11n.pt"


def test_tool_names_match_poc_architecture() -> None:
    assert {tool.value for tool in ToolName} == {
        "speak",
        "look_for",
        "navigate_to",
        "patrol",
        "stop",
        "describe_scene",
    }
    call = ToolCall(name=ToolName.LOOK_FOR, arguments={"object": "mug"})
    assert call.name == ToolName.LOOK_FOR


def test_scene_state_store_and_perception_provider() -> None:
    store: PerceptionProvider = SceneStateStore()
    assert store.latest_scene().detections == ()

    box = BoundingBox(0.1, 0.2, 0.5, 0.8)
    assert box.center_x == pytest.approx(0.3)
    assert box.area > 0.0

    scene = SceneState(
        detections=(
            Detection(
                label="person",
                confidence=0.92,
                bbox=box,
                bearing=Bearing.LEFT,
                proximity=Proximity.NEAR,
            ),
        ),
        obstacles=(Obstacle(x=1.0, y=0.5, radius=0.3),),
        targets=(Target(name="kitchen", x=2.0, y=1.0),),
        frame_width=1280,
        frame_height=720,
    )
    assert isinstance(store, SceneStateStore)
    store.update(scene)
    assert store.latest_scene().detections[0].label == "person"
    assert NullPerceptionProvider().latest_scene().detections == ()


def test_safety_fast_path_keyword_matching() -> None:
    assert is_safety_stop("stop") is True
    assert is_safety_stop("Panther, FREEZE right now!") is True
    assert is_safety_stop("please halt") is True
    assert is_safety_stop("Panther, stand up") is False


def test_phase0_value_objects_import_without_optional_deps() -> None:
    frame = AudioFrame(pcm_bytes=b"\x00\x00")
    cam = CameraFrame(data=None, width=640, height=480)
    plan = NavigationPlan(target_name="dock", waypoints=(RobotPose(),))
    snap = VisualizerSnapshot(velocity=VelocityCommand(linear_mps=0.5, angular_dps=10.0))

    assert frame.sample_rate_hz == 16000
    assert cam.width == 640
    assert plan.target_name == "dock"
    assert snap.velocity.linear_mps == 0.5
    assert RobotController is not None
