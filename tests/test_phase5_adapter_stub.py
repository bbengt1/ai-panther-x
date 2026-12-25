from __future__ import annotations

import inspect
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from pantherx_brain.adapters.panther_x_adapter import (
    DESIGN_DOC,
    UNCONFIGURED_FAULT,
    PantherXAdapter,
    PantherXConnectionConfig,
    PantherXHardwareNotConfiguredError,
    PantherXRobotController,
)
from pantherx_brain.config import SafetyConfig
from pantherx_brain.models import CommandName, CommandResult, RobotCommand, RobotMode, RobotState, utc_now
from pantherx_brain.navigation.controller import RobotController
from pantherx_brain.robot_api import RobotAdapter
from pantherx_brain.safety import SafetyError, SafetyPolicy
from pantherx_brain.voice.fast_path import EmergencySafetyFastPath

REPO_ROOT = Path(__file__).resolve().parents[1]

VENDOR_PREFIXES = (
    "mirrorme",
    "mirror_me",
    "mirrorx",
    "panther_sdk",
    "unitree",
    "cv2",
    "ultralytics",
    "torch",
    "numpy",
    "pyrealsense2",
    "onnxruntime",
    "tensorrt",
)


def _is_vendor(module_name: str) -> bool:
    lowered = module_name.lower()
    return any(lowered == p or lowered.startswith(p + ".") or lowered.startswith(p) for p in VENDOR_PREFIXES)


# -- Protocol conformance ------------------------------------------------------


def test_adapter_satisfies_robot_adapter_protocol() -> None:
    adapter: RobotAdapter = PantherXAdapter()
    assert adapter.get_state().mode == RobotMode.STOPPED
    for name in ("get_state", "heartbeat", "emergency_stop", "execute"):
        proto_sig = inspect.signature(getattr(RobotAdapter, name))
        impl_sig = inspect.signature(getattr(PantherXAdapter, name))
        assert list(proto_sig.parameters) == list(impl_sig.parameters), name


def test_controller_bridge_matches_robot_controller_protocol() -> None:
    controller: RobotController = PantherXRobotController()
    pose = controller.get_pose()
    assert pose.heading_deg == 0.0
    for name in ("move", "turn", "stop", "stand", "sit", "get_pose"):
        proto_sig = inspect.signature(getattr(RobotController, name))
        impl_sig = inspect.signature(getattr(PantherXRobotController, name))
        assert list(proto_sig.parameters) == list(impl_sig.parameters), name


# -- Zero vendor SDK imports ---------------------------------------------------


def test_importing_adapter_loads_no_vendor_or_optional_modules() -> None:
    code = (
        "import sys\n"
        "import pantherx_brain.adapters.panther_x_adapter\n"
        "import pantherx_brain.brain\n"
        "print('\\n'.join(sorted(sys.modules)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(REPO_ROOT / "src"), "PATH": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = proc.stdout.split()
    offenders = [m for m in loaded if _is_vendor(m)]
    assert offenders == [], offenders


def test_adapter_source_has_no_vendor_imports() -> None:
    source = (REPO_ROOT / "src" / "pantherx_brain" / "adapters" / "panther_x_adapter.py").read_text()
    import_lines = [line.strip() for line in source.splitlines() if line.strip().startswith(("import ", "from "))]
    for line in import_lines:
        assert not _is_vendor(line.split()[1]), line
    assert not any("socket" in line for line in import_lines)


# -- Loud failures for hardware actuation --------------------------------------


@pytest.mark.parametrize("method", ["connect", "heartbeat", "stand", "sit", "stop"])
def test_no_arg_hardware_methods_fail_loudly(method: str) -> None:
    adapter = PantherXAdapter()
    with pytest.raises(PantherXHardwareNotConfiguredError) as excinfo:
        getattr(adapter, method)()
    message = str(excinfo.value)
    assert isinstance(excinfo.value, NotImplementedError)
    assert method in message
    assert "not configured" in message
    assert DESIGN_DOC in message
    assert adapter.connected is False


def test_move_and_turn_fail_loudly() -> None:
    adapter = PantherXAdapter()
    with pytest.raises(PantherXHardwareNotConfiguredError, match="'move'"):
        adapter.move(0.5)
    with pytest.raises(PantherXHardwareNotConfiguredError, match="'turn'"):
        adapter.turn(30.0)


@pytest.mark.parametrize("name", list(CommandName))
def test_execute_fails_loudly_for_every_command(name: CommandName) -> None:
    adapter = PantherXAdapter()
    with pytest.raises(PantherXHardwareNotConfiguredError) as excinfo:
        adapter.execute(RobotCommand(name))
    assert f"execute:{name.value}" in str(excinfo.value)
    assert adapter.get_state().mode == RobotMode.STOPPED


def test_controller_bridge_motion_fails_loudly() -> None:
    controller = PantherXRobotController()
    calls = [
        lambda: controller.move(0.3),
        lambda: controller.turn(10.0),
        controller.stop,
        controller.stand,
        controller.sit,
    ]
    for call in calls:
        with pytest.raises(PantherXHardwareNotConfiguredError):
            call()
    pose = controller.get_pose()
    assert (pose.x, pose.y, pose.heading_deg) == (0.0, 0.0, 0.0)


# -- Safe state, emergency stop, safety integration ----------------------------


def test_get_state_returns_safe_disconnected_snapshot() -> None:
    adapter = PantherXAdapter()
    state = adapter.get_state()
    assert isinstance(state, RobotState)
    assert state.mode == RobotMode.STOPPED
    assert state.fault_state == UNCONFIGURED_FAULT
    assert state.manual_override is False
    assert (utc_now() - state.last_heartbeat_at) > timedelta(days=365)
    assert adapter.connected is False

    state.mode = RobotMode.STANDING
    state.pose.x = 5.0
    fresh = adapter.get_state()
    assert fresh.mode == RobotMode.STOPPED
    assert fresh.pose.x == 0.0


def test_safety_policy_rejects_commands_against_stub_state() -> None:
    adapter = PantherXAdapter()
    policy = SafetyPolicy(SafetyConfig())
    for name in (CommandName.STAND, CommandName.PATROL, CommandName.STOP, CommandName.SPEAK):
        with pytest.raises(SafetyError, match="faulted"):
            policy.validate(adapter.get_state(), RobotCommand(name))

    # Even if the fault label were cleared, the stale heartbeat still blocks motion.
    state = adapter.get_state()
    state.fault_state = None
    with pytest.raises(SafetyError, match="heartbeat"):
        policy.validate(state, RobotCommand(CommandName.STAND))


def test_emergency_stop_is_safe_and_does_not_claim_hardware_stop() -> None:
    adapter = PantherXAdapter()
    result = adapter.emergency_stop()
    assert isinstance(result, CommandResult)
    assert result.accepted is False
    assert "not configured" in result.message
    assert DESIGN_DOC in result.message
    assert result.state.mode == RobotMode.STOPPED
    assert result.state.fault_state == UNCONFIGURED_FAULT
    assert result.state.last_command == CommandName.STOP.value
    assert adapter.emergency_stopped is True
    # Idempotent.
    again = adapter.emergency_stop()
    assert again.accepted is False
    assert again.state.mode == RobotMode.STOPPED


def test_fast_path_stop_through_stub_does_not_crash() -> None:
    adapter = PantherXAdapter()
    fast_path = EmergencySafetyFastPath(adapter)
    result = fast_path.handle_if_stop("Panther, freeze!")
    assert result is not None
    assert result.accepted is False
    assert result.state.mode == RobotMode.STOPPED
    assert adapter.emergency_stopped is True
    bridge_result = PantherXRobotController(adapter).emergency_stop()
    assert bridge_result.state.mode == RobotMode.STOPPED


def test_disconnect_is_safe_and_idempotent() -> None:
    adapter = PantherXAdapter()
    adapter.disconnect()
    adapter.disconnect()
    assert adapter.connected is False
    assert adapter.get_state().mode == RobotMode.STOPPED


# -- Configuration and clamping ------------------------------------------------


def test_connection_config_defaults_are_unconfigured_and_match_safety_limits() -> None:
    cfg = PantherXConnectionConfig()
    assert cfg.is_configured is False
    assert cfg.transport == "wifi"
    assert cfg.heartbeat_timeout_s == SafetyConfig().heartbeat_timeout_seconds
    assert cfg.max_velocity_mps == SafetyConfig().max_velocity_mps
    assert PantherXConnectionConfig(host="robot.local", port=1234).is_configured is True
    assert PantherXAdapter(cfg).config is cfg


def test_velocity_clamping_helpers() -> None:
    adapter = PantherXAdapter(PantherXConnectionConfig(max_velocity_mps=0.5, max_angular_dps=45.0))
    assert adapter.clamp_linear_mps(2.0) == 0.5
    assert adapter.clamp_linear_mps(-2.0) == -0.5
    assert adapter.clamp_linear_mps(0.2) == 0.2
    assert adapter.clamp_angular_dps(90.0) == 45.0
    assert adapter.clamp_angular_dps(-90.0) == -45.0


# -- Design doc ----------------------------------------------------------------


def test_design_doc_covers_stage2_and_stage3() -> None:
    doc = REPO_ROOT / DESIGN_DOC
    assert doc.is_file()
    text = doc.read_text()
    for needle in (
        "Stage 2",
        "Stage 3",
        "MirrorMe",
        "HARDWARE.md",
        "manual",
        "heartbeat",
        "RealSense D435i",
        "Looper Insight 9",
        "Jetson Orin Nano Super",
        "TensorRT",
        "USB microphone",
        "USB speaker",
        "40-pin",
    ):
        assert needle in text, needle
