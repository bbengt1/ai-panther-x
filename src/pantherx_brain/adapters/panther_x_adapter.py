from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import NoReturn

from ..companion.emotes import DogEmote
from ..models import CommandName, CommandResult, RobotCommand, RobotMode, RobotPose, RobotState
from ..robot_api import RobotAdapter

DESIGN_DOC = "docs/PANTHERX_ADAPTER_DESIGN.md"

# Stage 2 planned MirrorMe SDK action mappings (unverified until hardware bring-up;
# zero vendor SDK imports exist in this codebase).
EMOTE_SDK_ACTIONS: dict[DogEmote, str] = {
    DogEmote.SIT: "posture.sit",
    DogEmote.LIE_DOWN: "posture.lie_down",
    DogEmote.SHAKE_PAW: "trick.shake_paw",
    DogEmote.PLAY_BOW: "trick.play_bow",
    DogEmote.HAPPY_WIGGLE: "trick.happy_wiggle",
    DogEmote.LOOK_AT_PERSON: "head.track_person",
    DogEmote.GREET: "trick.greet",
    DogEmote.IDLE_REST: "posture.rest",
}

#: Fault label reported while no real robot link exists. ``SafetyPolicy`` rejects every
#: command while ``fault_state`` is set, so the stub can never be mistaken for a ready robot.
UNCONFIGURED_FAULT = "panther_x_hardware_not_configured"

#: Heartbeat timestamp used while disconnected: far in the past, so the ``SafetyPolicy``
#: heartbeat-timeout check also fails closed.
_NEVER = datetime(1970, 1, 1, tzinfo=UTC)


class PantherXHardwareNotConfiguredError(NotImplementedError):
    """Raised when a hardware call is attempted on the unconfigured Panther X stub.

    Subclasses :class:`NotImplementedError` so existing ``except NotImplementedError``
    handling keeps working, while callers can catch this type specifically.
    """

    def __init__(self, operation: str) -> None:
        self.operation = operation
        super().__init__(
            f"Panther X hardware is not configured: '{operation}' was not sent to any robot. "
            f"PantherXAdapter is a Stage 2 stub and does not control real hardware yet. "
            f"See {DESIGN_DOC}."
        )


@dataclass(frozen=True, slots=True)
class PantherXConnectionConfig:
    """Planned Stage 2 link settings (MacBook brain -> Black Panther X over Wi-Fi).

    Defaults describe an unconfigured link: no host, no port. Nothing in this module
    opens a socket or imports a vendor SDK.
    """

    host: str = ""
    port: int = 0
    transport: str = "wifi"
    heartbeat_timeout_s: float = 2.0
    max_velocity_mps: float = 1.25
    max_angular_dps: float = 90.0

    @property
    def is_configured(self) -> bool:
        return bool(self.host) and self.port > 0


def _clamp(value: float, limit: float) -> float:
    bound = abs(limit)
    return max(-bound, min(bound, value))


class PantherXAdapter(RobotAdapter):
    """Stage 2 hardware stub for the Mirror Me Black Panther X.

    The brain talks only to the :class:`RobotAdapter` boundary, so this class can later
    wrap MirrorMe's SDK over Wi-Fi (see ``docs/PANTHERX_ADAPTER_DESIGN.md``). Until the
    robot is in hand it stays a stub:

    * ``connect``, ``heartbeat``, ``execute``, ``stand``, ``sit``, ``stop``, ``move`` and
      ``turn`` raise :class:`PantherXHardwareNotConfiguredError` so nothing silently
      pretends to move real hardware.
    * ``get_state`` returns a safe, disconnected snapshot (``STOPPED`` mode, ``fault_state``
      set to :data:`UNCONFIGURED_FAULT`, stale heartbeat) that ``SafetyPolicy`` rejects.
    * ``emergency_stop`` never raises: it latches a local stopped state and returns a
      ``CommandResult`` with ``accepted=False`` saying no hardware stop was sent, so the
      safety fast-path can still halt the brain-side navigator without crashing.
    * ``disconnect`` is always safe and idempotent.
    """

    def __init__(self, config: PantherXConnectionConfig | None = None) -> None:
        self._config = config or PantherXConnectionConfig()
        self._connected = False
        self._emergency_stopped = False
        self._state = RobotState(
            mode=RobotMode.STOPPED,
            fault_state=UNCONFIGURED_FAULT,
            camera_stream_handle="unconfigured://panther-x-camera",
            microphone_input="unconfigured://panther-x-microphone",
            last_heartbeat_at=_NEVER,
        )

    @property
    def config(self) -> PantherXConnectionConfig:
        return self._config

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def emergency_stopped(self) -> bool:
        return self._emergency_stopped

    def _unconfigured(self, operation: str) -> NoReturn:
        raise PantherXHardwareNotConfiguredError(operation)

    # -- RobotAdapter protocol -------------------------------------------------

    def get_state(self) -> RobotState:
        snapshot = replace(self._state)
        snapshot.pose = replace(self._state.pose)
        return snapshot

    def heartbeat(self) -> None:
        # Never refresh last_heartbeat_at: a stub must not look like a live robot link.
        self._unconfigured("heartbeat")

    def emergency_stop(self) -> CommandResult:
        self._emergency_stopped = True
        self._state.mode = RobotMode.STOPPED
        self._state.active_behavior = None
        self._state.last_command = CommandName.STOP.value
        self._state.updated_at = datetime.now(UTC)
        return CommandResult(
            False,
            "Emergency stop latched locally. Panther X hardware is not configured, so no stop "
            f"command was sent to a robot. See {DESIGN_DOC}.",
            self.get_state(),
        )

    def execute(self, command: RobotCommand) -> CommandResult:
        self._unconfigured(f"execute:{command.name.value}")

    # -- Link lifecycle --------------------------------------------------------

    def connect(self) -> None:
        self._unconfigured("connect")

    def disconnect(self) -> None:
        self._connected = False
        self._state.updated_at = datetime.now(UTC)

    # -- Controller-aligned motion API ------------------------------------------

    def stand(self) -> None:
        self._unconfigured("stand")

    def sit(self) -> None:
        self._unconfigured("sit")

    def stop(self) -> None:
        self._unconfigured("stop")

    def move(self, linear_mps: float) -> None:
        self._unconfigured("move")

    def turn(self, angular_dps: float) -> None:
        self._unconfigured("turn")

    # -- Companion emote hooks (Stage 2 stub; fail closed) ---------------------

    def perform_emote(self, emote: DogEmote) -> CommandResult:
        action = EMOTE_SDK_ACTIONS[emote]
        self._unconfigured(f"perform_emote:{emote.value} ({action})")

    def cancel_emote(self) -> None:
        self._unconfigured("cancel_emote")

    # -- Planning helpers (pure, no hardware I/O) --------------------------------

    def clamp_linear_mps(self, linear_mps: float) -> float:
        """Clamp a linear velocity to ``config.max_velocity_mps`` (no command is sent)."""
        return _clamp(linear_mps, self._config.max_velocity_mps)

    def clamp_angular_dps(self, angular_dps: float) -> float:
        """Clamp an angular velocity to ``config.max_angular_dps`` (no command is sent)."""
        return _clamp(angular_dps, self._config.max_angular_dps)


class PantherXRobotController:
    """``RobotController``-shaped bridge over :class:`PantherXAdapter` (Stage 2 stub).

    Mirrors ``navigation.controller.RobotController`` (``move``, ``turn``, ``stop``,
    ``stand``, ``sit``, ``get_pose``). Motion calls delegate to the adapter and therefore
    raise :class:`PantherXHardwareNotConfiguredError`. ``get_pose`` returns the adapter's
    safe snapshot pose, and ``emergency_stop`` delegates to the adapter's non-raising stop.
    """

    def __init__(self, adapter: PantherXAdapter | None = None) -> None:
        self._adapter = adapter if adapter is not None else PantherXAdapter()

    @property
    def adapter(self) -> PantherXAdapter:
        return self._adapter

    def move(self, linear_mps: float) -> None:
        self._adapter.move(self._adapter.clamp_linear_mps(linear_mps))

    def turn(self, angular_dps: float) -> None:
        self._adapter.turn(self._adapter.clamp_angular_dps(angular_dps))

    def stop(self) -> None:
        self._adapter.stop()

    def stand(self) -> None:
        self._adapter.stand()

    def sit(self) -> None:
        self._adapter.sit()

    def get_pose(self) -> RobotPose:
        pose = self._adapter.get_state().pose
        return RobotPose(x=pose.x, y=pose.y, heading_deg=pose.heading_deg)

    def emergency_stop(self) -> CommandResult:
        return self._adapter.emergency_stop()

    def perform_emote(self, emote: DogEmote) -> CommandResult:
        return self._adapter.perform_emote(emote)

    def cancel_emote(self) -> None:
        self._adapter.cancel_emote()
