from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum
from typing import Protocol

from ..adapters.sim_adapter import SimRobotAdapter
from ..companion.emotes import (
    EMOTE_DURATION_SECONDS,
    EMOTE_MOOD_MAP,
    EMOTE_POSTURE_MAP,
    EMOTE_SPEECH_MAP,
    CompanionMood,
    DogEmote,
    EmoteState,
)
from ..config import SafetyConfig
from ..models import CommandName, CommandResult, RobotCommand, RobotMode, RobotPose, RobotState
from ..perception import Obstacle
from ..safety import SafetyPolicy


class GaitState(StrEnum):
    """Posture / gait state tracked by the simulated quadruped controller."""

    SITTING = "sitting"
    STANDING = "standing"
    MOVING = "moving"
    STOPPED = "stopped"


class RobotController(Protocol):
    """Low-level motion interface used by the navigation layer."""

    def move(self, linear_mps: float) -> None: ...

    def turn(self, angular_dps: float) -> None: ...

    def stop(self) -> None: ...

    def stand(self) -> None: ...

    def sit(self) -> None: ...

    def get_pose(self) -> RobotPose: ...


def _clamp(value: float, limit: float) -> float:
    bound = abs(limit)
    return max(-bound, min(bound, value))


def _normalize_heading(deg: float) -> float:
    return deg % 360.0


class SimulatedRobotController:
    """2D kinematic simulated quadruped satisfying RobotController.

    Tracks 2D pose (x, y, heading_deg), linear/angular velocities, gait
    posture, and obstacle collisions, while clamping speed commands against
    SafetyPolicy.config.max_velocity_mps and bridging cleanly with
    SimRobotAdapter.
    """

    def __init__(
        self,
        *,
        adapter: SimRobotAdapter | None = None,
        safety: SafetyPolicy | None = None,
        max_velocity_mps: float | None = None,
        max_angular_dps: float = 90.0,
        robot_radius: float = 0.25,
        default_step_dt: float = 0.1,
        auto_step: bool = True,
        initial_pose: RobotPose | None = None,
        obstacles: Sequence[Obstacle] = (),
    ) -> None:
        self._adapter = adapter
        self._safety = safety or SafetyPolicy(SafetyConfig())
        policy_max = self._safety.config.max_velocity_mps
        if max_velocity_mps is not None:
            self._max_velocity_mps = min(abs(max_velocity_mps), abs(policy_max))
        else:
            self._max_velocity_mps = abs(policy_max)
        self._max_angular_dps = abs(max_angular_dps)
        self._robot_radius = max(0.05, robot_radius)
        self._default_step_dt = max(0.01, default_step_dt)
        self._auto_step = auto_step

        if initial_pose is not None:
            self._pose = RobotPose(
                x=initial_pose.x,
                y=initial_pose.y,
                heading_deg=_normalize_heading(initial_pose.heading_deg),
            )
        elif adapter is not None:
            adapter_pose = adapter.get_state().pose
            self._pose = RobotPose(
                x=adapter_pose.x,
                y=adapter_pose.y,
                heading_deg=_normalize_heading(adapter_pose.heading_deg),
            )
        else:
            self._pose = RobotPose()

        self._obstacles: tuple[Obstacle, ...] = tuple(obstacles)
        self._linear_mps: float = 0.0
        self._angular_dps: float = 0.0
        self._gait_state: GaitState = GaitState.SITTING
        self._collision_detected: bool = False
        self._last_collision_label: str | None = None
        self._collision_count: int = 0
        self._emergency_stopped: bool = False
        self._active_emote: DogEmote | None = None
        self._emote_elapsed_s: float = 0.0
        self._emote_duration_s: float = 0.0
        self._emote_base_heading_deg: float = self._pose.heading_deg
        self._mood: CompanionMood = CompanionMood.CALM
        if self._adapter is not None:
            self._adapter.set_external_pose_control(True)
            self._adapter.sync_pose(self._pose)

    @property
    def max_velocity_mps(self) -> float:
        return self._max_velocity_mps

    @property
    def max_angular_dps(self) -> float:
        return self._max_angular_dps

    @property
    def robot_radius(self) -> float:
        return self._robot_radius

    @property
    def linear_velocity_mps(self) -> float:
        return self._linear_mps

    @property
    def angular_velocity_dps(self) -> float:
        return self._angular_dps

    @property
    def yaw_rad(self) -> float:
        return math.radians(self._pose.heading_deg)

    @property
    def gait_state(self) -> GaitState:
        return self._gait_state

    @property
    def collision_detected(self) -> bool:
        return self._collision_detected

    @property
    def last_collision_label(self) -> str | None:
        return self._last_collision_label

    @property
    def collision_count(self) -> int:
        return self._collision_count

    @property
    def emergency_stopped(self) -> bool:
        return self._emergency_stopped

    @property
    def adapter(self) -> SimRobotAdapter | None:
        return self._adapter

    @property
    def active_emote(self) -> DogEmote | None:
        return self._active_emote

    @property
    def mood(self) -> CompanionMood:
        return self._mood

    @property
    def emote_state(self) -> EmoteState:
        emote = self._active_emote
        if emote is None:
            return EmoteState(
                emote=None,
                mood=self._mood,
                progress=0.0,
                posture=self._gait_state.value,
            )
        dur = max(self._emote_duration_s, 1e-6)
        return EmoteState(
            emote=emote,
            mood=self._mood,
            progress=min(1.0, self._emote_elapsed_s / dur),
            posture=EMOTE_POSTURE_MAP[emote],
        )

    @property
    def obstacles(self) -> tuple[Obstacle, ...]:
        return self._obstacles

    def set_obstacles(self, obstacles: Sequence[Obstacle]) -> None:
        self._obstacles = tuple(obstacles)

    def set_pose(self, pose: RobotPose) -> None:
        self._pose = RobotPose(
            x=pose.x,
            y=pose.y,
            heading_deg=_normalize_heading(pose.heading_deg),
        )
        self._sync_adapter_pose()

    def _motion_blocked_by_safety(self) -> bool:
        if self._adapter is None:
            return False
        state = self._adapter.get_state()
        if state.manual_override or state.fault_state:
            return True
        if state.battery_percent < self._safety.config.minimum_battery_percent:
            return True
        return False

    def _sync_adapter_pose(self) -> None:
        if self._adapter is not None:
            self._adapter.sync_pose(self._pose)

    def _check_collision(
        self,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        obstacles: Sequence[Obstacle],
    ) -> Obstacle | None:
        if not obstacles:
            return None
        samples = 4
        for idx in range(1, samples + 1):
            t = idx / samples
            px = start_x + (end_x - start_x) * t
            py = start_y + (end_y - start_y) * t
            for obs in obstacles:
                min_dist = obs.radius + self._robot_radius
                if math.hypot(px - obs.x, py - obs.y) < min_dist:
                    return obs
        return None

    def move(self, linear_mps: float) -> None:
        if self._motion_blocked_by_safety():
            self.stop()
            return
        clamped = _clamp(float(linear_mps), self._max_velocity_mps)
        self._linear_mps = clamped
        self._emergency_stopped = False
        if abs(clamped) > 1e-6:
            self._gait_state = GaitState.MOVING
        elif self._gait_state != GaitState.SITTING:
            self._gait_state = GaitState.STANDING
        if self._auto_step:
            self._integrate_translation(self._default_step_dt, self._obstacles)

    def turn(self, angular_dps: float) -> None:
        if self._motion_blocked_by_safety():
            self.stop()
            return
        clamped = _clamp(float(angular_dps), self._max_angular_dps)
        self._angular_dps = clamped
        self._emergency_stopped = False
        if abs(clamped) > 1e-6:
            self._gait_state = GaitState.MOVING
        elif abs(self._linear_mps) <= 1e-6 and self._gait_state != GaitState.SITTING:
            self._gait_state = GaitState.STANDING
        if self._auto_step:
            self._integrate_rotation(self._default_step_dt)

    def apply_velocity(
        self,
        linear_mps: float,
        angular_dps: float,
        *,
        dt: float | None = None,
        obstacles: Sequence[Obstacle] | None = None,
    ) -> tuple[float, float]:
        """Clamp and apply linear + angular velocity over a single timestep dt."""
        if self._motion_blocked_by_safety():
            self.stop()
            return (0.0, 0.0)
        clamped_lin = _clamp(float(linear_mps), self._max_velocity_mps)
        clamped_ang = _clamp(float(angular_dps), self._max_angular_dps)
        self._linear_mps = clamped_lin
        self._angular_dps = clamped_ang
        self._emergency_stopped = False
        if abs(clamped_lin) > 1e-6 or abs(clamped_ang) > 1e-6:
            self._gait_state = GaitState.MOVING
        else:
            self._gait_state = GaitState.STANDING
        step_dt = self._default_step_dt if dt is None else max(0.0, float(dt))
        if step_dt > 0.0:
            self.step(step_dt, obstacles=obstacles)
        return (self._linear_mps, self._angular_dps)

    def _integrate_rotation(self, dt: float) -> None:
        if dt <= 0.0 or abs(self._angular_dps) <= 1e-9:
            return
        self._pose = RobotPose(
            x=self._pose.x,
            y=self._pose.y,
            heading_deg=_normalize_heading(self._pose.heading_deg + self._angular_dps * dt),
        )
        self._sync_adapter_pose()

    def _integrate_translation(self, dt: float, obstacles: Sequence[Obstacle]) -> None:
        if dt <= 0.0 or abs(self._linear_mps) <= 1e-9:
            self._collision_detected = False
            return
        rad = math.radians(self._pose.heading_deg)
        cand_x = self._pose.x + self._linear_mps * dt * math.cos(rad)
        cand_y = self._pose.y + self._linear_mps * dt * math.sin(rad)
        hit = self._check_collision(self._pose.x, self._pose.y, cand_x, cand_y, obstacles)
        if hit is not None:
            self._collision_detected = True
            self._last_collision_label = hit.label
            self._collision_count += 1
            self._linear_mps = 0.0
            self._gait_state = GaitState.STOPPED
            self._sync_adapter_pose()
            return
        self._collision_detected = False
        self._pose = RobotPose(x=cand_x, y=cand_y, heading_deg=self._pose.heading_deg)
        self._sync_adapter_pose()

    def step(
        self,
        dt: float | None = None,
        *,
        obstacles: Sequence[Obstacle] | None = None,
    ) -> RobotPose:
        """Advance simulated 2D kinematics by dt seconds."""
        if self._motion_blocked_by_safety():
            self.stop()
            return self.get_pose()
        step_dt = self._default_step_dt if dt is None else max(0.0, float(dt))
        active_obstacles = self._obstacles if obstacles is None else tuple(obstacles)
        self._integrate_rotation(step_dt)
        self._integrate_translation(step_dt, active_obstacles)
        return self.get_pose()

    def stop(self) -> None:
        self._linear_mps = 0.0
        self._angular_dps = 0.0
        self._gait_state = GaitState.STOPPED
        self.cancel_emote()
        self._sync_adapter_pose()

    def emergency_stop(self, *, notify_adapter: bool = True) -> CommandResult | None:
        """Immediately halt all motion and optionally forward emergency stop to the adapter."""
        self._linear_mps = 0.0
        self._angular_dps = 0.0
        self._gait_state = GaitState.STOPPED
        self._emergency_stopped = True
        self.cancel_emote()
        self._mood = CompanionMood.ALERT
        self._sync_adapter_pose()
        if notify_adapter and self._adapter is not None:
            return self._adapter.emergency_stop()
        return None

    def perform_emote(self, emote: DogEmote) -> CommandResult:
        """Execute a simulated dog emote after validating safety policy."""
        if self._adapter is not None:
            state = self._adapter.get_state()
            cmd_name = CommandName.SIT if emote == DogEmote.SIT else CommandName.STAND
            self._safety.validate(state, RobotCommand(cmd_name))
        if self._motion_blocked_by_safety():
            self.stop()
            state = (
                self._adapter.get_state()
                if self._adapter is not None
                else RobotState(mode=RobotMode.STOPPED, pose=self.get_pose())
            )
            return CommandResult(False, "Emote blocked by safety policy.", state)

        self._linear_mps = 0.0
        self._angular_dps = 0.0
        self._emergency_stopped = False
        self._active_emote = emote
        self._emote_elapsed_s = 0.0
        self._emote_duration_s = EMOTE_DURATION_SECONDS[emote]
        self._emote_base_heading_deg = self._pose.heading_deg
        self._mood = EMOTE_MOOD_MAP[emote]

        if emote in {DogEmote.SIT, DogEmote.LIE_DOWN, DogEmote.IDLE_REST}:
            self._gait_state = GaitState.SITTING
        else:
            self._gait_state = GaitState.STANDING

        self._sync_adapter_pose()
        if self._adapter is not None:
            self._adapter.set_emote(emote.value)
            result_state = self._adapter.get_state()
        else:
            mode = (
                RobotMode.SITTING
                if self._gait_state == GaitState.SITTING
                else RobotMode.STANDING
            )
            result_state = RobotState(
                mode=mode,
                pose=self.get_pose(),
                active_behavior=f"emote:{emote.value}",
            )
        return CommandResult(True, EMOTE_SPEECH_MAP[emote], result_state)

    def cancel_emote(self) -> None:
        """Cancel any active emote and restore base heading if mid-wiggle."""
        if self._active_emote in {DogEmote.HAPPY_WIGGLE, DogEmote.GREET}:
            self._pose = RobotPose(
                x=self._pose.x,
                y=self._pose.y,
                heading_deg=_normalize_heading(self._emote_base_heading_deg),
            )
            self._sync_adapter_pose()
        self._active_emote = None
        self._emote_elapsed_s = 0.0
        self._emote_duration_s = 0.0
        if self._adapter is not None:
            cur_behavior = self._adapter.get_state().active_behavior
            if cur_behavior and cur_behavior.startswith("emote:"):
                self._adapter.set_emote(None)

    def step_emote(self, dt: float) -> EmoteState:
        """Advance simulated emote animation (e.g., happy wiggle heading oscillation)."""
        if self._active_emote is None or dt <= 0.0:
            return self.emote_state
        if self._motion_blocked_by_safety():
            self.stop()
            return self.emote_state

        self._emote_elapsed_s += float(dt)
        emote = self._active_emote

        if emote in {DogEmote.HAPPY_WIGGLE, DogEmote.GREET}:
            amplitude_deg = 8.0 if emote == DogEmote.HAPPY_WIGGLE else 5.0
            offset = amplitude_deg * math.sin(self._emote_elapsed_s * 2.0 * math.pi * 2.0)
            self._pose = RobotPose(
                x=self._pose.x,
                y=self._pose.y,
                heading_deg=_normalize_heading(self._emote_base_heading_deg + offset),
            )
            self._sync_adapter_pose()

        # Finite-duration expressive tricks settle cleanly once finished; sustained postures stay active.
        if (
            emote in {DogEmote.SHAKE_PAW, DogEmote.PLAY_BOW, DogEmote.HAPPY_WIGGLE, DogEmote.GREET}
            and self._emote_elapsed_s >= self._emote_duration_s
        ):
            self.cancel_emote()

        return self.emote_state

    def stand(self) -> None:
        self._linear_mps = 0.0
        self._angular_dps = 0.0
        self._gait_state = GaitState.STANDING
        self._emergency_stopped = False
        self._sync_adapter_pose()

    def sit(self) -> None:
        self._linear_mps = 0.0
        self._angular_dps = 0.0
        self._gait_state = GaitState.SITTING
        self._emergency_stopped = False
        self._sync_adapter_pose()

    def get_pose(self) -> RobotPose:
        return RobotPose(
            x=self._pose.x,
            y=self._pose.y,
            heading_deg=self._pose.heading_deg,
        )
