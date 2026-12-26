from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from ..config import SafetyConfig
from ..models import RobotPose
from ..perception import (
    Bearing,
    Detection,
    NullPerceptionProvider,
    Obstacle,
    PerceptionProvider,
    Proximity,
    SceneState,
    Target,
)
from ..safety import SafetyPolicy
from .controller import GaitState, RobotController, SimulatedRobotController

if TYPE_CHECKING:
    from .visualizer import VisualizerSnapshot


class NavigationStatus(StrEnum):
    IDLE = "idle"
    NAVIGATING = "navigating"
    PATROLLING = "patrolling"
    ARRIVED = "arrived"
    BLOCKED = "blocked"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class VelocityCommand:
    linear_mps: float = 0.0
    angular_dps: float = 0.0


@dataclass(frozen=True, slots=True)
class NavigationPlan:
    target_name: str
    waypoints: tuple[RobotPose, ...] = field(default_factory=tuple)


class Navigator(Protocol):
    def navigate_to(self, target_name: str) -> NavigationPlan: ...

    def stop(self) -> None: ...


DEFAULT_NAMED_WAYPOINTS: dict[str, RobotPose] = {
    "dock": RobotPose(x=0.0, y=0.0, heading_deg=0.0),
    "home": RobotPose(x=0.0, y=0.0, heading_deg=0.0),
    "kitchen": RobotPose(x=3.0, y=1.5, heading_deg=0.0),
    "living room": RobotPose(x=2.0, y=-1.5, heading_deg=0.0),
    "living_room": RobotPose(x=2.0, y=-1.5, heading_deg=0.0),
    "hallway": RobotPose(x=2.5, y=0.0, heading_deg=0.0),
    "waypoint": RobotPose(x=2.0, y=1.0, heading_deg=0.0),
}

DEFAULT_PATROL_WAYPOINTS: tuple[RobotPose, ...] = (
    RobotPose(x=2.0, y=0.0, heading_deg=0.0),
    RobotPose(x=2.0, y=2.0, heading_deg=90.0),
    RobotPose(x=0.0, y=2.0, heading_deg=180.0),
    RobotPose(x=0.0, y=0.0, heading_deg=270.0),
)

_BEARING_OFFSET_DEG: dict[Bearing, float] = {
    Bearing.LEFT: 30.0,
    Bearing.CENTER: 0.0,
    Bearing.RIGHT: -30.0,
}

_PROXIMITY_DISTANCE_M: dict[Proximity, float] = {
    Proximity.NEAR: 0.5,
    Proximity.MEDIUM: 1.8,
    Proximity.FAR: 3.2,
}


def _clamp(value: float, limit: float) -> float:
    bound = abs(limit)
    return max(-bound, min(bound, value))


def _angle_diff_deg(target_deg: float, current_deg: float) -> float:
    diff = (target_deg - current_deg + 180.0) % 360.0 - 180.0
    return diff


def _point_to_segment_distance(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def _find_blocking_obstacle(
    start: RobotPose,
    goal: RobotPose,
    obstacles: Sequence[Obstacle],
    clearance_m: float,
) -> Obstacle | None:
    closest: Obstacle | None = None
    closest_dist = float("inf")
    for obs in obstacles:
        dist_to_seg = _point_to_segment_distance(obs.x, obs.y, start.x, start.y, goal.x, goal.y)
        if dist_to_seg < obs.radius + clearance_m:
            dist_from_start = math.hypot(obs.x - start.x, obs.y - start.y)
            if dist_from_start < closest_dist:
                closest = obs
                closest_dist = dist_from_start
    return closest


def _point_clear_of_obstacles(
    x: float,
    y: float,
    obstacles: Sequence[Obstacle],
    clearance_m: float,
) -> bool:
    for obs in obstacles:
        if math.hypot(x - obs.x, y - obs.y) < obs.radius + clearance_m:
            return False
    return True


def _compute_detour_waypoint(
    start: RobotPose,
    goal: RobotPose,
    blocker: Obstacle,
    obstacles: Sequence[Obstacle],
    clearance_m: float,
) -> RobotPose | None:
    dx = goal.x - start.x
    dy = goal.y - start.y
    seg_len = math.hypot(dx, dy)
    if seg_len <= 1e-6:
        return None
    ux = dx / seg_len
    uy = dy / seg_len
    perp_candidates = ((-uy, ux), (uy, -ux))
    offset = blocker.radius + clearance_m + 0.25

    valid: list[tuple[float, RobotPose]] = []
    for px, py in perp_candidates:
        wx = blocker.x + px * offset
        wy = blocker.y + py * offset
        if _point_clear_of_obstacles(wx, wy, obstacles, clearance_m * 0.85):
            wp = RobotPose(x=wx, y=wy, heading_deg=goal.heading_deg)
            leg1_blocker = _find_blocking_obstacle(start, wp, obstacles, clearance_m * 0.7)
            leg2_blocker = _find_blocking_obstacle(wp, goal, obstacles, clearance_m * 0.7)
            if leg1_blocker is None and leg2_blocker is None:
                cost = math.hypot(wx - start.x, wy - start.y) + math.hypot(goal.x - wx, goal.y - wy)
                valid.append((cost, wp))
    if not valid:
        wide_offset = blocker.radius + clearance_m + 0.75
        for px, py in perp_candidates:
            wx = blocker.x + px * wide_offset
            wy = blocker.y + py * wide_offset
            if _point_clear_of_obstacles(wx, wy, obstacles, clearance_m * 0.85):
                wp = RobotPose(x=wx, y=wy, heading_deg=goal.heading_deg)
                cost = math.hypot(wx - start.x, wy - start.y) + math.hypot(goal.x - wx, goal.y - wy)
                valid.append((cost, wp))
    if not valid:
        return None
    valid.sort(key=lambda item: item[0])
    return valid[0][1]


class LocalNavigator:
    """Reactive 2D local navigator satisfying Navigator.

    Consumes SceneState from PerceptionProvider (detections, bearings,
    proximities, 2D obstacles, and targets), outputs NavigationPlan and
    safety-clamped VelocityCommand, and drives RobotController.
    """

    def __init__(
        self,
        controller: RobotController,
        perception: PerceptionProvider | None = None,
        safety: SafetyPolicy | None = None,
        *,
        named_waypoints: dict[str, RobotPose] | None = None,
        patrol_waypoints: Sequence[RobotPose] | None = None,
        arrival_tolerance_m: float = 0.25,
        obstacle_clearance_m: float = 0.45,
        cruise_velocity_mps: float = 0.6,
        max_angular_dps: float = 60.0,
        step_dt: float = 0.1,
    ) -> None:
        self.controller = controller
        self.perception: PerceptionProvider = perception or NullPerceptionProvider()
        self.safety = safety or SafetyPolicy(SafetyConfig())
        self._named_waypoints: dict[str, RobotPose] = (
            dict(DEFAULT_NAMED_WAYPOINTS) if named_waypoints is None else dict(named_waypoints)
        )
        self._patrol_waypoints: tuple[RobotPose, ...] = (
            tuple(DEFAULT_PATROL_WAYPOINTS) if patrol_waypoints is None else tuple(patrol_waypoints)
        )
        self.arrival_tolerance_m = max(0.05, arrival_tolerance_m)
        self.obstacle_clearance_m = max(0.15, obstacle_clearance_m)
        self.cruise_velocity_mps = min(abs(cruise_velocity_mps), self.max_velocity_mps)
        self.max_angular_dps = abs(max_angular_dps)
        self.step_dt = max(0.01, step_dt)

        self._status: NavigationStatus = NavigationStatus.IDLE
        self._active_target: str | None = None
        self._waypoints: list[RobotPose] = []
        self._current_plan: NavigationPlan | None = None
        self._last_velocity: VelocityCommand = VelocityCommand()
        self._last_action: str | None = None
        self._patrol_index: int = 0
        self._patrol_cycles_completed: int = 0
        self._replan_count: int = 0
        self._stopped_reason: str | None = None
        self._lock = threading.RLock()

    @property
    def max_velocity_mps(self) -> float:
        return abs(self.safety.config.max_velocity_mps)

    @property
    def status(self) -> NavigationStatus:
        return self._status

    @property
    def active_target(self) -> str | None:
        return self._active_target

    @property
    def current_plan(self) -> NavigationPlan | None:
        return self._current_plan

    @property
    def last_velocity(self) -> VelocityCommand:
        return self._last_velocity

    @property
    def last_action(self) -> str | None:
        return self._last_action

    @property
    def patrol_index(self) -> int:
        return self._patrol_index

    @property
    def patrol_cycles_completed(self) -> int:
        return self._patrol_cycles_completed

    @property
    def replan_count(self) -> int:
        return self._replan_count

    @property
    def stopped_reason(self) -> str | None:
        return self._stopped_reason

    def _match_detection(self, scene: SceneState, target_name: str) -> Detection | None:
        needle = target_name.strip().lower()
        if not needle:
            return None
        matches = [
            det
            for det in scene.detections
            if needle in det.label.lower() or det.label.lower() in needle
        ]
        if not matches:
            return None
        matches.sort(key=lambda det: det.confidence, reverse=True)
        return matches[0]

    def _resolve_target_pose(
        self,
        target_name: str,
        scene: SceneState,
        current_pose: RobotPose,
    ) -> tuple[RobotPose, Detection | None]:
        needle = target_name.strip().lower()
        for target in scene.targets:
            if needle == target.name.lower() or needle in target.name.lower():
                return RobotPose(x=target.x, y=target.y, heading_deg=current_pose.heading_deg), None

        det = self._match_detection(scene, target_name)
        if det is not None:
            bearing_deg = current_pose.heading_deg + _BEARING_OFFSET_DEG[det.bearing]
            distance_m = _PROXIMITY_DISTANCE_M[det.proximity]
            standoff_m = 0.5
            travel_m = max(0.0, distance_m - standoff_m)
            rad = math.radians(bearing_deg)
            goal = RobotPose(
                x=current_pose.x + travel_m * math.cos(rad),
                y=current_pose.y + travel_m * math.sin(rad),
                heading_deg=bearing_deg % 360.0,
            )
            return goal, det

        if needle in self._named_waypoints:
            wp = self._named_waypoints[needle]
            return RobotPose(x=wp.x, y=wp.y, heading_deg=wp.heading_deg), None

        return RobotPose(x=2.0, y=1.0, heading_deg=0.0), None

    def _has_near_blocking_detection(self, scene: SceneState, target_name: str | None) -> Detection | None:
        needle = (target_name or "").strip().lower()
        for det in scene.detections:
            if det.bearing == Bearing.CENTER and det.proximity == Proximity.NEAR:
                if needle and (needle in det.label.lower() or det.label.lower() in needle):
                    continue
                return det
        return None

    def _plan_route(
        self,
        start: RobotPose,
        goal: RobotPose,
        obstacles: Sequence[Obstacle],
    ) -> list[RobotPose] | None:
        if not _point_clear_of_obstacles(goal.x, goal.y, obstacles, self.obstacle_clearance_m * 0.5):
            return None
        blocker = _find_blocking_obstacle(start, goal, obstacles, self.obstacle_clearance_m)
        if blocker is None:
            return [goal]
        detour = _compute_detour_waypoint(start, goal, blocker, obstacles, self.obstacle_clearance_m)
        if detour is None:
            return None
        self._replan_count += 1
        return [detour, goal]

    def navigate_to(
        self,
        target_name: str,
        *,
        goal_pose: RobotPose | None = None,
        max_steps: int = 0,
    ) -> NavigationPlan:
        with self._lock:
            scene = self.perception.latest_scene()
            pose = self.controller.get_pose()
            self._stopped_reason = None
            self._last_action = f"navigate_to:{target_name}"

            matched_det: Detection | None = None
            if goal_pose is not None:
                goal = RobotPose(x=goal_pose.x, y=goal_pose.y, heading_deg=goal_pose.heading_deg)
            else:
                goal, matched_det = self._resolve_target_pose(target_name, scene, pose)

            if matched_det is not None and matched_det.proximity == Proximity.NEAR:
                self._waypoints = []
                self._active_target = target_name
                self._status = NavigationStatus.ARRIVED
                self._last_velocity = VelocityCommand()
                self.controller.stop()
                plan = NavigationPlan(target_name=target_name, waypoints=())
                self._current_plan = plan
                return plan

            self._active_target = target_name

            near_blocker = self._has_near_blocking_detection(scene, target_name)
            if near_blocker is not None:
                self._halt_blocked(f"near obstacle ahead: {near_blocker.label}")
                plan = NavigationPlan(target_name=target_name, waypoints=(goal,))
                self._current_plan = plan
                return plan

            route = self._plan_route(pose, goal, scene.obstacles)
            if route is None:
                self._halt_blocked(f"path to {target_name} blocked by obstacle")
                plan = NavigationPlan(target_name=target_name, waypoints=(goal,))
                self._current_plan = plan
                return plan

            self._waypoints = route
            self._active_target = target_name
            self._status = NavigationStatus.NAVIGATING
            plan = NavigationPlan(target_name=target_name, waypoints=tuple(route))
            self._current_plan = plan

            if max_steps > 0:
                self.run_to_completion(max_steps=max_steps)

            return plan

    def look_for(self, target_name: str, *, approach: bool = False) -> NavigationPlan:
        """Locate a target in SceneState and optionally approach it."""
        with self._lock:
            scene = self.perception.latest_scene()
            self._last_action = f"look_for:{target_name}"
            if approach:
                return self.navigate_to(target_name)

            det = self._match_detection(scene, target_name)
            if det is not None:
                self._active_target = target_name
                if det.proximity == Proximity.NEAR:
                    self._status = NavigationStatus.ARRIVED
                    self._last_velocity = VelocityCommand()
                    self.controller.stop()
                    plan = NavigationPlan(target_name=target_name, waypoints=())
                    self._current_plan = plan
                    return plan
                angular = _clamp(_BEARING_OFFSET_DEG[det.bearing], self.max_angular_dps)
                cmd = VelocityCommand(linear_mps=0.0, angular_dps=angular)
                self._apply_velocity(cmd, scene.obstacles, self.step_dt)
                pose = self.controller.get_pose()
                goal, _ = self._resolve_target_pose(target_name, scene, pose)
                plan = NavigationPlan(target_name=target_name, waypoints=(goal,))
                self._current_plan = plan
                return plan

            for target in scene.targets:
                if target_name.strip().lower() in target.name.lower():
                    self._active_target = target.name
                    plan = NavigationPlan(
                        target_name=target.name,
                        waypoints=(RobotPose(x=target.x, y=target.y),),
                    )
                    self._current_plan = plan
                    return plan

            plan = NavigationPlan(target_name=target_name, waypoints=())
            self._current_plan = plan
            return plan

    def start_patrol(
        self,
        waypoints: Sequence[RobotPose] | None = None,
        *,
        area: str | None = None,
    ) -> NavigationPlan:
        """Start a looping waypoint patrol with reactive obstacle avoidance."""
        with self._lock:
            if waypoints is not None:
                if not waypoints:
                    raise ValueError("patrol waypoints must not be empty")
                self._patrol_waypoints = tuple(waypoints)

            scene = self.perception.latest_scene()
            pose = self.controller.get_pose()
            self._patrol_index = 0
            self._patrol_cycles_completed = 0
            self._stopped_reason = None
            target_label = f"patrol:{area}" if area else "patrol"
            self._last_action = target_label
            self._active_target = target_label

            near_blocker = self._has_near_blocking_detection(scene, None)
            if near_blocker is not None:
                self._halt_blocked(f"near obstacle ahead: {near_blocker.label}")
                plan = NavigationPlan(
                    target_name=target_label,
                    waypoints=self._patrol_waypoints,
                )
                self._current_plan = plan
                return plan

            first_wp = self._patrol_waypoints[0]
            route = self._plan_route(pose, first_wp, scene.obstacles)
            if route is None:
                self._halt_blocked("patrol path blocked by obstacle")
                plan = NavigationPlan(
                    target_name=target_label,
                    waypoints=self._patrol_waypoints,
                )
                self._current_plan = plan
                return plan

            self._waypoints = route
            self._active_target = target_label
            self._status = NavigationStatus.PATROLLING
            plan = NavigationPlan(
                target_name=target_label,
                waypoints=tuple(route) + self._patrol_waypoints[1:],
            )
            self._current_plan = plan
            return plan

    def patrol(
        self,
        waypoints: Sequence[RobotPose] | None = None,
        *,
        area: str | None = None,
    ) -> NavigationPlan:
        """Alias for start_patrol."""
        return self.start_patrol(waypoints=waypoints, area=area)

    def _halt_blocked(self, reason: str) -> None:
        self._status = NavigationStatus.BLOCKED
        self._stopped_reason = reason
        self._waypoints = []
        self._last_velocity = VelocityCommand()
        self.controller.stop()

    def _apply_velocity(
        self,
        command: VelocityCommand,
        obstacles: Sequence[Obstacle],
        dt: float,
    ) -> VelocityCommand:
        clamped = VelocityCommand(
            linear_mps=_clamp(command.linear_mps, self.max_velocity_mps),
            angular_dps=_clamp(command.angular_dps, self.max_angular_dps),
        )
        if isinstance(self.controller, SimulatedRobotController):
            actual_lin, actual_ang = self.controller.apply_velocity(
                clamped.linear_mps,
                clamped.angular_dps,
                dt=dt,
                obstacles=obstacles,
            )
            applied = VelocityCommand(linear_mps=actual_lin, angular_dps=actual_ang)
        else:
            self.controller.turn(clamped.angular_dps)
            self.controller.move(clamped.linear_mps)
            applied = clamped
        self._last_velocity = applied
        return applied

    def step(self, dt: float | None = None) -> VelocityCommand:
        """Execute one closed-loop navigation and obstacle-avoidance control tick."""
        with self._lock:
            step_dt = self.step_dt if dt is None else max(0.01, float(dt))
            if self._status not in {NavigationStatus.NAVIGATING, NavigationStatus.PATROLLING}:
                self._last_velocity = VelocityCommand()
                return self._last_velocity

            scene = self.perception.latest_scene()
            pose = self.controller.get_pose()

            near_blocker = self._has_near_blocking_detection(scene, self._active_target)
            if near_blocker is not None:
                self._halt_blocked(f"near obstacle ahead: {near_blocker.label}")
                return VelocityCommand()

            if self._status == NavigationStatus.NAVIGATING and self._active_target:
                matched_det = self._match_detection(scene, self._active_target)
                if matched_det is not None and matched_det.proximity == Proximity.NEAR:
                    self._waypoints = []
                    self._status = NavigationStatus.ARRIVED
                    self._last_velocity = VelocityCommand()
                    self.controller.stop()
                    return VelocityCommand()

            while self._waypoints:
                next_wp = self._waypoints[0]
                if math.hypot(next_wp.x - pose.x, next_wp.y - pose.y) <= self.arrival_tolerance_m:
                    self._waypoints.pop(0)
                else:
                    break

            if not self._waypoints:
                if self._status == NavigationStatus.PATROLLING and self._patrol_waypoints:
                    self._patrol_index = (self._patrol_index + 1) % len(self._patrol_waypoints)
                    if self._patrol_index == 0:
                        self._patrol_cycles_completed += 1
                    next_patrol_wp = self._patrol_waypoints[self._patrol_index]
                    route = self._plan_route(pose, next_patrol_wp, scene.obstacles)
                    if route is None:
                        self._halt_blocked("patrol waypoint blocked by obstacle")
                        return VelocityCommand()
                    self._waypoints = route
                    self._current_plan = NavigationPlan(
                        target_name=self._active_target or "patrol",
                        waypoints=tuple(self._waypoints),
                    )
                else:
                    self._status = NavigationStatus.ARRIVED
                    self._last_velocity = VelocityCommand()
                    self.controller.stop()
                    return VelocityCommand()

            target_wp = self._waypoints[0]
            blocker = _find_blocking_obstacle(pose, target_wp, scene.obstacles, self.obstacle_clearance_m)
            if blocker is not None:
                detour = _compute_detour_waypoint(
                    pose,
                    target_wp,
                    blocker,
                    scene.obstacles,
                    self.obstacle_clearance_m,
                )
                if detour is None:
                    self._halt_blocked(f"blocked by obstacle: {blocker.label}")
                    return VelocityCommand()
                self._waypoints.insert(0, detour)
                self._replan_count += 1
                self._current_plan = NavigationPlan(
                    target_name=self._active_target or "target",
                    waypoints=tuple(self._waypoints),
                )
                target_wp = detour

            dx = target_wp.x - pose.x
            dy = target_wp.y - pose.y
            distance = math.hypot(dx, dy)
            desired_heading = math.degrees(math.atan2(dy, dx)) % 360.0
            heading_err = _angle_diff_deg(desired_heading, pose.heading_deg)

            angular_dps = _clamp(heading_err * 2.5, self.max_angular_dps)
            if abs(heading_err) > 40.0:
                linear_mps = 0.0
            else:
                alignment = max(0.2, math.cos(math.radians(heading_err)))
                approach_speed = min(self.cruise_velocity_mps, distance / max(step_dt, 0.35))
                linear_mps = _clamp(approach_speed * alignment, self.max_velocity_mps)

            cmd = VelocityCommand(linear_mps=linear_mps, angular_dps=angular_dps)
            applied = self._apply_velocity(cmd, scene.obstacles, step_dt)

            if isinstance(self.controller, SimulatedRobotController) and self.controller.collision_detected:
                self._halt_blocked(
                    f"collision with {self.controller.last_collision_label or 'obstacle'}"
                )
                return VelocityCommand()

            return applied

    def run_to_completion(
        self,
        *,
        max_steps: int = 250,
        dt: float | None = None,
    ) -> NavigationStatus:
        """Step the navigator until arrival, stop, block, or max_steps."""
        for _ in range(max_steps):
            if self._status not in {NavigationStatus.NAVIGATING, NavigationStatus.PATROLLING}:
                break
            self.step(dt=dt)
        return self._status

    def stop(self) -> None:
        with self._lock:
            self._status = NavigationStatus.STOPPED
            self._active_target = None
            self._waypoints = []
            self._current_plan = None
            self._last_velocity = VelocityCommand()
            self._last_action = "stop"
            self._stopped_reason = "stop requested"
            self.controller.stop()

    def emergency_stop(self, *, notify_adapter: bool = True) -> None:
        """Immediately halt navigation, clear active plan, and trigger controller e-stop."""
        with self._lock:
            self._status = NavigationStatus.STOPPED
            self._active_target = None
            self._waypoints = []
            self._current_plan = None
            self._last_velocity = VelocityCommand()
            self._last_action = "emergency_stop"
            self._stopped_reason = "emergency stop"
            if isinstance(self.controller, SimulatedRobotController):
                self.controller.emergency_stop(notify_adapter=notify_adapter)
            else:
                self.controller.stop()

    def snapshot(
        self,
        *,
        last_spoken: str | None = None,
        last_command: str | None = None,
        companion_mode: str = "off",
        companion_mood: str | None = None,
    ) -> VisualizerSnapshot:
        """Build a 2D VisualizerSnapshot reflecting current pose, scene, and plan."""
        with self._lock:
            from .visualizer import VisualizerSnapshot

            scene = self.perception.latest_scene()
            pose = self.controller.get_pose()
            gait = (
                self.controller.gait_state.value
                if isinstance(self.controller, SimulatedRobotController)
                else GaitState.STANDING.value
            )
            collision = (
                self.controller.collision_detected
                if isinstance(self.controller, SimulatedRobotController)
                else False
            )
            planned_path = tuple(self._waypoints)
            if not planned_path and self._current_plan is not None:
                planned_path = self._current_plan.waypoints
            obstacles, targets = self._project_scene_for_visualizer(pose, scene)
            active_emote = (
                self.controller.active_emote.value
                if isinstance(self.controller, SimulatedRobotController)
                and self.controller.active_emote is not None
                else None
            )
            resolved_mood = (
                companion_mood
                if companion_mood is not None
                else (
                    self.controller.mood.value
                    if isinstance(self.controller, SimulatedRobotController)
                    else "calm"
                )
            )
            return VisualizerSnapshot(
                pose=pose,
                obstacles=obstacles,
                targets=targets,
                planned_path=planned_path,
                velocity=self._last_velocity,
                detections=scene.detections,
                status=self._status.value,
                active_target=self._active_target,
                last_command=last_command or self._last_action,
                last_spoken=last_spoken,
                gait_state=gait,
                collision_detected=collision,
                active_emote=active_emote,
                companion_mode=companion_mode,
                companion_mood=resolved_mood,
            )

    def _project_scene_for_visualizer(
        self,
        pose: RobotPose,
        scene: SceneState,
    ) -> tuple[tuple[Obstacle, ...], tuple[Target, ...]]:
        """Project live camera detections onto 2D map coordinates when map obstacles/targets are empty."""
        obstacles = scene.obstacles
        targets = scene.targets
        if not scene.detections:
            return obstacles, targets

        needle = (self._active_target or "").strip().lower()
        is_patrol = needle.startswith("patrol")
        projected_obstacles: list[Obstacle] = []
        projected_targets: list[Target] = []

        for det in scene.detections:
            angle_deg = (pose.heading_deg + _BEARING_OFFSET_DEG[det.bearing]) % 360.0
            dist = _PROXIMITY_DISTANCE_M[det.proximity]
            ox = round(pose.x + dist * math.cos(math.radians(angle_deg)), 3)
            oy = round(pose.y + dist * math.sin(math.radians(angle_deg)), 3)
            is_target = (
                bool(needle)
                and not is_patrol
                and (needle in det.label.lower() or det.label.lower() in needle)
            )
            if is_target:
                projected_targets.append(Target(name=det.label, x=ox, y=oy))
            else:
                radius = 0.25 if det.proximity == Proximity.NEAR else 0.20
                projected_obstacles.append(Obstacle(label=det.label, x=ox, y=oy, radius=radius))

        if not obstacles and projected_obstacles:
            obstacles = tuple(projected_obstacles)
        if not targets and projected_targets:
            targets = tuple(projected_targets)
        return obstacles, targets
