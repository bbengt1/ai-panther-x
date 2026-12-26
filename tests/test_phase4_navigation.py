from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from pantherx_brain.adapters.sim_adapter import SimRobotAdapter
from pantherx_brain.brain import BrainService
from pantherx_brain.cli import build_brain
from pantherx_brain.config import BrainConfig, SafetyConfig
from pantherx_brain.dashboard import make_handler
from pantherx_brain.memory import MemoryStore
from pantherx_brain.models import RobotMode, RobotPose
from pantherx_brain.navigation import (
    GaitState,
    LocalNavigator,
    NavigationStatus,
    SimulatedRobotController,
    VelocityCommand,
    VisualizerSnapshot,
    render_visualizer_html,
    snapshot_to_dict,
)
from pantherx_brain.perception import (
    Bearing,
    BoundingBox,
    Detection,
    Obstacle,
    Proximity,
    SceneState,
    Target,
)
from pantherx_brain.safety import SafetyPolicy
from pantherx_brain.vision.scene import SceneStateStore

# ---------------------------------------------------------------------------
# 1. SimulatedRobotController tests
# ---------------------------------------------------------------------------


def test_simulated_controller_kinematics_and_posture_transitions() -> None:
    adapter = SimRobotAdapter()
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=1.0))
    ctrl = SimulatedRobotController(
        adapter=adapter,
        safety=safety,
        default_step_dt=0.5,
        auto_step=True,
    )

    assert ctrl.gait_state == GaitState.SITTING
    assert ctrl.get_pose() == RobotPose(0.0, 0.0, 0.0)

    ctrl.stand()
    assert ctrl.gait_state == GaitState.STANDING

    # Move forward along +X (heading = 0 deg) for dt=0.5s at 0.8 m/s -> x = 0.4
    ctrl.move(0.8)
    pose = ctrl.get_pose()
    assert ctrl.gait_state == GaitState.MOVING
    assert pose.x == pytest.approx(0.4, abs=1e-6)
    assert pose.y == pytest.approx(0.0, abs=1e-6)
    assert adapter.get_state().pose.x == pytest.approx(0.4, abs=1e-6)

    # Turn 90 deg/s for 0.5s -> heading = 45 deg
    ctrl.turn(90.0)
    assert ctrl.get_pose().heading_deg == pytest.approx(45.0, abs=1e-6)
    assert ctrl.yaw_rad == pytest.approx(math.radians(45.0), abs=1e-6)

    ctrl.sit()
    assert ctrl.gait_state == GaitState.SITTING
    assert ctrl.linear_velocity_mps == 0.0
    assert ctrl.angular_velocity_dps == 0.0


def test_simulated_controller_clamps_velocity_to_safety_policy() -> None:
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=0.75))
    ctrl = SimulatedRobotController(safety=safety, max_angular_dps=45.0, auto_step=False)

    ctrl.move(5.0)
    assert ctrl.linear_velocity_mps == pytest.approx(0.75)

    ctrl.move(-3.0)
    assert ctrl.linear_velocity_mps == pytest.approx(-0.75)

    ctrl.turn(200.0)
    assert ctrl.angular_velocity_dps == pytest.approx(45.0)

    lin, ang = ctrl.apply_velocity(2.5, -180.0, dt=0.2)
    assert abs(lin) <= 0.75
    assert abs(ang) <= 45.0


def test_simulated_controller_obstacle_collision_blocks_penetration() -> None:
    obstacle = Obstacle(x=0.8, y=0.0, radius=0.3, label="chair")
    ctrl = SimulatedRobotController(
        robot_radius=0.25,
        default_step_dt=0.5,
        auto_step=True,
        obstacles=(obstacle,),
    )

    # Candidate position at x=0.5 would be 0.3m from chair (< 0.3 + 0.25 = 0.55m)
    ctrl.move(1.0)
    assert ctrl.collision_detected is True
    assert ctrl.last_collision_label == "chair"
    assert ctrl.collision_count == 1
    assert ctrl.linear_velocity_mps == 0.0
    assert ctrl.gait_state == GaitState.STOPPED
    assert ctrl.get_pose().x == pytest.approx(0.0)


def test_simulated_controller_emergency_stop_and_safety_blocks() -> None:
    adapter = SimRobotAdapter()
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=1.0, minimum_battery_percent=15.0))
    ctrl = SimulatedRobotController(adapter=adapter, safety=safety, auto_step=False)

    ctrl.move(0.6)
    ctrl.turn(20.0)
    res = ctrl.emergency_stop()
    assert res is not None and res.accepted is True
    assert ctrl.emergency_stopped is True
    assert ctrl.linear_velocity_mps == 0.0
    assert ctrl.angular_velocity_dps == 0.0
    assert ctrl.gait_state == GaitState.STOPPED
    assert adapter.get_state().mode == RobotMode.STOPPED

    # Fault blocks motion
    adapter.inject_fault("leg_overtemp")
    ctrl.move(0.5)
    assert ctrl.linear_velocity_mps == 0.0
    adapter.inject_fault(None)

    # Low battery blocks motion
    adapter.set_battery_percent(10.0)
    ctrl.move(0.5)
    assert ctrl.linear_velocity_mps == 0.0


# ---------------------------------------------------------------------------
# 2. LocalNavigator tests
# ---------------------------------------------------------------------------


def test_navigator_reaches_target_and_respects_max_velocity() -> None:
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=0.8))
    ctrl = SimulatedRobotController(safety=safety, auto_step=False)
    scene_store = SceneStateStore()
    scene_store.update(
        SceneState(targets=(Target(name="kitchen", x=2.5, y=1.5),))
    )
    nav = LocalNavigator(controller=ctrl, perception=scene_store, safety=safety, cruise_velocity_mps=1.2)

    plan = nav.navigate_to("kitchen")
    assert plan.target_name == "kitchen"
    assert len(plan.waypoints) >= 1
    assert nav.status == NavigationStatus.NAVIGATING

    max_seen_speed = 0.0
    for _ in range(200):
        cmd = nav.step(dt=0.1)
        max_seen_speed = max(max_seen_speed, abs(cmd.linear_mps))
        if nav.status == NavigationStatus.ARRIVED:
            break

    assert nav.status == NavigationStatus.ARRIVED
    assert max_seen_speed <= 0.8 + 1e-9
    final_pose = ctrl.get_pose()
    assert math.hypot(final_pose.x - 2.5, final_pose.y - 1.5) <= nav.arrival_tolerance_m
    assert nav.last_velocity == VelocityCommand(0.0, 0.0)


def test_navigator_avoids_obstacle_on_path_without_collision() -> None:
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=1.0))
    obstacle = Obstacle(x=1.5, y=0.0, radius=0.35, label="coffee_table")
    ctrl = SimulatedRobotController(safety=safety, auto_step=False, obstacles=(obstacle,))
    scene_store = SceneStateStore()
    scene_store.update(
        SceneState(
            obstacles=(obstacle,),
            targets=(Target(name="couch", x=3.0, y=0.0),),
        )
    )
    nav = LocalNavigator(controller=ctrl, perception=scene_store, safety=safety)

    plan = nav.navigate_to("couch")
    # Should have inserted a detour waypoint around the coffee table
    assert len(plan.waypoints) >= 2
    assert nav.replan_count >= 1

    status = nav.run_to_completion(max_steps=250, dt=0.1)
    assert status == NavigationStatus.ARRIVED
    assert ctrl.collision_count == 0
    final_pose = ctrl.get_pose()
    assert math.hypot(final_pose.x - 3.0, final_pose.y - 0.0) <= nav.arrival_tolerance_m


def test_navigator_approaches_detected_target_and_stops_at_near_proximity() -> None:
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=1.0))
    ctrl = SimulatedRobotController(safety=safety, auto_step=False)
    scene_store = SceneStateStore()
    bbox = BoundingBox(0.4, 0.3, 0.6, 0.7)

    # Start with target detected at MEDIUM proximity to the LEFT
    scene_store.update(
        SceneState(
            detections=(
                Detection(
                    label="person",
                    confidence=0.91,
                    bbox=bbox,
                    bearing=Bearing.LEFT,
                    proximity=Proximity.MEDIUM,
                ),
            )
        )
    )
    nav = LocalNavigator(controller=ctrl, perception=scene_store, safety=safety)

    look_plan = nav.look_for("person", approach=True)
    assert look_plan.target_name == "person"
    assert nav.status == NavigationStatus.NAVIGATING

    # Take a few steps toward the person
    for _ in range(5):
        nav.step(dt=0.1)
    assert ctrl.get_pose().heading_deg > 0.0

    # Target is now at NEAR proximity -> navigator stops cleanly at safe distance
    scene_store.update(
        SceneState(
            detections=(
                Detection(
                    label="person",
                    confidence=0.95,
                    bbox=bbox,
                    bearing=Bearing.CENTER,
                    proximity=Proximity.NEAR,
                ),
            )
        )
    )
    cmd = nav.step(dt=0.1)
    assert nav.status == NavigationStatus.ARRIVED
    assert cmd == VelocityCommand(0.0, 0.0)


def test_navigator_halts_immediately_on_near_blocking_obstacle() -> None:
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=1.0))
    ctrl = SimulatedRobotController(safety=safety, auto_step=False)
    scene_store = SceneStateStore()
    scene_store.update(SceneState(targets=(Target(name="hallway", x=3.0, y=0.0),)))
    nav = LocalNavigator(controller=ctrl, perception=scene_store, safety=safety)

    nav.navigate_to("hallway")
    nav.step(dt=0.1)
    assert nav.status == NavigationStatus.NAVIGATING

    # Sudden NEAR non-target obstacle directly in CENTER of view
    scene_store.update(
        SceneState(
            detections=(
                Detection(
                    label="chair",
                    confidence=0.88,
                    bbox=BoundingBox(0.35, 0.2, 0.65, 0.9),
                    bearing=Bearing.CENTER,
                    proximity=Proximity.NEAR,
                ),
            ),
            targets=(Target(name="hallway", x=3.0, y=0.0),),
        )
    )
    cmd = nav.step(dt=0.1)
    assert nav.status == NavigationStatus.BLOCKED
    assert cmd == VelocityCommand(0.0, 0.0)
    assert ctrl.linear_velocity_mps == 0.0
    assert nav.stopped_reason is not None and "chair" in nav.stopped_reason


def test_navigator_patrol_loops_and_avoids_obstacles() -> None:
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=1.0))
    obstacle = Obstacle(x=0.9, y=0.0, radius=0.25, label="box")
    ctrl = SimulatedRobotController(safety=safety, auto_step=False, obstacles=(obstacle,))
    scene_store = SceneStateStore()
    scene_store.update(SceneState(obstacles=(obstacle,)))

    waypoints = (
        RobotPose(x=1.8, y=0.0),
        RobotPose(x=1.8, y=1.2),
        RobotPose(x=0.0, y=1.2),
    )
    nav = LocalNavigator(controller=ctrl, perception=scene_store, safety=safety)
    plan = nav.start_patrol(waypoints=waypoints, area="studio")
    assert plan.target_name == "patrol:studio"
    assert nav.status == NavigationStatus.PATROLLING

    for _ in range(300):
        nav.step(dt=0.1)
        if nav.patrol_cycles_completed >= 1:
            break

    assert nav.patrol_cycles_completed >= 1
    assert ctrl.collision_count == 0
    assert nav.replan_count >= 1


def test_navigator_emergency_stop_clears_plan_and_halts_controller() -> None:
    adapter = SimRobotAdapter()
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=1.0))
    ctrl = SimulatedRobotController(adapter=adapter, safety=safety, auto_step=False)
    nav = LocalNavigator(controller=ctrl, safety=safety)

    nav.navigate_to("kitchen")
    nav.step(dt=0.1)
    assert nav.status == NavigationStatus.NAVIGATING

    nav.emergency_stop()
    assert nav.status == NavigationStatus.STOPPED
    assert nav.active_target is None
    assert nav.current_plan is None
    assert nav.last_velocity == VelocityCommand(0.0, 0.0)
    assert ctrl.linear_velocity_mps == 0.0
    assert ctrl.angular_velocity_dps == 0.0
    assert adapter.get_state().mode == RobotMode.STOPPED


# ---------------------------------------------------------------------------
# 3. BrainService + Fast-Path + VisualizerSnapshot integration tests
# ---------------------------------------------------------------------------


def test_brain_service_wires_navigation_and_fast_path_stop(tmp_path: Path) -> None:
    scene_store = SceneStateStore()
    scene_store.update(
        SceneState(
            obstacles=(Obstacle(x=1.2, y=0.5, radius=0.3, label="stool"),),
            targets=(Target(name="kitchen", x=3.0, y=1.5),),
        )
    )
    brain, _adapter = build_brain(database_path=tmp_path / "brain.db", scene_store=scene_store)

    nav_resp = brain.handle_utterance("Panther, go to the kitchen waypoint")
    assert nav_resp.ok is True
    assert nav_resp.state.mode == RobotMode.NAVIGATING

    snap = brain.visualizer_snapshot()
    assert isinstance(snap, VisualizerSnapshot)
    assert snap.status == NavigationStatus.NAVIGATING.value
    assert snap.active_target == "kitchen"
    assert len(snap.planned_path) >= 1
    assert len(snap.obstacles) == 1
    assert len(snap.targets) == 1

    # Emergency stop fast-path immediately halts both adapter and navigator
    stop_resp = brain.handle_utterance("Panther, freeze!")
    assert stop_resp.ok is True
    assert stop_resp.state.mode == RobotMode.STOPPED

    stopped_snap = brain.visualizer_snapshot()
    assert stopped_snap.status == NavigationStatus.STOPPED.value
    assert stopped_snap.active_target is None
    assert stopped_snap.planned_path == ()
    assert stopped_snap.velocity == VelocityCommand(0.0, 0.0)


def test_brain_service_visualizer_snapshot_works_without_navigator(tmp_path: Path) -> None:
    cfg = BrainConfig(database_path=tmp_path / "bare.db")
    adapter = SimRobotAdapter()
    memory = MemoryStore(cfg.database_path)
    brain = BrainService(config=cfg, adapter=adapter, memory=memory)

    snap = brain.visualizer_snapshot()
    assert snap.pose == RobotPose(0.0, 0.0, 0.0)
    assert snap.status == RobotMode.SITTING.value


# ---------------------------------------------------------------------------
# 4. Dashboard & 2D Top-Down Visualizer HTTP integration tests
# ---------------------------------------------------------------------------


def test_dashboard_visualizer_routes_and_json_contract(tmp_path: Path) -> None:
    scene_store = SceneStateStore()
    scene_store.update(
        SceneState(
            detections=(
                Detection(
                    label="dog",
                    confidence=0.87,
                    bbox=BoundingBox(0.2, 0.4, 0.4, 0.8),
                    bearing=Bearing.LEFT,
                    proximity=Proximity.MEDIUM,
                ),
            ),
            obstacles=(Obstacle(x=1.5, y=0.2, radius=0.3, label="table"),),
            targets=(Target(name="kitchen", x=3.0, y=1.5),),
        )
    )
    brain, _adapter = build_brain(database_path=tmp_path / "dash.db", scene_store=scene_store)
    brain.handle_utterance("Panther, go to the kitchen waypoint")

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(brain))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"

        # Index page links to /visualizer
        with urllib.request.urlopen(f"{base_url}/") as resp:
            assert resp.status == 200
            index_html = resp.read().decode("utf-8")
            assert 'href="/visualizer"' in index_html
            assert "Pose" in index_html

        # /visualizer serves self-contained HTML5 Canvas with zero external CDN deps
        with urllib.request.urlopen(f"{base_url}/visualizer") as resp:
            assert resp.status == 200
            viz_html = resp.read().decode("utf-8")
            assert "<canvas" in viz_html
            assert "/api/visualizer" in viz_html
            assert "https://" not in viz_html
            assert "http://" not in viz_html

        # /api/visualizer returns structured VisualizerSnapshot JSON
        with urllib.request.urlopen(f"{base_url}/api/visualizer") as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["status"] == "navigating"
            assert payload["active_target"] == "kitchen"
            assert "x" in payload["pose"] and "heading_deg" in payload["pose"]
            assert "linear_mps" in payload["velocity"] and "angular_dps" in payload["velocity"]
            assert len(payload["obstacles"]) == 1
            assert payload["obstacles"][0]["label"] == "table"
            assert len(payload["targets"]) == 1
            assert payload["targets"][0]["name"] == "kitchen"
            assert len(payload["planned_path"]) >= 1
            assert len(payload["detections"]) == 1
            assert payload["detections"][0]["label"] == "dog"

        # /api/state includes pose
        with urllib.request.urlopen(f"{base_url}/api/state") as resp:
            assert resp.status == 200
            state_payload = json.loads(resp.read().decode("utf-8"))
            assert "pose" in state_payload["state"]

        # Unknown path returns 404
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base_url}/does-not-exist")
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_snapshot_serialization_and_html_helper() -> None:
    snap = VisualizerSnapshot(
        pose=RobotPose(1.25, -0.5, 90.0),
        velocity=VelocityCommand(0.4, -15.0),
        status="navigating",
        active_target="dock",
        last_command="go_to_waypoint",
        last_spoken="Navigating to dock.",
    )
    data = snapshot_to_dict(snap)
    assert data["pose"] == {"x": 1.25, "y": -0.5, "heading_deg": 90.0}
    assert data["velocity"] == {"linear_mps": 0.4, "angular_dps": -15.0}
    assert data["active_target"] == "dock"
    assert "<canvas" in render_visualizer_html()


def test_patrol_does_not_teleport_pose_when_controller_attached_and_stop_freezes_in_place(
    tmp_path: Path,
) -> None:
    """With SimulatedRobotController attached, patrol starts from current pose and stop freezes in place."""
    adapter = SimRobotAdapter()
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=1.0))
    ctrl = SimulatedRobotController(adapter=adapter, safety=safety, auto_step=False)
    scene_store = SceneStateStore()
    nav = LocalNavigator(controller=ctrl, perception=scene_store, safety=safety)
    memory = MemoryStore(tmp_path / "memory.db")
    brain = BrainService(
        config=BrainConfig(cloud_available=True),
        adapter=adapter,
        memory=memory,
        safety=safety,
        scene_store=scene_store,
        controller=ctrl,
        navigator=nav,
    )

    stand_resp = brain.handle_utterance("Panther, stand up.")
    assert stand_resp.ok
    assert stand_resp.state.pose == RobotPose(0.0, 0.0, 0.0)

    patrol_resp = brain.handle_utterance("Panther Patrol")
    assert patrol_resp.ok
    # Must NOT teleport to legacy SimRobotAdapter (1.0, 1.0)
    assert patrol_resp.state.pose == RobotPose(0.0, 0.0, 0.0)
    assert adapter.get_state().pose == RobotPose(0.0, 0.0, 0.0)

    # Advance continuous patrol motion via navigator ticks
    for _ in range(10):
        nav.step(dt=0.1)
    moved_pose = ctrl.get_pose()
    assert moved_pose.x > 0.2
    assert adapter.get_state().pose.x == pytest.approx(moved_pose.x, abs=1e-6)

    # Emergency stop must freeze in place rather than resetting pose to (0, 0)
    stop_resp = brain.handle_utterance("Panther stop patrol.")
    assert stop_resp.ok
    assert stop_resp.state.pose.x == pytest.approx(moved_pose.x, abs=1e-6)
    assert stop_resp.state.pose.y == pytest.approx(moved_pose.y, abs=1e-6)
    assert adapter.get_state().pose.x == pytest.approx(moved_pose.x, abs=1e-6)
    assert brain.visualizer_snapshot().pose.x == pytest.approx(moved_pose.x, abs=1e-6)


def test_navigate_to_and_return_home_preserve_continuous_pose_with_controller(
    tmp_path: Path,
) -> None:
    """navigate_to and return_home must not teleport SimRobotAdapter when a controller owns pose."""
    adapter = SimRobotAdapter()
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=1.0))
    ctrl = SimulatedRobotController(
        adapter=adapter,
        safety=safety,
        auto_step=False,
        initial_pose=RobotPose(0.75, 0.25, 0.0),
    )
    scene_store = SceneStateStore()
    nav = LocalNavigator(controller=ctrl, perception=scene_store, safety=safety)
    memory = MemoryStore(tmp_path / "memory.db")
    brain = BrainService(
        config=BrainConfig(cloud_available=True),
        adapter=adapter,
        memory=memory,
        safety=safety,
        scene_store=scene_store,
        controller=ctrl,
        navigator=nav,
    )

    go_resp = brain.handle_utterance("Panther, go to kitchen")
    assert go_resp.ok
    assert go_resp.state.pose.x == pytest.approx(0.75, abs=1e-6)
    assert go_resp.state.pose.y == pytest.approx(0.25, abs=1e-6)

    home_resp = brain.handle_utterance("Panther, return home")
    assert home_resp.ok
    assert home_resp.state.pose.x == pytest.approx(0.75, abs=1e-6)
    assert home_resp.state.pose.y == pytest.approx(0.25, abs=1e-6)


def test_bare_sim_adapter_keeps_legacy_discrete_pose_without_controller() -> None:
    """Without an attached RobotController, SimRobotAdapter keeps its legacy discrete pose jumps."""
    from pantherx_brain.models import CommandName, RobotCommand

    adapter = SimRobotAdapter()
    res = adapter.execute(RobotCommand(CommandName.PATROL))
    assert res.state.pose == RobotPose(1.0, 1.0, 180.0)
    res_home = adapter.execute(RobotCommand(CommandName.RETURN_HOME))
    assert res_home.state.pose == RobotPose(0.0, 0.0, 0.0)


def test_visualizer_projects_live_detections_and_preserves_patrol_target_when_blocked() -> None:
    """When patrol is blocked by a live camera detection, /visualizer still shows target, path, and red obstacles."""
    adapter = SimRobotAdapter()
    safety = SafetyPolicy(SafetyConfig(max_velocity_mps=1.0))
    ctrl = SimulatedRobotController(adapter=adapter, safety=safety, auto_step=False)
    scene_store = SceneStateStore()
    scene_store.update(
        SceneState(
            detections=(
                Detection(
                    label="person",
                    confidence=0.93,
                    bbox=BoundingBox(0.25, 0.1, 0.75, 0.9),
                    bearing=Bearing.CENTER,
                    proximity=Proximity.NEAR,
                ),
                Detection(
                    label="book",
                    confidence=0.50,
                    bbox=BoundingBox(0.75, 0.5, 0.85, 0.65),
                    bearing=Bearing.RIGHT,
                    proximity=Proximity.FAR,
                ),
            )
        )
    )
    nav = LocalNavigator(controller=ctrl, perception=scene_store, safety=safety)

    nav.start_patrol()
    assert nav.status == NavigationStatus.BLOCKED

    snap = nav.snapshot()
    assert snap.status == "blocked"
    assert snap.active_target == "patrol"
    assert len(snap.planned_path) == 4
    obstacle_labels = {obs.label for obs in snap.obstacles}
    assert obstacle_labels == {"person", "book"}
    person_obs = next(obs for obs in snap.obstacles if obs.label == "person")
    assert person_obs.x == pytest.approx(0.5, abs=1e-3)
    assert person_obs.y == pytest.approx(0.0, abs=1e-3)

    # When targeting a detected object, it projects as a Target (green) while blockers stay Obstacles (red).
    nav.navigate_to("book")
    nav_snap = nav.snapshot()
    assert nav_snap.status == "blocked"
    assert nav_snap.active_target == "book"
    assert len(nav_snap.planned_path) == 1
    assert [t.name for t in nav_snap.targets] == ["book"]
    assert [o.label for o in nav_snap.obstacles] == ["person"]
