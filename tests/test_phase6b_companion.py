from __future__ import annotations

import math
from pathlib import Path

import pytest

from pantherx_brain.adapters.panther_x_adapter import (
    EMOTE_SDK_ACTIONS,
    PantherXAdapter,
    PantherXHardwareNotConfiguredError,
    PantherXRobotController,
)
from pantherx_brain.adapters.sim_adapter import SimRobotAdapter
from pantherx_brain.brain import BrainService
from pantherx_brain.companion import (
    CompanionBehavior,
    CompanionMode,
    CompanionMood,
    DogEmote,
    EmoteController,
)
from pantherx_brain.config import BrainConfig, SafetyConfig
from pantherx_brain.memory import MemoryStore
from pantherx_brain.models import RobotPose
from pantherx_brain.navigation import (
    GaitState,
    LocalNavigator,
    SimulatedRobotController,
    render_visualizer_html,
    snapshot_to_dict,
)
from pantherx_brain.perception import (
    Bearing,
    BoundingBox,
    Detection,
    Proximity,
    SceneState,
)
from pantherx_brain.safety import SafetyPolicy
from pantherx_brain.vision import SceneStateStore


def _make_brain(tmp_path: Path) -> tuple[BrainService, SimRobotAdapter, SimulatedRobotController, SceneStateStore]:
    config = BrainConfig()
    adapter = SimRobotAdapter()
    safety = SafetyPolicy(config.safety)
    controller = SimulatedRobotController(adapter=adapter, safety=safety)
    scene_store = SceneStateStore()
    navigator = LocalNavigator(controller=controller, perception=scene_store, safety=safety)
    memory = MemoryStore(tmp_path / "memory.db")
    brain = BrainService(
        config=config,
        adapter=adapter,
        memory=memory,
        safety=safety,
        scene_store=scene_store,
        controller=controller,
        navigator=navigator,
    )
    return brain, adapter, controller, scene_store


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# -- Emotes on SimulatedRobotController & Visualizer --------------------------


@pytest.mark.parametrize("emote", list(DogEmote))
def test_all_dog_emotes_work_without_teleporting_pose(emote: DogEmote) -> None:
    adapter = SimRobotAdapter()
    controller = SimulatedRobotController(adapter=adapter, initial_pose=RobotPose(1.5, -0.5, 30.0))
    assert isinstance(controller, EmoteController)

    result = controller.perform_emote(emote)
    assert result.accepted is True
    assert result.message
    assert controller.active_emote == emote
    assert adapter.get_state().active_behavior == f"emote:{emote.value}"
    # Pose must not teleport when triggering an emote
    pose = adapter.get_state().pose
    assert pose.x == pytest.approx(1.5)
    assert pose.y == pytest.approx(-0.5)


def test_happy_wiggle_animates_heading_and_settles() -> None:
    adapter = SimRobotAdapter()
    controller = SimulatedRobotController(adapter=adapter, initial_pose=RobotPose(0.0, 0.0, 10.0))
    controller.perform_emote(DogEmote.HAPPY_WIGGLE)

    # Step 0.125s -> quarter cycle of 2Hz sine wave -> peak +8 deg offset
    controller.step_emote(0.125)
    assert controller.get_pose().heading_deg == pytest.approx(18.0, abs=0.5)
    assert controller.get_pose().x == pytest.approx(0.0)
    assert controller.get_pose().y == pytest.approx(0.0)

    # Advance past full duration -> settles back to base heading and clears active emote
    controller.step_emote(2.0)
    assert controller.active_emote is None
    assert controller.get_pose().heading_deg == pytest.approx(10.0, abs=0.1)


def test_visualizer_snapshot_and_html_include_emote_and_mood(tmp_path: Path) -> None:
    brain, _, controller, _ = _make_brain(tmp_path)
    resp = brain.handle_utterance("Panther, play bow")
    assert resp.ok is True
    assert controller.active_emote == DogEmote.PLAY_BOW

    snap = brain.visualizer_snapshot()
    assert snap.active_emote == "play_bow"
    assert snap.companion_mode == "off"
    assert snap.companion_mood == "happy"

    payload = snapshot_to_dict(snap)
    assert payload["active_emote"] == "play_bow"
    assert payload["companion_mode"] == "off"
    assert payload["companion_mood"] == "happy"

    html = render_visualizer_html()
    assert "mood-badge" in html
    assert "companion-mode-text" in html
    assert "emote-val" in html


# -- CompanionBehavior autonomous loop ----------------------------------------


def test_companion_mode_is_off_by_default(tmp_path: Path) -> None:
    brain, _, _, _ = _make_brain(tmp_path)
    assert brain.companion is not None
    assert brain.companion.mode == CompanionMode.OFF
    tick = brain.companion.step(dt=0.1)
    assert tick.mode == CompanionMode.OFF
    assert tick.action_taken is None


def test_hang_out_greets_on_person_entry_respects_cooldown_and_tracks_bearing() -> None:
    adapter = SimRobotAdapter()
    safety = SafetyPolicy(SafetyConfig())
    controller = SimulatedRobotController(adapter=adapter, safety=safety, initial_pose=RobotPose(0.0, 0.0, 0.0))
    scene_store = SceneStateStore()
    clock = _FakeClock(start=100.0)
    greetings: list[str] = []

    companion = CompanionBehavior(
        controller=controller,
        perception=scene_store,
        safety=safety,
        on_greeting=greetings.append,
        greeting_cooldown_s=60.0,
        idle_rest_after_s=15.0,
        clock=clock,
    )
    companion.set_mode(CompanionMode.HANG_OUT)

    # Person enters on the left -> greets once
    scene_store.update(
        SceneState(
            detections=(
                Detection(label="person", confidence=0.92, bbox=BoundingBox(0.1, 0.2, 0.3, 0.6), bearing=Bearing.LEFT, proximity=Proximity.MEDIUM),
            )
        )
    )
    tick1 = companion.step(dt=0.2)
    assert tick1.action_taken == "greet_person"
    assert tick1.greeting_text is not None
    assert len(greetings) == 1
    assert tick1.mood == CompanionMood.HAPPY

    # Next tick with person still present -> tracks bearing (turns left / +heading), no repeat greeting
    heading_before = controller.get_pose().heading_deg
    tick2 = companion.step(dt=0.2)
    assert tick2.action_taken == "look_at_person"
    assert tick2.greeting_text is None
    assert len(greetings) == 1
    assert controller.get_pose().heading_deg > heading_before

    # Person leaves and returns within cooldown -> does NOT re-greet
    scene_store.update(SceneState(detections=()))
    companion.step(dt=0.2)
    clock.advance(10.0)
    scene_store.update(
        SceneState(
            detections=(
                Detection(label="person", confidence=0.90, bbox=BoundingBox(0.3, 0.2, 0.6, 0.7), bearing=Bearing.CENTER, proximity=Proximity.MEDIUM),
            )
        )
    )
    tick3 = companion.step(dt=0.2)
    assert tick3.greeting_text is None
    assert len(greetings) == 1

    # Person leaves for longer than idle_rest_after_s -> enters IDLE_REST
    scene_store.update(SceneState(detections=()))
    companion.step(dt=0.2)
    clock.advance(20.0)
    tick4 = companion.step(dt=0.2)
    assert tick4.action_taken == "idle_rest"
    assert tick4.mood == CompanionMood.RESTING
    assert controller.active_emote == DogEmote.IDLE_REST

    # After cooldown expires and person returns -> greets again
    clock.advance(65.0)
    scene_store.update(
        SceneState(
            detections=(
                Detection(label="person", confidence=0.95, bbox=BoundingBox(0.3, 0.2, 0.7, 0.8), bearing=Bearing.CENTER, proximity=Proximity.MEDIUM),
            )
        )
    )
    tick5 = companion.step(dt=0.2)
    assert tick5.action_taken == "greet_person"
    assert len(greetings) == 2


def test_heel_follows_person_and_stops_for_near_obstacle_or_standoff() -> None:
    adapter = SimRobotAdapter()
    safety = SafetyPolicy(SafetyConfig())
    controller = SimulatedRobotController(adapter=adapter, safety=safety, initial_pose=RobotPose(0.0, 0.0, 0.0))
    scene_store = SceneStateStore()
    companion = CompanionBehavior(
        controller=controller,
        perception=scene_store,
        safety=safety,
    )
    companion.set_mode(CompanionMode.HEEL)

    # Person at MEDIUM distance ahead -> advances cautiously
    scene_store.update(
        SceneState(
            detections=(
                Detection(label="person", confidence=0.90, bbox=BoundingBox(0.3, 0.2, 0.6, 0.7), bearing=Bearing.CENTER, proximity=Proximity.MEDIUM),
            )
        )
    )
    tick_follow = companion.step(dt=0.5)
    assert tick_follow.action_taken == "heel_follow"
    assert controller.get_pose().x > 0.0
    assert math.isfinite(controller.get_pose().x)

    # Near obstacle ahead -> halts immediately
    x_before = controller.get_pose().x
    scene_store.update(
        SceneState(
            detections=(
                Detection(label="chair", confidence=0.88, bbox=BoundingBox(0.3, 0.3, 0.7, 0.9), bearing=Bearing.CENTER, proximity=Proximity.NEAR),
                Detection(label="person", confidence=0.90, bbox=BoundingBox(0.3, 0.2, 0.6, 0.7), bearing=Bearing.CENTER, proximity=Proximity.FAR),
            )
        )
    )
    tick_blocked = companion.step(dt=0.5)
    assert tick_blocked.action_taken == "heel_blocked:chair"
    assert tick_blocked.mood == CompanionMood.ALERT
    assert controller.get_pose().x == pytest.approx(x_before)
    assert controller.gait_state == GaitState.STOPPED

    # Person at NEAR standoff -> halts politely without colliding
    scene_store.update(
        SceneState(
            detections=(
                Detection(label="person", confidence=0.95, bbox=BoundingBox(0.3, 0.2, 0.7, 0.8), bearing=Bearing.CENTER, proximity=Proximity.NEAR),
            )
        )
    )
    tick_standoff = companion.step(dt=0.5)
    assert tick_standoff.action_taken == "heel_standoff"
    assert controller.get_pose().x == pytest.approx(x_before)


def test_chill_mode_rests_without_moving() -> None:
    adapter = SimRobotAdapter()
    safety = SafetyPolicy(SafetyConfig())
    controller = SimulatedRobotController(adapter=adapter, safety=safety, initial_pose=RobotPose(1.0, 2.0, 0.0))
    scene_store = SceneStateStore()
    companion = CompanionBehavior(controller=controller, perception=scene_store, safety=safety)

    reply = companion.set_mode(CompanionMode.CHILL)
    assert "chill" in reply.lower()
    assert controller.active_emote == DogEmote.IDLE_REST

    scene_store.update(
        SceneState(
            detections=(
                Detection(label="person", confidence=0.95, bbox=BoundingBox(0.3, 0.2, 0.7, 0.8), bearing=Bearing.LEFT, proximity=Proximity.FAR),
            )
        )
    )
    tick = companion.step(dt=0.5)
    assert tick.mode == CompanionMode.CHILL
    assert tick.mood == CompanionMood.RESTING
    assert controller.get_pose().x == pytest.approx(1.0)
    assert controller.get_pose().y == pytest.approx(2.0)


# -- Safety preemption & BrainService spoken triggers -------------------------


def test_stop_fast_path_cancels_emote_and_exits_companion_mode(tmp_path: Path) -> None:
    brain, _, controller, _ = _make_brain(tmp_path)
    assert brain.companion is not None

    resp_mode = brain.handle_utterance("Panther, hang out")
    assert resp_mode.ok is True
    assert brain.companion.mode == CompanionMode.HANG_OUT

    resp_emote = brain.handle_utterance("Panther, wiggle")
    assert resp_emote.ok is True
    assert controller.active_emote == DogEmote.HAPPY_WIGGLE

    # Fast-path emergency stop must immediately cancel emote and exit companion mode
    resp_stop = brain.handle_utterance("Panther, stop!")
    assert resp_stop.ok is True
    assert "stop" in resp_stop.spoken_response.lower()
    assert brain.companion.mode == CompanionMode.OFF
    assert controller.active_emote is None


def test_navigation_command_exits_companion_mode(tmp_path: Path) -> None:
    brain, _, _, _ = _make_brain(tmp_path)
    assert brain.companion is not None

    brain.handle_utterance("Panther, hang out")
    assert brain.companion.mode == CompanionMode.HANG_OUT

    resp = brain.handle_utterance("Panther, patrol")
    assert resp.ok is True
    assert brain.companion.mode == CompanionMode.OFF


def test_safety_policy_rejects_emotes_and_companion_when_faulted_or_override(tmp_path: Path) -> None:
    brain, adapter, _, _ = _make_brain(tmp_path)
    assert brain.companion is not None

    adapter.inject_fault("motor_overtemp")
    resp_emote = brain.handle_utterance("Panther, shake paw")
    assert resp_emote.ok is False
    assert "rejected" in resp_emote.spoken_response.lower()

    resp_mode = brain.handle_utterance("Panther, hang out")
    assert resp_mode.ok is False
    assert brain.companion.mode == CompanionMode.OFF

    # Clear fault, enable companion, then trigger manual override -> pauses on next tick
    adapter.inject_fault(None)
    brain.handle_utterance("Panther, hang out")
    assert brain.companion.mode == CompanionMode.HANG_OUT
    adapter.set_manual_override(True)
    tick = brain.companion.step(dt=0.1)
    assert tick.mode == CompanionMode.OFF
    assert tick.action_taken == "paused_for_safety"


def test_spoken_sit_preserves_existing_command_and_tricks_work(tmp_path: Path) -> None:
    brain, _, controller, _ = _make_brain(tmp_path)

    resp_sit = brain.handle_utterance("Panther, sit")
    assert resp_sit.ok is True
    assert "sitting" in resp_sit.spoken_response.lower()

    for phrase, expected in [
        ("Panther, lie down", DogEmote.LIE_DOWN),
        ("Panther, shake", DogEmote.SHAKE_PAW),
        ("Panther, bow", DogEmote.PLAY_BOW),
        ("Panther, wiggle", DogEmote.HAPPY_WIGGLE),
    ]:
        resp = brain.handle_utterance(phrase)
        assert resp.ok is True
        assert controller.active_emote == expected


# -- PantherXAdapter Stage 2 fail-closed emote hooks --------------------------


def test_panther_x_adapter_emote_hooks_fail_closed() -> None:
    adapter = PantherXAdapter()
    controller = PantherXRobotController(adapter=adapter)
    assert isinstance(adapter, EmoteController)
    assert isinstance(controller, EmoteController)

    # Every DogEmote has a planned Stage 2 SDK action mapping
    assert set(EMOTE_SDK_ACTIONS.keys()) == set(DogEmote)

    for emote in DogEmote:
        with pytest.raises(PantherXHardwareNotConfiguredError):
            adapter.perform_emote(emote)
        with pytest.raises(PantherXHardwareNotConfiguredError):
            controller.perform_emote(emote)

    with pytest.raises(PantherXHardwareNotConfiguredError):
        adapter.cancel_emote()
    with pytest.raises(PantherXHardwareNotConfiguredError):
        controller.cancel_emote()

    # Emergency stop remains non-raising
    stop_res = controller.emergency_stop()
    assert stop_res.accepted is False


# -- Phase 6B + 6C proactive greeting integration -----------------------------


def test_hang_out_greeting_enqueues_proactive_event_with_cooldown_and_stop_preemption(
    tmp_path: Path,
) -> None:
    brain, _, _, scene_store = _make_brain(tmp_path)
    assert brain.companion is not None

    resp = brain.handle_utterance("Panther, hang out")
    assert resp.ok is True
    assert brain.companion.mode == CompanionMode.HANG_OUT

    # Person enters view -> companion greeting lands on brain.proactive_queue
    scene_store.update(
        SceneState(
            detections=(
                Detection(
                    label="person",
                    confidence=0.94,
                    bbox=BoundingBox(0.3, 0.2, 0.7, 0.8),
                    bearing=Bearing.CENTER,
                    proximity=Proximity.MEDIUM,
                ),
            )
        )
    )
    tick = brain.companion.step(dt=0.2)
    assert tick.action_taken == "greet_person"
    assert tick.greeting_text is not None

    events = brain.poll_proactive_events()
    assert len(events) == 1
    assert events[0].kind == "greeting"
    assert events[0].source == "companion"
    assert events[0].text == tick.greeting_text

    # Person leaves and re-enters immediately -> cooldown prevents duplicate proactive greeting
    scene_store.update(SceneState(detections=()))
    brain.companion.step(dt=0.2)
    scene_store.update(
        SceneState(
            detections=(
                Detection(
                    label="person",
                    confidence=0.94,
                    bbox=BoundingBox(0.3, 0.2, 0.7, 0.8),
                    bearing=Bearing.CENTER,
                    proximity=Proximity.MEDIUM,
                ),
            )
        )
    )
    brain.companion.step(dt=0.2)
    assert brain.poll_proactive_events() == []


def test_stop_preempts_queued_companion_greeting(tmp_path: Path) -> None:
    brain, _, _, scene_store = _make_brain(tmp_path)
    assert brain.companion is not None

    brain.handle_utterance("Panther, hang out")
    scene_store.update(
        SceneState(
            detections=(
                Detection(
                    label="person",
                    confidence=0.92,
                    bbox=BoundingBox(0.3, 0.2, 0.7, 0.8),
                    bearing=Bearing.CENTER,
                    proximity=Proximity.MEDIUM,
                ),
            )
        )
    )
    brain.companion.step(dt=0.2)
    assert brain.proactive_queue.pending_count == 1

    # Emergency stop clears the queued greeting, suppresses proactive speech, and exits hang_out
    stop_resp = brain.handle_utterance("Panther, stop!")
    assert stop_resp.ok is True
    assert brain.companion.mode == CompanionMode.OFF
    assert brain.proactive_queue.suppressed is True
    assert brain.proactive_queue.pending_count == 0
    assert brain.poll_proactive_events() == []
