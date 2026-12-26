from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from ..models import CommandName, RobotCommand, RobotMode
from ..navigation.controller import RobotController, SimulatedRobotController
from ..navigation.navigator import LocalNavigator
from ..perception import Bearing, Detection, PerceptionProvider, Proximity
from ..safety import SafetyError, SafetyPolicy
from .emotes import CompanionMood, DogEmote, EmoteController


class CompanionMode(StrEnum):
    """Opt-in autonomous companion behavior modes (Phase 6B)."""

    OFF = "off"
    HANG_OUT = "hang_out"
    HEEL = "heel"
    CHILL = "chill"


@dataclass(frozen=True, slots=True)
class CompanionTickResult:
    """Outcome of a single CompanionBehavior.step() tick."""

    mode: CompanionMode
    mood: CompanionMood
    active_emote: DogEmote | None = None
    greeting_text: str | None = None
    action_taken: str | None = None


_BEARING_TURN_DPS: dict[Bearing, float] = {
    Bearing.LEFT: 35.0,
    Bearing.CENTER: 0.0,
    Bearing.RIGHT: -35.0,
}


class CompanionBehavior:
    """Opt-in autonomous companion loop ("4 legs" personality layer).

    Off by default (`CompanionMode.OFF`). In `hang_out`, greets newly arriving
    people (respecting `greeting_cooldown_s`), tracks the nearest person's
    bearing (`look_at_person`), and settles into `idle_rest` when nobody is
    around. In `heel`, follows a visible person at a safe standoff distance and
    halts immediately for any near obstacle. In `chill`, rests quietly and only
    responds when spoken to.

    Any emergency stop, fault, manual override, or explicit navigation command
    immediately exits or pauses companion mode.
    """

    def __init__(
        self,
        *,
        controller: RobotController,
        perception: PerceptionProvider,
        safety: SafetyPolicy,
        navigator: LocalNavigator | None = None,
        on_greeting: Callable[[str], None] | None = None,
        greeting_cooldown_s: float = 60.0,
        idle_rest_after_s: float = 20.0,
        heel_velocity_mps: float = 0.4,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._controller = controller
        self._perception = perception
        self._safety = safety
        self._navigator = navigator
        self._on_greeting = on_greeting
        self._greeting_cooldown_s = max(0.0, float(greeting_cooldown_s))
        self._idle_rest_after_s = max(0.0, float(idle_rest_after_s))
        self._heel_velocity_mps = max(0.05, float(heel_velocity_mps))
        self._clock = clock

        self._lock = threading.RLock()
        self._mode: CompanionMode = CompanionMode.OFF
        self._mood: CompanionMood = CompanionMood.CALM
        self._person_was_present: bool = False
        self._last_greeting_at: float | None = None
        self._last_person_seen_at: float | None = None
        self._last_greeting_text: str | None = None

    @property
    def mode(self) -> CompanionMode:
        with self._lock:
            return self._mode

    @property
    def mood(self) -> CompanionMood:
        with self._lock:
            return self._mood

    @property
    def last_greeting_text(self) -> str | None:
        with self._lock:
            return self._last_greeting_text

    @property
    def greeting_cooldown_s(self) -> float:
        return self._greeting_cooldown_s

    @property
    def has_greeting_callback(self) -> bool:
        with self._lock:
            return self._on_greeting is not None

    def set_greeting_callback(self, callback: Callable[[str], None] | None) -> None:
        with self._lock:
            self._on_greeting = callback

    def set_mode(self, mode: CompanionMode, *, requested_by: str = "operator") -> str:
        """Switch companion mode, enforcing SafetyPolicy before enabling motion."""
        with self._lock:
            if mode == CompanionMode.OFF:
                self._mode = CompanionMode.OFF
                self._mood = CompanionMood.CALM
                self._person_was_present = False
                self._cancel_controller_emote()
                return "Companion mode off."

            self._validate_safety_for_companion(requested_by=requested_by)

            now = self._clock()
            self._mode = mode
            self._person_was_present = False
            self._last_person_seen_at = now

            if mode == CompanionMode.CHILL:
                self._mood = CompanionMood.RESTING
                self._perform_controller_emote(DogEmote.IDLE_REST)
                return "Chill mode on. I will rest here until you need me."
            if mode == CompanionMode.HEEL:
                self._mood = CompanionMood.CURIOUS
                self._controller.stand()
                return "Heel mode on. I will stay close at a safe distance."
            # HANG_OUT
            self._mood = CompanionMood.CURIOUS
            self._controller.stand()
            return "Hang out mode on. I will keep an eye out and say hi."

    def pause_or_exit(self, reason: str = "preempted") -> None:
        """Exit companion mode cleanly when preempted by navigation, fault, or override."""
        del reason
        with self._lock:
            if self._mode == CompanionMode.OFF:
                return
            self._mode = CompanionMode.OFF
            self._mood = CompanionMood.CALM
            self._person_was_present = False
            self._cancel_controller_emote()

    def emergency_stop(self) -> None:
        """Immediately halt companion mode and cancel any active emote (fast-path safe)."""
        with self._lock:
            self._mode = CompanionMode.OFF
            self._mood = CompanionMood.ALERT
            self._person_was_present = False
            self._cancel_controller_emote()

    def step(self, dt: float = 0.1) -> CompanionTickResult:
        """Run one non-blocking tick of the companion behavior loop."""
        with self._lock:
            step_dt = max(0.01, float(dt))
            if isinstance(self._controller, SimulatedRobotController):
                self._controller.step_emote(step_dt)

            if self._mode == CompanionMode.OFF:
                return CompanionTickResult(
                    mode=self._mode,
                    mood=self._current_mood(),
                    active_emote=self._current_emote(),
                )

            if self._is_safety_interrupted():
                self._mode = CompanionMode.OFF
                self._mood = CompanionMood.ALERT
                self._person_was_present = False
                self._cancel_controller_emote()
                return CompanionTickResult(
                    mode=self._mode,
                    mood=self._mood,
                    active_emote=None,
                    action_taken="paused_for_safety",
                )

            if self._mode == CompanionMode.CHILL:
                self._mood = CompanionMood.RESTING
                return CompanionTickResult(
                    mode=self._mode,
                    mood=self._mood,
                    active_emote=self._current_emote(),
                    action_taken="resting",
                )

            scene = self._perception.latest_scene()
            person = self._nearest_person(scene.detections)
            now = self._clock()

            if self._mode == CompanionMode.HANG_OUT:
                return self._step_hang_out(person=person, now=now, dt=step_dt)

            return self._step_heel(person=person, detections=scene.detections, dt=step_dt)

    # -- internal helpers ------------------------------------------------------

    def _step_hang_out(
        self,
        *,
        person: Detection | None,
        now: float,
        dt: float,
    ) -> CompanionTickResult:
        if person is not None:
            newly_entered = not self._person_was_present
            self._person_was_present = True
            self._last_person_seen_at = now

            if newly_entered and self._can_greet(now):
                self._last_greeting_at = now
                self._mood = CompanionMood.HAPPY
                greeting = "Hey there! Good to see you."
                self._last_greeting_text = greeting
                self._perform_controller_emote(DogEmote.GREET)
                if self._on_greeting is not None:
                    self._on_greeting(greeting)
                return CompanionTickResult(
                    mode=self._mode,
                    mood=self._mood,
                    active_emote=DogEmote.GREET,
                    greeting_text=greeting,
                    action_taken="greet_person",
                )

            # Turn gently to look at the nearest person
            self._mood = CompanionMood.CURIOUS
            turn_dps = _BEARING_TURN_DPS[person.bearing]
            if turn_dps != 0.0:
                if isinstance(self._controller, SimulatedRobotController):
                    self._controller.apply_velocity(0.0, turn_dps, dt=dt)
                else:
                    self._controller.turn(turn_dps)
            if self._current_emote() not in {DogEmote.GREET, DogEmote.LOOK_AT_PERSON}:
                self._perform_controller_emote(DogEmote.LOOK_AT_PERSON)
            return CompanionTickResult(
                mode=self._mode,
                mood=self._mood,
                active_emote=self._current_emote(),
                action_taken="look_at_person",
            )

        # No person in view
        self._person_was_present = False
        if self._last_person_seen_at is None:
            self._last_person_seen_at = now

        if now - self._last_person_seen_at >= self._idle_rest_after_s:
            self._mood = CompanionMood.RESTING
            if self._current_emote() != DogEmote.IDLE_REST:
                self._perform_controller_emote(DogEmote.IDLE_REST)
            return CompanionTickResult(
                mode=self._mode,
                mood=self._mood,
                active_emote=self._current_emote(),
                action_taken="idle_rest",
            )

        self._mood = CompanionMood.CURIOUS
        return CompanionTickResult(
            mode=self._mode,
            mood=self._mood,
            active_emote=self._current_emote(),
            action_taken="idle_curious",
        )

    def _step_heel(
        self,
        *,
        person: Detection | None,
        detections: tuple[Detection, ...],
        dt: float,
    ) -> CompanionTickResult:
        # Stop immediately if any near-center obstacle (or person at standoff) is ahead
        for det in detections:
            if det.bearing == Bearing.CENTER and det.proximity == Proximity.NEAR:
                self._controller.stop()
                if det.label.lower() == "person":
                    self._mood = CompanionMood.HAPPY
                    return CompanionTickResult(
                        mode=self._mode,
                        mood=self._mood,
                        active_emote=self._current_emote(),
                        action_taken="heel_standoff",
                    )
                self._mood = CompanionMood.ALERT
                return CompanionTickResult(
                    mode=self._mode,
                    mood=self._mood,
                    active_emote=self._current_emote(),
                    action_taken=f"heel_blocked:{det.label}",
                )

        if person is None:
            self._mood = CompanionMood.CURIOUS
            self._controller.stop()
            return CompanionTickResult(
                mode=self._mode,
                mood=self._mood,
                active_emote=self._current_emote(),
                action_taken="heel_waiting",
            )

        self._mood = CompanionMood.HAPPY
        turn_dps = _BEARING_TURN_DPS[person.bearing]
        linear_mps = (
            min(self._heel_velocity_mps, self._safety.config.max_velocity_mps)
            if person.proximity in {Proximity.MEDIUM, Proximity.FAR}
            else 0.0
        )
        if isinstance(self._controller, SimulatedRobotController):
            self._controller.apply_velocity(linear_mps, turn_dps, dt=dt)
        else:
            if turn_dps != 0.0:
                self._controller.turn(turn_dps)
            if linear_mps > 0.0:
                self._controller.move(linear_mps)
        return CompanionTickResult(
            mode=self._mode,
            mood=self._mood,
            active_emote=self._current_emote(),
            action_taken="heel_follow",
        )

    def _can_greet(self, now: float) -> bool:
        if self._last_greeting_at is None:
            return True
        return (now - self._last_greeting_at) >= self._greeting_cooldown_s

    @staticmethod
    def _nearest_person(detections: tuple[Detection, ...]) -> Detection | None:
        rank = {Proximity.NEAR: 0, Proximity.MEDIUM: 1, Proximity.FAR: 2}
        people = [d for d in detections if d.label.lower() == "person"]
        if not people:
            return None
        people.sort(key=lambda d: (rank[d.proximity], -d.confidence))
        return people[0]

    def _validate_safety_for_companion(self, *, requested_by: str) -> None:
        if isinstance(self._controller, SimulatedRobotController) and self._controller.adapter is not None:
            state = self._controller.adapter.get_state()
            self._safety.validate(
                state,
                RobotCommand(CommandName.STAND, requested_by=requested_by),
            )

    def _is_safety_interrupted(self) -> bool:
        if isinstance(self._controller, SimulatedRobotController):
            if self._controller.emergency_stopped:
                return True
            if self._controller.adapter is not None:
                state = self._controller.adapter.get_state()
                if state.fault_state or state.manual_override or state.mode == RobotMode.STOPPED:
                    return True
                try:
                    self._safety.validate(state, RobotCommand(CommandName.STAND))
                except SafetyError:
                    return True
        return False

    def _perform_controller_emote(self, emote: DogEmote) -> None:
        if isinstance(self._controller, EmoteController):
            self._controller.perform_emote(emote)

    def _cancel_controller_emote(self) -> None:
        if isinstance(self._controller, EmoteController):
            self._controller.cancel_emote()

    def _current_emote(self) -> DogEmote | None:
        if isinstance(self._controller, SimulatedRobotController):
            return self._controller.active_emote
        return None

    def _current_mood(self) -> CompanionMood:
        if isinstance(self._controller, SimulatedRobotController) and self._controller.active_emote is not None:
            return self._controller.mood
        return self._mood
