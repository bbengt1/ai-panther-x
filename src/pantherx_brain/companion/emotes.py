from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from ..models import CommandResult


class DogEmote(StrEnum):
    """Expressive quadruped tricks and companion postures (Phase 6B)."""

    SIT = "sit"
    LIE_DOWN = "lie_down"
    SHAKE_PAW = "shake_paw"
    PLAY_BOW = "play_bow"
    HAPPY_WIGGLE = "happy_wiggle"
    LOOK_AT_PERSON = "look_at_person"
    GREET = "greet"
    IDLE_REST = "idle_rest"


class CompanionMood(StrEnum):
    """High-level companion mood surfaced on the visualizer HUD."""

    CALM = "calm"
    CURIOUS = "curious"
    HAPPY = "happy"
    ALERT = "alert"
    RESTING = "resting"


@dataclass(frozen=True, slots=True)
class EmoteState:
    """Snapshot of an active or completed simulated emote."""

    emote: DogEmote | None = None
    mood: CompanionMood = CompanionMood.CALM
    progress: float = 0.0
    posture: str = "sitting"


EMOTE_MOOD_MAP: dict[DogEmote, CompanionMood] = {
    DogEmote.SIT: CompanionMood.CALM,
    DogEmote.LIE_DOWN: CompanionMood.RESTING,
    DogEmote.SHAKE_PAW: CompanionMood.HAPPY,
    DogEmote.PLAY_BOW: CompanionMood.HAPPY,
    DogEmote.HAPPY_WIGGLE: CompanionMood.HAPPY,
    DogEmote.LOOK_AT_PERSON: CompanionMood.CURIOUS,
    DogEmote.GREET: CompanionMood.HAPPY,
    DogEmote.IDLE_REST: CompanionMood.RESTING,
}

EMOTE_POSTURE_MAP: dict[DogEmote, str] = {
    DogEmote.SIT: "sitting",
    DogEmote.LIE_DOWN: "lying_down",
    DogEmote.SHAKE_PAW: "paw_raised",
    DogEmote.PLAY_BOW: "play_bow",
    DogEmote.HAPPY_WIGGLE: "wiggling",
    DogEmote.LOOK_AT_PERSON: "looking",
    DogEmote.GREET: "greeting",
    DogEmote.IDLE_REST: "resting",
}

EMOTE_DURATION_SECONDS: dict[DogEmote, float] = {
    DogEmote.SIT: 0.5,
    DogEmote.LIE_DOWN: 0.8,
    DogEmote.SHAKE_PAW: 1.5,
    DogEmote.PLAY_BOW: 1.5,
    DogEmote.HAPPY_WIGGLE: 2.0,
    DogEmote.LOOK_AT_PERSON: 1.0,
    DogEmote.GREET: 2.0,
    DogEmote.IDLE_REST: 0.8,
}

EMOTE_SPEECH_MAP: dict[DogEmote, str] = {
    DogEmote.SIT: "Sitting.",
    DogEmote.LIE_DOWN: "Lying down.",
    DogEmote.SHAKE_PAW: "Nice to meet you! Offering a paw.",
    DogEmote.PLAY_BOW: "Play bow! Ready when you are.",
    DogEmote.HAPPY_WIGGLE: "Happy wiggle!",
    DogEmote.LOOK_AT_PERSON: "Looking your way.",
    DogEmote.GREET: "Hey there! Good to see you.",
    DogEmote.IDLE_REST: "Settling in to rest.",
}


@runtime_checkable
class EmoteController(Protocol):
    """Optional body-layer protocol for executing expressive quadruped emotes.

    Kept separate from RobotAdapter and RobotController so existing Phase 0-5
    implementations and tests remain unchanged.
    """

    def perform_emote(self, emote: DogEmote) -> CommandResult: ...

    def cancel_emote(self) -> None: ...
