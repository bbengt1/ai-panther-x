from __future__ import annotations

from pathlib import Path

from pantherx_brain.cli import build_brain
from pantherx_brain.models import RobotMode


def test_follow_me_command_updates_state_and_memory(tmp_path: Path) -> None:
    brain, _adapter = build_brain(database_path=tmp_path / "memory.db")

    response = brain.handle_utterance("Panther, follow me")

    assert response.ok is True
    assert response.state.mode == RobotMode.FOLLOWING
    assert "Following target" in response.spoken_response
    assert brain.recall_last_task() == "I was last following you."


def test_offline_mode_rejects_cloud_only_phrase(tmp_path: Path) -> None:
    brain, _adapter = build_brain(cloud_available=False, database_path=tmp_path / "memory.db")

    response = brain.handle_utterance("Panther, go to the kitchen waypoint")

    assert response.ok is False
    assert "MVP command set" in response.spoken_response


def test_low_battery_rejects_non_stop_commands(tmp_path: Path) -> None:
    brain, adapter = build_brain(database_path=tmp_path / "memory.db")
    adapter.set_battery_percent(10.0)

    response = brain.handle_utterance("Panther, follow me")

    assert response.ok is False
    assert "battery below minimum threshold" in response.spoken_response


def test_stop_allowed_when_battery_is_low(tmp_path: Path) -> None:
    brain, adapter = build_brain(database_path=tmp_path / "memory.db")
    adapter.set_battery_percent(10.0)

    response = brain.handle_utterance("Panther, stop")

    assert response.ok is True
    assert response.state.mode == RobotMode.STOPPED


def test_fault_blocks_motion_commands(tmp_path: Path) -> None:
    brain, adapter = build_brain(database_path=tmp_path / "memory.db")
    adapter.inject_fault("motor fault")

    response = brain.handle_utterance("Panther, stand")

    assert response.ok is False
    assert "robot faulted" in response.spoken_response


def test_recall_without_prior_task(tmp_path: Path) -> None:
    brain, _adapter = build_brain(database_path=tmp_path / "memory.db")

    response = brain.handle_utterance("Panther, what were you doing?")

    assert response.ok is True
    assert response.spoken_response == "I have not performed a task yet."
