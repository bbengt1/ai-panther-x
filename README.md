# Panther X Brain MVP

Simulation-first MVP scaffold for a Panther X robot "brain". This repository provides:

- A stable internal robot API
- A simulation adapter with safety gating
- A brain service for wake-word handling, intent parsing, planning, and memory
- A lightweight SQLite memory/event store
- A CLI demo loop and a minimal operator dashboard
- A placeholder Panther X adapter boundary for later hardware integration

## Quick Start

Create a virtual environment if desired, then install the package in editable mode:

```bash
python3 -m pip install -e .[dev]
```

Then run:

```bash
python3 -m pantherx_brain demo
```

Example commands in the demo:

- `Panther, stand`
- `Panther, follow me`
- `Panther, stop`
- `Panther, what were you doing?`
- `status`
- `fault on`
- `manual on`

Run the dashboard:

```bash
python3 -m pantherx_brain dashboard --port 8765
```

Then open [http://127.0.0.1:8765](http://127.0.0.1:8765).

Run tests:

```bash
python3 -m pytest
```

## Architecture

- `brain-service`: wake word detection, intent parsing, planning, memory, and orchestration
- `robot-runtime`: represented here as the shared robot API, safety policy, and command execution flow
- `sim-adapter`: working in-process simulation target
- `panther-x-adapter`: stub adapter that preserves the future hardware boundary

## Planning docs

- [MacBook proof-of-concept architecture and phased plan](docs/POC_ARCHITECTURE.md): local voice loop, object detection, small local brain, and simulated navigation on the MacBook, plus the upgrade path in [HARDWARE.md](HARDWARE.md).

## Notes

- The current MVP uses text input to simulate speech input.
- The cloud/local split is represented by a planner mode:
  - `cloud_available=True` enables richer phrase mapping
  - offline mode supports a fixed command set and recall
- This scaffold intentionally sits above locomotion and low-level controls.
