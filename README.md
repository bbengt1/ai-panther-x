# Panther X Brain MVP

Simulation-first local AI brain for Brent Bengtson's Mirror Me Black Panther X quadruped robot (MacBook + Apple Studio Display PoC first, per [docs/POC_ARCHITECTURE.md](docs/POC_ARCHITECTURE.md)). This repository provides:

- A stable internal robot API (`RobotAdapter`, `RobotController`, `PerceptionProvider`, `SafetyPolicy`)
- A local voice loop (push-to-talk + wake word `Panther`, local STT/TTS, and an LLM-bypassing `EmergencySafetyFastPath`)
- Live object detection (`OpenCVCameraSource`, `YOLO11Detector`, `LiveScenePublisher`, `SceneStateStore`, optional on-demand VLM)
- A local LLM brain (`OllamaPlanner` / `MlxPlanner` with strict tool schemas and safe offline fallback)
- Simulated autonomous navigation (`SimulatedRobotController`, `LocalNavigator`) and a live 2D top-down visualizer (`/visualizer`)
- A lightweight SQLite `MemoryStore`
- A unified MacBook PoC runner (`pantherx-brain poc`) and a placeholder `PantherXAdapter` boundary for later hardware integration

## MacBook PoC Quick Start

One-command macOS setup via Homebrew (installs `python@3.12`, `portaudio`, `ffmpeg`, `ollama`, creates `.venv`, installs `.[voice,vision,llm]`, and pre-pulls `qwen2.5:3b` + `yolo11n.pt`):

```bash
./scripts/install_macos.sh
# Optional flags: --with-vlm (also pulls qwen2.5vl:3b), --skip-models, --dev, --dry-run
source .venv/bin/activate
```

Or install manually into your own Python 3.11+ environment (core package has zero required dependencies; add extras for live MacBook mic, camera, and local LLM):

```bash
python3 -m pip install -e ".[voice,vision,llm]"
```

Launch the unified MacBook PoC (voice + Studio Display camera + local LLM + simulated navigation + 2D visualizer):

```bash
pantherx-brain poc \
  --mode wake \
  --audio-device "Studio Display" \
  --camera-device "Studio Display" \
  --llm \
  --port 8765
```

Or try a zero-camera dry run with built-in simulated vision:

```bash
pantherx-brain poc --sim-vision --mode ptt --port 8765
```

Then open [http://127.0.0.1:8765/visualizer](http://127.0.0.1:8765/visualizer) and follow the full offline setup and demo script in [docs/OPERATOR_RUNBOOK.md](docs/OPERATOR_RUNBOOK.md).

## Text Demo & Standalone Dashboard

Install dev tools for running the test suite:

```bash
python3 -m pip install -e ".[dev]"
```

Run the typed simulation demo:

```bash
python3 -m pantherx_brain demo
```

Example commands in the demo:

- `Panther, stand`
- `Panther, what do you see?`
- `Panther, go to the person`
- `Panther, stop`
- `Panther, what were you doing?`
- `status`
- `fault on`
- `manual on`

Run the standalone dashboard (including `/visualizer`):

```bash
python3 -m pantherx_brain dashboard --port 8765
```

Then open [http://127.0.0.1:8765](http://127.0.0.1:8765).

Run tests:

```bash
python3 -m pytest
```

## Architecture

- `poc.py`: unified `PoCRuntime` wiring vision publisher, `BrainService`, background navigation tick, dashboard HTTP server, and `VoiceLoop`
- `brain.py` / `llm.py`: safety fast-path, local LLM tool calling, fallback planner, memory, and orchestration
- `vision/`: camera capture, YOLO11n detection, `LiveScenePublisher`, `SceneStateStore`, and optional on-demand VLM
- `navigation/`: `SimulatedRobotController`, `LocalNavigator` with reactive obstacle avoidance, and 2D `/visualizer`
- `voice/`: audio capture, local STT/TTS backends, wake-word gate, and `EmergencySafetyFastPath`
- `adapters/`: `SimRobotAdapter` (working simulation target) and `PantherXAdapter` (future hardware stub)

## Planning & Operator Docs

- [MacBook PoC Operator Runbook](docs/OPERATOR_RUNBOOK.md): offline model setup, Studio Display verification, launch commands, and live demo script.
- [Phase 6: Jarvis + Companion Dog plan](docs/PHASE6_JARVIS_COMPANION.md): "Jarvis with 4 legs" assistant tools, multi-turn memory, companion dog behaviors, proactive events, and safety invariants on top of the MacBook PoC.
- [MacBook proof-of-concept architecture and phased plan](docs/POC_ARCHITECTURE.md): local voice loop, object detection, small local brain, and simulated navigation on the MacBook, plus the upgrade path in [HARDWARE.md](HARDWARE.md).
