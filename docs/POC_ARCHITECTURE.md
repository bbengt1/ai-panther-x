# MacBook proof-of-concept architecture and phased plan

Written December 25, 2026. This is a plan, not an implementation. Nothing described here has been built or purchased yet, and the later hardware in [HARDWARE.md](../HARDWARE.md) is still unpurchased.

## Goal and PoC scope

Prove out the complete local AI brain on Brent's MacBook, using the Apple Studio Display camera and microphone, before connecting real robot hardware.

The proof of concept should:

- Hear a spoken command (local speech-to-text) and answer out loud (local text-to-speech).
- Detect objects from the Studio Display camera and keep a live, structured view of the scene.
- Decide what to do with a small local language model that calls a fixed set of tools.
- Navigate on its own in simulation, behind the same robot boundary the Black Panther X will use later.
- Run locally and offline by default. No cloud model is required for the PoC loop.

Out of scope for the PoC:

- Driving the real Black Panther X.
- Buying or mounting the depth camera or the Jetson Orin Nano Super.
- Low-level locomotion. This repo already sits above locomotion and low-level controls, and the PoC keeps that boundary.

The existing scaffold is the starting point, not a rewrite:

| Existing piece | Role in the PoC |
| --- | --- |
| `BrainService` | Orchestration. Gains a local-model planner and a safety fast-path in front of it. |
| `RobotAdapter` | Stable robot boundary (`get_state`, `heartbeat`, `emergency_stop`, `execute`). |
| `SimRobotAdapter` | In-process simulation target. Grows into the mock robot used by navigation. |
| `PantherXAdapter` | Placeholder for the later hardware adapter. Stays a stub until the robot is in hand. |
| `SafetyPolicy` | Manual override, faults, low battery, and heartbeat timeout. Still gates every motion command. |
| `MemoryStore` | SQLite memory and event log. Keeps short conversation and task state. |
| CLI demo and dashboard | Text demo stays useful. The dashboard grows a 2D top-down view. |

The current MVP uses typed text to stand in for speech, and `cloud_available` only switches richer phrase mapping. The PoC replaces typed input with the local voice loop and replaces phrase mapping with a local model. The offline command set remains the fallback when the local model is unavailable.

## System architecture

```mermaid
flowchart LR
  subgraph inputs [MacBook inputs]
    Mic[Studio Display microphone]
    Cam[Studio Display camera]
  end

  subgraph voice [Voice loop]
    Capture[Wake word or push-to-talk]
    STT[Local STT<br/>mlx-whisper or whisper.cpp]
    FastPath[Safety fast-path<br/>stop / freeze / halt]
    TTS[Local TTS<br/>Kokoro or Piper<br/>macOS say to start]
  end

  subgraph vision [Vision]
    Det[YOLO11n on CoreML / MPS]
    Scene[Live scene state]
    VLM[Optional local VLM<br/>Qwen2.5-VL on demand]
  end

  subgraph brain [Local brain]
    LLM[3B-7B local model<br/>Qwen2.5 or Llama 3.2]
    Tools[Tools<br/>speak, look_for, navigate_to,<br/>patrol, stop, describe_scene]
    Safety[SafetyPolicy]
    Memory[SQLite memory]
  end

  subgraph embodiment [Embodiment boundary]
    Adapter[RobotAdapter]
    Controller[RobotController]
    Perception[PerceptionProvider]
    Mock[Mock robot + 2D visualizer]
    BPX[Panther X adapter<br/>later, over Wi-Fi]
  end

  Mic --> Capture --> STT
  STT --> FastPath
  STT --> LLM
  FastPath -->|halt immediately| Adapter
  Cam --> Det --> Scene --> LLM
  Scene --> Perception
  Cam -.->|on demand| VLM -.-> LLM
  LLM --> Tools
  Tools --> Safety --> Adapter
  Memory --- LLM
  Adapter --> Controller
  Controller --> Mock
  Controller -.-> BPX
  Tools -->|spoken reply| TTS
  FastPath -->|spoken confirmation| TTS
```

Solid arrows are the PoC path. Dashed arrows are on-demand or later hardware.

### Voice loop (local STT + TTS)

1. **Capture.** The Studio Display microphone feeds a short audio window. Start with push-to-talk so the first loop is reliable, then add a wake word. The existing robot name is `Panther`, so the spoken wake phrase stays `Panther` unless Brent picks another.
2. **Speech to text.** Transcribe locally on Apple Silicon with `mlx-whisper`, or `whisper.cpp` if a lighter runtime is preferable. The transcript is the same string `BrainService.handle_utterance` already accepts, so the text demo and the voice loop share one entry point.
3. **Safety fast-path.** If the transcript contains `stop`, `freeze`, or `halt`, issue the stop immediately through `RobotAdapter.emergency_stop` (or the existing stop command) and speak a short confirmation. Do not wait for the language model. This path still works when the model is slow, busy, or down. `SafetyPolicy` already allows stop when the battery is low; the fast-path keeps that behavior.
4. **Text to speech.** Speak the brain's reply locally. Use macOS `say` on day one because it needs no extra model. Move to `Kokoro` or `Piper` once the loop works, for a more natural local voice.
5. **Feedback.** Every accepted or rejected command gets a spoken reply, including safety rejections that the scaffold already phrases as `Command rejected: ...`.

### Vision and object detection

1. Read the Studio Display camera as a live stream.
2. Run a lightweight local detector, `YOLO11n`, on CoreML or MPS, at a steady frame rate.
3. Publish a structured live scene state. Each detection carries:
   - class label
   - confidence
   - bounding box
   - rough bearing: left, center, or right
   - rough proximity, estimated from bounding-box size until a depth camera exists
4. Keep the latest scene state in memory so the brain can answer from it without running the detector again.
5. Optionally, when asked an open-ended question such as "what do you see?", run a local vision-language model (`Qwen2.5-VL` via Ollama or MLX) on the current frame. This is on demand only, so it does not sit in the continuous detection loop.

Proximity from box size is a PoC estimate, not a measured distance. Real obstacle distance waits for the depth camera in [HARDWARE.md](../HARDWARE.md).

### Small local AI brain

- A fast 3B-7B local model, `Qwen2.5` or `Llama 3.2`, served by Ollama or MLX.
- Structured tool calls only. The model does not emit free-form motor commands.

| Tool | What it does |
| --- | --- |
| `speak` | Say a reply through the local TTS path. Maps to the existing `speak` command. |
| `look_for` | Search the live scene state for a named object and report bearing and rough proximity. |
| `navigate_to` | Ask the navigation layer to go to a detected object or a named target in the simulated world. |
| `patrol` | Start the existing patrol behavior in simulation. |
| `stop` | Halt motion. Also reachable from the safety fast-path without the model. |
| `describe_scene` | Summarize the live scene state, or the on-demand VLM description when that was requested. |

- Keep short conversation and task state in the existing SQLite `MemoryStore`, including the last task used by "what were you doing?".
- If the model returns an unknown tool, a bad argument, or no tool, fall back to the current fixed command set and say so.
- Every tool that moves the robot still passes through `SafetyPolicy` before `RobotAdapter.execute`.

Latency targets for the PoC, to measure rather than assume:

- Safety fast-path stop: well under a second after the stop word is recognized, and never blocked on the language model.
- Short spoken command to spoken reply: a few seconds on the MacBook.
- Detector: a steady live rate, targeted around 10 frames per second or better on Apple Silicon.
- On-demand VLM: allowed to be slower, because it is not in the control loop.

### Autonomous navigation (hardware-abstracted)

Put navigation behind two interfaces so the brain does not depend on the MacBook mock or on the real robot.

`RobotAdapter` stays the brain-facing command boundary that already exists. `RobotController` is the lower-level motion interface the navigation layer uses:

```python
class RobotController(Protocol):
    def move(self, linear_mps: float) -> None: ...
    def turn(self, angular_dps: float) -> None: ...
    def stop(self) -> None: ...
    def stand(self) -> None: ...
    def sit(self) -> None: ...
    def get_pose(self) -> RobotPose: ...
```

`PerceptionProvider` supplies the scene the navigator plans against:

```python
class PerceptionProvider(Protocol):
    def latest_scene(self) -> SceneState: ...
```

For the MacBook PoC:

- Back `RobotController` with a mock robot that integrates `move` and `turn` into `RobotPose` (`x`, `y`, `heading_deg`), which the scaffold already defines.
- Back `PerceptionProvider` with the live Studio Display detections when a real object is the target, and with simulated obstacles and targets in the 2D world when exercising autonomous navigation.
- Show a simple 2D top-down visualizer, extending the existing local dashboard, with robot pose, detected obstacles and targets, the planned path, and the velocity commands being issued.
- Clamp commanded speed to `SafetyConfig.max_velocity_mps` (currently 1.25).
- A stop from the fast-path, the brain, or the operator clears the active behavior and zeroes velocity.

The navigator plans in the simulated plane: turn toward the target, move, replan if an obstacle is in the way, and stop on arrival or on stop. It does not need a depth camera for the PoC.

### Upgrade path to the Black Panther X

[HARDWARE.md](../HARDWARE.md) says to start with the Mac approach, program the robot from a Mac already on hand using MirrorMe's free SDK, and later add sight and interaction. The PoC follows that order and keeps the brain unchanged across the steps.

| Stage | Brain | Perception | Embodiment |
| --- | --- | --- | --- |
| 1. MacBook PoC | MacBook, local STT, TTS, detector, and small model | Studio Display camera and microphone | Mock robot and 2D visualizer behind `RobotAdapter` / `RobotController` |
| 2. MacBook brain, real robot | Same MacBook brain | Studio Display at first; robot camera if the SDK exposes one | `PantherXAdapter` over Wi-Fi, wrapping MirrorMe's SDK, still implementing the same adapter boundary |
| 3. Onboard compute | Jetson Orin Nano Super runs vision and the local model on the robot | RealSense D435i ($399) or Looper Insight 9 ($429) for seeing and avoiding obstacles | Same adapter boundary, now local to the robot |

Stage 3 notes from the hardware file: the Jetson kit has no built-in microphone and no built-in speaker. A USB microphone and a USB speaker can be plugged in, or the 40-pin header can take an audio board. The voice loop therefore cannot assume onboard audio on the Jetson.

Swapping stages means swapping the adapter and the perception provider. Tool names, safety checks, memory, and the spoken command flow stay the same.

## Phased implementation plan

Each phase ends only when its exit criteria are met. Later phases can start design work earlier, but they should not be called done before the previous phase's exit criteria pass.

### Phase 0 — Setup and repo scaffolding

Deliverables:

- Confirm the MacBook can use the Studio Display camera and microphone, and record the device names the PoC will select.
- Add optional dependency groups for voice, vision, and the local model, without making the current zero-dependency install fail.
- Add module placeholders under `src/pantherx_brain/` for voice, vision, navigation, and perception, matching the layout below.
- Keep `python3 -m pytest` green for the existing brain tests.

Exit criteria:

- The existing demo (`python3 -m pantherx_brain demo`) and dashboard still run.
- The six current tests still pass.
- New optional extras install on the MacBook without changing default behavior.

### Phase 1 — Voice loop

Deliverables:

- Microphone capture from the Studio Display, with push-to-talk first and `Panther` as the wake phrase next.
- Local transcription with `mlx-whisper` or `whisper.cpp`.
- Spoken replies with macOS `say`, then `Kokoro` or `Piper`.
- Safety fast-path for `stop`, `freeze`, and `halt` that stops without calling the language model.
- Voice input fed into `BrainService.handle_utterance`.

Exit criteria:

- A spoken "Panther, stand" is transcribed, executed on the simulation adapter, and answered out loud.
- A spoken "stop" or "freeze" halts the simulated robot even if the language model is disabled.
- The typed demo still works as a fallback.

### Phase 2 — Live object detection

Deliverables:

- Studio Display camera capture.
- `YOLO11n` inference on CoreML or MPS.
- A live scene-state publisher: class, confidence, bounding box, left/center/right bearing, and rough proximity from box size.
- Optional on-demand `Qwen2.5-VL` path for "what do you see?".

Exit criteria:

- With a known object in front of the camera, the scene state reports its class, a left/center/right bearing that matches where it is, and a rough proximity.
- The detector keeps updating while the voice loop is idle.
- The optional VLM is not required for detection to run.

### Phase 3 — Local LLM brain and tool calling

Deliverables:

- A local 3B-7B model (`Qwen2.5` or `Llama 3.2` via Ollama or MLX).
- Tool schemas for `speak`, `look_for`, `navigate_to`, `patrol`, `stop`, and `describe_scene`.
- Short conversation and task state in SQLite.
- Fallback to the existing fixed command set when the model is unavailable or returns an invalid tool call.
- Safety gating unchanged for every motion tool.

Exit criteria:

- "What do you see?" produces a spoken summary from the live scene state.
- "Look for" a visible object reports whether it was found and where.
- An invalid or unknown tool call does not move the robot.
- Stop, low battery, fault, manual override, and heartbeat timeout still behave as the current tests require.
- The model runs locally with the network unavailable after models are downloaded.

### Phase 4 — Simulated autonomous navigation and 2D visualizer

Deliverables:

- `RobotController` and `PerceptionProvider` interfaces.
- Mock robot that applies `move`, `turn`, `stop`, `stand`, `sit`, and `get_pose`.
- A navigator that can go to a target, avoid simulated obstacles, and stop.
- 2D top-down visualizer showing pose, obstacles, targets, planned path, and velocity commands.
- `navigate_to` and `patrol` driving the mock robot through these interfaces.

Exit criteria:

- A `navigate_to` command moves the mock robot to the target in the visualizer and stops on arrival.
- An obstacle on the path causes a replan or a safe stop, not a drive-through.
- "stop" during navigation halts motion promptly and clears the active behavior.
- Speed commands do not exceed `max_velocity_mps`.

### Phase 5 — End-to-end PoC and Black Panther X adapter prep

Deliverables:

- One MacBook demo that ties voice, detection, the local brain, spoken feedback, and simulated navigation together.
- A short operator script: wake or push-to-talk, ask what it sees, ask it to go to a detected or simulated target, then say stop.
- `PantherXAdapter` design notes for stage 2: which MirrorMe SDK calls map to `stand`, `sit`, `stop`, `move`, `turn`, and state, without implementing hardware control until the robot is available.
- A note of what changes in stage 3 for the Jetson and the depth camera, including USB audio.

Exit criteria:

- The end-to-end script works offline on the MacBook, with spoken commands and spoken feedback.
- Object detection results are visible to the brain and, when relevant, on the visualizer.
- Simulated navigation completes and can be stopped by voice.
- The hardware adapter is still a stub, and the brain does not import vendor SDK code.
- Existing safety tests still pass.

## Recommended stack and project layout

Local-first and offline-capable by default. Download models ahead of time. Do not require a cloud API for the PoC loop.

| Concern | PoC choice | Fallback |
| --- | --- | --- |
| Speech to text | `mlx-whisper` on Apple Silicon | `whisper.cpp` |
| Text to speech | `Kokoro` or `Piper` | macOS `say` |
| Wake | Push-to-talk, then wake word `Panther` | Typed CLI demo |
| Detection | `YOLO11n` on CoreML / MPS | Recorded frames for tests |
| Open-ended vision | `Qwen2.5-VL` via Ollama or MLX, on demand | Scene-state summary only |
| Brain | `Qwen2.5` or `Llama 3.2`, 3B-7B, via Ollama or MLX | Existing fixed command set |
| Memory | Existing SQLite `MemoryStore` | — |
| Simulation | Mock `RobotController` plus 2D visualizer on the local dashboard | Current `SimRobotAdapter` |
| Tests | `pytest`, with fake audio, frames, and model responses | — |

Proposed layout, extending the current package rather than replacing it:

```text
ai-panther-x/
  README.md
  HARDWARE.md
  docs/
    POC_ARCHITECTURE.md
  pyproject.toml
  src/pantherx_brain/
    brain.py
    cli.py
    config.py
    dashboard.py
    memory.py
    models.py
    robot_api.py
    safety.py
    voice/
      capture.py
      stt.py
      tts.py
      fast_path.py
    vision/
      camera.py
      detector.py
      scene.py
      vlm.py
    navigation/
      controller.py
      navigator.py
      visualizer.py
    perception.py
    adapters/
      sim_adapter.py
      panther_x_adapter.py
  tests/
    test_brain.py
```

Configuration stays in `BrainConfig`, with new fields for audio device, camera device, model names, and whether the local model is enabled. `embodiment` stays `sim` for the PoC.

## Open choices

These do not block writing the plan, and they can be decided during Phase 0 or Phase 1:

- Push-to-talk only at first, or wake word from the start.
- `mlx-whisper` versus `whisper.cpp`.
- `Kokoro` versus `Piper` after the `say` starter.
- Ollama versus MLX for the local language model.
- Whether the 2D visualizer is a new dashboard page or a separate local view.
