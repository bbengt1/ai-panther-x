# PantherXAdapter design: Stage 2 hardware stub and Stage 3 Jetson prep

Phase 5B design notes for `bbengt1/ai-panther-x`. This document describes how the
MacBook brain will later drive the real Mirror Me Black Panther X, and what changes
when compute moves onto a Jetson Orin Nano Super with a depth camera.

**Status:** design only. `PantherXAdapter` is still a stub. Nothing here has been run
against real robot hardware, and no depth camera or Jetson has been purchased
(see [HARDWARE.md](../HARDWARE.md)). The brain imports no vendor SDK code.

Related: [POC_ARCHITECTURE.md](POC_ARCHITECTURE.md), section "Upgrade path to the
Black Panther X" and Phase 5.

## Current stub

The stub lives in `src/pantherx_brain/adapters/panther_x_adapter.py` (the module name
used by the Phase 0 layout in `POC_ARCHITECTURE.md`).

| Piece | Behavior in the stub |
| --- | --- |
| `PantherXConnectionConfig` | Typed link settings: `host` (default empty), `port` (default `0`), `transport` (`wifi`), `heartbeat_timeout_s` (`2.0`), `max_velocity_mps` (`1.25`, matching `SafetyConfig.max_velocity_mps`), `max_angular_dps` (`90.0`). `is_configured` is true only when a host and a positive port are set. |
| `PantherXHardwareNotConfiguredError` | Subclass of `NotImplementedError`. Message names the operation, says nothing was sent to a robot, and points to this document. |
| `connect`, `heartbeat`, `execute`, `stand`, `sit`, `stop`, `move`, `turn` | Raise `PantherXHardwareNotConfiguredError`. Nothing pretends to move hardware. |
| `get_state` | Returns a safe disconnected snapshot: `mode=STOPPED`, `fault_state="panther_x_hardware_not_configured"`, `last_heartbeat_at` at the Unix epoch. `SafetyPolicy.validate` rejects commands against this state (fault, and stale heartbeat). |
| `emergency_stop` | Never raises. Latches a local stopped state and returns `CommandResult(accepted=False, ...)` stating that no stop was sent to hardware. The safety fast-path can call it without crashing. |
| `disconnect` | Safe and idempotent. |
| `clamp_linear_mps`, `clamp_angular_dps` | Pure helpers that clamp to the configured limits. They send nothing. |
| `PantherXRobotController` | `RobotController`-shaped bridge (`move`, `turn`, `stop`, `stand`, `sit`, `get_pose`) over the adapter. Motion calls raise the same error; `get_pose` returns the snapshot pose; `emergency_stop` delegates to the adapter. |

`heartbeat` raises rather than succeeding because a successful heartbeat would make
the link look alive. The stale timestamp keeps the heartbeat-timeout check closed.

## Stage 2: MacBook brain to the real Black Panther X over Wi-Fi

[HARDWARE.md](../HARDWARE.md) says to start by programming the robot from a Mac
already on hand, using MirrorMe's free SDK. Stage 2 keeps the MacBook brain and
replaces the simulated embodiment with `PantherXAdapter` over Wi-Fi.

### Data flow

```mermaid
flowchart LR
  Voice[Voice loop / CLI] --> Brain[BrainService]
  Fast[Safety fast-path<br/>stop / freeze / halt] --> Brain
  Brain --> Safety[SafetyPolicy<br/>override, fault, battery, heartbeat]
  Safety --> Nav[LocalNavigator]
  Nav --> Ctrl[RobotController<br/>PantherXRobotController]
  Brain --> Adapter[PantherXAdapter<br/>RobotAdapter boundary]
  Ctrl --> Adapter
  Adapter --> Link[Wi-Fi transport<br/>heartbeat + watchdog]
  Link --> SDK[MirrorMe SDK<br/>verified when robot arrives]
  SDK --> Robot[Mirror Me Black Panther X]
  Robot -- telemetry --> SDK
  SDK -- state --> Adapter
```

Rules that stay the same as the PoC:

- `BrainService`, `LocalNavigator`, `SafetyPolicy`, tool schemas, and memory do not
  change. Only the adapter (and, later, the perception provider) is swapped.
- Every motion command passes `SafetyPolicy.validate` before it reaches the adapter.
- The fast-path stop calls `emergency_stop` directly and does not wait for the LLM.
- The vendor SDK is imported only inside the adapter module, and only once Stage 2
  hardware work begins. Until then the import list stays free of vendor packages.

### Command and telemetry mapping

MirrorMe SDK method names, transports, units, and telemetry fields are **not verified**.
The right-hand column lists the capability the SDK must provide. Each entry marked
**verify** must be checked against the SDK documentation and the robot when it arrives.
No package name is assumed here.

| Brain call | Intended robot behavior | MirrorMe SDK capability (verify) | Notes |
| --- | --- | --- | --- |
| `stand()` / `execute(STAND)` | Rise to standing posture | Posture command that stands the robot (**verify** name) | Refuse if faulted, manually overridden, or not armed. |
| `sit()` / `execute(SIT)` | Lower to sitting posture | Posture command that sits the robot (**verify** name) | Allowed while stopped. |
| `stop()` / `execute(STOP)` | Halt current motion, stay standing or hold | Velocity-zero or stop-motion call (**verify** name) | Distinct from emergency stop; clears active behavior. |
| `move(linear_mps)` | Walk forward/backward at a body-frame speed | Velocity or locomotion command with a linear component (**verify** name and units) | Clamp to `min(config.max_velocity_mps, SafetyConfig.max_velocity_mps)` before sending. |
| `turn(angular_dps)` | Yaw in place | Velocity or locomotion command with a yaw-rate component (**verify** name and units, deg/s vs rad/s) | Clamp to `max_angular_dps`. |
| `emergency_stop()` | Immediate halt, highest priority | Emergency stop / damping / safe-stop call (**verify** name and whether it latches) | Must work even if the normal command path is busy. Never blocked by `SafetyPolicy`. |
| `heartbeat()` | Refresh the link watchdog | Periodic status or keepalive from the robot (**verify**) | Updates `last_heartbeat_at` only from a real robot response. |
| `get_state().battery_percent` | Battery level | Battery telemetry (**verify** field and scale) | Feeds the low-battery check. |
| `get_state().fault_state` | Fault / error code | Fault or error telemetry (**verify**) | Any fault blocks motion. |
| `get_state().manual_override` | Handheld controller has control | Remote-controller / manual-mode flag (**verify** whether exposed) | Manual override takes precedence over brain commands. |
| `get_state().last_heartbeat_at` | Time of last robot status | Timestamp of last received telemetry | Stale beyond `heartbeat_timeout_s` blocks motion. |
| `get_state().pose` | Position and heading | Odometry / pose estimate if the SDK exposes one (**verify**) | If unavailable, keep pose from the navigator's dead reckoning and mark it estimated. |
| `get_state().mode` | Standing, sitting, moving, stopped, fault | Robot mode / gait state (**verify**) | Map vendor modes onto `RobotMode`. |

High-level commands (`FOLLOW_ME`, `GO_TO_WAYPOINT`, `PATROL`, `RETURN_HOME`) stay in
`LocalNavigator`. The adapter only receives the low-level posture and velocity calls
above, so navigation logic does not depend on vendor behaviors.

### Safety rules for the Wi-Fi link

1. **Pre-arming.** The adapter starts disarmed. Arming requires an explicit operator
   action, a successful connection, a fresh heartbeat, no fault, no manual override,
   and battery at or above `SafetyConfig.minimum_battery_percent`. Until armed, motion
   calls are rejected.
2. **Velocity clamping.** Every `move` / `turn` is clamped to the configured limits
   before it is sent, using the lower of the adapter config and `SafetyPolicy` limits.
   Non-finite values are rejected.
3. **Heartbeat timeout.** If no robot telemetry arrives within
   `heartbeat_timeout_s` (default 2.0 s, same as `SafetyConfig.heartbeat_timeout_seconds`),
   the adapter treats the link as lost, requests a stop, and reports a stale heartbeat so
   `SafetyPolicy` blocks further motion.
4. **Link loss.** A dropped Wi-Fi connection or send failure is treated like a heartbeat
   timeout: stop, disarm, set `fault_state` to a link-loss label, and require re-arming
   after reconnect. Commands are never queued for replay after reconnect.
5. **Dead-man switch / watchdog.** Motion commands carry a short validity window. If the
   brain stops refreshing motion (crash, hang, lost link), the robot must stop on its own.
   Prefer a robot-side watchdog if the SDK provides one (**verify**); otherwise the
   adapter sends zero velocity when its command refresh timer expires.
6. **Manual controller override precedence.** If the handheld controller takes control,
   `manual_override` becomes true, brain motion is rejected by `SafetyPolicy`, and the
   adapter does not fight the controller. Returning control requires the override to
   clear and the operator to re-arm.
7. **Emergency stop.** `emergency_stop` is always attempted, even when disarmed, faulted,
   or disconnected. If it cannot be delivered, the failure is reported loudly
   (`accepted=False`) rather than hidden, and the local state is latched stopped.
8. **Stop latch.** After an emergency stop, motion stays blocked until an explicit
   re-arm, matching the PoC rule that stop clears the active behavior.

### Stage 2 bring-up checklist (when the robot arrives)

- Obtain MirrorMe SDK documentation and record the real package, transport, and call names.
- Confirm units for linear and angular velocity and the available telemetry fields.
- Confirm whether the SDK exposes a robot camera, battery, faults, manual override, and odometry.
- Test stop and emergency stop first, with the robot supported or in a clear area.
- Test heartbeat timeout and Wi-Fi disconnect by interrupting the link while stopped, then while moving slowly.
- Only then enable `move` and `turn`, at a low speed limit.

## Stage 3: onboard Jetson Orin Nano Super and depth camera

Stage 3 moves vision and the local model onto the robot. The adapter boundary stays
the same and becomes local to the robot.

### Module swaps

| Boundary | Stage 1 / 2 | Stage 3 | Unchanged |
| --- | --- | --- | --- |
| `PerceptionProvider` | Studio Display camera + YOLO11n, proximity from bounding-box area | Depth-camera provider (RealSense D435i or Looper Insight 9) producing metric depth | `SceneState`, `Detection`, `Obstacle`, `Target` shapes consumed by `LocalNavigator` |
| `RobotAdapter` / `RobotController` | `PantherXAdapter` over Wi-Fi from the MacBook | Same adapter running on the Jetson, over the robot's local link (**verify** transport) | `BrainService`, `LocalNavigator`, `SafetyPolicy`, tool schemas, memory |
| Detector runtime | YOLO11n on CoreML / MPS | YOLO11n exported to TensorRT or ONNX Runtime on the Jetson GPU | Detection output: class, confidence, box, bearing |
| Local LLM | Qwen2.5 / Llama 3.2 via Ollama or MLX on the MacBook | Local LLM on the Jetson via Ollama, llama.cpp, or MLC-LLM | Tool names and JSON schemas |
| Audio | Studio Display microphone and speakers | USB microphone + USB speaker, or a 40-pin audio board | Voice loop, wake phrase, fast-path keywords |

### Depth camera

[HARDWARE.md](../HARDWARE.md) lists two candidates: the RealSense D435i ($399) and the
Looper Insight 9 ($429). Either replaces monocular proximity estimation:

- Today `Proximity` (`near` / `medium` / `far`) is a rough estimate from bounding-box area.
- With depth, each detection gets a metric position `(x, y, z)` in the camera frame,
  for example the median depth inside the box, transformed into the robot frame.
- Obstacles come from a depth slice or point-cloud projection onto the ground plane,
  converted into `Obstacle(x, y, radius)` entries for `LocalNavigator`.
- `Proximity` can still be filled from metric distance using fixed thresholds, so
  existing consumers keep working.
- Depth dropouts (reflective, dark, or too-close surfaces) must be treated as unknown,
  and unknown space in the path should cause a slow-down or stop, not a drive-through.

### Compute and inference

- Export YOLO11n to ONNX, then build a TensorRT engine on the Jetson, or run the ONNX
  model with ONNX Runtime and its GPU provider. Keep the detector behind the existing
  detector interface.
- Run the small local LLM on the Jetson GPU with Ollama, llama.cpp, or MLC-LLM. Model
  size must fit alongside the detector in memory; measure before choosing.
- Keep the fixed command set as the fallback if the local model is unavailable.

### Audio I/O

The Jetson Orin Nano Super developer kit has **no built-in microphone and no built-in
speaker**. NVIDIA's carrier-board specification lists USB, Ethernet, DisplayPort, camera
connectors, and a 40-pin header with I2S audio pins. Plan for:

- a **USB microphone** and a **USB speaker**, or
- a **40-pin audio expansion board**.

The voice loop must select these devices explicitly and must not assume onboard audio.

### Power, thermal, mounting, and bring-up

These items are open until hardware is chosen; none are specified in `HARDWARE.md`.

- **Power:** confirm the robot can supply the Jetson, depth camera, and USB audio, and
  measure draw under load before relying on the robot battery.
- **Thermal:** provide cooling sized for sustained detector plus LLM inference, and
  watch for throttling during long runs.
- **Mounting:** mount the depth camera rigidly with a known forward-facing pose, keep
  cables clear of the legs, and record the camera-to-robot transform for calibration.
- **Bring-up checklist:**
  1. Boot the Jetson and confirm the depth camera streams depth and color.
  2. Confirm the USB microphone and speaker (or audio board) are detected and selected.
  3. Run YOLO11n on TensorRT / ONNX and compare detections with the MacBook results.
  4. Run the local LLM and confirm tool calls match the MacBook behavior.
  5. Verify metric depth against measured distances.
  6. Run the adapter stop and emergency-stop checks locally before any motion.
  7. Run the end-to-end script with the robot supported or in a clear area.
