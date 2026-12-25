# Panther X MacBook PoC Operator Runbook

Concise offline runbook for running the end-to-end Panther X proof-of-concept on a MacBook with an Apple Studio Display (microphone + camera), matching [docs/POC_ARCHITECTURE.md](POC_ARCHITECTURE.md).

---

## 1. One-Command macOS Install (Homebrew)

Run the idempotent macOS setup script to install Homebrew prerequisites (`python@3.12`, `portaudio`, `ffmpeg`, `ollama`), create `.venv`, install `.[voice,vision,llm]`, start Ollama, and pre-pull `qwen2.5:3b` + `yolo11n.pt` for offline use:

```bash
./scripts/install_macos.sh
source .venv/bin/activate
```

Useful flags:

- `--with-vlm`: also pull `qwen2.5vl:3b` for on-demand `--vlm` scene descriptions.
- `--skip-models`: install packages only without starting Ollama or downloading weights.
- `--dev`: also install `pytest`, `ruff`, and `mypy`.
- `--dry-run`: preview every command without changing your system.

### Manual Install Alternative

Create or activate a Python 3.11+ virtual environment, then install the PoC extras:

```bash
python3 -m pip install -e ".[voice,vision,llm]"
```

For a headless or no-camera dry run (zero optional dependencies required):

```bash
python3 -m pip install -e .
```

---

## 2. Verify Studio Display Mic & Camera (macOS)

Grant **Microphone** and **Camera** permissions to your terminal app in **System Settings -> Privacy & Security**.

Verify the Apple Studio Display audio input device name:

```bash
python3 -c "import sounddevice as sd; print(sd.query_devices())"
```

Look for `Studio Display Microphone` (passing `--audio-device "Studio Display"` matches by substring).

Verify the Apple Studio Display camera index or name:

```bash
python3 -c "from pantherx_brain.vision.camera import list_system_camera_names; print(list_system_camera_names())"
```

Passing `--camera-device "Studio Display"` resolves the Studio Display camera automatically, or pass a numeric index such as `--camera-device 0`.

---

## 3. Pre-Download Local Models for Offline Use

Run these once while online so the PoC loop runs completely offline afterward:

1. **Local LLM (Ollama)**:
   ```bash
   ollama serve &
   ollama pull qwen2.5:3b
   ```
   Optional on-demand vision-language model (`--vlm`):
   ```bash
   ollama pull qwen2.5vl:3b
   ```

2. **Local Speech-to-Text (`mlx-whisper`)**:
   ```bash
   python3 -c "import mlx_whisper; print('mlx-whisper ready')"
   ```
   The first transcription downloads `mlx-community/whisper-small-mlx` into your local Hugging Face cache. Run one short test turn while online so it is cached for offline use.

3. **Local Object Detection (`YOLO11n`)**:
   ```bash
   python3 -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
   ```

4. **Local Text-to-Speech**:
   macOS `say` works out of the box with no download (`--tts-backend say`). Optional Kokoro or Piper backends can be selected with `--tts-backend kokoro` or `--tts-backend piper`.

---

## 4. Launch the Unified MacBook PoC

### Live Studio Display Mode (Voice + Camera + Local LLM + 2D Visualizer)

```bash
pantherx-brain poc \
  --mode wake \
  --wake-word Panther \
  --audio-device "Studio Display" \
  --camera-device "Studio Display" \
  --llm \
  --llm-model qwen2.5:3b \
  --stt-backend mlx_whisper \
  --tts-backend say \
  --port 8765
```

For push-to-talk instead of wake-word mode, use `--mode ptt`.

### Dry-Run Mode (Simulated Vision, No Camera or YOLO Required)

```bash
pantherx-brain poc --sim-vision --mode ptt --tts-backend say --port 8765
```

Once started, open the local dashboard and 2D top-down visualizer in your browser:

- Operator Dashboard: [http://127.0.0.1:8765](http://127.0.0.1:8765)
- 2D Top-Down Visualizer: [http://127.0.0.1:8765/visualizer](http://127.0.0.1:8765/visualizer)

---

## 5. Live Demo Script

With the PoC running and `/visualizer` open side by side:

1. **Scene query** — Trigger PTT or say:
   > `"Panther, what do you see?"`
   - **Expected**: Panther speaks a concise summary of the objects currently detected in `SceneStateStore` (bearing + proximity; or rich description if `--vlm` is enabled).
2. **Autonomous simulated navigation** — Say:
   > `"Panther, go to the person"` *(or any detected/simulated target such as `"cup"`, `"chair"`, or `"kitchen"`)*
   - **Expected**: Panther confirms navigation out loud, `LocalNavigator` plans a route toward the target, and the simulated robot moves on `/visualizer` while avoiding obstacles.
3. **Emergency voice fast-path stop** — While the robot is moving, say (no wake word required):
   > `"stop"` *(or `"freeze"` / `"halt"`)*
   - **Expected**: `EmergencySafetyFastPath` bypasses the LLM, halts both `SimRobotAdapter` and `LocalNavigator` immediately, zeroes velocity on `/visualizer`, sets mode to `stopped`, and speaks confirmation.
4. **Memory recall** — Say:
   > `"Panther, what were you doing?"`
   - **Expected**: Panther recalls its last task from the local SQLite `MemoryStore`.

Press `Ctrl+C` to shut down cleanly (voice loop, navigation tick thread, camera publisher, and HTTP server all stop gracefully).

---

## 6. Troubleshooting Quick-Checks

- **No audio captured / wrong mic**: Check macOS Privacy -> Microphone permission for your terminal, run `sounddevice.query_devices()`, and pass `--audio-device "<exact substring>"`.
- **Camera fails to open**: Check macOS Privacy -> Camera permission, verify no other app holds exclusive camera access, or test with `--sim-vision` to isolate vision vs. voice.
- **Ollama offline or model not pulled**: `BrainService` automatically catches `PlannerError` and falls back to the deterministic local command set (`what do you see`, `look for ...`, `go to ...`, `patrol`, `stand`, `sit`, `stop`, `what were you doing?`). Start Ollama with `ollama serve` and verify `curl http://127.0.0.1:11434/api/tags`.
- **Safety stop / motion rejected**: Check the dashboard at `/` for active `fault_state`, `manual_override`, or low battery (`< 15%`). Voice `"stop"`, `"freeze"`, and `"halt"` always remain permitted even during fault or low-battery conditions.
