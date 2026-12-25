#!/usr/bin/env bash
# Idempotent macOS (Apple Silicon / Intel) Homebrew installer for the AI Panther X MacBook PoC.
# Installs Homebrew prerequisites, creates a Python 3.12 virtualenv, installs optional PoC extras,
# starts Ollama, and pre-pulls local models for offline operation.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VENV_DIR="${REPO_ROOT}/.venv"
LLM_MODEL="qwen2.5:3b"
VLM_MODEL="qwen2.5vl:3b"
WITH_VLM=0
SKIP_MODELS=0
SKIP_BREW=0
INCLUDE_DEV=0
DRY_RUN=0

BREW_FORMULAE=(
  "python@3.12"
  "portaudio"
  "ffmpeg"
  "ollama"
)

usage() {
  cat <<'USAGE'
Usage: ./scripts/install_macos.sh [options]

Idempotent macOS setup script for the AI Panther X MacBook + Apple Studio Display PoC.

Options:
  --venv <path>        Virtualenv directory (default: <repo>/.venv)
  --llm-model <model>  Ollama LLM model to pull (default: qwen2.5:3b)
  --vlm-model <model>  Ollama VLM model when --with-vlm is set (default: qwen2.5vl:3b)
  --with-vlm           Also pull the optional on-demand VLM model via Ollama
  --skip-models        Skip starting Ollama and pre-downloading LLM/YOLO models
  --skip-brew          Skip Homebrew formula checks and installs
  --dev                Also install [dev] tooling (pytest, ruff, mypy)
  --dry-run            Print commands without executing them
  -h, --help           Show this help message
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)
      if [[ $# -lt 2 ]]; then
        echo "Error: --venv requires a path argument." >&2
        exit 2
      fi
      VENV_DIR="$2"
      shift 2
      ;;
    --llm-model)
      if [[ $# -lt 2 ]]; then
        echo "Error: --llm-model requires a model name." >&2
        exit 2
      fi
      LLM_MODEL="$2"
      shift 2
      ;;
    --vlm-model)
      if [[ $# -lt 2 ]]; then
        echo "Error: --vlm-model requires a model name." >&2
        exit 2
      fi
      VLM_MODEL="$2"
      shift 2
      ;;
    --with-vlm)
      WITH_VLM=1
      shift
      ;;
    --skip-models)
      SKIP_MODELS=1
      shift
      ;;
    --skip-brew)
      SKIP_BREW=1
      shift
      ;;
    --dev)
      INCLUDE_DEV=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option '$1'." >&2
      usage >&2
      exit 2
      ;;
  esac
done

log() {
  printf "\n==> %s\n" "$*"
}

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf "[dry-run] %s\n" "$*"
    return 0
  fi
  "$@"
}

OS_NAME="$(uname -s)"
if [[ "${OS_NAME}" != "Darwin" ]]; then
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "Note: running in --dry-run mode on ${OS_NAME} (target platform is macOS/Darwin)."
  else
    echo "Error: scripts/install_macos.sh targets macOS (Darwin); detected ${OS_NAME}." >&2
    echo "On Linux, create a Python 3.11+ venv and run: python3 -m pip install -e '.[voice,vision,llm]'" >&2
    exit 1
  fi
fi

# 1. Homebrew prerequisites
if [[ "${SKIP_BREW}" -eq 0 ]]; then
  log "Checking Homebrew"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    if ! command -v brew >/dev/null 2>&1; then
      if [[ -x /opt/homebrew/bin/brew ]]; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
      elif [[ -x /usr/local/bin/brew ]]; then
        eval "$(/usr/local/bin/brew shellenv)"
      else
        echo "Homebrew is not installed. Install it first from https://brew.sh/:" >&2
        echo '  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"' >&2
        exit 1
      fi
    fi
  else
    echo "[dry-run] verify brew is on PATH (or /opt/homebrew/bin/brew)"
  fi

  log "Installing Homebrew packages: ${BREW_FORMULAE[*]}"
  for formula in "${BREW_FORMULAE[@]}"; do
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      echo "[dry-run] brew list --formula ${formula} || brew install ${formula}"
    elif brew list --formula "${formula}" >/dev/null 2>&1; then
      echo "  - ${formula} (already installed)"
    else
      run_cmd brew install "${formula}"
    fi
  done
fi

# 2. Resolve Python 3.12+ and create virtualenv
log "Setting up Python virtual environment at ${VENV_DIR}"
PYTHON_BIN=""
if [[ "${DRY_RUN}" -eq 1 ]]; then
  PYTHON_BIN="python3.12"
else
  if command -v brew >/dev/null 2>&1; then
    BREW_PY="$(brew --prefix python@3.12 2>/dev/null || true)/bin/python3.12"
    if [[ -x "${BREW_PY}" ]]; then
      PYTHON_BIN="${BREW_PY}"
    fi
  fi
  if [[ -z "${PYTHON_BIN}" ]]; then
    for candidate in python3.12 python3.13 python3.11 python3; do
      if command -v "${candidate}" >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v "${candidate}")"
        break
      fi
    done
  fi
  if [[ -z "${PYTHON_BIN}" ]]; then
    echo "Error: Python 3.11+ not found on PATH." >&2
    exit 1
  fi
fi

if [[ "${DRY_RUN}" -eq 1 || ! -d "${VENV_DIR}" ]]; then
  run_cmd "${PYTHON_BIN}" -m venv "${VENV_DIR}"
else
  echo "  - reusing existing venv at ${VENV_DIR}"
fi

VENV_PYTHON="${VENV_DIR}/bin/python"
EXTRAS="voice,vision,llm"
if [[ "${INCLUDE_DEV}" -eq 1 ]]; then
  EXTRAS="voice,vision,llm,dev"
fi

log "Installing pantherx-brain[${EXTRAS}] in editable mode"
run_cmd "${VENV_PYTHON}" -m pip install --upgrade pip
run_cmd "${VENV_PYTHON}" -m pip install -e "${REPO_ROOT}[${EXTRAS}]"

# 3. Pre-download local models for offline use
if [[ "${SKIP_MODELS}" -eq 0 ]]; then
  log "Ensuring Ollama service is running and pulling local models"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] curl -fsS http://127.0.0.1:11434/api/tags || brew services start ollama"
  else
    if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
      if command -v brew >/dev/null 2>&1; then
        run_cmd brew services start ollama
      else
        ollama serve >/tmp/pantherx-ollama.log 2>&1 &
      fi
      echo "  - waiting for Ollama daemon on http://127.0.0.1:11434 ..."
      for _ in $(seq 1 20); do
        if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
          break
        fi
        sleep 1
      done
    fi
  fi

  run_cmd ollama pull "${LLM_MODEL}"
  if [[ "${WITH_VLM}" -eq 1 ]]; then
    run_cmd ollama pull "${VLM_MODEL}"
  fi

  log "Pre-downloading YOLO11n weights (yolo11n.pt)"
  run_cmd "${VENV_PYTHON}" -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
fi

# 4. Smoke-check CLI and print next steps
log "Verifying pantherx-brain CLI"
run_cmd "${VENV_DIR}/bin/pantherx-brain" --help >/dev/null

cat <<SUMMARY

Panther X MacBook PoC setup complete!

Next steps:
  1. Activate the environment:
       source "${VENV_DIR}/bin/activate"
  2. Grant Microphone and Camera permissions to your terminal in
     System Settings -> Privacy & Security, then verify Studio Display devices:
       python -c "import sounddevice as sd; print(sd.query_devices())"
       python -c "from pantherx_brain.vision.camera import list_system_camera_names; print(list_system_camera_names())"
  3. Launch the MacBook PoC (see docs/OPERATOR_RUNBOOK.md for the demo script):
       pantherx-brain poc --mode wake --wake-word Panther --audio-device "Studio Display" --camera-device "Studio Display" --llm --llm-model ${LLM_MODEL} --stt-backend mlx_whisper --tts-backend say --port 8765
  4. Open the 2D top-down visualizer:
       http://127.0.0.1:8765/visualizer
SUMMARY
