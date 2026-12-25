from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SCRIPT = REPO_ROOT / "scripts" / "install_macos.sh"


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(INSTALL_SCRIPT), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_install_script_exists_and_is_executable() -> None:
    assert INSTALL_SCRIPT.is_file()
    assert os.access(INSTALL_SCRIPT, os.X_OK)


def test_install_script_bash_syntax_is_valid() -> None:
    result = subprocess.run(
        ["bash", "-n", str(INSTALL_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_install_script_help_lists_key_options() -> None:
    result = _run_script("--help")
    assert result.returncode == 0
    for flag in ("--venv", "--llm-model", "--with-vlm", "--skip-models", "--dev", "--dry-run"):
        assert flag in result.stdout


def test_install_script_dry_run_default_plan() -> None:
    result = _run_script("--dry-run")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    for formula in ("python@3.12", "portaudio", "ffmpeg", "ollama"):
        assert formula in out
    assert "[voice,vision,llm]" in out
    assert "ollama pull qwen2.5:3b" in out
    assert "qwen2.5vl:3b" not in out
    assert "YOLO('yolo11n.pt')" in out


def test_install_script_dry_run_with_vlm_and_dev() -> None:
    result = _run_script("--dry-run", "--with-vlm", "--dev", "--llm-model", "qwen2.5:7b")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "[voice,vision,llm,dev]" in out
    assert "ollama pull qwen2.5:7b" in out
    assert "ollama pull qwen2.5vl:3b" in out


def test_install_script_dry_run_skip_models_and_skip_brew() -> None:
    result = _run_script("--dry-run", "--skip-models", "--skip-brew")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "brew install" not in out
    assert "ollama pull" not in out
    assert "YOLO('yolo11n.pt')" not in out
    assert "[voice,vision,llm]" in out


def test_install_script_rejects_unknown_option() -> None:
    result = _run_script("--not-a-real-flag")
    assert result.returncode == 2
    assert "unknown option" in result.stderr
