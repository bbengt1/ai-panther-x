from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class SafetyConfig:
    minimum_battery_percent: float = 15.0
    heartbeat_timeout_seconds: float = 2.0
    max_velocity_mps: float = 1.25
    command_timeout_seconds: float = 30.0


@dataclass(slots=True)
class VoiceConfig:
    input_device: str | None = None
    output_device: str | None = None
    wake_mode: str = "push_to_talk"  # "push_to_talk" | "wake_word"
    stt_backend: str = "mlx_whisper"  # "mlx_whisper" | "whisper_cpp"
    stt_model: str = "mlx-community/whisper-small-mlx"
    tts_backend: str = "say"  # "say" | "kokoro" | "piper"
    tts_voice: str | None = None
    sample_rate_hz: int = 16000
    silence_rms_threshold: float = 0.005  # 0.0 disables the pre-STT silence gate
    stt_language: str | None = "en"
    # Energy-VAD utterance capture (wake-word mode only). Bypassed automatically when
    # silence_rms_threshold <= 0.0 or vad_enabled is False (fixed-duration capture).
    vad_enabled: bool = True
    vad_chunk_ms: int = 100
    vad_pre_roll_seconds: float = 0.5
    vad_silence_seconds: float = 0.8
    vad_max_seconds: float = 10.0
    # Returns an empty frame when no speech starts within this window so VoiceLoop can
    # poll the proactive event queue (due timers/greetings) about once per second.
    vad_idle_timeout_seconds: float = 1.0
    # Require consecutive loud chunks (default 2 x 100ms = 200ms) so single transient
    # desk clicks or room bumps never trigger Whisper.
    vad_min_speech_chunks: int = 2
    # Self-echo guard: drops STT transcripts that overlap Panther's own active or recent
    # TTS output (never blocks emergency stop/freeze/halt). 0.0 disables echo filtering.
    echo_guard_seconds: float = 1.5
    # Brief reverb-tail pause after TTS before reopening a live microphone.
    post_tts_cooldown_seconds: float = 0.35


@dataclass(slots=True)
class VisionConfig:
    camera_device: str | int = 0
    detector_model: str = "yolo11n.pt"
    target_fps: float = 10.0
    min_confidence: float = 0.35
    vlm_enabled: bool = False
    vlm_model: str = "qwen2.5vl:3b"


@dataclass(slots=True)
class LLMConfig:
    enabled: bool = False
    backend: str = "ollama"  # "ollama" | "mlx"
    model: str = "qwen2.5:3b"
    base_url: str = "http://127.0.0.1:11434"
    timeout_seconds: float = 15.0
    max_tokens: int = 256


@dataclass(slots=True)
class AssistantConfig:
    conversation_window: int = 6
    confirmation_timeout_seconds: float = 15.0
    persona_style: str = "jarvis"  # "jarvis" | "concise"
    enable_builtin_tools: bool = True
    enable_connectors: bool = True
    expose_tools_to_planner: bool = False
    # Phase 6C: optional cloud-LLM escalation. Strictly opt-in; API key comes from env only.
    allow_cloud_escalation: bool = False
    cloud_llm_base_url: str = ""
    cloud_llm_model: str = ""
    cloud_llm_timeout_seconds: float = 8.0


@dataclass(slots=True)
class BrainConfig:
    robot_name: str = "Panther"
    cloud_available: bool = True
    embodiment: str = "sim"
    database_path: Path = field(default_factory=lambda: Path("pantherx_brain.db"))
    home_waypoint_name: str = "dock"
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
