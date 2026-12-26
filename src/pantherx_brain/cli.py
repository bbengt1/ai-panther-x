from __future__ import annotations

import argparse
from pathlib import Path

from .adapters.sim_adapter import SimRobotAdapter
from .brain import BrainService
from .config import AssistantConfig, BrainConfig, LLMConfig, VisionConfig, VoiceConfig
from .dashboard import run_dashboard
from .llm import BrainPlanner
from .memory import MemoryStore
from .navigation import LocalNavigator, Navigator, RobotController, SimulatedRobotController
from .perception import PerceptionProvider
from .poc import run_poc
from .safety import SafetyPolicy
from .vision.scene import SceneStateStore
from .vision.vlm import SceneDescriber
from .voice import (
    AudioCapture,
    SoundDeviceAudioCapture,
    SpeechToText,
    TextToSpeech,
    VoiceLoop,
    VoiceTurnResult,
    create_stt,
    create_tts,
)


def build_brain(
    cloud_available: bool = True,
    database_path: Path | None = None,
    *,
    config: BrainConfig | None = None,
    planner: BrainPlanner | None = None,
    scene_store: PerceptionProvider | SceneStateStore | None = None,
    scene_describer: SceneDescriber | None = None,
    controller: RobotController | None = None,
    navigator: Navigator | None = None,
) -> tuple[BrainService, SimRobotAdapter]:
    cfg = config or BrainConfig(
        cloud_available=cloud_available,
        database_path=database_path or Path("pantherx_brain.db"),
    )
    adapter = SimRobotAdapter()
    memory = MemoryStore(cfg.database_path)
    safety = SafetyPolicy(cfg.safety)
    perception: PerceptionProvider = scene_store if scene_store is not None else SceneStateStore()
    ctrl: RobotController = (
        controller
        if controller is not None
        else SimulatedRobotController(adapter=adapter, safety=safety)
    )
    nav: Navigator = (
        navigator
        if navigator is not None
        else LocalNavigator(controller=ctrl, perception=perception, safety=safety)
    )
    brain = BrainService(
        config=cfg,
        adapter=adapter,
        memory=memory,
        safety=safety,
        planner=planner,
        scene_store=perception,
        scene_describer=scene_describer,
        controller=ctrl,
        navigator=nav,
    )
    return brain, adapter


def _add_llm_arguments(parser: argparse.ArgumentParser) -> None:
    llm_defaults = LLMConfig()
    parser.add_argument(
        "--llm",
        action=argparse.BooleanOptionalAction,
        default=llm_defaults.enabled,
        help="Enable or disable the local LLM planner (default: disabled)",
    )
    parser.add_argument(
        "--llm-backend",
        choices=["ollama", "mlx"],
        default=llm_defaults.backend,
        help="Local LLM backend (ollama or mlx)",
    )
    parser.add_argument(
        "--llm-model",
        default=llm_defaults.model,
        help="Local LLM model name (e.g. qwen2.5:3b)",
    )
    parser.add_argument(
        "--ollama-url",
        default=llm_defaults.base_url,
        help="Local Ollama HTTP base URL",
    )


def _add_audio_gate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--silence-threshold",
        type=float,
        default=None,
        help=(
            "Peak-chunk RMS silence gate applied before STT "
            f"(default: {VoiceConfig().silence_rms_threshold}). Pass 0 to disable the gate."
        ),
    )
    parser.add_argument(
        "--debug-audio",
        action="store_true",
        help="Print each captured frame's peak RMS and whether it was gated or sent to STT",
    )


def _add_cloud_llm_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--allow-cloud-llm",
        action="store_true",
        default=False,
        help=(
            "Opt in to optional cloud-LLM escalation for explicit/complex questions "
            "(default: disabled; requires PANTHERX_CLOUD_LLM_API_KEY, OPENAI_API_KEY, or XAI_API_KEY; "
            "fails closed to the local planner)"
        ),
    )


def _assistant_config_from_args(args: argparse.Namespace) -> AssistantConfig:
    return AssistantConfig(
        expose_tools_to_planner=True,
        allow_cloud_escalation=bool(getattr(args, "allow_cloud_llm", False)),
    )


def build_llm_config_from_args(args: argparse.Namespace) -> LLMConfig:
    return LLMConfig(
        enabled=bool(args.llm),
        backend=args.llm_backend,
        model=args.llm_model,
        base_url=args.ollama_url,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Panther X Brain MVP")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser("demo", help="Run the interactive simulation demo")
    demo_parser.add_argument("--offline", action="store_true", help="Disable cloud-enhanced phrase mapping")
    demo_parser.add_argument("--db", default="pantherx_brain.db", help="SQLite path for memory/event storage")
    _add_llm_arguments(demo_parser)
    _add_cloud_llm_argument(demo_parser)

    dash_parser = subparsers.add_parser("dashboard", help="Run the local operator dashboard")
    dash_parser.add_argument("--host", default="127.0.0.1")
    dash_parser.add_argument("--port", type=int, default=8765)
    dash_parser.add_argument("--db", default="pantherx_brain.db")

    voice_defaults = VoiceConfig()
    voice_parser = subparsers.add_parser("voice", help="Run the local microphone voice loop")
    voice_parser.add_argument(
        "--mode",
        choices=["ptt", "wake", "push_to_talk", "wake_word"],
        default="ptt",
        help="Voice trigger mode: push-to-talk (ptt) or wake-word (wake)",
    )
    voice_parser.add_argument(
        "--wake-word",
        default="Panther",
        help="Wake word required in wake mode (safety stop keywords always bypass)",
    )
    voice_parser.add_argument(
        "--audio-device",
        default=voice_defaults.input_device,
        help="Microphone device name substring (e.g. 'Studio Display') or numeric index",
    )
    voice_parser.add_argument(
        "--duration",
        type=float,
        default=4.0,
        help="Audio capture window in seconds",
    )
    voice_parser.add_argument(
        "--stt-backend",
        choices=["mlx_whisper", "whisper_cpp", "auto"],
        default=voice_defaults.stt_backend,
        help="Local speech-to-text backend",
    )
    voice_parser.add_argument(
        "--stt-model",
        default=voice_defaults.stt_model,
        help="STT model identifier or local path",
    )
    voice_parser.add_argument(
        "--whisper-cpp-binary",
        default="whisper-cli",
        help="Path or name of the whisper.cpp CLI binary",
    )
    voice_parser.add_argument(
        "--whisper-cpp-model",
        default=None,
        help="Local GGML/GGUF model path for whisper.cpp",
    )
    voice_parser.add_argument(
        "--tts-backend",
        choices=["say", "kokoro", "piper", "null"],
        default=voice_defaults.tts_backend,
        help="Local text-to-speech backend",
    )
    voice_parser.add_argument(
        "--tts-voice",
        default=voice_defaults.tts_voice,
        help="Voice name (say/kokoro) or model path (piper)",
    )
    voice_parser.add_argument(
        "--piper-binary",
        default="piper",
        help="Path or name of the Piper CLI binary",
    )
    voice_parser.add_argument(
        "--piper-model",
        default=None,
        help="Local ONNX model path for Piper",
    )
    voice_parser.add_argument("--offline", action="store_true", help="Disable cloud-enhanced phrase mapping")
    voice_parser.add_argument("--db", default="pantherx_brain.db", help="SQLite path for memory/event storage")
    voice_parser.add_argument("--max-turns", type=int, default=None, help="Optional maximum voice turns to run")
    _add_audio_gate_arguments(voice_parser)
    _add_llm_arguments(voice_parser)
    _add_cloud_llm_argument(voice_parser)

    vision_defaults = VisionConfig()
    poc_parser = subparsers.add_parser(
        "poc",
        help="Run the unified MacBook PoC (voice + vision + brain + simulated nav + dashboard)",
    )
    poc_parser.add_argument(
        "--mode",
        choices=["ptt", "wake", "push_to_talk", "wake_word"],
        default="ptt",
        help="Voice trigger mode: push-to-talk (ptt) or wake-word (wake)",
    )
    poc_parser.add_argument(
        "--wake-word",
        default="Panther",
        help="Wake word required in wake mode (safety stop keywords always bypass)",
    )
    poc_parser.add_argument(
        "--audio-device",
        default=voice_defaults.input_device,
        help="Microphone device name substring (e.g. 'Studio Display') or numeric index",
    )
    poc_parser.add_argument(
        "--duration",
        type=float,
        default=4.0,
        help="Audio capture window in seconds",
    )
    poc_parser.add_argument(
        "--camera-device",
        default=str(vision_defaults.camera_device),
        help="Camera device index (e.g. '0') or name substring (e.g. 'Studio Display')",
    )
    poc_parser.add_argument(
        "--sim-vision",
        action="store_true",
        help="Use built-in zero-dependency simulated camera and object detections",
    )
    poc_parser.add_argument(
        "--vlm",
        action=argparse.BooleanOptionalAction,
        default=vision_defaults.vlm_enabled,
        help="Enable or disable optional on-demand VLM scene descriptions",
    )
    poc_parser.add_argument(
        "--vlm-model",
        default=vision_defaults.vlm_model,
        help="Local VLM model name for on-demand scene description",
    )
    poc_parser.add_argument(
        "--stt-backend",
        choices=["mlx_whisper", "whisper_cpp", "auto"],
        default=voice_defaults.stt_backend,
        help="Local speech-to-text backend",
    )
    poc_parser.add_argument(
        "--stt-model",
        default=voice_defaults.stt_model,
        help="STT model identifier or local path",
    )
    poc_parser.add_argument(
        "--whisper-cpp-binary",
        default="whisper-cli",
        help="Path or name of the whisper.cpp CLI binary",
    )
    poc_parser.add_argument(
        "--whisper-cpp-model",
        default=None,
        help="Local GGML/GGUF model path for whisper.cpp",
    )
    poc_parser.add_argument(
        "--tts-backend",
        choices=["say", "kokoro", "piper", "null"],
        default=voice_defaults.tts_backend,
        help="Local text-to-speech backend",
    )
    poc_parser.add_argument(
        "--tts-voice",
        default=voice_defaults.tts_voice,
        help="Voice name (say/kokoro) or model path (piper)",
    )
    poc_parser.add_argument(
        "--piper-binary",
        default="piper",
        help="Path or name of the Piper CLI binary",
    )
    poc_parser.add_argument(
        "--piper-model",
        default=None,
        help="Local ONNX model path for Piper",
    )
    poc_parser.add_argument("--host", default="127.0.0.1", help="Dashboard HTTP bind host")
    poc_parser.add_argument("--port", type=int, default=8765, help="Dashboard HTTP bind port")
    poc_parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Disable the local HTTP dashboard and 2D visualizer server",
    )
    poc_parser.add_argument(
        "--nav-tick-hz",
        type=float,
        default=10.0,
        help="Background simulated navigation control loop rate in Hz",
    )
    poc_parser.add_argument("--offline", action="store_true", help="Disable cloud-enhanced phrase mapping")
    poc_parser.add_argument("--db", default="pantherx_brain.db", help="SQLite path for memory/event storage")
    poc_parser.add_argument("--max-turns", type=int, default=None, help="Optional maximum voice turns to run")
    _add_audio_gate_arguments(poc_parser)
    _add_llm_arguments(poc_parser)
    _add_cloud_llm_argument(poc_parser)

    return parser


def _normalize_wake_mode(mode: str) -> str:
    if mode == "ptt":
        return "push_to_talk"
    if mode == "wake":
        return "wake_word"
    return mode


def build_demo_config_from_args(args: argparse.Namespace) -> BrainConfig:
    return BrainConfig(
        cloud_available=not args.offline,
        database_path=Path(args.db),
        llm=build_llm_config_from_args(args),
        assistant=_assistant_config_from_args(args),
    )


def _silence_threshold_from_args(args: argparse.Namespace) -> float:
    value = getattr(args, "silence_threshold", None)
    if value is None:
        return VoiceConfig().silence_rms_threshold
    return float(value)


def build_voice_config_from_args(args: argparse.Namespace) -> BrainConfig:
    voice_cfg = VoiceConfig(
        input_device=args.audio_device,
        wake_mode=_normalize_wake_mode(args.mode),
        stt_backend=args.stt_backend,
        stt_model=args.stt_model,
        tts_backend=args.tts_backend,
        tts_voice=args.tts_voice,
        silence_rms_threshold=_silence_threshold_from_args(args),
    )
    return BrainConfig(
        robot_name=args.wake_word,
        cloud_available=not args.offline,
        database_path=Path(args.db),
        voice=voice_cfg,
        llm=build_llm_config_from_args(args),
        assistant=_assistant_config_from_args(args),
    )


def _parse_camera_device(value: str | int) -> str | int:
    if isinstance(value, int):
        return value
    stripped = value.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def build_poc_config_from_args(args: argparse.Namespace) -> BrainConfig:
    voice_cfg = VoiceConfig(
        input_device=args.audio_device,
        wake_mode=_normalize_wake_mode(args.mode),
        stt_backend=args.stt_backend,
        stt_model=args.stt_model,
        tts_backend=args.tts_backend,
        tts_voice=args.tts_voice,
        silence_rms_threshold=_silence_threshold_from_args(args),
    )
    vision_cfg = VisionConfig(
        camera_device=_parse_camera_device(args.camera_device),
        vlm_enabled=bool(args.vlm),
        vlm_model=args.vlm_model,
    )
    return BrainConfig(
        robot_name=args.wake_word,
        cloud_available=not args.offline,
        database_path=Path(args.db),
        voice=voice_cfg,
        vision=vision_cfg,
        llm=build_llm_config_from_args(args),
        assistant=_assistant_config_from_args(args),
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        config = build_demo_config_from_args(args)
        brain, adapter = build_brain(config=config)
        return run_demo(brain, adapter)
    if args.command == "dashboard":
        brain, _ = build_brain(database_path=Path(args.db))
        run_dashboard(brain, args.host, args.port)
        return 0
    if args.command == "voice":
        config = build_voice_config_from_args(args)
        brain, _adapter = build_brain(config=config)
        capture = SoundDeviceAudioCapture(config.voice, duration_seconds=args.duration)
        stt = create_stt(
            config.voice,
            whisper_cpp_binary=args.whisper_cpp_binary,
            whisper_cpp_model=args.whisper_cpp_model,
        )
        tts = create_tts(
            config.voice,
            piper_binary=args.piper_binary,
            piper_model=args.piper_model,
        )
        return run_voice(
            brain,
            capture,
            stt,
            tts,
            max_turns=args.max_turns,
            debug_audio=bool(args.debug_audio),
        )
    if args.command == "poc":
        config = build_poc_config_from_args(args)
        return run_poc(
            config=config,
            sim_vision=bool(args.sim_vision),
            enable_dashboard=not bool(args.no_dashboard),
            dashboard_host=args.host,
            dashboard_port=args.port,
            nav_tick_hz=args.nav_tick_hz,
            audio_duration_seconds=args.duration,
            whisper_cpp_binary=args.whisper_cpp_binary,
            whisper_cpp_model=args.whisper_cpp_model,
            piper_binary=args.piper_binary,
            piper_model=args.piper_model,
            max_turns=args.max_turns,
            debug_audio=bool(args.debug_audio),
        )
    return 1


def run_voice(
    brain: BrainService,
    capture: AudioCapture,
    stt: SpeechToText,
    tts: TextToSpeech,
    *,
    max_turns: int | None = None,
    debug_audio: bool = False,
) -> int:
    loop = VoiceLoop(brain=brain, capture=capture, stt=stt, tts=tts, debug_audio=debug_audio)
    print(
        f"Panther X Brain voice loop "
        f"[mode={brain.config.voice.wake_mode} stt={brain.config.voice.stt_backend} "
        f"tts={brain.config.voice.tts_backend} llm={'on' if brain.config.llm.enabled else 'off'}]"
    )

    def _print_turn(turn: VoiceTurnResult) -> None:
        if turn.ignored:
            if turn.transcript:
                print(f"[ignored] {turn.transcript}")
            return
        print(f"Heard: {turn.transcript}")
        if turn.response is not None:
            state = turn.response.state
            print(turn.response.spoken_response)
            print(
                f"[mode={state.mode.value} battery={state.battery_percent:.1f}% "
                f"behavior={state.active_behavior or 'none'} fault={state.fault_state or 'none'}]"
            )

    return loop.run(max_turns=max_turns, on_turn=_print_turn)


def run_demo(brain: BrainService, adapter: SimRobotAdapter) -> int:
    print("Panther X Brain demo")
    print("Type commands like 'Panther, follow me' or local controls like 'fault on', 'manual on', 'battery 10', 'status', 'quit'.")
    while True:
        try:
            utterance = input("> ").strip()
        except EOFError:
            print()
            return 0
        if utterance in {"quit", "exit"}:
            return 0
        if not utterance:
            continue

        if utterance.startswith("fault "):
            value = utterance.split(" ", 1)[1]
            adapter.inject_fault(None if value == "off" else "simulated fault")
            print(f"fault_state={adapter.get_state().fault_state or 'none'}")
            continue
        if utterance.startswith("manual "):
            value = utterance.split(" ", 1)[1]
            adapter.set_manual_override(value == "on")
            print(f"manual_override={adapter.get_state().manual_override}")
            continue
        if utterance.startswith("battery "):
            percent = float(utterance.split(" ", 1)[1])
            adapter.set_battery_percent(percent)
            print(f"battery={adapter.get_state().battery_percent:.1f}%")
            continue
        if utterance == "estop":
            result = adapter.emergency_stop()
            print(result.message)
            continue

        response = brain.handle_utterance(utterance)
        print(response.spoken_response)
        print(
            f"[mode={response.state.mode.value} battery={response.state.battery_percent:.1f}% "
            f"behavior={response.state.active_behavior or 'none'} fault={response.state.fault_state or 'none'}]"
        )
