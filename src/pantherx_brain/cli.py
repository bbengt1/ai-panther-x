from __future__ import annotations

import argparse
from pathlib import Path

from .adapters.sim_adapter import SimRobotAdapter
from .brain import BrainService
from .config import BrainConfig
from .dashboard import run_dashboard
from .memory import MemoryStore
from .safety import SafetyPolicy


def build_brain(cloud_available: bool = True, database_path: Path | None = None) -> tuple[BrainService, SimRobotAdapter]:
    config = BrainConfig(cloud_available=cloud_available, database_path=database_path or Path("pantherx_brain.db"))
    adapter = SimRobotAdapter()
    memory = MemoryStore(config.database_path)
    brain = BrainService(config=config, adapter=adapter, memory=memory, safety=SafetyPolicy(config.safety))
    return brain, adapter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Panther X Brain MVP")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser("demo", help="Run the interactive simulation demo")
    demo_parser.add_argument("--offline", action="store_true", help="Disable cloud-enhanced phrase mapping")
    demo_parser.add_argument("--db", default="pantherx_brain.db", help="SQLite path for memory/event storage")

    dash_parser = subparsers.add_parser("dashboard", help="Run the local operator dashboard")
    dash_parser.add_argument("--host", default="127.0.0.1")
    dash_parser.add_argument("--port", type=int, default=8765)
    dash_parser.add_argument("--db", default="pantherx_brain.db")

    args = parser.parse_args(argv)

    if args.command == "demo":
        brain, adapter = build_brain(cloud_available=not args.offline, database_path=Path(args.db))
        return run_demo(brain, adapter)
    if args.command == "dashboard":
        brain, _ = build_brain(database_path=Path(args.db))
        run_dashboard(brain, args.host, args.port)
        return 0
    return 1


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
