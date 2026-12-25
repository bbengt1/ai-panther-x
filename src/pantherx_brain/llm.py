from __future__ import annotations

import importlib
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from .config import LLMConfig
from .memory import ConversationTurn
from .models import RobotState, ToolCall, ToolName
from .perception import SceneState

# Transport signature: (url, json_body_bytes, timeout_seconds) -> response bytes.
HttpTransport = Callable[[str, bytes, float], bytes]

# Optional callable used by MlxPlanner for testing or custom generation.
MlxGenerator = Callable[[str, int], str]


class PlannerError(RuntimeError):
    """Raised when the local LLM planner cannot produce a decision."""


class InvalidToolCallError(PlannerError):
    """Raised when the model returns an unknown tool name or invalid arguments."""


@dataclass(frozen=True, slots=True)
class PlannerContext:
    utterance: str
    robot_state: RobotState
    scene: SceneState | None = None
    recent_turns: tuple[ConversationTurn, ...] = ()
    last_task: str | None = None
    robot_name: str = "Panther"


@dataclass(frozen=True, slots=True)
class PlannerDecision:
    tool_call: ToolCall
    raw_text: str | None = None
    backend: str = ""


class BrainPlanner(Protocol):
    """Local language-model planner that maps an utterance and context to a ToolCall."""

    def plan(self, context: PlannerContext) -> PlannerDecision: ...


TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": ToolName.SPEAK.value,
            "description": "Speak a short reply to the operator without moving the robot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Short spoken response to say out loud.",
                    }
                },
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ToolName.LOOK_FOR.value,
            "description": "Check the live scene state for a specific object class or label.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object": {
                        "type": "string",
                        "description": "Object class or label to look for (e.g. 'person', 'mug', 'dog').",
                    }
                },
                "required": ["object"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ToolName.NAVIGATE_TO.value,
            "description": "Navigate the robot to a named waypoint or target.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Waypoint or destination name (e.g. 'kitchen', 'dock').",
                    }
                },
                "required": ["target"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ToolName.PATROL.value,
            "description": "Start patrolling an area or default patrol route.",
            "parameters": {
                "type": "object",
                "properties": {
                    "area": {
                        "type": "string",
                        "description": "Optional area or route label to patrol.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ToolName.STOP.value,
            "description": "Immediately stop the robot.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ToolName.DESCRIBE_SCENE.value,
            "description": "Summarize what is currently visible in the scene.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Optional specific question about the current scene.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
)

_ALLOWED_ARGS: dict[ToolName, frozenset[str]] = {
    ToolName.SPEAK: frozenset({"text"}),
    ToolName.LOOK_FOR: frozenset({"object"}),
    ToolName.NAVIGATE_TO: frozenset({"target"}),
    ToolName.PATROL: frozenset({"area"}),
    ToolName.STOP: frozenset(),
    ToolName.DESCRIBE_SCENE: frozenset({"prompt"}),
}

_REQUIRED_ARGS: dict[ToolName, frozenset[str]] = {
    ToolName.SPEAK: frozenset({"text"}),
    ToolName.LOOK_FOR: frozenset({"object"}),
    ToolName.NAVIGATE_TO: frozenset({"target"}),
    ToolName.PATROL: frozenset(),
    ToolName.STOP: frozenset(),
    ToolName.DESCRIBE_SCENE: frozenset(),
}


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return a mutable copy of the 6 structured tool schemas for LLM tool calling."""
    return [dict(schema) for schema in TOOL_SCHEMAS]


def summarize_scene(scene: SceneState | None) -> str:
    """Produce a concise spoken summary from a structured SceneState."""
    if scene is None or not scene.detections:
        return "I do not see any objects right now."
    ordered = sorted(scene.detections, key=lambda det: det.confidence, reverse=True)
    parts = [
        f"{det.label} ({det.bearing.value}, {det.proximity.value})"
        for det in ordered[:5]
    ]
    if len(parts) == 1:
        return f"I see {parts[0]}."
    if len(parts) == 2:
        return f"I see {parts[0]} and {parts[1]}."
    return f"I see {', '.join(parts[:-1])}, and {parts[-1]}."


def validate_tool_call(name: Any, arguments: Any) -> ToolCall:
    """Strictly validate a model tool call against the 6 allowed ToolName schemas.

    Never allows unknown tool names, free-form motor commands, missing required
    arguments, wrong argument types, or unexpected extra keys.
    """
    if not isinstance(name, str) or not name.strip():
        raise InvalidToolCallError(f"Tool name must be a non-empty string, got {name!r}.")
    try:
        tool_name = ToolName(name.strip())
    except ValueError as exc:
        raise InvalidToolCallError(f"Unknown tool name: {name!r}.") from exc

    parsed_args: dict[str, Any]
    if arguments is None:
        parsed_args = {}
    elif isinstance(arguments, str):
        stripped = arguments.strip()
        if not stripped:
            parsed_args = {}
        else:
            try:
                loaded = json.loads(stripped)
            except ValueError as exc:
                raise InvalidToolCallError(
                    f"Tool {tool_name.value!r} arguments must be valid JSON object: {exc}"
                ) from exc
            if not isinstance(loaded, dict):
                raise InvalidToolCallError(
                    f"Tool {tool_name.value!r} arguments must decode to an object."
                )
            parsed_args = loaded
    elif isinstance(arguments, dict):
        parsed_args = dict(arguments)
    else:
        raise InvalidToolCallError(
            f"Tool {tool_name.value!r} arguments must be a dict, got {type(arguments).__name__}."
        )

    allowed = _ALLOWED_ARGS[tool_name]
    unknown_keys = set(parsed_args.keys()) - allowed
    if unknown_keys:
        raise InvalidToolCallError(
            f"Tool {tool_name.value!r} received unexpected arguments: {sorted(unknown_keys)}."
        )

    required = _REQUIRED_ARGS[tool_name]
    clean_args: dict[str, Any] = {}
    for key in required:
        val = parsed_args.get(key)
        if not isinstance(val, str) or not val.strip():
            raise InvalidToolCallError(
                f"Tool {tool_name.value!r} requires non-empty string argument {key!r}."
            )
        clean_args[key] = val.strip()

    for key in allowed - required:
        if key in parsed_args and parsed_args[key] is not None:
            val = parsed_args[key]
            if not isinstance(val, str):
                raise InvalidToolCallError(
                    f"Tool {tool_name.value!r} argument {key!r} must be a string."
                )
            stripped_val = val.strip()
            if stripped_val:
                clean_args[key] = stripped_val

    return ToolCall(name=tool_name, arguments=clean_args)


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```[ \t]*[A-Za-z0-9_-]*[ \t]*\r?\n?(.*?)```", re.DOTALL)


def _iter_json_objects(text: str) -> list[str]:
    """Return top-level balanced `{...}` substrings, ignoring braces inside JSON strings."""
    objects: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"' and depth > 0:
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start != -1:
                objects.append(text[start : index + 1])
                start = -1
    return objects


def _tool_call_from_json_value(value: Any) -> ToolCall | None:
    """Convert a decoded JSON value into a strictly validated ToolCall, if it looks like one."""
    if isinstance(value, list):
        for item in value:
            found = _tool_call_from_json_value(item)
            if found is not None:
                return found
        return None
    if not isinstance(value, dict):
        return None
    if "function" in value:
        fn = value["function"]
        if isinstance(fn, dict):
            return validate_tool_call(fn.get("name"), fn.get("arguments", fn.get("args")))
        if isinstance(fn, str):
            return validate_tool_call(fn, value.get("arguments", value.get("args", {})))
        return None
    if "name" in value or "tool" in value:
        tool_name = value.get("name", value.get("tool"))
        arguments = value.get("arguments", value.get("args", {}))
        return validate_tool_call(tool_name, arguments)
    if "tool_calls" in value:
        return _tool_call_from_json_value(value["tool_calls"])
    return None


def _extract_json_tool_call(text: str) -> ToolCall | None:
    """Attempt to parse a JSON tool-call object from plain model text.

    Handles Qwen-style `<tool_call>{...}</tool_call>` blocks, fenced
    ```json ... ``` blocks, raw JSON objects, and JSON embedded in prose.
    Supported shapes: `{"name"|"tool": ..., "arguments"|"args": ...}` and
    `{"function": {"name": ..., "arguments": ...}}`. Raises
    InvalidToolCallError when a tool-call-shaped object fails strict validation.
    """
    stripped = text.strip()
    if not stripped:
        return None

    candidates: list[str] = []
    candidates.extend(match.strip() for match in _TOOL_CALL_TAG_RE.findall(stripped))
    candidates.extend(match.strip() for match in _CODE_FENCE_RE.findall(stripped))
    candidates.append(stripped)

    for candidate in candidates:
        if not candidate:
            continue
        try:
            whole = json.loads(candidate)
        except ValueError:
            whole = None
        if whole is not None:
            found = _tool_call_from_json_value(whole)
            if found is not None:
                return found
            continue
        for obj_text in _iter_json_objects(candidate):
            try:
                obj = json.loads(obj_text)
            except ValueError:
                continue
            found = _tool_call_from_json_value(obj)
            if found is not None:
                return found
    return None


def build_planner_messages(context: PlannerContext) -> list[dict[str, str]]:
    """Build compact chat messages for local LLM tool-calling inference."""
    state = context.robot_state
    scene_summary = summarize_scene(context.scene)
    last_task = context.last_task or "none"
    fault = state.fault_state or "none"

    system_prompt = (
        f"You are {context.robot_name}, the local AI brain for a Panther X quadruped robot. "
        "You must respond with exactly one tool call chosen from the allowed tools "
        "(speak, look_for, navigate_to, patrol, stop, describe_scene). "
        "Never invent tools or free-form motor commands, and never answer in plain text.\n"
        "Tool selection guide:\n"
        "- 'what do you see', 'what can you see', 'describe the room/scene' -> describe_scene\n"
        "- 'find X', 'look for X', 'where is X', 'do you see X' -> look_for with object=X\n"
        "- 'go to X', 'move to X', 'navigate to X' -> navigate_to with target=X\n"
        "- 'patrol', 'patrol the area' -> patrol\n"
        "- 'stop', 'freeze', 'halt' -> stop\n"
        "- greetings, small talk, and other questions -> speak with a short text reply\n"
        'If you cannot use the tool_calls field, reply with only this JSON: '
        '{"name": "<tool>", "arguments": {...}}\n'
        f"Robot state: mode={state.mode.value}, battery={state.battery_percent:.1f}%, "
        f"fault={fault}, manual_override={state.manual_override}, last_task={last_task}.\n"
        f"Live scene: {scene_summary}"
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for turn in context.recent_turns:
        messages.append({"role": "user", "content": turn.utterance})
        messages.append({"role": "assistant", "content": turn.response})
    messages.append({"role": "user", "content": context.utterance})
    return messages


def urllib_transport(url: str, body: bytes, timeout: float) -> bytes:
    """Default stdlib HTTP transport (zero third-party dependencies)."""
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data: bytes = response.read()
            return data
    except urllib.error.HTTPError as exc:
        raise PlannerError(f"Ollama returned HTTP {exc.code} for {url}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PlannerError(f"Could not reach local Ollama at {url}: {exc}") from exc


class OllamaPlanner:
    """Local LLM planner talking to Ollama /api/chat over stdlib urllib.request."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        transport: HttpTransport | None = None,
    ) -> None:
        self.config = config or LLMConfig(enabled=True)
        self.base_url = self.config.base_url.rstrip("/")
        self._transport = transport or urllib_transport

    def plan(self, context: PlannerContext) -> PlannerDecision:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": build_planner_messages(context),
            "tools": get_tool_schemas(),
            "stream": False,
            "options": {"num_predict": self.config.max_tokens},
        }
        url = f"{self.base_url}/api/chat"
        raw = self._transport(
            url,
            json.dumps(payload).encode("utf-8"),
            self.config.timeout_seconds,
        )
        try:
            parsed = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise PlannerError(f"Invalid JSON response from Ollama: {exc}") from exc

        if not isinstance(parsed, dict):
            raise PlannerError("Unexpected response shape from Ollama.")
        if "error" in parsed:
            raise PlannerError(f"Ollama error: {parsed['error']}")

        message = parsed.get("message")
        if not isinstance(message, dict):
            raise PlannerError("Ollama response missing 'message' object.")

        content = message.get("content")
        raw_text = content if isinstance(content, str) else None

        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            first = tool_calls[0]
            if not isinstance(first, dict):
                raise InvalidToolCallError("Malformed tool_calls entry from Ollama.")
            fn = first.get("function")
            if not isinstance(fn, dict):
                raise InvalidToolCallError("Malformed tool_calls.function entry from Ollama.")
            tool_call = validate_tool_call(fn.get("name"), fn.get("arguments"))
            return PlannerDecision(tool_call=tool_call, raw_text=raw_text, backend="ollama")

        if raw_text is not None:
            extracted = _extract_json_tool_call(raw_text)
            if extracted is not None:
                return PlannerDecision(tool_call=extracted, raw_text=raw_text, backend="ollama")

        raise InvalidToolCallError("Ollama response did not contain a valid tool call.")


class MlxPlanner:
    """Optional local MLX planner (lazy-imports mlx_lm only when plan() runs)."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        generator: MlxGenerator | None = None,
    ) -> None:
        self.config = config or LLMConfig(enabled=True, backend="mlx")
        self._generator = generator
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any, Any]:
        try:
            mlx_lm = importlib.import_module("mlx_lm")
        except ImportError as exc:
            raise PlannerError(
                "MLX backend requires optional 'mlx-lm' package on Apple Silicon."
            ) from exc
        if self._model is None or self._tokenizer is None:
            self._model, self._tokenizer = mlx_lm.load(self.config.model)
        return mlx_lm, self._model, self._tokenizer

    def _format_prompt(self, context: PlannerContext) -> str:
        messages = build_planner_messages(context)
        schema_json = json.dumps(get_tool_schemas())
        lines = [
            f"Allowed tool schemas: {schema_json}",
            'Respond ONLY with a JSON object: {"name": "<tool>", "arguments": {...}}',
        ]
        for msg in messages:
            lines.append(f"{msg['role'].upper()}: {msg['content']}")
        lines.append("ASSISTANT:")
        return "\n".join(lines)

    def plan(self, context: PlannerContext) -> PlannerDecision:
        prompt = self._format_prompt(context)
        if self._generator is not None:
            raw_text = self._generator(prompt, self.config.max_tokens)
        else:
            mlx_lm, model, tokenizer = self._ensure_loaded()
            try:
                raw_text = str(
                    mlx_lm.generate(
                        model,
                        tokenizer,
                        prompt=prompt,
                        max_tokens=self.config.max_tokens,
                    )
                )
            except Exception as exc:
                raise PlannerError(f"MLX generation failed: {exc}") from exc

        tool_call = _extract_json_tool_call(raw_text)
        if tool_call is None:
            raise InvalidToolCallError("MLX response did not contain a valid JSON tool call.")
        return PlannerDecision(tool_call=tool_call, raw_text=raw_text, backend="mlx")


def create_planner(
    config: LLMConfig | None = None,
    *,
    transport: HttpTransport | None = None,
) -> BrainPlanner | None:
    """Create a local BrainPlanner when LLMConfig.enabled is True, else return None."""
    cfg = config or LLMConfig()
    if not cfg.enabled:
        return None
    backend = cfg.backend.strip().lower()
    if backend == "ollama":
        return OllamaPlanner(cfg, transport=transport)
    if backend == "mlx":
        return MlxPlanner(cfg)
    raise ValueError(f"Unsupported LLM backend: {cfg.backend!r}")
