from __future__ import annotations

import importlib
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .assistant.tools import validate_schema_arguments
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
class AssistantToolCall:
    """Validated call to an extensible AssistantTool from ToolRegistry."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PlannerContext:
    utterance: str
    robot_state: RobotState
    scene: SceneState | None = None
    recent_turns: tuple[ConversationTurn, ...] = ()
    last_task: str | None = None
    robot_name: str = "Panther"
    extra_tool_schemas: tuple[dict[str, Any], ...] = ()
    conversation_summary: str | None = None
    persona_style: str = "jarvis"


@dataclass(frozen=True, slots=True)
class PlannerDecision:
    tool_call: ToolCall | None = None
    raw_text: str | None = None
    backend: str = ""
    assistant_tool_call: AssistantToolCall | None = None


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
            "description": "Immediately stop all robot motion.",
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

_CORE_TOOL_VALUES: frozenset[str] = frozenset(item.value for item in ToolName)


def get_tool_schemas(
    extra_schemas: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Return a mutable copy of the 6 core tool schemas plus any extra assistant schemas."""
    schemas = [dict(schema) for schema in TOOL_SCHEMAS]
    schemas.extend(dict(schema) for schema in extra_schemas)
    return schemas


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


def _index_extra_schemas(
    extra_schemas: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for entry in extra_schemas:
        fn = entry.get("function")
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        params = fn.get("parameters")
        if isinstance(name, str) and name.strip() and isinstance(params, dict):
            indexed[name.strip()] = params
    return indexed


def validate_any_tool_call(
    name: Any,
    arguments: Any,
    extra_schemas: Sequence[dict[str, Any]] = (),
) -> tuple[ToolCall | None, AssistantToolCall | None]:
    """Validate either one of the 6 core ToolName tools or an available AssistantTool."""
    if not isinstance(name, str) or not name.strip():
        raise InvalidToolCallError(f"Tool name must be a non-empty string, got {name!r}.")
    clean_name = name.strip()
    if clean_name in _CORE_TOOL_VALUES:
        return validate_tool_call(clean_name, arguments), None

    indexed = _index_extra_schemas(extra_schemas)
    if clean_name not in indexed:
        raise InvalidToolCallError(f"Unknown tool name: {name!r}.")
    try:
        clean_args = validate_schema_arguments(clean_name, indexed[clean_name], arguments)
    except ValueError as exc:
        raise InvalidToolCallError(str(exc)) from exc
    return None, AssistantToolCall(name=clean_name, arguments=clean_args)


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


def _any_tool_call_from_json_value(
    value: Any,
    extra_schemas: Sequence[dict[str, Any]] = (),
) -> tuple[ToolCall | None, AssistantToolCall | None] | None:
    """Convert a decoded JSON value into a strictly validated core or assistant tool call."""
    if isinstance(value, list):
        for item in value:
            found = _any_tool_call_from_json_value(item, extra_schemas)
            if found is not None:
                return found
        return None
    if not isinstance(value, dict):
        return None
    if "function" in value:
        fn = value["function"]
        if isinstance(fn, dict):
            return validate_any_tool_call(
                fn.get("name"),
                fn.get("arguments", fn.get("args")),
                extra_schemas,
            )
        if isinstance(fn, str):
            return validate_any_tool_call(
                fn,
                value.get("arguments", value.get("args", {})),
                extra_schemas,
            )
        return None
    if "name" in value or "tool" in value:
        tool_name = value.get("name", value.get("tool"))
        arguments = value.get("arguments", value.get("args", {}))
        return validate_any_tool_call(tool_name, arguments, extra_schemas)
    if "tool_calls" in value:
        return _any_tool_call_from_json_value(value["tool_calls"], extra_schemas)
    return None


def _extract_json_any_tool_call(
    text: str,
    extra_schemas: Sequence[dict[str, Any]] = (),
) -> tuple[ToolCall | None, AssistantToolCall | None] | None:
    """Attempt to parse a JSON tool-call object from plain model text."""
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
            found = _any_tool_call_from_json_value(whole, extra_schemas)
            if found is not None:
                return found
            continue
        for obj_text in _iter_json_objects(candidate):
            try:
                obj = json.loads(obj_text)
            except ValueError:
                continue
            found = _any_tool_call_from_json_value(obj, extra_schemas)
            if found is not None:
                return found
    return None


def _extract_json_tool_call(text: str) -> ToolCall | None:
    """Backward-compatible wrapper returning a validated core ToolCall."""
    found = _extract_json_any_tool_call(text, ())
    if found is None:
        return None
    return found[0]


def build_planner_messages(context: PlannerContext) -> list[dict[str, str]]:
    """Build compact chat messages for local LLM tool-calling inference."""
    state = context.robot_state
    scene_summary = summarize_scene(context.scene)
    last_task = context.last_task or "none"
    fault = state.fault_state or "none"

    if context.persona_style == "jarvis":
        persona = (
            f"You are {context.robot_name}, a warm, polite, concise, lightly witty, "
            "loyal home assistant with four legs — Jarvis in a Panther X quadruped robot. "
            "Keep spoken replies brief (1-2 natural sentences) and helpful."
        )
    else:
        persona = f"You are {context.robot_name}, the local AI brain for a Panther X quadruped robot."

    extra_names: list[str] = []
    for entry in context.extra_tool_schemas:
        fn = entry.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            extra_names.append(fn["name"])

    allowed_list = "speak, look_for, navigate_to, patrol, stop, describe_scene"
    if extra_names:
        allowed_list = f"{allowed_list}, {', '.join(extra_names)}"

    extra_guide = ""
    if extra_names:
        extra_guide = (
            "- time/date, timers, reminders, notes, or smart-home queries -> "
            f"use the matching assistant tool ({', '.join(extra_names)})\n"
        )

    summary_line = ""
    if context.conversation_summary:
        summary_line = f"\nEarlier conversation summary: {context.conversation_summary}"

    system_prompt = (
        f"{persona} "
        "You must respond with exactly one tool call chosen from the allowed tools "
        f"({allowed_list}). "
        "Never invent tools or free-form motor commands, and never answer in plain text.\n"
        "Tool selection guide:\n"
        "- 'what do you see', 'what can you see', 'describe the room/scene' -> describe_scene\n"
        "- 'find X', 'look for X', 'where is X', 'do you see X' -> look_for with object=X\n"
        "- 'go to X', 'move to X', 'navigate to X' -> navigate_to with target=X\n"
        "- 'patrol', 'patrol the area' -> patrol\n"
        "- 'stop', 'freeze', 'halt' -> stop\n"
        f"{extra_guide}"
        "- greetings, small talk, and other questions -> speak with a short text reply\n"
        'If you cannot use the tool_calls field, reply with only this JSON: '
        '{"name": "<tool>", "arguments": {...}}\n'
        f"Robot state: mode={state.mode.value}, battery={state.battery_percent:.1f}%, "
        f"fault={fault}, manual_override={state.manual_override}, last_task={last_task}.\n"
        f"Live scene: {scene_summary}{summary_line}"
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
            "tools": get_tool_schemas(context.extra_tool_schemas),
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
            core_call, asst_call = validate_any_tool_call(
                fn.get("name"),
                fn.get("arguments"),
                context.extra_tool_schemas,
            )
            return PlannerDecision(
                tool_call=core_call,
                assistant_tool_call=asst_call,
                raw_text=raw_text,
                backend="ollama",
            )

        if raw_text is not None:
            extracted = _extract_json_any_tool_call(raw_text, context.extra_tool_schemas)
            if extracted is not None:
                core_call, asst_call = extracted
                return PlannerDecision(
                    tool_call=core_call,
                    assistant_tool_call=asst_call,
                    raw_text=raw_text,
                    backend="ollama",
                )

        raise InvalidToolCallError("Ollama response did not contain a valid tool call.")


class MlxPlanner:
    """Optional Apple Silicon MLX local planner (lazy-imports mlx_lm)."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        importer: Callable[[str], Any] = importlib.import_module,
        generator: MlxGenerator | None = None,
    ) -> None:
        self.config = config or LLMConfig(enabled=True, backend="mlx")
        self._importer = importer
        self._generator = generator
        self._loaded: tuple[Any, Any, Any] | None = None

    def _ensure_loaded(self) -> tuple[Any, Any, Any]:
        if self._loaded is None:
            try:
                mlx_lm = self._importer("mlx_lm")
            except ImportError as exc:
                raise PlannerError(
                    "MLX planner requires optional 'mlx-lm' package on Apple Silicon."
                ) from exc
            model, tokenizer = mlx_lm.load(self.config.model)
            self._loaded = (mlx_lm, model, tokenizer)
        return self._loaded

    def _format_prompt(self, context: PlannerContext) -> str:
        messages = build_planner_messages(context)
        schema_json = json.dumps(get_tool_schemas(context.extra_tool_schemas))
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

        extracted = _extract_json_any_tool_call(raw_text, context.extra_tool_schemas)
        if extracted is None:
            raise InvalidToolCallError("MLX response did not contain a valid JSON tool call.")
        core_call, asst_call = extracted
        return PlannerDecision(
            tool_call=core_call,
            assistant_tool_call=asst_call,
            raw_text=raw_text,
            backend="mlx",
        )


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
