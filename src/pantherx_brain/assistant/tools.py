from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from ..models import ToolName

RiskLevel = Literal["read", "write", "confirm"]

_CORE_TOOL_NAMES: frozenset[str] = frozenset(item.value for item in ToolName)

_AFFIRMATIVE_REPLIES: frozenset[str] = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "confirm",
        "confirmed",
        "do it",
        "go ahead",
        "proceed",
        "yes please",
        "please do",
        "affirmative",
        "sure",
    }
)

_NEGATIVE_REPLIES: frozenset[str] = frozenset(
    {
        "no",
        "nope",
        "nah",
        "cancel",
        "cancel that",
        "never mind",
        "nevermind",
        "abort",
        "don't",
        "dont",
        "do not",
        "negative",
    }
)


@dataclass(frozen=True, slots=True)
class ToolResult:
    ok: bool
    spoken: str
    data: dict[str, Any] = field(default_factory=dict)


class AssistantTool(Protocol):
    name: str
    description: str
    parameters: dict[str, Any]
    risk_level: RiskLevel

    def is_available(self) -> bool: ...
    def run(self, arguments: dict[str, Any]) -> ToolResult: ...


@dataclass(frozen=True, slots=True)
class PendingConfirmation:
    tool_name: str
    arguments: dict[str, Any]
    summary: str
    created_at_monotonic: float
    expires_at_monotonic: float


def validate_schema_arguments(
    tool_name: str,
    schema: dict[str, Any],
    arguments: Any,
) -> dict[str, Any]:
    """Validate tool arguments against a JSON-schema object definition."""
    parsed: dict[str, Any]
    if arguments is None:
        parsed = {}
    elif isinstance(arguments, str):
        stripped = arguments.strip()
        if not stripped:
            parsed = {}
        else:
            try:
                loaded = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"Tool {tool_name!r} arguments must be a valid JSON object: {exc}"
                ) from exc
            if not isinstance(loaded, dict):
                raise ValueError(f"Tool {tool_name!r} arguments must decode to an object.")
            parsed = loaded
    elif isinstance(arguments, dict):
        parsed = dict(arguments)
    else:
        raise ValueError(
            f"Tool {tool_name!r} arguments must be a dict, got {type(arguments).__name__}."
        )

    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        properties = {}
    required = schema.get("required", [])
    if not isinstance(required, list):
        required = []
    additional_allowed = schema.get("additionalProperties", False)

    if additional_allowed is False:
        unknown = set(parsed.keys()) - set(properties.keys())
        if unknown:
            raise ValueError(
                f"Tool {tool_name!r} received unexpected arguments: {sorted(unknown)}."
            )

    clean: dict[str, Any] = {}
    for key in required:
        if key not in parsed or parsed[key] is None:
            raise ValueError(f"Tool {tool_name!r} requires argument {key!r}.")

    for key, value in parsed.items():
        if value is None:
            if key in required:
                raise ValueError(f"Tool {tool_name!r} requires argument {key!r}.")
            continue
        prop_spec = properties.get(key)
        if isinstance(prop_spec, dict):
            expected_type = prop_spec.get("type")
            coerced = _validate_value_type(tool_name, key, value, expected_type, key in required)
            if coerced is not None:
                clean[key] = coerced
        else:
            clean[key] = value

    return clean


def _validate_value_type(
    tool_name: str,
    key: str,
    value: Any,
    expected_type: Any,
    is_required: bool,
) -> Any:
    if expected_type == "string":
        if not isinstance(value, str):
            raise ValueError(f"Tool {tool_name!r} argument {key!r} must be a string.")
        stripped = value.strip()
        if is_required and not stripped:
            raise ValueError(f"Tool {tool_name!r} requires non-empty string argument {key!r}.")
        return stripped if stripped else None
    if expected_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Tool {tool_name!r} argument {key!r} must be an integer.")
        return value
    if expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Tool {tool_name!r} argument {key!r} must be a number.")
        return float(value)
    if expected_type == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"Tool {tool_name!r} argument {key!r} must be a boolean.")
        return value
    if expected_type == "array":
        if not isinstance(value, list):
            raise ValueError(f"Tool {tool_name!r} argument {key!r} must be a list.")
        return list(value)
    if expected_type == "object":
        if not isinstance(value, dict):
            raise ValueError(f"Tool {tool_name!r} argument {key!r} must be an object.")
        return dict(value)
    return value


def _normalize_reply(utterance: str, robot_name: str = "Panther") -> str:
    text = utterance.strip().lower()
    wake_comma = f"{robot_name.lower()},"
    if text.startswith(wake_comma):
        text = text[len(wake_comma) :].strip()
    elif text.startswith(robot_name.lower()):
        remainder = text[len(robot_name) :]
        if not remainder or remainder[0] in {" ", ",", ":", "!"}:
            text = remainder.strip(" ,:!")
    return text.rstrip(".!?").strip()


class ToolRegistry:
    """Registry for extensible AssistantTool plugins with risk-level gating."""

    def __init__(
        self,
        *,
        confirmation_timeout_seconds: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
        robot_name: str = "Panther",
    ) -> None:
        if confirmation_timeout_seconds <= 0:
            raise ValueError("confirmation_timeout_seconds must be > 0.")
        self._tools: dict[str, AssistantTool] = {}
        self._confirmation_timeout_seconds = confirmation_timeout_seconds
        self._clock = clock
        self._robot_name = robot_name
        self._lock = threading.Lock()
        self._pending: PendingConfirmation | None = None

    def register(self, tool: AssistantTool) -> None:
        name = tool.name.strip()
        if not name:
            raise ValueError("AssistantTool name must be non-empty.")
        if name in _CORE_TOOL_NAMES:
            raise ValueError(
                f"AssistantTool name {name!r} conflicts with a core robot ToolName."
            )
        if tool.risk_level not in {"read", "write", "confirm"}:
            raise ValueError(f"Unsupported risk_level {tool.risk_level!r} for tool {name!r}.")
        with self._lock:
            self._tools[name] = tool

    def get(self, name: str) -> AssistantTool | None:
        with self._lock:
            return self._tools.get(name.strip())

    def list_tools(self, *, available_only: bool = True) -> list[AssistantTool]:
        with self._lock:
            tools = list(self._tools.values())
        if available_only:
            return [tool for tool in tools if tool.is_available()]
        return tools

    def schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI/Ollama function schemas for currently available tools only."""
        result: list[dict[str, Any]] = []
        for tool in self.list_tools(available_only=True):
            result.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": dict(tool.parameters),
                    },
                }
            )
        return result

    def pending_confirmation(self) -> PendingConfirmation | None:
        """Return the active pending confirmation, clearing it if expired."""
        with self._lock:
            if self._pending is None:
                return None
            if self._clock() > self._pending.expires_at_monotonic:
                self._pending = None
                return None
            return self._pending

    def clear_pending_confirmation(self) -> bool:
        """Immediately cancel any pending confirmation. Returns True if one existed."""
        with self._lock:
            had_pending = self._pending is not None
            self._pending = None
            return had_pending

    def _build_confirmation_summary(self, tool: AssistantTool, arguments: dict[str, Any]) -> str:
        formatter = getattr(tool, "confirmation_summary", None)
        if callable(formatter):
            try:
                text = str(formatter(arguments)).strip()
                if text:
                    return text
            except Exception:
                pass
        return tool.description.rstrip(".")

    def invoke(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            return ToolResult(
                ok=False,
                spoken=f"I do not have a tool named {name}.",
                data={"error": "unknown_tool"},
            )
        if not tool.is_available():
            return ToolResult(
                ok=False,
                spoken=f"{tool.name.replace('_', ' ')} is not configured right now.",
                data={"error": "unavailable", "tool": tool.name},
            )
        try:
            clean_args = validate_schema_arguments(tool.name, tool.parameters, arguments or {})
        except ValueError as exc:
            return ToolResult(
                ok=False,
                spoken=f"I could not run {tool.name.replace('_', ' ')}: {exc}",
                data={"error": "invalid_arguments", "tool": tool.name},
            )

        if tool.risk_level == "confirm":
            now = self._clock()
            summary = self._build_confirmation_summary(tool, clean_args)
            pending = PendingConfirmation(
                tool_name=tool.name,
                arguments=clean_args,
                summary=summary,
                created_at_monotonic=now,
                expires_at_monotonic=now + self._confirmation_timeout_seconds,
            )
            with self._lock:
                self._pending = pending
            return ToolResult(
                ok=True,
                spoken=f"{summary}? Say yes to confirm.",
                data={
                    "pending_confirmation": True,
                    "tool": tool.name,
                    "summary": summary,
                    "expires_in_seconds": self._confirmation_timeout_seconds,
                },
            )

        return self._execute_tool(tool, clean_args)

    def handle_confirmation_reply(self, utterance: str) -> ToolResult | None:
        """Process a follow-up utterance against any pending confirmation.

        - Explicit affirmative within timeout -> executes the pending tool.
        - Explicit negative within timeout -> cancels and returns a spoken notice.
        - Expired or unrelated utterance -> clears pending confirmation and returns None
          so the caller processes the utterance normally (confirmation never carries over).
        """
        with self._lock:
            pending = self._pending
            if pending is None:
                return None
            now = self._clock()
            if now > pending.expires_at_monotonic:
                self._pending = None
                return None
            # Consume pending confirmation regardless of outcome so it never carries over.
            self._pending = None

        normalized = _normalize_reply(utterance, robot_name=self._robot_name)
        if normalized in _AFFIRMATIVE_REPLIES:
            tool = self.get(pending.tool_name)
            if tool is None or not tool.is_available():
                return ToolResult(
                    ok=False,
                    spoken=f"{pending.tool_name.replace('_', ' ')} is no longer available.",
                    data={"error": "unavailable", "tool": pending.tool_name},
                )
            return self._execute_tool(tool, pending.arguments)

        if normalized in _NEGATIVE_REPLIES:
            return ToolResult(
                ok=True,
                spoken="Okay, cancelled.",
                data={"cancelled": True, "tool": pending.tool_name},
            )

        # Unrelated turn: confirmation was cleared above; let normal routing handle utterance.
        return None

    def _execute_tool(self, tool: AssistantTool, arguments: dict[str, Any]) -> ToolResult:
        try:
            return tool.run(arguments)
        except Exception as exc:
            return ToolResult(
                ok=False,
                spoken=f"Something went wrong running {tool.name.replace('_', ' ')}.",
                data={"error": str(exc), "tool": tool.name},
            )
