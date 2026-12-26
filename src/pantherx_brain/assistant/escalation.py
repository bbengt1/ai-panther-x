from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..llm import (
    BrainPlanner,
    InvalidToolCallError,
    PlannerContext,
    PlannerDecision,
    PlannerError,
    _extract_json_any_tool_call,
    build_planner_messages,
    validate_any_tool_call,
)
from ..models import ToolName

logger = logging.getLogger(__name__)

# Signature: (url, headers, body_bytes, timeout_seconds) -> response bytes.
CloudTransport = Callable[[str, Mapping[str, str], bytes, float], bytes]

CLOUD_API_KEY_ENV_VARS: tuple[str, ...] = (
    "PANTHERX_CLOUD_LLM_API_KEY",
    "OPENAI_API_KEY",
    "XAI_API_KEY",
)
CLOUD_BASE_URL_ENV = "PANTHERX_CLOUD_LLM_BASE_URL"
CLOUD_MODEL_ENV = "PANTHERX_CLOUD_LLM_MODEL"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_XAI_BASE_URL = "https://api.x.ai/v1"
DEFAULT_CLOUD_MODEL = "gpt-4o-mini"
DEFAULT_XAI_MODEL = "grok-3-mini"

# Core tools the cloud model may never drive: motion, perception actions, and safety.
_CLOUD_FORBIDDEN_CORE: frozenset[ToolName] = frozenset(
    {
        ToolName.LOOK_FOR,
        ToolName.NAVIGATE_TO,
        ToolName.PATROL,
        ToolName.STOP,
        ToolName.DESCRIBE_SCENE,
    }
)

_EXPLICIT_CLOUD_RE = re.compile(
    r"^(?:please\s+)?(?:ask|use|check\s+with|query)\s+(?:the\s+)?cloud(?:\s+(?:llm|model|brain|ai))?"
    r"(?:\s*[:,]?\s*(?:about|for|to)?\s*)?(.*)$",
    re.IGNORECASE,
)

_MOTION_WORDS_RE = re.compile(
    r"\b(?:stop|freeze|halt|go|move|navigate|patrol|walk|follow|turn|come|sit|stand|drive)\b",
    re.IGNORECASE,
)

_QUESTION_RE = re.compile(
    r"^(?:who|what|what's|whats|why|how|when|where|which|explain|tell\s+me\s+about|describe|"
    r"compare|summarize|is|are|can|could|does|do|did|will|would|should)\b",
    re.IGNORECASE,
)


class CloudLLMError(RuntimeError):
    """Raised when the optional cloud LLM cannot answer. Messages never contain secrets."""


@dataclass(frozen=True, slots=True)
class CloudLLMSettings:
    api_key: str | None
    base_url: str
    model: str
    key_source: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


def resolve_cloud_settings(
    env: Mapping[str, str] | None = None,
    *,
    base_url: str = "",
    model: str = "",
) -> CloudLLMSettings:
    """Resolve cloud credentials from env vars. Never logs or returns the key anywhere else."""
    source = env if env is not None else os.environ
    api_key: str | None = None
    key_source: str | None = None
    for name in CLOUD_API_KEY_ENV_VARS:
        value = source.get(name, "").strip()
        if value:
            api_key = value
            key_source = name
            break
    resolved_base = (base_url or source.get(CLOUD_BASE_URL_ENV, "")).strip()
    if not resolved_base:
        resolved_base = DEFAULT_XAI_BASE_URL if key_source == "XAI_API_KEY" else DEFAULT_OPENAI_BASE_URL
    resolved_model = (model or source.get(CLOUD_MODEL_ENV, "")).strip()
    if not resolved_model:
        resolved_model = DEFAULT_XAI_MODEL if key_source == "XAI_API_KEY" else DEFAULT_CLOUD_MODEL
    return CloudLLMSettings(
        api_key=api_key,
        base_url=resolved_base.rstrip("/"),
        model=resolved_model,
        key_source=key_source,
    )


def stdlib_cloud_transport(
    url: str,
    headers: Mapping[str, str],
    body: bytes,
    timeout: float,
) -> bytes:
    """Single-shot stdlib POST. Error messages omit headers so the API key is never surfaced."""
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data: bytes = response.read()
            return data
    except urllib.error.HTTPError as exc:
        raise CloudLLMError(f"Cloud LLM returned HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise CloudLLMError(f"Cloud LLM unreachable ({type(exc).__name__})") from None


def explicit_cloud_request(utterance: str) -> str | None:
    """Return the question after an explicit 'ask the cloud ...' trigger, else None."""
    cleaned = utterance.strip().rstrip(".!?").strip()
    match = _EXPLICIT_CLOUD_RE.match(cleaned)
    if match is None:
        return None
    return match.group(1).strip(" ,:")


def looks_like_general_knowledge(utterance: str) -> bool:
    """Heuristic: a question / explanation request that is not a motion command."""
    cleaned = utterance.strip()
    if not cleaned or _MOTION_WORDS_RE.search(cleaned):
        return False
    if cleaned.endswith("?"):
        return True
    return _QUESTION_RE.match(cleaned) is not None


class CloudLLMClient:
    """OpenAI-compatible /chat/completions client over stdlib urllib.request."""

    def __init__(
        self,
        settings: CloudLLMSettings,
        *,
        timeout_seconds: float = 8.0,
        max_tokens: int = 256,
        transport: CloudTransport | None = None,
    ) -> None:
        self.settings = settings
        self.timeout_seconds = max(0.5, float(timeout_seconds))
        self.max_tokens = max_tokens
        self._transport = transport or stdlib_cloud_transport

    def complete(
        self,
        context: PlannerContext,
        *,
        tool_schemas: Sequence[dict[str, Any]] = (),
    ) -> PlannerDecision:
        if not self.settings.api_key:
            raise CloudLLMError("Cloud LLM API key is not configured")
        messages = build_planner_messages(context)
        messages[0] = {
            "role": "system",
            "content": messages[0]["content"]
            + "\nYou are answering a general knowledge or reasoning question. "
            "Reply with the speak tool and a concise spoken answer. "
            "Never issue robot motion, perception, or stop commands.",
        }
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "stream": False,
            "max_tokens": self.max_tokens,
        }
        if tool_schemas:
            payload["tools"] = [dict(schema) for schema in tool_schemas]
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.api_key}",
        }
        url = f"{self.settings.base_url}/chat/completions"
        try:
            raw = self._transport(url, headers, json.dumps(payload).encode("utf-8"), self.timeout_seconds)
        except CloudLLMError:
            raise
        except Exception as exc:
            raise CloudLLMError(f"Cloud LLM request failed ({type(exc).__name__})") from None

        try:
            parsed = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
            message = parsed["choices"][0]["message"]
        except (ValueError, UnicodeDecodeError, KeyError, IndexError, TypeError):
            raise CloudLLMError("Cloud LLM returned an unreadable response") from None
        if not isinstance(message, dict):
            raise CloudLLMError("Cloud LLM returned an unreadable response")

        extra = tuple(tool_schemas)
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls and isinstance(tool_calls[0], dict):
            fn = tool_calls[0].get("function")
            if isinstance(fn, dict):
                core, asst = validate_any_tool_call(fn.get("name"), fn.get("arguments"), extra)
                return PlannerDecision(tool_call=core, assistant_tool_call=asst, backend="cloud")

        content = message.get("content")
        text = content.strip() if isinstance(content, str) else ""
        if not text:
            raise CloudLLMError("Cloud LLM returned an empty response")
        extracted = _extract_json_any_tool_call(text, extra)
        if extracted is not None:
            core, asst = extracted
            return PlannerDecision(tool_call=core, assistant_tool_call=asst, raw_text=text, backend="cloud")
        if text.startswith("{") or text.startswith("["):
            raise InvalidToolCallError("Cloud LLM returned an unrecognized tool call.")
        from ..models import ToolCall

        spoken = " ".join(text.split())
        return PlannerDecision(
            tool_call=ToolCall(name=ToolName.SPEAK, arguments={"text": spoken}),
            raw_text=text,
            backend="cloud",
        )


def cloud_decision_allowed(decision: PlannerDecision) -> bool:
    """Cloud answers may only speak or call registered assistant tools (confirm gate applies)."""
    if decision.tool_call is not None:
        return decision.tool_call.name not in _CLOUD_FORBIDDEN_CORE and decision.tool_call.name == ToolName.SPEAK
    return decision.assistant_tool_call is not None


class EscalatingPlanner:
    """Wraps the local planner; escalates to an opt-in cloud LLM only for explicit/complex questions.

    The local planner always runs first unless the user explicitly asked the cloud. Any cloud
    failure (disabled, no key, timeout, network, bad output, forbidden tool) falls back to the
    local result, re-raising the local error if the local planner failed.
    """

    def __init__(
        self,
        local: BrainPlanner | None,
        cloud: CloudLLMClient | None,
        *,
        enabled: bool = False,
    ) -> None:
        self.local = local
        self.cloud = cloud
        self.enabled = bool(enabled)
        self.last_escalated = False

    @property
    def available(self) -> bool:
        return self.enabled and self.cloud is not None and self.cloud.settings.configured

    def _try_cloud(self, context: PlannerContext, question: str | None = None) -> PlannerDecision | None:
        if not self.available or self.cloud is None:
            return None
        cloud_context = context
        if question:
            from dataclasses import replace

            cloud_context = replace(context, utterance=question)
        try:
            decision = self.cloud.complete(cloud_context, tool_schemas=context.extra_tool_schemas)
        except (CloudLLMError, InvalidToolCallError) as exc:
            logger.warning("Cloud LLM escalation failed closed: %s", exc)
            return None
        except Exception as exc:  # defensive: never crash a turn because of the cloud
            logger.warning("Cloud LLM escalation failed closed (%s)", type(exc).__name__)
            return None
        if not cloud_decision_allowed(decision):
            logger.warning("Cloud LLM proposed a non-speech robot tool; ignoring cloud answer.")
            return None
        self.last_escalated = True
        return decision

    def plan(self, context: PlannerContext) -> PlannerDecision:
        self.last_escalated = False
        explicit = explicit_cloud_request(context.utterance) if self.enabled else None
        if explicit is not None and not _MOTION_WORDS_RE.search(explicit):
            cloud_decision = self._try_cloud(context, explicit or context.utterance)
            if cloud_decision is not None:
                return cloud_decision

        local_error: PlannerError | None = None
        decision: PlannerDecision | None = None
        if self.local is not None:
            try:
                decision = self.local.plan(context)
            except PlannerError as exc:
                local_error = exc

        if decision is not None:
            return decision
        if (
            self.enabled
            and explicit is None
            and looks_like_general_knowledge(context.utterance)
        ):
            cloud_decision = self._try_cloud(context)
            if cloud_decision is not None:
                return cloud_decision
        if local_error is not None:
            raise local_error
        raise PlannerError("No local planner decision available.")


def wrap_planner_with_escalation(
    local: BrainPlanner | None,
    *,
    enabled: bool,
    timeout_seconds: float = 8.0,
    base_url: str = "",
    model: str = "",
    env: Mapping[str, str] | None = None,
    transport: CloudTransport | None = None,
) -> BrainPlanner | None:
    """Return an EscalatingPlanner when escalation is opted in, otherwise the local planner unchanged."""
    if not enabled:
        return local
    settings = resolve_cloud_settings(env, base_url=base_url, model=model)
    cloud = CloudLLMClient(settings, timeout_seconds=timeout_seconds, transport=transport)
    return EscalatingPlanner(local, cloud, enabled=True)


__all__ = [
    "CLOUD_API_KEY_ENV_VARS",
    "CloudLLMClient",
    "CloudLLMError",
    "CloudLLMSettings",
    "CloudTransport",
    "EscalatingPlanner",
    "cloud_decision_allowed",
    "explicit_cloud_request",
    "looks_like_general_knowledge",
    "resolve_cloud_settings",
    "stdlib_cloud_transport",
    "wrap_planner_with_escalation",
]
