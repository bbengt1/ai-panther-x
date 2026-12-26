from __future__ import annotations

from collections.abc import Mapping

from ..tools import ToolRegistry
from ._http import ConnectorHttpError, HttpRequester
from .argusai import ArgusAIClient, ArgusAISummaryTool, register_argusai_tools
from .home_assistant import (
    HomeAssistantActionTool,
    HomeAssistantClient,
    HomeAssistantReadTool,
    register_home_assistant_tools,
)
from .wled import WledClient, WledControlTool, WledStatusTool, register_wled_tools


def register_default_connectors(
    registry: ToolRegistry,
    *,
    env: Mapping[str, str] | None = None,
    requester: HttpRequester | None = None,
    timeout_seconds: float = 3.0,
) -> None:
    """Register all optional fail-closed home-integration connectors."""
    register_home_assistant_tools(
        registry,
        env=env,
        requester=requester,
        timeout_seconds=timeout_seconds,
    )
    register_wled_tools(
        registry,
        env=env,
        requester=requester,
        timeout_seconds=timeout_seconds,
    )
    register_argusai_tools(
        registry,
        env=env,
        requester=requester,
        timeout_seconds=timeout_seconds,
    )


__all__ = [
    "ArgusAIClient",
    "ArgusAISummaryTool",
    "ConnectorHttpError",
    "HomeAssistantActionTool",
    "HomeAssistantClient",
    "HomeAssistantReadTool",
    "HttpRequester",
    "WledClient",
    "WledControlTool",
    "WledStatusTool",
    "register_argusai_tools",
    "register_default_connectors",
    "register_home_assistant_tools",
    "register_wled_tools",
]
