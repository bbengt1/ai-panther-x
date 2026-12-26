from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from ..tools import RiskLevel, ToolRegistry, ToolResult
from ._http import ConnectorHttpError, HttpRequester, request_json, stdlib_json_requester


class ArgusAIClient:
    """Strictly read-only ArgusAI summary client (GET only, zero write endpoints)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        operator_key: str | None = None,
        timeout_seconds: float = 3.0,
        requester: HttpRequester | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        source = env if env is not None else os.environ
        raw_url = (
            base_url
            if base_url is not None
            else (source.get("PANTHERX_ARGUSAI_URL", "").strip() or source.get("ARGUSAI_URL", "").strip())
        )
        raw_key = (
            operator_key
            if operator_key is not None
            else source.get("ARGUSAI_OPERATOR_KEY", "").strip()
        )
        self._base_url = raw_url.strip().rstrip("/")
        self._operator_key = raw_key.strip()
        self._timeout = timeout_seconds
        self._requester: HttpRequester = requester or stdlib_json_requester

    @property
    def configured(self) -> bool:
        return bool(self._base_url and self._operator_key)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._operator_key}",
            "X-API-Key": self._operator_key,
            "Accept": "application/json",
        }

    def fetch_recent_events(self, *, limit: int = 5) -> list[dict[str, Any]]:
        """Read recent camera/package events via HTTP GET only."""
        if not self.configured:
            raise ConnectorHttpError("ArgusAI is not configured.")
        clamped = max(1, min(int(limit), 20))
        url = f"{self._base_url}/api/v1/events?limit={clamped}"
        data = request_json(
            self._requester,
            method="GET",
            url=url,
            headers=self._headers(),
            timeout=self._timeout,
        )
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict):
            events = data.get("events", data.get("items", []))
            if isinstance(events, list):
                return [item for item in events if isinstance(item, dict)]
        raise ConnectorHttpError("Unexpected ArgusAI events payload.")


class ArgusAISummaryTool:
    name: str = "argusai_summary"
    description: str = "Read a brief summary of recent ArgusAI home camera or package events (read-only)."
    risk_level: RiskLevel = "read"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Maximum number of recent events to summarize (1-10, default 3).",
            }
        },
        "required": [],
        "additionalProperties": False,
    }

    def __init__(self, client: ArgusAIClient) -> None:
        self._client = client

    def is_available(self) -> bool:
        return self._client.configured

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        if not self._client.configured:
            return ToolResult(
                ok=False,
                spoken="ArgusAI is not configured.",
                data={"error": "unconfigured"},
            )
        limit = max(1, min(int(arguments.get("limit", 3)), 10))
        try:
            events = self._client.fetch_recent_events(limit=limit)
        except ConnectorHttpError:
            return ToolResult(
                ok=False,
                spoken="I could not reach ArgusAI for recent camera events.",
                data={"error": "http_error"},
            )

        if not events:
            return ToolResult(
                ok=True,
                spoken="ArgusAI reports no recent camera events.",
                data={"events": []},
            )

        parts: list[str] = []
        for ev in events[:limit]:
            summary = str(ev.get("summary") or ev.get("description") or ev.get("label") or "activity").strip()
            camera = str(ev.get("camera") or ev.get("camera_name") or "").strip()
            parts.append(f"{camera}: {summary}" if camera else summary)
        return ToolResult(
            ok=True,
            spoken=f"Recent ArgusAI events: {'; '.join(parts)}.",
            data={"events": events[:limit]},
        )


def register_argusai_tools(
    registry: ToolRegistry,
    *,
    env: Mapping[str, str] | None = None,
    requester: HttpRequester | None = None,
    timeout_seconds: float = 3.0,
) -> ArgusAIClient:
    client = ArgusAIClient(
        env=env,
        requester=requester,
        timeout_seconds=timeout_seconds,
    )
    registry.register(ArgusAISummaryTool(client))
    return client
