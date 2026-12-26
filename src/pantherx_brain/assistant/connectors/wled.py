from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

from ..tools import RiskLevel, ToolRegistry, ToolResult
from ._http import ConnectorHttpError, HttpRequester, request_json, stdlib_json_requester

_HOST_RE = re.compile(r"^[A-Za-z0-9.-:]+$")


def _parse_wled_hosts(raw: str) -> dict[str, str]:
    """Parse comma-separated WLED hosts ('name=host,host2') into alias -> host mapping."""
    hosts: dict[str, str] = {}
    for item in raw.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        if "=" in cleaned:
            alias, host = cleaned.split("=", 1)
            alias = alias.strip().lower()
            host = host.strip()
        else:
            host = cleaned
            alias = host.lower()
        host = host.removeprefix("http://").removeprefix("https://").rstrip("/")
        if alias and host and _HOST_RE.match(host):
            hosts[alias] = host
    return hosts


class WledClient:
    """Fail-closed WLED HTTP JSON API client with explicit host allowlist."""

    def __init__(
        self,
        *,
        hosts: Mapping[str, str] | None = None,
        sensitive_hosts: set[str] | None = None,
        timeout_seconds: float = 3.0,
        requester: HttpRequester | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        source = env if env is not None else os.environ
        if hosts is not None:
            self._hosts = {k.strip().lower(): v.strip() for k, v in hosts.items() if k.strip() and v.strip()}
        else:
            raw = source.get("PANTHERX_WLED_HOSTS", "").strip() or source.get("WLED_HOSTS", "").strip()
            self._hosts = _parse_wled_hosts(raw)

        if sensitive_hosts is not None:
            self._sensitive = {item.strip().lower() for item in sensitive_hosts if item.strip()}
        else:
            raw_sensitive = source.get("PANTHERX_WLED_SENSITIVE_HOSTS", "").strip()
            self._sensitive = {
                item.strip().lower() for item in raw_sensitive.split(",") if item.strip()
            }

        self._timeout = timeout_seconds
        self._requester: HttpRequester = requester or stdlib_json_requester

    @property
    def configured(self) -> bool:
        return bool(self._hosts)

    @property
    def has_sensitive_hosts(self) -> bool:
        return bool(self._sensitive)

    def resolve_host(self, target: str | None) -> tuple[str, str] | None:
        """Resolve an alias or allowed host from the allowlist. Returns (alias, host) or None."""
        if not self._hosts:
            return None
        if not target or not target.strip():
            first_alias = next(iter(self._hosts))
            return first_alias, self._hosts[first_alias]
        needle = target.strip().lower()
        if needle in self._hosts:
            return needle, self._hosts[needle]
        for alias, host in self._hosts.items():
            if host.lower() == needle:
                return alias, host
        return None

    def get_state(self, target: str | None = None) -> tuple[str, dict[str, Any]]:
        resolved = self.resolve_host(target)
        if resolved is None:
            raise ValueError("Requested WLED host is not in the configured allowlist.")
        alias, host = resolved
        url = f"http://{host}/json/state"
        data = request_json(
            self._requester,
            method="GET",
            url=url,
            headers={"Accept": "application/json"},
            timeout=self._timeout,
        )
        if not isinstance(data, dict):
            raise ConnectorHttpError("Unexpected WLED state payload.")
        return alias, data

    def set_state(self, payload: dict[str, Any], target: str | None = None) -> tuple[str, Any]:
        resolved = self.resolve_host(target)
        if resolved is None:
            raise ValueError("Requested WLED host is not in the configured allowlist.")
        alias, host = resolved
        url = f"http://{host}/json/state"
        data = request_json(
            self._requester,
            method="POST",
            url=url,
            headers={"Accept": "application/json"},
            payload=payload,
            timeout=self._timeout,
        )
        return alias, data


class WledStatusTool:
    name: str = "wled_status"
    description: str = "Read the power, brightness, and preset status of a configured WLED light."
    risk_level: RiskLevel = "read"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "host": {
                "type": "string",
                "description": "Optional configured WLED alias or host from the allowlist.",
            }
        },
        "required": [],
        "additionalProperties": False,
    }

    def __init__(self, client: WledClient) -> None:
        self._client = client

    def is_available(self) -> bool:
        return self._client.configured

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        if not self._client.configured:
            return ToolResult(
                ok=False,
                spoken="WLED is not configured.",
                data={"error": "unconfigured"},
            )
        target = arguments.get("host")
        try:
            alias, state = self._client.get_state(str(target) if isinstance(target, str) else None)
        except ValueError:
            return ToolResult(
                ok=False,
                spoken="That WLED light is not in my configured allowlist.",
                data={"error": "host_not_allowed"},
            )
        except ConnectorHttpError:
            return ToolResult(
                ok=False,
                spoken="I could not reach the WLED controller right now.",
                data={"error": "http_error"},
            )

        is_on = bool(state.get("on", False))
        bri = int(state.get("bri", 0))
        pct = round((bri / 255) * 100) if bri > 0 else 0
        power_text = f"on at {pct}% brightness" if is_on else "off"
        return ToolResult(
            ok=True,
            spoken=f"WLED {alias} is {power_text}.",
            data={"alias": alias, "on": is_on, "bri": bri, "preset": state.get("ps")},
        )


class WledControlTool:
    name: str = "wled_control"
    description: str = "Change power, brightness, preset, or RGB color on an allowlisted WLED light."
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "host": {
                "type": "string",
                "description": "Optional configured WLED alias or host from the allowlist.",
            },
            "on": {
                "type": "boolean",
                "description": "Turn the WLED light on (true) or off (false).",
            },
            "brightness": {
                "type": "integer",
                "description": "Brightness from 0 to 255.",
            },
            "preset": {
                "type": "integer",
                "description": "Optional WLED preset ID.",
            },
            "color": {
                "type": "array",
                "description": "Optional [R, G, B] color array (0-255 each).",
            },
        },
        "required": [],
        "additionalProperties": False,
    }

    def __init__(self, client: WledClient) -> None:
        self._client = client
        self.risk_level: RiskLevel = "confirm" if client.has_sensitive_hosts else "write"

    def is_available(self) -> bool:
        return self._client.configured

    def confirmation_summary(self, arguments: dict[str, Any]) -> str:
        host = arguments.get("host") or "WLED"
        if "on" in arguments:
            return f"Turn {'on' if arguments['on'] else 'off'} WLED {host}"
        return f"Update WLED {host}"

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        if not self._client.configured:
            return ToolResult(
                ok=False,
                spoken="WLED is not configured.",
                data={"error": "unconfigured"},
            )
        payload: dict[str, Any] = {}
        if "on" in arguments:
            payload["on"] = bool(arguments["on"])
        if "brightness" in arguments:
            bri = max(0, min(255, int(arguments["brightness"])))
            payload["bri"] = bri
        if "preset" in arguments:
            payload["ps"] = int(arguments["preset"])
        if "color" in arguments:
            raw_color = arguments["color"]
            if (
                not isinstance(raw_color, list)
                or len(raw_color) != 3
                or not all(isinstance(c, int) and not isinstance(c, bool) for c in raw_color)
            ):
                return ToolResult(
                    ok=False,
                    spoken="WLED color must be three integers for red, green, and blue.",
                    data={"error": "invalid_color"},
                )
            clamped = [max(0, min(255, c)) for c in raw_color]
            payload["seg"] = [{"col": [clamped]}]

        if not payload:
            return ToolResult(
                ok=False,
                spoken="Tell me what WLED setting to change, like power, brightness, or preset.",
                data={"error": "empty_update"},
            )

        target = arguments.get("host")
        try:
            alias, _ = self._client.set_state(
                payload,
                target=str(target) if isinstance(target, str) else None,
            )
        except ValueError:
            return ToolResult(
                ok=False,
                spoken="That WLED light is not in my configured allowlist.",
                data={"error": "host_not_allowed"},
            )
        except ConnectorHttpError:
            return ToolResult(
                ok=False,
                spoken="I could not reach the WLED controller right now.",
                data={"error": "http_error"},
            )

        return ToolResult(
            ok=True,
            spoken=f"Updated WLED {alias}.",
            data={"alias": alias, "applied": payload},
        )


def register_wled_tools(
    registry: ToolRegistry,
    *,
    env: Mapping[str, str] | None = None,
    requester: HttpRequester | None = None,
    timeout_seconds: float = 3.0,
) -> WledClient:
    client = WledClient(
        env=env,
        requester=requester,
        timeout_seconds=timeout_seconds,
    )
    registry.register(WledStatusTool(client))
    registry.register(WledControlTool(client))
    return client
