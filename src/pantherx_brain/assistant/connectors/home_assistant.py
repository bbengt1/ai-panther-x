from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

from ..tools import RiskLevel, ToolRegistry, ToolResult
from ._http import ConnectorHttpError, HttpRequester, request_json, stdlib_json_requester

_ENTITY_ID_RE = re.compile(r"^[a-z0-9_]+.[a-z0-9_]+$")
_SEGMENT_RE = re.compile(r"^[a-z0-9_]+$")


class HomeAssistantClient:
    """Fail-closed Home Assistant REST client configured via HA_URL and HA_TOKEN."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        token: str | None = None,
        timeout_seconds: float = 3.0,
        requester: HttpRequester | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        source = env if env is not None else os.environ
        raw_url = base_url if base_url is not None else source.get("HA_URL", "")
        raw_token = token if token is not None else source.get("HA_TOKEN", "")
        self._base_url = raw_url.strip().rstrip("/")
        self._token = raw_token.strip()
        self._timeout = timeout_seconds
        self._requester: HttpRequester = requester or stdlib_json_requester

    @property
    def configured(self) -> bool:
        return bool(self._base_url and self._token)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
        }

    def get_state(self, entity_id: str) -> dict[str, Any]:
        if not self.configured:
            raise ConnectorHttpError("Home Assistant is not configured.")
        if not _ENTITY_ID_RE.match(entity_id):
            raise ValueError(f"Invalid Home Assistant entity_id: {entity_id!r}")
        url = f"{self._base_url}/api/states/{entity_id}"
        data = request_json(
            self._requester,
            method="GET",
            url=url,
            headers=self._headers(),
            timeout=self._timeout,
        )
        if not isinstance(data, dict):
            raise ConnectorHttpError("Unexpected Home Assistant state payload.")
        return data

    def call_service(
        self,
        domain: str,
        service: str,
        entity_id: str,
    ) -> Any:
        if not self.configured:
            raise ConnectorHttpError("Home Assistant is not configured.")
        if not _SEGMENT_RE.match(domain) or not _SEGMENT_RE.match(service):
            raise ValueError("Invalid Home Assistant domain or service name.")
        if not _ENTITY_ID_RE.match(entity_id):
            raise ValueError(f"Invalid Home Assistant entity_id: {entity_id!r}")
        url = f"{self._base_url}/api/services/{domain}/{service}"
        return request_json(
            self._requester,
            method="POST",
            url=url,
            headers=self._headers(),
            payload={"entity_id": entity_id},
            timeout=self._timeout,
        )


class HomeAssistantReadTool:
    name: str = "home_assistant_read"
    description: str = "Read the current state of a Home Assistant entity (sensor, light, lock, cover)."
    risk_level: RiskLevel = "read"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "entity_id": {
                "type": "string",
                "description": "Home Assistant entity ID, e.g. 'light.kitchen' or 'cover.garage_door'.",
            }
        },
        "required": ["entity_id"],
        "additionalProperties": False,
    }

    def __init__(self, client: HomeAssistantClient) -> None:
        self._client = client

    def is_available(self) -> bool:
        return self._client.configured

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        if not self._client.configured:
            return ToolResult(
                ok=False,
                spoken="Home Assistant is not configured.",
                data={"error": "unconfigured"},
            )
        entity_id = str(arguments["entity_id"]).strip().lower()
        try:
            payload = self._client.get_state(entity_id)
        except ValueError as exc:
            return ToolResult(ok=False, spoken=str(exc), data={"error": "invalid_entity"})
        except ConnectorHttpError:
            return ToolResult(
                ok=False,
                spoken=f"I could not reach Home Assistant to check {entity_id}.",
                data={"error": "http_error", "entity_id": entity_id},
            )

        state = str(payload.get("state", "unknown"))
        attrs = payload.get("attributes")
        friendly = entity_id
        unit = ""
        if isinstance(attrs, dict):
            if isinstance(attrs.get("friendly_name"), str) and attrs["friendly_name"].strip():
                friendly = attrs["friendly_name"].strip()
            if isinstance(attrs.get("unit_of_measurement"), str):
                unit = f" {attrs['unit_of_measurement'].strip()}"
        return ToolResult(
            ok=True,
            spoken=f"{friendly} is {state}{unit}.",
            data={"entity_id": entity_id, "state": state, "friendly_name": friendly},
        )


class HomeAssistantActionTool:
    name: str = "home_assistant_action"
    description: str = (
        "Control a Home Assistant device (turn on/off, toggle, lock/unlock, open/close). "
        "Requires spoken confirmation."
    )
    risk_level: RiskLevel = "confirm"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "entity_id": {
                "type": "string",
                "description": "Home Assistant entity ID, e.g. 'light.kitchen' or 'cover.garage_door'.",
            },
            "service": {
                "type": "string",
                "description": "Service action, e.g. 'turn_on', 'turn_off', 'toggle', 'open_cover', 'lock'.",
            },
            "domain": {
                "type": "string",
                "description": "Optional service domain; defaults to the entity_id prefix.",
            },
        },
        "required": ["entity_id", "service"],
        "additionalProperties": False,
    }

    def __init__(self, client: HomeAssistantClient) -> None:
        self._client = client

    def is_available(self) -> bool:
        return self._client.configured

    def confirmation_summary(self, arguments: dict[str, Any]) -> str:
        entity_id = str(arguments.get("entity_id", "device")).strip().lower()
        service = str(arguments.get("service", "actuate")).strip().lower().replace("_", " ")
        return f"{service.capitalize()} {entity_id}"

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        if not self._client.configured:
            return ToolResult(
                ok=False,
                spoken="Home Assistant is not configured.",
                data={"error": "unconfigured"},
            )
        entity_id = str(arguments["entity_id"]).strip().lower()
        service = str(arguments["service"]).strip().lower()
        domain_raw = arguments.get("domain")
        domain = (
            str(domain_raw).strip().lower()
            if isinstance(domain_raw, str) and domain_raw.strip()
            else entity_id.split(".", 1)[0]
        )
        try:
            self._client.call_service(domain, service, entity_id)
        except ValueError as exc:
            return ToolResult(ok=False, spoken=str(exc), data={"error": "invalid_arguments"})
        except ConnectorHttpError:
            return ToolResult(
                ok=False,
                spoken=f"I could not reach Home Assistant to {service.replace('_', ' ')} {entity_id}.",
                data={"error": "http_error", "entity_id": entity_id, "service": service},
            )
        return ToolResult(
            ok=True,
            spoken=f"Done: {service.replace('_', ' ')} on {entity_id}.",
            data={"entity_id": entity_id, "domain": domain, "service": service},
        )


def register_home_assistant_tools(
    registry: ToolRegistry,
    *,
    env: Mapping[str, str] | None = None,
    requester: HttpRequester | None = None,
    timeout_seconds: float = 3.0,
) -> HomeAssistantClient:
    client = HomeAssistantClient(
        env=env,
        requester=requester,
        timeout_seconds=timeout_seconds,
    )
    registry.register(HomeAssistantReadTool(client))
    registry.register(HomeAssistantActionTool(client))
    return client
