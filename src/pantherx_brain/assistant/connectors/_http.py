from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

# Signature: (method, url, headers, body_bytes | None, timeout_seconds) -> (status_code, response_bytes)
HttpRequester = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]


class ConnectorHttpError(RuntimeError):
    """Raised when an optional home-integration HTTP request fails."""


def stdlib_json_requester(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, bytes]:
    """Single-shot stdlib urllib.request transport (no retries, never logs headers/tokens)."""
    request = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method=method.upper(),
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = int(getattr(response, "status", 200))
            data: bytes = response.read()
            return status, data
    except urllib.error.HTTPError as exc:
        raise ConnectorHttpError(f"HTTP {exc.code} from {url}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ConnectorHttpError(f"Could not reach {url}") from exc


def request_json(
    requester: HttpRequester,
    *,
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 3.0,
) -> Any:
    req_headers = dict(headers or {})
    body: bytes | None = None
    if payload is not None:
        req_headers.setdefault("Content-Type", "application/json")
        body = json.dumps(payload).encode("utf-8")
    status, raw = requester(method.upper(), url, req_headers, body, timeout)
    if status < 200 or status >= 300:
        raise ConnectorHttpError(f"HTTP {status} from {url}")
    if not raw:
        return {}
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ConnectorHttpError(f"Invalid JSON response from {url}") from exc
