"""Protection of the local HTTP services against other web pages, and checks for ids that become file names."""
from __future__ import annotations

import ipaddress
import json
import os
import re
from typing import Any
from urllib.parse import urlsplit

SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
_ID = re.compile(r"[A-Za-z0-9_-]{1,96}")


def safe_id(value: str) -> bool:
    """Letters, digits, "_" and "-" only, so an id can never leave its folder (a backslash is a separator on Windows)."""
    return bool(_ID.fullmatch(value or ""))


def _host_name(netloc: str) -> str:
    return (urlsplit(f"//{netloc}").hostname or "").lower()


def _local_name(host: str) -> bool:
    """localhost, an address, or a name from ALPHAPULSE_ALLOWED_HOSTS. Any other name could be a page that had its
    domain point here (DNS rebinding)."""
    if host == "localhost" or host.endswith(".localhost") or host in os.getenv("ALPHAPULSE_ALLOWED_HOSTS", "").lower().replace(" ", "").split(","):
        return bool(host)
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def refusal(method: str, headers: dict[str, str]) -> str | None:
    """Why a request that changes something is refused. Programs send no Origin and no Sec-Fetch-Site and pass."""
    if method.upper() in SAFE_METHODS:
        return None
    site, origin, host = headers.get("sec-fetch-site"), headers.get("origin"), _host_name(headers.get("host", ""))
    if site is None and origin is None:
        return None
    if site is not None and site not in ("same-origin", "none"):
        return "This request came from another web page."
    if origin is not None and _host_name(urlsplit(origin).netloc) != host:
        return "This request came from another web page."
    if not _local_name(host):
        return f"The address {host} is not allowed. Add it to ALPHAPULSE_ALLOWED_HOSTS."
    return None


class SameOriginOnly:
    """ASGI middleware: refuses changes asked for by other web pages, before the request reaches a route."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            why = refusal(scope["method"], {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]})
            if why:
                body = json.dumps({"detail": why}).encode()
                await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)
