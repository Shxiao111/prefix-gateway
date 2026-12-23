"""Byte-exact pass-through proxy that records Chat Completions and Responses requests."""

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

SESSION_HEADER = "x-gateway-session"
METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]

_HOP_BY_HOP = {
    b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization", b"proxy-connection",
    b"te", b"trailer", b"transfer-encoding", b"upgrade",
}  # fmt: skip
_NOT_FORWARDED = _HOP_BY_HOP | {b"host", b"content-length", b"expect", b"accept-encoding", SESSION_HEADER.encode()}

log = logging.getLogger("prefix_gateway")


class _Relay(StreamingResponse):
    """A streaming response that always releases the upstream, even if the client hangs up."""

    def __init__(self, upstream: httpx.Response, on_close) -> None:
        self.received = bytearray()
        self.complete = False
        self.upstream = upstream
        self.on_close = on_close
        super().__init__(self._chunks(), upstream.status_code)
        self.raw_headers = [(k.lower(), v) for k, v in upstream.headers.raw if k.lower() not in _HOP_BY_HOP]

    async def _chunks(self) -> AsyncIterator[bytes]:
        async for chunk in self.upstream.aiter_raw():
            self.received += chunk
            yield chunk
        self.complete = True

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.upstream.aclose()
            self.on_close(self)


def create_app(upstream: str, recording: Path) -> Starlette:
    base = httpx.URL(upstream)
    # Local upstreams must not go through a system proxy.
    direct = {f"all://{host}": None for host in ("127.0.0.1", "localhost", "[::1]")}
    client = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10), mounts=direct)

    @asynccontextmanager
    async def lifespan(_):
        async with client:
            yield

    async def forward(request: Request) -> Response:
        started = time.time()
        body = await request.body()
        path = request.scope["raw_path"]
        query = request.scope["query_string"]
        url = base.copy_with(raw_path=base.raw_path.rstrip(b"/") + path + (b"?" + query if query else b""))
        headers = [(k, v) for k, v in request.headers.raw if k not in _NOT_FORWARDED]
        # Uncompressed, so that usage can be read from a copy of the bytes.
        headers.append((b"accept-encoding", b"identity"))
        outgoing = httpx.Request(request.method, url, headers=headers, content=body)
        try:
            incoming = await client.send(outgoing, stream=True)
        except httpx.TransportError as error:
            message = f"gateway could not reach the upstream: {type(error).__name__}"
            return JSONResponse({"error": {"message": message, "type": "gateway_error"}}, 502)

        def record(relay: _Relay) -> None:
            if request.method == "POST" and path.endswith((b"/chat/completions", b"/responses")):
                session = request.headers.get(SESSION_HEADER, "")
                _record(recording, started, session, body, relay)

        return _Relay(incoming, record)

    return Starlette(routes=[Route("/{path:path}", forward, methods=METHODS)], lifespan=lifespan)


def _record(recording: Path, started: float, session: str, body: bytes, relay: _Relay) -> None:
    """Append one line. Headers are left out on purpose: they carry the API key."""
    try:
        text = body.decode()
        json.loads(text)
    except ValueError:
        log.warning("request not recorded: the body is not UTF-8 JSON")
        return
    line = {
        "ts": started,
        "session": session,
        "status": relay.status_code,
        "complete": relay.complete,
        "usage": find_usage(bytes(relay.received)),
        "body": text,
    }
    recording.parent.mkdir(parents=True, exist_ok=True)
    with recording.open("a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


def find_usage(response: bytes) -> dict | None:
    """The usage object of a JSON or SSE response; None if the provider sent none."""
    events = [line[5:] for line in response.splitlines() if line.startswith(b"data:")] or [response]
    for event in reversed(events):
        try:
            data = json.loads(event)
            usage = data.get("usage") or (data.get("response") or {}).get("usage")
        except (ValueError, AttributeError):
            continue
        if usage:
            return usage
    return None
