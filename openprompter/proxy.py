"""OpenAI-compatible local proxy that forwards requests to an upstream LLM API."""

from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse, StreamingResponse
from starlette.routing import Route

from .config import AppConfig, ConfigError

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}

REQUEST_DROP = HOP_BY_HOP | {"host", "accept-encoding", "content-length"}
RESPONSE_DROP = HOP_BY_HOP | {"content-encoding", "content-length"}


def upstream_target(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[len("/v1"):]
    return base + path


def filter_request_headers(
    headers: dict[str, str], upstream_api_key: str | None
) -> dict[str, str]:
    result = {
        name.lower(): value
        for name, value in headers.items()
        if name.lower() not in REQUEST_DROP
    }
    if upstream_api_key:
        result["authorization"] = f"Bearer {upstream_api_key}"
    return result


def filter_response_headers(headers: dict[str, str]) -> dict[str, str]:
    return {
        name.lower(): value
        for name, value in headers.items()
        if name.lower() not in RESPONSE_DROP
    }


async def _response_stream(response: httpx.Response):
    try:
        async for chunk in response.aiter_bytes():
            yield chunk
    finally:
        await response.aclose()


def create_app(
    cfg: AppConfig, transport: httpx.AsyncBaseTransport | None = None
) -> Starlette:
    if not cfg.upstream.base_url:
        raise ConfigError("upstream.base_url is required")
    if cfg.upstream.style != "openai":
        raise ConfigError("upstream must be OpenAI-style in v1")

    @asynccontextmanager
    async def lifespan(app):
        app.state.client = httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(connect=10, read=None, write=30, pool=10),
        )
        try:
            yield
        finally:
            await app.state.client.aclose()

    async def endpoint(request: Request) -> StreamingResponse | PlainTextResponse:
        body = await request.body()
        target = upstream_target(cfg.upstream.base_url, request.url.path)
        if request.url.query:
            target = f"{target}?{request.url.query}"
        headers = filter_request_headers(
            dict(request.headers), cfg.upstream.api_key
        )
        headers.update(cfg.upstream.extra_headers)
        client: httpx.AsyncClient = request.app.state.client
        upstream_request = client.build_request(
            request.method, target, headers=headers, content=body
        )
        try:
            upstream_response = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as exc:
            return PlainTextResponse(f"upstream error: {exc}", status_code=502)
        return StreamingResponse(
            _response_stream(upstream_response),
            status_code=upstream_response.status_code,
            headers=filter_response_headers(dict(upstream_response.headers)),
        )

    return Starlette(routes=[Route("/{path:path}", endpoint)], lifespan=lifespan)
