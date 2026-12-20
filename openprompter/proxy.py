"""OpenAI-compatible local proxy that forwards requests to an upstream LLM API."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse, StreamingResponse
from starlette.routing import Route

from .config import AppConfig, ConfigError, ServerConfig
from .enhancer import (
    EnhancerEmpty,
    EnhancerError,
    EnhancerTimeout,
    enhance_prompt,
    should_enhance,
)

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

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
    if base.endswith("/v1"):
        if path == "/v1":
            path = ""
        elif path.startswith("/v1/"):
            path = path[len("/v1"):]
    return base + path


def filter_request_headers(
    headers: Iterable[tuple[str, str]], upstream_api_key: str | None
) -> list[tuple[str, str]]:
    result = [
        (name.lower(), value)
        for name, value in headers
        if name.lower() not in REQUEST_DROP
    ]
    if upstream_api_key:
        result = [(name, value) for name, value in result if name != "authorization"]
        result.append(("authorization", f"Bearer {upstream_api_key}"))
    return result


def _header_items(headers) -> Iterable[tuple[str, str]]:
    if hasattr(headers, "multi_items"):
        return headers.multi_items()
    return list(headers.items())


def filter_response_headers(headers) -> list[tuple[str, str]]:
    return [
        (name.lower(), value)
        for name, value in _header_items(headers)
        if name.lower() not in RESPONSE_DROP
    ]


async def _response_stream(response: httpx.Response):
    try:
        async for chunk in response.aiter_bytes():
            yield chunk
    finally:
        await response.aclose()


def get_last_user_text(body: dict) -> str | None:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [
                part["text"]
                for part in content
                if isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ]
            return "\n".join(texts) if texts else None
        return None
    return None


def rewrite_last_user_message(body: dict, new_text: str) -> dict:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        new_message = dict(message)
        if isinstance(content, str):
            new_message["content"] = new_text
        elif isinstance(content, list):
            parts = []
            inserted = False
            for part in content:
                is_text = isinstance(part, dict) and part.get("type") == "text"
                if is_text and not inserted:
                    parts.append({"type": "text", "text": new_text})
                    inserted = True
                elif not is_text:
                    parts.append(part)
            if not inserted:
                parts.append({"type": "text", "text": new_text})
            new_message["content"] = parts
        else:
            return body
        new_messages = list(messages)
        new_messages[index] = new_message
        return {**body, "messages": new_messages}
    return body


async def _maybe_enhance(
    body: bytes, cfg: AppConfig, client: httpx.AsyncClient
) -> bytes:
    try:
        payload = json.loads(body)
    except ValueError:
        return body
    if not isinstance(payload, dict):
        return body
    text = get_last_user_text(payload)
    if text is None:
        return body
    if not cfg.enhancer.enabled:
        return body
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": payload.get("model"),
        "enhancer_model": cfg.enhancer.model,
        "original": text,
    }
    if not should_enhance(text, cfg.enhancer):
        log_enhancement(
            cfg.server, {**record, "status": "skipped", "enhanced": None, "duration_ms": 0}
        )
        return body
    started = time.perf_counter()
    enhanced: str | None = None
    try:
        enhanced = await enhance_prompt(text, cfg.enhancer, client)
    except EnhancerTimeout:
        status = "fallback_timeout"
    except EnhancerEmpty:
        status = "fallback_empty"
    except EnhancerError:
        status = "fallback_error"
    except Exception:
        status = "fallback_error"
    else:
        status = "enhanced"
    duration_ms = int((time.perf_counter() - started) * 1000)
    log_enhancement(
        cfg.server,
        {**record, "status": status, "enhanced": enhanced, "duration_ms": duration_ms},
    )
    if enhanced is None:
        return body
    return json.dumps(rewrite_last_user_message(payload, enhanced)).encode()


def _effective_port(url: str) -> tuple[str | None, int]:
    parts = urlsplit(url)
    port = parts.port
    if port is None:
        port = 443 if parts.scheme == "https" else 80
    return parts.hostname, port


def check_recursion(cfg: AppConfig) -> None:
    for url in (cfg.upstream.base_url, cfg.enhancer.api_url):
        if not url:
            continue
        host, port = _effective_port(url)
        if host in LOOPBACK_HOSTS and port == cfg.server.port:
            raise ConfigError(
                f"{url} points at the proxy itself "
                f"({cfg.server.host}:{cfg.server.port})"
            )


def check_bind_host(host: str, allow_remote: bool) -> None:
    if allow_remote or host in LOOPBACK_HOSTS:
        return
    raise ConfigError(
        f"Refusing to bind {host}: pass --allow-remote to expose the proxy."
    )


def log_enhancement(cfg: ServerConfig, record: dict) -> None:
    if not cfg.log_enabled:
        return
    try:
        cfg.log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(cfg.log_path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, (json.dumps(record) + "\n").encode())
        finally:
            os.close(fd)
    except OSError:
        pass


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
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            body = await _maybe_enhance(body, cfg, request.app.state.client)
        target = upstream_target(cfg.upstream.base_url, request.url.path)
        if request.url.query:
            target = f"{target}?{request.url.query}"
        raw_headers = [
            (name.decode("latin-1"), value.decode("latin-1"))
            for name, value in request.scope["headers"]
        ]
        headers = filter_request_headers(raw_headers, cfg.upstream.api_key)
        headers.extend((str(k), str(v)) for k, v in cfg.upstream.extra_headers.items())
        client: httpx.AsyncClient = request.app.state.client
        upstream_request = client.build_request(
            request.method, target, headers=headers, content=body
        )
        try:
            upstream_response = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as exc:
            return PlainTextResponse(f"upstream error: {exc}", status_code=502)
        response = StreamingResponse(
            _response_stream(upstream_response),
            status_code=upstream_response.status_code,
        )
        response.raw_headers = [
            (name.encode("latin-1"), value.encode("latin-1"))
            for name, value in filter_response_headers(upstream_response.headers)
        ]
        return response

    return Starlette(
        routes=[
            Route(
                "/{path:path}",
                endpoint,
                methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
            )
        ],
        lifespan=lifespan,
    )
