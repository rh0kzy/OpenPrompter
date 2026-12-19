import gzip

import httpx
import pytest
from starlette.testclient import TestClient

from openprompter.config import AppConfig, Config, ConfigError, ServerConfig, UpstreamConfig
from openprompter.proxy import (
    create_app,
    filter_request_headers,
    filter_response_headers,
    upstream_target,
)


def app_cfg(**upstream_kw):
    up = dict(base_url="https://up.example/v1")
    up.update(upstream_kw)
    return AppConfig(upstream=UpstreamConfig(**up),
                     enhancer=Config(enabled=False),
                     server=ServerConfig())


def make_client(handler, cfg=None):
    cfg = cfg or app_cfg()
    return TestClient(create_app(cfg, transport=httpx.MockTransport(handler)))


def test_upstream_target():
    assert upstream_target("https://up.example/v1", "/v1/chat/completions") == "https://up.example/v1/chat/completions"
    assert upstream_target("https://up.example", "/v1/models") == "https://up.example/v1/models"
    assert upstream_target("https://up.example/openai/v1", "/v1/chat/completions") == "https://up.example/openai/v1/chat/completions"


def test_request_headers_filtered():
    headers = {"host": "localhost:8787", "accept-encoding": "gzip", "content-length": "5",
               "connection": "keep-alive", "x-keep": "1", "authorization": "Bearer client"}
    assert filter_request_headers(headers, None) == {"x-keep": "1", "authorization": "Bearer client"}
    assert filter_request_headers(headers, "up-key")["authorization"] == "Bearer up-key"


def test_response_headers_filtered():
    headers = {"content-encoding": "gzip", "content-length": "10", "transfer-encoding": "chunked",
               "content-type": "application/json", "x-up": "1"}
    assert filter_response_headers(headers) == {"content-type": "application/json", "x-up": "1"}


def test_passthrough_non_chat_path():
    seen = {}

    def handler(request):
        seen["method"] = request.method
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"data": []})

    with make_client(handler) as client:
        r = client.get("/v1/models")
    assert r.status_code == 200
    assert r.json() == {"data": []}
    assert seen == {"method": "GET", "url": "https://up.example/v1/models"}


def test_gzip_upstream_response_is_decoded():
    def handler(request):
        payload = gzip.compress(b"hello world")
        return httpx.Response(200, content=payload,
                              headers={"content-encoding": "gzip",
                                       "content-length": str(len(payload))})

    with make_client(handler) as client:
        r = client.get("/v1/models")
    assert r.content == b"hello world"
    assert "content-encoding" not in r.headers
    assert "content-length" not in r.headers


def test_upstream_error_status_forwarded():
    def handler(request):
        return httpx.Response(429, json={"error": "rate limited"})

    with make_client(handler) as client:
        r = client.get("/v1/models")
    assert r.status_code == 429
    assert r.json() == {"error": "rate limited"}


def test_upstream_unreachable_returns_502():
    def handler(request):
        raise httpx.ConnectError("no route")

    with make_client(handler) as client:
        r = client.get("/v1/models")
    assert r.status_code == 502


def test_extra_headers_sent_upstream():
    seen = {}

    def handler(request):
        seen["x-extra"] = request.headers.get("x-extra")
        return httpx.Response(200)

    with make_client(handler, cfg=app_cfg(extra_headers={"X-Extra": "1"})) as client:
        client.get("/v1/models")
    assert seen["x-extra"] == "1"


def test_create_app_validates_upstream():
    with pytest.raises(ConfigError):
        create_app(AppConfig(upstream=UpstreamConfig(), enhancer=Config(enabled=False),
                             server=ServerConfig()))
    with pytest.raises(ConfigError):
        create_app(AppConfig(upstream=UpstreamConfig(base_url="https://x/v1", style="anthropic"),
                             enhancer=Config(enabled=False), server=ServerConfig()))
