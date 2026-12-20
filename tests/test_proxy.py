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
    assert upstream_target("https://up.example/v1", "/v1") == "https://up.example/v1"


def test_request_headers_filtered():
    headers = [("host", "localhost:8787"), ("accept-encoding", "gzip"),
               ("content-length", "5"), ("connection", "keep-alive"),
               ("x-keep", "1"), ("authorization", "Bearer client")]
    assert filter_request_headers(headers, None) == [("x-keep", "1"),
                                                     ("authorization", "Bearer client")]
    assert filter_request_headers(headers, "up-key") == [("x-keep", "1"),
                                                         ("authorization", "Bearer up-key")]


def test_response_headers_filtered():
    headers = {"content-encoding": "gzip", "content-length": "10", "transfer-encoding": "chunked",
               "content-type": "application/json", "x-up": "1"}
    assert filter_response_headers(headers) == [("content-type", "application/json"),
                                                ("x-up", "1")]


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


import json

from openprompter.proxy import get_last_user_text, rewrite_last_user_message


def chat_body(content="rough prompt", model="gpt-x"):
    return {"model": model, "messages": [{"role": "user", "content": content}]}


def test_get_last_user_text_string():
    body = {"messages": [{"role": "user", "content": "first"},
                         {"role": "assistant", "content": "reply"},
                         {"role": "user", "content": "last"}]}
    assert get_last_user_text(body) == "last"


def test_get_last_user_text_content_array():
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "a"},
        {"type": "image_url", "image_url": {"url": "http://img"}},
        {"type": "text", "text": "b"},
    ]}]}
    assert get_last_user_text(body) == "a\nb"


def test_get_last_user_text_none():
    assert get_last_user_text({"messages": [{"role": "assistant", "content": "x"}]}) is None
    assert get_last_user_text({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "http://img"}}]}]}) is None
    assert get_last_user_text({}) is None


def test_rewrite_does_not_mutate_input():
    body = chat_body()
    new = rewrite_last_user_message(body, "better")
    assert new["messages"][0]["content"] == "better"
    assert body["messages"][0]["content"] == "rough prompt"


def test_rewrite_content_array_preserves_image():
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "http://img"}},
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
    ]}]}
    parts = rewrite_last_user_message(body, "better")["messages"][0]["content"]
    assert parts == [{"type": "image_url", "image_url": {"url": "http://img"}},
                     {"type": "text", "text": "better"}]


def enhancer_app(upstream_handler, enhancer_handler, server_kw=None, **enh_kw):
    enh = Config(provider="openai", api_url="https://enh.example/v1/chat/completions",
                 model="em", api_key="ek", **enh_kw)

    def handler(request):
        if request.url.host == "enh.example":
            return enhancer_handler(request)
        return upstream_handler(request)

    cfg = AppConfig(upstream=UpstreamConfig(base_url="https://up.example/v1"),
                    enhancer=enh,
                    server=ServerConfig(**{"log_enabled": False, **(server_kw or {})}))
    return TestClient(create_app(cfg, transport=httpx.MockTransport(handler)))


def test_chat_request_enhanced():
    seen = {}

    def upstream(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True})

    def enhancer(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "Enhanced!"}}]})

    with enhancer_app(upstream, enhancer) as client:
        r = client.post("/v1/chat/completions", json=chat_body())
    assert r.status_code == 200
    assert seen["body"]["messages"][-1]["content"] == "Enhanced!"


def test_enhancer_error_forwards_original():
    seen = {}

    def upstream(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={})

    def enhancer(request):
        return httpx.Response(500, json={"error": "boom"})

    with enhancer_app(upstream, enhancer) as client:
        client.post("/v1/chat/completions", json=chat_body())
    assert seen["body"]["messages"][-1]["content"] == "rough prompt"


def test_empty_enhancement_forwards_original():
    seen = {}

    def upstream(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={})

    def enhancer(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]})

    with enhancer_app(upstream, enhancer) as client:
        client.post("/v1/chat/completions", json=chat_body())
    assert seen["body"]["messages"][-1]["content"] == "rough prompt"


def test_skip_rules_forward_original():
    seen = {}

    def upstream(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={})

    def enhancer(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "Enhanced!"}}]})

    with enhancer_app(upstream, enhancer, min_chars=100) as client:
        client.post("/v1/chat/completions", json=chat_body())
    assert seen["body"]["messages"][-1]["content"] == "rough prompt"


def test_malformed_json_forwarded_unchanged():
    seen = {}

    def upstream(request):
        seen["body"] = request.content
        return httpx.Response(200, json={})

    with make_client(upstream) as client:
        client.post("/v1/chat/completions", content=b"not json",
                    headers={"content-type": "application/json"})
    assert seen["body"] == b"not json"


def test_content_array_enhanced_preserves_image():
    seen = {}

    def upstream(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={})

    def enhancer(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "Better"}}]})

    body = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "http://img"}},
        {"type": "text", "text": "a"}]}]}
    with enhancer_app(upstream, enhancer) as client:
        client.post("/v1/chat/completions", json=body)
    assert seen["body"]["messages"][0]["content"] == [
        {"type": "image_url", "image_url": {"url": "http://img"}},
        {"type": "text", "text": "Better"}]


from openprompter.proxy import check_bind_host, check_recursion, log_enhancement


def test_check_recursion_rejects_self_targets():
    cfg = AppConfig(upstream=UpstreamConfig(base_url="http://127.0.0.1:8787/v1"),
                    enhancer=Config(enabled=False, api_url="https://enh.example/x"),
                    server=ServerConfig(port=8787))
    with pytest.raises(ConfigError):
        check_recursion(cfg)
    cfg.upstream.base_url = "https://up.example/v1"
    cfg.enhancer.api_url = "http://localhost:8787/v1/chat/completions"
    with pytest.raises(ConfigError):
        check_recursion(cfg)
    cfg.enhancer.api_url = "https://enh.example/x"
    check_recursion(cfg)


def test_check_bind_host():
    check_bind_host("127.0.0.1", allow_remote=False)
    check_bind_host("localhost", allow_remote=False)
    with pytest.raises(ConfigError):
        check_bind_host("0.0.0.0", allow_remote=False)
    check_bind_host("0.0.0.0", allow_remote=True)


def test_log_written_with_0600(tmp_path):
    log = tmp_path / "logs" / "enh.jsonl"
    log_enhancement(ServerConfig(log_path=log), {"status": "enhanced", "original": "a"})
    record = json.loads(log.read_text().strip())
    assert record["status"] == "enhanced"
    assert (log.stat().st_mode & 0o777) == 0o600


def test_log_disabled_writes_nothing(tmp_path):
    log = tmp_path / "enh.jsonl"
    log_enhancement(ServerConfig(log_enabled=False, log_path=log), {"status": "enhanced"})
    assert not log.exists()


def test_log_unwritable_path_does_not_raise(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    log_enhancement(ServerConfig(log_path=blocker / "sub" / "enh.jsonl"), {"status": "x"})


def test_proxy_logs_enhanced_and_fallback(tmp_path):
    log = tmp_path / "enh.jsonl"

    def upstream(request):
        return httpx.Response(200, json={})

    def enhancer(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "Better"}}]})

    with enhancer_app(upstream, enhancer, server_kw={"log_path": log, "log_enabled": True}) as client:
        client.post("/v1/chat/completions", json=chat_body())
    first = json.loads(log.read_text().splitlines()[0])
    assert first["status"] == "enhanced"
    assert first["original"] == "rough prompt"
    assert first["enhanced"] == "Better"

    def failing(request):
        return httpx.Response(500)

    with enhancer_app(upstream, failing, server_kw={"log_path": log, "log_enabled": True}) as client:
        client.post("/v1/chat/completions", json=chat_body())
    second = json.loads(log.read_text().splitlines()[1])
    assert second["status"] == "fallback_error"
    assert second["enhanced"] is None


def test_proxy_logs_timeout_status(tmp_path):
    log = tmp_path / "enh.jsonl"

    def upstream(request):
        return httpx.Response(200, json={})

    def timeout(request):
        raise httpx.TimeoutException("slow")

    with enhancer_app(upstream, timeout, server_kw={"log_path": log, "log_enabled": True}) as client:
        client.post("/v1/chat/completions", json=chat_body())
    assert json.loads(log.read_text().splitlines()[0])["status"] == "fallback_timeout"


def test_disabled_enhancer_does_not_log(tmp_path):
    log = tmp_path / "enh.jsonl"

    def upstream(request):
        return httpx.Response(200, json={})

    def enhancer(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "X"}}]})

    with enhancer_app(upstream, enhancer, server_kw={"log_path": log, "log_enabled": True},
                      enabled=False) as client:
        client.post("/v1/chat/completions", json=chat_body())
    assert not log.exists()


def test_unexpected_enhancer_exception_forwards_original(monkeypatch):
    seen = {}

    def upstream(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={})

    def enhancer(request):
        return httpx.Response(200)

    async def boom(*args, **kwargs):
        raise RuntimeError("enhancer bug")

    monkeypatch.setattr("openprompter.proxy.enhance_prompt", boom)
    with enhancer_app(upstream, enhancer) as client:
        r = client.post("/v1/chat/completions", json=chat_body())
    assert r.status_code == 200
    assert seen["body"]["messages"][-1]["content"] == "rough prompt"


def test_duplicate_request_headers_forwarded():
    seen = {}

    def handler(request):
        seen["cookies"] = request.headers.get_list("cookie")
        return httpx.Response(200)

    with make_client(handler) as client:
        client.get("/v1/models", headers=[("cookie", "a=1"), ("cookie", "b=2")])
    assert seen["cookies"] == ["a=1", "b=2"]


def test_duplicate_response_headers_preserved():
    def handler(request):
        return httpx.Response(200, headers=[("set-cookie", "a=1"), ("set-cookie", "b=2")])

    with make_client(handler) as client:
        r = client.get("/v1/models")
    assert r.headers.get_list("set-cookie") == ["a=1", "b=2"]


def test_sse_chunks_passthrough():
    payload = b"data: one\n\ndata: two\n\n"

    def handler(request):
        return httpx.Response(200, content=payload,
                              headers={"content-type": "text/event-stream"})

    with make_client(handler) as client:
        with client.stream("GET", "/v1/models") as r:
            streamed = b"".join(r.iter_bytes())
    assert streamed == payload
    assert r.headers["content-type"] == "text/event-stream"


def test_query_string_forwarded():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200)

    with make_client(handler) as client:
        client.get("/v1/models?foo=bar")
    assert seen["url"] == "https://up.example/v1/models?foo=bar"


def test_client_authorization_forwarded():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200)

    with make_client(handler) as client:
        client.get("/v1/models", headers={"Authorization": "Bearer client"})
    assert seen["auth"] == "Bearer client"


def test_existing_log_file_tightened_to_0600(tmp_path):
    log = tmp_path / "enh.jsonl"
    log.write_text("")
    log.chmod(0o644)
    log_enhancement(ServerConfig(log_path=log), {"status": "x"})
    assert (log.stat().st_mode & 0o777) == 0o600
