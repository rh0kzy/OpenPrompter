# OpenPrompter Proxy v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local OpenAI-compatible proxy that rewrites the last user message with a configurable AI API before forwarding the request upstream, plus a CLI (`serve`, `enhance`).

**Architecture:** A Starlette ASGI app (served by uvicorn) around one shared `httpx.AsyncClient`. The enhancer core is a pure async function that builds provider-specific requests (OpenAI-compatible or Anthropic), parses their responses, and raises typed errors; every failure in the proxy falls back to forwarding the original body. Config is loaded from `.openprompter.json` plus environment variables into `AppConfig`.

**Tech Stack:** Python 3.10+, httpx, Starlette, uvicorn, pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-openprompter-proxy-design.md`

## Global Constraints

- Python >= 3.10; keep `from __future__ import annotations` and type hints, matching `config.py`.
- Inbound API is OpenAI-compatible only (`/v1/chat/completions`); the upstream must be OpenAI-style.
- Never break a request: any enhancer failure forwards the original body unchanged.
- Proxy binds loopback by default; a non-loopback host requires explicit `--allow-remote`.
- API keys come from env or config file and are never logged.
- Enhancer default timeout 8 s; prompts longer than 12000 chars are skipped; the log file is created with mode `0600`.
- Only the last user message is enhanced.
- Header names are handled lowercase (HTTP is case-insensitive).

## Review Focus

1. Gzip or chunked upstream responses: the client must receive decoded bytes with no stale `Content-Encoding`/`Content-Length`.
2. Client disconnect mid-stream: the upstream response must be closed (manual check; the generator's `finally` handles it).
3. Authorization precedence: a configured upstream key wins; otherwise the client's header is forwarded untouched.
4. Malformed or non-chat JSON: forwarded unchanged, never a proxy 500.
5. Enhancer HTTP 200 with an error-shaped body: treated as fallback, original forwarded.

---

### Task 1: Proxy configuration model

**Files:**
- Modify: `pyproject.toml`
- Modify: `openprompter/config.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: existing `PROVIDERS`, `CONFIG_NAME`, `ConfigError`, `_find_project_config`.
- Produces:
  - `Config` (enhancer) gains: `timeout_s: float = 8.0`, `enabled: bool = True`, `min_chars: int = 0`, `max_prompt_chars: int = 12000`, `skip_regexes: list[str] = []`.
  - `@dataclass UpstreamConfig(base_url: str = "", api_key: str | None = None, extra_headers: dict[str, str] = {}, style: str = "openai")`
  - `@dataclass ServerConfig(host: str = "127.0.0.1", port: int = 8787, log_enabled: bool = True, log_path: Path = <~/.local/share/openprompter/enhancements.jsonl>)`
  - `@dataclass AppConfig(upstream: UpstreamConfig, enhancer: Config, server: ServerConfig)`
  - `load_app_config(cwd: Path | None = None, provider_override: str | None = None) -> AppConfig`
  - `normalize_upstream_base(url: str) -> str`
  - `load_config(...) -> Config` stays, as a wrapper around `load_app_config(...).enhancer`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_config.py
import json

import pytest

from openprompter.config import (
    ConfigError,
    load_app_config,
    load_config,
    normalize_upstream_base,
)


def write_cfg(tmp_path, data):
    (tmp_path / ".openprompter.json").write_text(json.dumps(data))


def test_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg = load_app_config(tmp_path)
    assert cfg.enhancer.provider == "openai"
    assert cfg.enhancer.timeout_s == 8.0
    assert cfg.enhancer.enabled is True
    assert cfg.enhancer.max_prompt_chars == 12000
    assert cfg.server.host == "127.0.0.1"
    assert cfg.server.port == 8787
    assert cfg.upstream.base_url == ""
    assert cfg.upstream.style == "openai"


def test_legacy_top_level_keys_map_to_enhancer(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENPROMPTER_API_KEY", "sk-test")
    write_cfg(tmp_path, {"provider": "groq", "model": "m1",
                         "api_url": "http://x/v1/chat/completions"})
    cfg = load_app_config(tmp_path)
    assert cfg.enhancer.provider == "groq"
    assert cfg.enhancer.model == "m1"
    assert cfg.enhancer.api_url == "http://x/v1/chat/completions"


def test_nested_sections_override_legacy(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    write_cfg(tmp_path, {
        "model": "old",
        "enhancer": {"model": "new"},
        "upstream": {"base_url": "https://api.openai.com/v1/"},
        "server": {"port": 9000},
    })
    cfg = load_app_config(tmp_path)
    assert cfg.enhancer.model == "new"
    assert cfg.upstream.base_url == "https://api.openai.com/v1"
    assert cfg.server.port == 9000


def test_env_overrides_file(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENPROMPTER_MODEL", "env-model")
    monkeypatch.setenv("OPENPROMPTER_PORT", "9999")
    write_cfg(tmp_path, {"enhancer": {"model": "file-model"}})
    cfg = load_app_config(tmp_path)
    assert cfg.enhancer.model == "env-model"
    assert cfg.server.port == 9999


def test_upstream_key_and_headers(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENPROMPTER_UPSTREAM_API_KEY", "up-key")
    write_cfg(tmp_path, {"upstream": {"base_url": "http://localhost:9001",
                                      "extra_headers": {"X-A": "1"}}})
    cfg = load_app_config(tmp_path)
    assert cfg.upstream.api_key == "up-key"
    assert cfg.upstream.extra_headers == {"X-A": "1"}


def test_normalize_upstream_base():
    assert normalize_upstream_base("https://api.openai.com/v1/chat/completions") == "https://api.openai.com/v1"
    assert normalize_upstream_base("https://api.openai.com/v1/") == "https://api.openai.com/v1"
    assert normalize_upstream_base(" https://x.dev ") == "https://x.dev"


def test_skip_regexes_validated(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    write_cfg(tmp_path, {"enhancer": {"skip_regexes": ["("]}})
    with pytest.raises(ConfigError):
        load_app_config(tmp_path)


def test_disabled_enhancer_needs_no_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    write_cfg(tmp_path, {"enhancer": {"enabled": False}})
    assert load_app_config(tmp_path).enhancer.enabled is False


def test_enabled_enhancer_requires_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        load_app_config(tmp_path)


def test_invalid_port(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENPROMPTER_PORT", "70000")
    with pytest.raises(ConfigError):
        load_app_config(tmp_path)


def test_load_config_wrapper(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert load_config(tmp_path).provider == "openai"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_config.py -v`
Expected: collection error (`load_app_config` / `normalize_upstream_base` not defined).

- [ ] **Step 3: Implement**

`pyproject.toml`:

```toml
dependencies = [
    "httpx>=0.27",
    "starlette>=0.37",
    "uvicorn>=0.30",
]

[project.optional-dependencies]
test = ["pytest>=8"]
```

`openprompter/config.py`:
- Add the new fields to `Config`; add `UpstreamConfig`, `ServerConfig`, `AppConfig`.
- `load_app_config` reads the same file once (via `_find_project_config`), then resolves, in order env > nested section > legacy top-level key > preset/default:
  - enhancer: `provider` (`OPENPROMPTER_ENHANCER_PROVIDER`, falling back to `OPENPROMPTER_PROVIDER`), `model`, `api_url`, `api_key`, `timeout_s` (`OPENPROMPTER_TIMEOUT_S`), `enabled`, `min_chars`, `max_prompt_chars`, `skip_regexes`.
  - upstream: `base_url` (`OPENPROMPTER_UPSTREAM_URL`), `api_key` (`OPENPROMPTER_UPSTREAM_API_KEY`), `extra_headers`, `style`.
  - server: `host` (`OPENPROMPTER_HOST`), `port` (`OPENPROMPTER_PORT`), `log_enabled`, `log_path` (`OPENPROMPTER_LOG_PATH`, `expanduser()`).
- Validate: port 1-65535 (int conversion errors are `ConfigError`), `timeout_s > 0`, every skip regex compiles.
- Keep the existing "no API key" error only when `enabled` is true.
- `normalize_upstream_base`: strip whitespace, trailing `/`, and a trailing `/chat/completions`, then strip `/` again.
- `load_config` becomes `return load_app_config(cwd, provider_override).enhancer`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_config.py -v`
Expected: PASS (11 tests).

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml openprompter/config.py tests/test_config.py
git commit -m "feat(config): add proxy config model and dependencies"
```

---

### Task 2: Enhancer core

**Files:**
- Create: `openprompter/enhancer.py`
- Create: `tests/test_enhancer.py`

**Interfaces:**
- Consumes: `Config` from Task 1.
- Produces:
  - `class EnhancerError(Exception)`, `class EnhancerTimeout(EnhancerError)`, `class EnhancerEmpty(EnhancerError)`
  - `SYSTEM_PROMPT: str`
  - `clean_output(text: str) -> str`
  - `should_enhance(prompt: str, cfg: Config) -> bool`
  - `build_enhancer_request(prompt: str, cfg: Config) -> httpx.Request`
  - `parse_enhancer_response(data: dict, style: str) -> str` (raises `EnhancerError`/`EnhancerEmpty`)
  - `async def enhance_prompt(prompt: str, cfg: Config, client: httpx.AsyncClient) -> str`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_enhancer.py
import asyncio
import json

import httpx
import pytest

from openprompter.config import Config
from openprompter.enhancer import (
    EnhancerError,
    SYSTEM_PROMPT,
    build_enhancer_request,
    clean_output,
    enhance_prompt,
    parse_enhancer_response,
    should_enhance,
)


def cfg(**kw):
    base = dict(provider="openai", api_url="https://enh.example/v1/chat/completions",
                model="m", api_key="k", style="openai")
    base.update(kw)
    return Config(**base)


def test_openai_request_shape():
    req = build_enhancer_request("make it better", cfg())
    assert req.method == "POST"
    assert str(req.url) == "https://enh.example/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer k"
    body = json.loads(req.content)
    assert body["model"] == "m"
    assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert body["messages"][1] == {"role": "user", "content": "make it better"}


def test_anthropic_request_shape():
    req = build_enhancer_request(
        "hi", cfg(provider="anthropic", style="anthropic",
                  api_url="https://api.anthropic.com/v1/messages"))
    assert req.headers["x-api-key"] == "k"
    assert req.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(req.content)
    assert body["system"] == SYSTEM_PROMPT
    assert body["max_tokens"] == 4096
    assert body["messages"] == [{"role": "user", "content": "hi"}]


def test_parse_openai_response():
    assert parse_enhancer_response(
        {"choices": [{"message": {"content": " Better prompt "}}]}, "openai") == "Better prompt"


def test_parse_anthropic_response():
    data = {"content": [{"type": "text", "text": "Hello "},
                        {"type": "text", "text": "world"}]}
    assert parse_enhancer_response(data, "anthropic") == "Hello world"


def test_parse_error_shaped_200():
    with pytest.raises(EnhancerError):
        parse_enhancer_response({"error": {"message": "nope"}}, "openai")
    with pytest.raises(EnhancerError):
        parse_enhancer_response({"content": []}, "anthropic")


def test_clean_output_strips_fences_and_quotes():
    assert clean_output("```text\nHello\n```") == "Hello"
    assert clean_output('"Hello"') == "Hello"
    assert clean_output("  Hello  ") == "Hello"


def test_should_enhance_rules():
    assert should_enhance("hello", cfg()) is True
    assert should_enhance("   ", cfg()) is False
    assert should_enhance("hello", cfg(enabled=False)) is False
    assert should_enhance("ab", cfg(min_chars=3)) is False
    assert should_enhance("x" * 20, cfg(max_prompt_chars=10)) is False
    assert should_enhance("skip me", cfg(skip_regexes=["skip"])) is False


def run_with(handler, coro_factory):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await coro_factory(client)
    return asyncio.run(run())


def test_enhance_prompt_success():
    handler = lambda request: httpx.Response(
        200, json={"choices": [{"message": {"content": "Enhanced!"}}]})
    assert run_with(handler, lambda c: enhance_prompt("rough", cfg(), c)) == "Enhanced!"


def test_enhance_prompt_http_error():
    handler = lambda request: httpx.Response(500, json={"error": "boom"})
    with pytest.raises(EnhancerError):
        run_with(handler, lambda c: enhance_prompt("rough", cfg(), c))


def test_enhance_prompt_timeout():
    def handler(request):
        raise httpx.TimeoutException("slow")
    with pytest.raises(EnhancerError):
        run_with(handler, lambda c: enhance_prompt("rough", cfg(), c))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_enhancer.py -v`
Expected: collection error (`openprompter.enhancer` not found).

- [ ] **Step 3: Implement `openprompter/enhancer.py`**

Pin `SYSTEM_PROMPT` verbatim:

```
You rewrite prompts. Given a rough prompt from a user, produce a clearer, more professional, more effective version of the same prompt. Preserve the user's intent, language, constraints, code, names and numbers exactly. Do not add requirements, context or facts the user did not provide. If the prompt is already clear and complete, return it unchanged. Output only the rewritten prompt: no explanation, no preamble, no quotes.
```

- `build_enhancer_request`: `httpx.Request("POST", cfg.api_url, headers=..., json=...)`. OpenAI style: `{"model": cfg.model, "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}], "temperature": 0.2}` with `Authorization: Bearer <key>`. Anthropic style: `{"model": cfg.model, "max_tokens": 4096, "system": SYSTEM_PROMPT, "messages": [{"role": "user", "content": prompt}]}` with `x-api-key` and `anthropic-version: 2023-06-01`. Merge `cfg.extra_headers`.
- `parse_enhancer_response`: OpenAI reads `data["choices"][0]["message"]["content"]`; Anthropic joins `block["text"]` for `block["type"] == "text"`. Raise `EnhancerError` on missing/error shapes, then `clean_output`; raise `EnhancerEmpty` if the result is empty.
- `clean_output`: strip; if fenced in backticks (first line starts with ```` ``` ```` and last line is ```` ``` ````), drop both fence lines; strip one matching pair of `"` or `'` quotes.
- `should_enhance`: `enabled` and `min_chars <= len(prompt.strip()) <= max_prompt_chars` and no skip regex matches (`re.search`).
- `enhance_prompt`: send with `timeout=cfg.timeout_s`; map `httpx.TimeoutException` to `EnhancerTimeout`, other `httpx.HTTPError` and status >= 400 / invalid JSON to `EnhancerError`; return `parse_enhancer_response(resp.json(), cfg.style)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_enhancer.py -v`
Expected: PASS (10 tests).

- [ ] **Step 5: Commit**

```bash
git add openprompter/enhancer.py tests/test_enhancer.py
git commit -m "feat(enhancer): add provider-agnostic prompt enhancer core"
```

---

### Task 3: Proxy app and streaming passthrough

**Files:**
- Create: `openprompter/proxy.py`
- Create: `tests/test_proxy.py`

**Interfaces:**
- Consumes: `AppConfig`, `UpstreamConfig`, `ServerConfig`, `Config`, `ConfigError`.
- Produces:
  - `upstream_target(base_url: str, path: str) -> str`
  - `filter_request_headers(headers: dict[str, str], upstream_api_key: str | None) -> dict[str, str]`
  - `filter_response_headers(headers: dict[str, str]) -> dict[str, str]`
  - `create_app(cfg: AppConfig, transport: httpx.AsyncBaseTransport | None = None) -> Starlette`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_proxy.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_proxy.py -v`
Expected: collection error (`openprompter.proxy` not found).

- [ ] **Step 3: Implement `openprompter/proxy.py`**

- `upstream_target`: if `base_url` ends with `/v1` and `path` starts with `/v1/`, drop the path's `/v1` prefix; return `base_url.rstrip("/") + path`.
- `filter_request_headers`: lowercase keys; drop hop-by-hop (`connection`, `keep-alive`, `proxy-authenticate`, `proxy-authorization`, `te`, `trailers`, `transfer-encoding`, `upgrade`), `host`, `accept-encoding`, `content-length`; if `upstream_api_key` is set, replace `authorization` with `Bearer <key>`.
- `filter_response_headers`: lowercase keys; drop the same hop-by-hop set plus `content-encoding`, `content-length`.
- `create_app`:
  - Raise `ConfigError` if `cfg.upstream.base_url` is empty or `cfg.upstream.style != "openai"`.
  - Lifespan creates `httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(connect=10, read=None, write=30, pool=10))` in `app.state.client` and closes it on shutdown.
  - One route `Route("/{path:path}", endpoint)` (all methods).
  - endpoint: read `await request.body()`; build target from `request.url.path` + query; filter headers and add `cfg.upstream.extra_headers`; `resp = await client.send(client.build_request(method, target, headers=headers, content=body), stream=True)`; return `StreamingResponse(response_stream(resp), status_code=resp.status_code, headers=filter_response_headers(dict(resp.headers)))`.
  - `response_stream` is an async generator: `try: async for chunk in resp.aiter_bytes(): yield chunk; finally: await resp.aclose()` (use `aiter_bytes`, which decodes content-encoding).
  - Catch `httpx.HTTPError` around `send` and return `PlainTextResponse(f"upstream error: {exc}", status_code=502)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_proxy.py -v`
Expected: PASS (9 tests).

- [ ] **Step 5: Commit**

```bash
git add openprompter/proxy.py tests/test_proxy.py
git commit -m "feat(proxy): add streaming OpenAI-compatible passthrough proxy"
```

---

### Task 4: Enhancement pipeline with fallback

**Files:**
- Modify: `openprompter/proxy.py`
- Modify: `tests/test_proxy.py`

**Interfaces:**
- Consumes: `enhance_prompt`, `should_enhance`, `EnhancerError` from Task 2; `create_app` internals from Task 3.
- Produces:
  - `get_last_user_text(body: dict) -> str | None` - string content, or text parts joined with `"\n"`; `None` when there is no user message or it has no text.
  - `rewrite_last_user_message(body: dict, new_text: str) -> dict` - returns a new body; the input is not mutated. String content is replaced. For a part list, the text parts are replaced by one `{"type": "text", "text": new_text}` at the position of the first text part, non-text parts stay in order.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_proxy.py`)

```python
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
                    enhancer=enh, server=ServerConfig(**(server_kw or {})))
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_proxy.py -v`
Expected: FAIL (`get_last_user_text` not defined; chat requests not enhanced).

- [ ] **Step 3: Implement in `openprompter/proxy.py`**

- Add `get_last_user_text` and `rewrite_last_user_message` per the Interfaces block (build new dicts, do not mutate).
- In the endpoint, only when `request.method == "POST" and request.url.path == "/v1/chat/completions"`: parse JSON (`json.loads`; on any error keep the original bytes), get the last user text, and if `should_enhance(text, cfg.enhancer)`, call `await enhance_prompt(text, cfg.enhancer, app.state.client)` inside `try/except EnhancerError`; on success rewrite the body and re-encode it. Every other case forwards the original bytes.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_proxy.py -v`
Expected: PASS (17 tests).

- [ ] **Step 5: Commit**

```bash
git add openprompter/proxy.py tests/test_proxy.py
git commit -m "feat(proxy): enhance last user message with fallback"
```

---

### Task 5: Logging and safety guards

**Files:**
- Modify: `openprompter/proxy.py`
- Modify: `tests/test_proxy.py`

**Interfaces:**
- Consumes: `ServerConfig`, `AppConfig`, `EnhancerTimeout`, `EnhancerEmpty` (both defined in Task 2).
- Produces:
  - `check_recursion(cfg: AppConfig) -> None` (raises `ConfigError`)
  - `check_bind_host(host: str, allow_remote: bool) -> None` (raises `ConfigError`)
  - `log_enhancement(cfg: ServerConfig, record: dict) -> None`

- [ ] **Step 1: Write the failing tests** (append to `tests/test_proxy.py`)

```python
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

    with enhancer_app(upstream, enhancer, server_kw={"log_path": log}) as client:
        client.post("/v1/chat/completions", json=chat_body())
    first = json.loads(log.read_text().splitlines()[0])
    assert first["status"] == "enhanced"
    assert first["original"] == "rough prompt"
    assert first["enhanced"] == "Better"

    def failing(request):
        return httpx.Response(500)

    with enhancer_app(upstream, failing, server_kw={"log_path": log}) as client:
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

    with enhancer_app(upstream, timeout, server_kw={"log_path": log}) as client:
        client.post("/v1/chat/completions", json=chat_body())
    assert json.loads(log.read_text().splitlines()[0])["status"] == "fallback_timeout"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_proxy.py -v`
Expected: FAIL (guards and log functions missing; `server_kw` unsupported).

- [ ] **Step 3: Implement**

`openprompter/proxy.py`:
- `check_bind_host`: loopback set `{"127.0.0.1", "localhost", "::1"}`; anything else raises `ConfigError` unless `allow_remote`. The message must contain `allow-remote` (the CLI test checks for it).
- `check_recursion`: parse `cfg.upstream.base_url` and `cfg.enhancer.api_url` with `urllib.parse.urlsplit`; if the host is loopback and `(port or default for scheme) == cfg.server.port`, raise `ConfigError` naming the offending URL.
- `log_enhancement`: return if disabled; `cfg.log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)`; `fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)`; write `json.dumps(record) + "\n"`; close; swallow `OSError`.
- In the endpoint, build the record (`timestamp` = `datetime.now(timezone.utc).isoformat()`, `model` from the request body, `enhancer_model`, `duration_ms` measured with `time.perf_counter()`, `status`, `original`, `enhanced`) and log it for `enhanced`, `skipped`, `fallback_timeout`, `fallback_error`, `fallback_empty`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_proxy.py -v`
Expected: PASS (23 tests).

- [ ] **Step 5: Commit**

```bash
git add openprompter/proxy.py openprompter/enhancer.py tests/test_proxy.py
git commit -m "feat(proxy): add enhancement log and safety guards"
```

---

### Task 6: CLI (`serve`, `enhance`)

**Files:**
- Create: `openprompter/cli.py`
- Create: `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_app_config`, `load_config`, `create_app`, `check_recursion`, `check_bind_host`, `enhance_prompt`, `should_enhance`.
- Produces: `main(argv: list[str] | None = None) -> int`, `cmd_serve(args) -> int`, `cmd_enhance(args) -> int`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_cli.py
import io

from openprompter import cli
from openprompter.config import AppConfig, Config, ConfigError, ServerConfig, UpstreamConfig
from openprompter.enhancer import EnhancerError


def fake_cfg():
    return AppConfig(upstream=UpstreamConfig(base_url="https://up.example/v1"),
                     enhancer=Config(enabled=True), server=ServerConfig())


def test_enhance_prints_result(monkeypatch, capsys):
    async def fake(prompt, cfg, client):
        return "BETTER " + prompt
    monkeypatch.setattr(cli, "load_config", lambda: Config(enabled=True))
    monkeypatch.setattr(cli, "enhance_prompt", fake)
    assert cli.main(["enhance", "make", "this", "better"]) == 0
    assert capsys.readouterr().out.strip() == "BETTER make this better"


def test_enhance_reads_stdin(monkeypatch, capsys):
    async def fake(prompt, cfg, client):
        return "BETTER " + prompt
    monkeypatch.setattr(cli, "load_config", lambda: Config(enabled=True))
    monkeypatch.setattr(cli, "enhance_prompt", fake)
    monkeypatch.setattr("sys.stdin", io.StringIO("from stdin"))
    assert cli.main(["enhance"]) == 0
    assert capsys.readouterr().out.strip() == "BETTER from stdin"


def test_enhance_fallback_exit_code(monkeypatch, capsys):
    async def fake(prompt, cfg, client):
        raise EnhancerError("boom")
    monkeypatch.setattr(cli, "load_config", lambda: Config(enabled=True))
    monkeypatch.setattr(cli, "enhance_prompt", fake)
    assert cli.main(["enhance", "rough"]) == 1
    out = capsys.readouterr()
    assert out.out.strip() == "rough"
    assert "boom" in out.err


def test_serve_calls_uvicorn(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "load_app_config", lambda: fake_cfg())
    monkeypatch.setattr(cli, "create_app", lambda cfg: "APP")
    monkeypatch.setattr(cli.uvicorn, "run", lambda app, host, port: seen.update(app=app, host=host, port=port))
    assert cli.main(["serve", "--port", "9001"]) == 0
    assert seen == {"app": "APP", "host": "127.0.0.1", "port": 9001}


def test_serve_refuses_remote_without_flag(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_app_config", lambda: fake_cfg())
    assert cli.main(["serve", "--host", "0.0.0.0"]) == 2
    assert "allow-remote" in capsys.readouterr().err
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli.py -v`
Expected: collection error (`openprompter.cli` not found).

- [ ] **Step 3: Implement `openprompter/cli.py`**

- Module-level imports: `argparse`, `asyncio`, `sys`, `httpx`, `uvicorn`, plus the package functions the tests monkeypatch (`load_config`, `load_app_config`, `create_app`, `enhance_prompt`, `should_enhance`).
- `argparse` with `prog="openprompter"`: `serve` (`--host`, `--port` int, `--allow-remote`) and `enhance` (`prompt`, `nargs="*"`).
- `main`: dispatch; catch `ConfigError`, print `error: <msg>` to stderr, return 2.
- `cmd_serve`: `cfg = load_app_config()`; override host/port from args when given; `check_bind_host(cfg.server.host, args.allow_remote)`; `check_recursion(cfg)`; `uvicorn.run(create_app(cfg), host=cfg.server.host, port=cfg.server.port)`; return 0.
- `cmd_enhance`: prompt = `" ".join(args.prompt)` or `sys.stdin.read()`; if blank, print usage to stderr and return 2; `cfg = load_config()`; if not `should_enhance(prompt, cfg)`: print prompt, return 0; run `asyncio.run` with an `httpx.AsyncClient`; on `EnhancerError`, print the original prompt to stdout and the error to stderr, return 1.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cli.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add openprompter/cli.py tests/test_cli.py
git commit -m "feat(cli): add serve and enhance commands"
```

---

### Task 7: README and end-to-end verification

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Document usage in `README.md`**

Keep it short: install (`pip install -e ".[test]"`), a `.openprompter.json` example with the three sections, how to point an OpenAI-compatible client at `http://127.0.0.1:8787/v1`, the `serve`/`enhance` commands, the local prompt log and its `0600` permissions, and the loopback-only default.

- [ ] **Step 2: Run the full suite**

Run: `pytest -v`
Expected: all tests pass.

- [ ] **Step 3: Smoke test the CLI**

Run: `pip install -e ".[test]"` then `openprompter --help`
Expected: usage lists `serve` and `enhance`.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: document proxy usage"
```
