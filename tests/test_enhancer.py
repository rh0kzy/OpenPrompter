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


def test_parse_anthropic_non_string_text():
    with pytest.raises(EnhancerError):
        parse_enhancer_response({"content": [{"type": "text", "text": None}]}, "anthropic")
