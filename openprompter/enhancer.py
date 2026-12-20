"""Prompt enhancer core: build provider requests and parse their responses."""

from __future__ import annotations

import re

import httpx

from .config import Config

SYSTEM_PROMPT = (
    "You rewrite prompts. Given a rough prompt from a user, produce a clearer, "
    "more professional, more effective version of the same prompt. Preserve the "
    "user's intent, language, constraints, code, names and numbers exactly. Do "
    "not add requirements, context or facts the user did not provide. If the "
    "prompt is already clear and complete, return it unchanged. Output only the "
    "rewritten prompt: no explanation, no preamble, no quotes."
)

ANTHROPIC_VERSION = "2023-06-01"
ANTHROPIC_MAX_TOKENS = 4096
OPENAI_TEMPERATURE = 0.2


class EnhancerError(Exception):
    """The enhancer call failed; the caller should fall back to the original."""


class EnhancerTimeout(EnhancerError):
    """The enhancer call timed out."""


class EnhancerEmpty(EnhancerError):
    """The enhancer returned no usable text."""


def clean_output(text: str) -> str:
    text = text.strip()
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        text = "\n".join(lines[1:-1]).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()
    return text


def should_enhance(prompt: str, cfg: Config) -> bool:
    if not cfg.enabled:
        return False
    stripped = prompt.strip()
    if not stripped:
        return False
    if not cfg.min_chars <= len(stripped) <= cfg.max_prompt_chars:
        return False
    return not any(re.search(pattern, prompt) for pattern in cfg.skip_regexes)


def build_enhancer_request(prompt: str, cfg: Config) -> httpx.Request:
    headers = {"content-type": "application/json", **cfg.extra_headers}
    if cfg.style == "anthropic":
        headers["x-api-key"] = cfg.api_key or ""
        headers["anthropic-version"] = ANTHROPIC_VERSION
        body = {
            "model": cfg.model,
            "max_tokens": ANTHROPIC_MAX_TOKENS,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
        }
    else:
        headers["authorization"] = f"Bearer {cfg.api_key or ''}"
        body = {
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": OPENAI_TEMPERATURE,
        }
    return httpx.Request("POST", cfg.api_url, headers=headers, json=body)


def parse_enhancer_response(data: dict, style: str) -> str:
    if style == "anthropic":
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise EnhancerError("unexpected enhancer response")
        texts = []
        for block in blocks:
            if not isinstance(block, dict) or block.get("type") != "text":
                continue
            text = block.get("text")
            if not isinstance(text, str):
                raise EnhancerError("unexpected enhancer response")
            texts.append(text)
        text = "".join(texts)
    else:
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise EnhancerError("unexpected enhancer response") from e
        if not isinstance(text, str):
            raise EnhancerError("unexpected enhancer response")
    cleaned = clean_output(text)
    if not cleaned:
        raise EnhancerEmpty("enhancer returned an empty prompt")
    return cleaned


async def enhance_prompt(prompt: str, cfg: Config, client: httpx.AsyncClient) -> str:
    request = build_enhancer_request(prompt, cfg)
    timeout = httpx.Timeout(cfg.timeout_s)
    request.extensions["timeout"] = timeout.as_dict()
    try:
        response = await client.send(request)
    except httpx.TimeoutException as e:
        raise EnhancerTimeout(str(e)) from e
    except httpx.HTTPError as e:
        raise EnhancerError(str(e)) from e
    except ValueError as e:
        raise EnhancerError(f"invalid enhancer URL: {e}") from e
    if response.status_code >= 400:
        raise EnhancerError(f"enhancer HTTP {response.status_code}")
    try:
        data = response.json()
    except ValueError as e:
        raise EnhancerError("enhancer returned invalid JSON") from e
    if not isinstance(data, dict):
        raise EnhancerError("unexpected enhancer response")
    return parse_enhancer_response(data, cfg.style)
