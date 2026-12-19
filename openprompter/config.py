"""Configuration: env vars > project config file > defaults."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

PROVIDERS = {
    "openai": {
        "url": "https://api.openai.com/v1/chat/completions",
        "model": "gpt-4o-mini",
        "style": "openai",
        "env": "OPENAI_API_KEY",
    },
    "anthropic": {
        "url": "https://api.anthropic.com/v1/messages",
        "model": "claude-sonnet-4-5",
        "style": "anthropic",
        "env": "ANTHROPIC_API_KEY",
    },
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "model": "llama-3.3-70b-versatile",
        "style": "openai",
        "env": "GROQ_API_KEY",
    },
    "openrouter": {
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "model": "anthropic/claude-sonnet-4.5",
        "style": "openai",
        "env": "OPENROUTER_API_KEY",
    },
    "ollama": {
        "url": "http://localhost:11434/v1/chat/completions",
        "model": "qwen2.5:7b",
        "style": "openai",
        "env": None,  # no key needed
    },
}

CONFIG_NAME = ".openprompter.json"


class ConfigError(Exception):
    """Raised when configuration is missing or invalid."""


@dataclass
class Config:
    provider: str = "openai"
    api_url: str = ""
    model: str = ""
    api_key: str | None = None
    style: str = "openai"
    extra_headers: dict[str, str] = field(default_factory=dict)


def _find_project_config(start: Path) -> Path | None:
    for parent in [start, *start.parents]:
        candidate = parent / CONFIG_NAME
        if candidate.is_file():
            return candidate
    return None


def load_config(cwd: Path | None = None, provider_override: str | None = None) -> Config:
    cwd = cwd or Path.cwd()
    file_data: dict = {}
    cfg_path = _find_project_config(cwd)
    if cfg_path:
        try:
            file_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ConfigError(f"Invalid JSON in {cfg_path}: {e}") from e
        if not isinstance(file_data, dict):
            raise ConfigError(f"{cfg_path} must contain a JSON object")

    provider = (
        provider_override
        or os.environ.get("OPENPROMPTER_PROVIDER")
        or file_data.get("provider")
        or "openai"
    )
    if provider not in PROVIDERS:
        raise ConfigError(
            f"Unknown provider '{provider}'. Choose from: {', '.join(PROVIDERS)}"
        )
    preset = PROVIDERS[provider]

    api_url = (
        os.environ.get("OPENPROMPTER_API_URL")
        or file_data.get("api_url")
        or preset["url"]
    )
    model = (
        os.environ.get("OPENPROMPTER_MODEL") or file_data.get("model") or preset["model"]
    )
    api_key = os.environ.get("OPENPROMPTER_API_KEY")
    if not api_key and preset["env"]:
        api_key = os.environ.get(preset["env"])
    if not api_key:
        api_key = file_data.get("api_key")
    if not api_key and preset["env"]:
        raise ConfigError(
            f"No API key for provider '{provider}'. Set {preset['env']} "
            f"or OPENPROMPTER_API_KEY."
        )

    headers = file_data.get("extra_headers") or {}
    if not isinstance(headers, dict):
        raise ConfigError("extra_headers must be an object of string values")

    return Config(
        provider=provider,
        api_url=api_url,
        model=model,
        api_key=api_key,
        style=preset["style"],
        extra_headers={str(k): str(v) for k, v in headers.items()},
    )
