"""Configuration: env vars > project config file > defaults."""

from __future__ import annotations

import json
import math
import os
import re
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

LEGACY_ENHANCER_KEYS = ("provider", "api_url", "model", "api_key", "extra_headers")


class ConfigError(Exception):
    """Raised when configuration is missing or invalid."""


@dataclass
class Config:
    """Enhancer backend configuration."""

    provider: str = "openai"
    api_url: str = ""
    model: str = ""
    api_key: str | None = None
    style: str = "openai"
    extra_headers: dict[str, str] = field(default_factory=dict)
    timeout_s: float = 8.0
    enabled: bool = True
    min_chars: int = 0
    max_prompt_chars: int = 12000
    skip_regexes: list[str] = field(default_factory=list)


@dataclass
class UpstreamConfig:
    """The LLM API the proxy forwards to."""

    base_url: str = ""
    api_key: str | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    style: str = "openai"


def default_log_path() -> Path:
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(data_home) / "openprompter" / "enhancements.jsonl"


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8787
    log_enabled: bool = True
    log_path: Path = field(default_factory=default_log_path)


@dataclass
class AppConfig:
    upstream: UpstreamConfig
    enhancer: Config
    server: ServerConfig


def _find_project_config(start: Path) -> Path | None:
    for parent in [start, *start.parents]:
        candidate = parent / CONFIG_NAME
        if candidate.is_file():
            return candidate
    return None


def _read_config_file(cwd: Path) -> dict:
    cfg_path = _find_project_config(cwd)
    if not cfg_path:
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ConfigError(f"Invalid JSON in {cfg_path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{cfg_path} must contain a JSON object")
    return data


def _section(data: dict, name: str) -> dict:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise ConfigError(f"'{name}' must be a JSON object")
    return value


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value else None


def _pick(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _as_int(value, name: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, float) and not value.is_integer():
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"{name} must be an integer, got {value!r}") from e


def _as_float(value, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"{name} must be a number, got {value!r}") from e


def _as_bool(value, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be true or false, got {value!r}")
    return value


def _headers(value, name: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be an object of string values")
    return {str(k): str(v) for k, v in value.items()}


def _check_url(url: str, name: str) -> str:
    if url and not url.startswith(("http://", "https://")):
        raise ConfigError(f"{name} must start with http:// or https://, got {url!r}")
    return url


def normalize_upstream_base(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")].rstrip("/")
    return url


def load_app_config(
    cwd: Path | None = None, provider_override: str | None = None
) -> AppConfig:
    cwd = cwd or Path.cwd()
    file_data = _read_config_file(cwd)
    legacy = {k: file_data[k] for k in LEGACY_ENHANCER_KEYS if k in file_data}
    enhancer_data = {**legacy, **_section(file_data, "enhancer")}
    upstream_data = _section(file_data, "upstream")
    server_data = _section(file_data, "server")

    provider = _pick(
        provider_override,
        _env("OPENPROMPTER_ENHANCER_PROVIDER"),
        _env("OPENPROMPTER_PROVIDER"),
        enhancer_data.get("provider"),
        "openai",
    )
    if provider not in PROVIDERS:
        raise ConfigError(
            f"Unknown provider '{provider}'. Choose from: {', '.join(PROVIDERS)}"
        )
    preset = PROVIDERS[provider]

    api_url = _check_url(
        _pick(_env("OPENPROMPTER_API_URL"), enhancer_data.get("api_url"), preset["url"]),
        "api_url",
    )
    model = _pick(
        _env("OPENPROMPTER_MODEL"), enhancer_data.get("model"), preset["model"]
    )
    api_key = _pick(
        _env("OPENPROMPTER_API_KEY"),
        os.environ.get(preset["env"]) if preset["env"] else None,
        enhancer_data.get("api_key"),
    )

    enabled = _as_bool(enhancer_data.get("enabled", True), "enabled")
    if enabled and not api_key and preset["env"]:
        raise ConfigError(
            f"No API key for provider '{provider}'. Set {preset['env']} "
            f"or OPENPROMPTER_API_KEY."
        )

    timeout_s = _as_float(
        _pick(_env("OPENPROMPTER_TIMEOUT_S"), enhancer_data.get("timeout_s"), 8.0),
        "timeout_s",
    )
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ConfigError("timeout_s must be a finite positive number")

    min_chars = _as_int(enhancer_data.get("min_chars", 0), "min_chars")
    max_prompt_chars = _as_int(
        enhancer_data.get("max_prompt_chars", 12000), "max_prompt_chars"
    )
    if min_chars < 0 or max_prompt_chars <= 0:
        raise ConfigError("min_chars must be >= 0 and max_prompt_chars > 0")

    skip_regexes = enhancer_data.get("skip_regexes", [])
    if not isinstance(skip_regexes, list) or not all(
        isinstance(p, str) for p in skip_regexes
    ):
        raise ConfigError("skip_regexes must be a list of strings")
    for pattern in skip_regexes:
        try:
            re.compile(pattern)
        except re.error as e:
            raise ConfigError(f"Invalid skip regex {pattern!r}: {e}") from e

    enhancer = Config(
        provider=provider,
        api_url=api_url,
        model=model,
        api_key=api_key,
        style=preset["style"],
        extra_headers=_headers(enhancer_data.get("extra_headers"), "extra_headers"),
        timeout_s=timeout_s,
        enabled=enabled,
        min_chars=min_chars,
        max_prompt_chars=max_prompt_chars,
        skip_regexes=skip_regexes,
    )

    upstream = UpstreamConfig(
        base_url=_check_url(
            normalize_upstream_base(
                _pick(_env("OPENPROMPTER_UPSTREAM_URL"), upstream_data.get("base_url"), "")
            ),
            "upstream.base_url",
        ),
        api_key=_pick(
            _env("OPENPROMPTER_UPSTREAM_API_KEY"), upstream_data.get("api_key")
        ),
        extra_headers=_headers(
            upstream_data.get("extra_headers"), "upstream.extra_headers"
        ),
        style=upstream_data.get("style", "openai"),
    )

    port = _as_int(
        _pick(_env("OPENPROMPTER_PORT"), server_data.get("port"), 8787), "port"
    )
    if not 1 <= port <= 65535:
        raise ConfigError(f"port must be between 1 and 65535, got {port}")

    log_path_raw = _pick(_env("OPENPROMPTER_LOG_PATH"), server_data.get("log_path"))
    if log_path_raw is not None and not isinstance(log_path_raw, str):
        raise ConfigError("log_path must be a string")
    server = ServerConfig(
        host=_pick(_env("OPENPROMPTER_HOST"), server_data.get("host"), "127.0.0.1"),
        port=port,
        log_enabled=_as_bool(server_data.get("log_enabled", True), "log_enabled"),
        log_path=Path(log_path_raw).expanduser() if log_path_raw else default_log_path(),
    )

    return AppConfig(upstream=upstream, enhancer=enhancer, server=server)


def load_config(cwd: Path | None = None, provider_override: str | None = None) -> Config:
    return load_app_config(cwd, provider_override).enhancer
