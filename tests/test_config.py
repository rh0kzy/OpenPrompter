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


def test_boolean_flags_must_be_booleans(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    write_cfg(tmp_path, {"enhancer": {"enabled": "false"}})
    with pytest.raises(ConfigError):
        load_app_config(tmp_path)
    write_cfg(tmp_path, {"server": {"log_enabled": "no"}})
    with pytest.raises(ConfigError):
        load_app_config(tmp_path)


def test_keyless_provider_needs_no_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENPROMPTER_ENHANCER_PROVIDER", "ollama")
    cfg = load_app_config(tmp_path)
    assert cfg.enhancer.provider == "ollama"
    assert cfg.enhancer.api_key is None


def test_log_path_must_be_string(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    write_cfg(tmp_path, {"server": {"log_path": 123}})
    with pytest.raises(ConfigError):
        load_app_config(tmp_path)


def test_timeout_must_be_finite_positive(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    write_cfg(tmp_path, {"enhancer": {"timeout_s": "nan"}})
    with pytest.raises(ConfigError):
        load_app_config(tmp_path)


def test_port_rejects_bool_and_fraction(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    write_cfg(tmp_path, {"server": {"port": True}})
    with pytest.raises(ConfigError):
        load_app_config(tmp_path)
    write_cfg(tmp_path, {"server": {"port": 8787.9}})
    with pytest.raises(ConfigError):
        load_app_config(tmp_path)


def test_invalid_enhancer_url(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENPROMPTER_API_URL", "not a url")
    with pytest.raises(ConfigError):
        load_app_config(tmp_path)


def test_legacy_extra_headers_mapped(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    write_cfg(tmp_path, {"extra_headers": {"X-A": "1"}})
    assert load_app_config(tmp_path).enhancer.extra_headers == {"X-A": "1"}
