import io

from openprompter import cli
from openprompter.config import AppConfig, Config, ServerConfig, UpstreamConfig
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


def test_serve_port_validation(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_app_config", lambda: fake_cfg())
    assert cli.main(["serve", "--port", "70000"]) == 2
    assert cli.main(["serve", "--port", "0"]) == 2
    assert "port" in capsys.readouterr().err
