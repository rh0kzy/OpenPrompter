"""Command line interface: serve the proxy or enhance one prompt."""

from __future__ import annotations

import argparse
import asyncio
import sys

import httpx
import uvicorn

from .config import Config, ConfigError, load_app_config, load_config
from .enhancer import EnhancerError, enhance_prompt, should_enhance
from .proxy import check_bind_host, check_recursion, create_app


def cmd_serve(args: argparse.Namespace) -> int:
    cfg = load_app_config()
    if args.host:
        cfg.server.host = args.host
    if args.port is not None:
        if not 1 <= args.port <= 65535:
            raise ConfigError(
                f"port must be between 1 and 65535, got {args.port}"
            )
        cfg.server.port = args.port
    check_bind_host(cfg.server.host, args.allow_remote)
    check_recursion(cfg)
    uvicorn.run(create_app(cfg), host=cfg.server.host, port=cfg.server.port)
    return 0


async def _enhance(prompt: str, cfg: Config) -> str:
    async with httpx.AsyncClient() as client:
        return await enhance_prompt(prompt, cfg, client)


def cmd_enhance(args: argparse.Namespace) -> int:
    prompt = " ".join(args.prompt) if args.prompt else sys.stdin.read()
    if not prompt.strip():
        print("usage: openprompter enhance <prompt>", file=sys.stderr)
        return 2
    cfg = load_config()
    if not should_enhance(prompt, cfg):
        print(prompt)
        return 0
    try:
        enhanced = asyncio.run(_enhance(prompt, cfg))
    except EnhancerError as exc:
        print(prompt)
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(enhanced)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openprompter",
        description="Enhance prompts with an AI API, as a CLI or a local proxy.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the local proxy")
    serve.add_argument("--host", help="bind host (default from config)")
    serve.add_argument("--port", type=int, help="bind port (default from config)")
    serve.add_argument(
        "--allow-remote", action="store_true", help="allow binding a non-loopback host"
    )
    serve.set_defaults(func=cmd_serve)

    enhance = sub.add_parser("enhance", help="enhance one prompt and print it")
    enhance.add_argument("prompt", nargs="*", help="prompt text (reads stdin if omitted)")
    enhance.set_defaults(func=cmd_enhance)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
