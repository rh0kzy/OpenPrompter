# OpenPrompter

An AI-powered prompt enhancer that sits between you and the AI: it takes your
rough prompt, rewrites it with an AI API, and forwards the improved prompt
upstream. Works as a **local OpenAI-compatible proxy** and a **CLI**.
Backend-agnostic: any OpenAI-compatible API (OpenAI, Groq, OpenRouter, Ollama,
...) or Anthropic's Messages API for the enhancer.

## Install

```bash
pip install -e ".[test]"
```

## Configure

Create `.openprompter.json` (or use environment variables):

```json
{
  "upstream": {
    "base_url": "https://api.openai.com/v1",
    "api_key": null
  },
  "enhancer": {
    "provider": "openai",
    "model": "gpt-4o-mini",
    "timeout_s": 8
  },
  "server": { "port": 8787 }
}
```

- `upstream`: the real LLM API the proxy forwards to. Its key can also come
  from `OPENPROMPTER_UPSTREAM_API_KEY`; if unset, the client's own
  `Authorization` header is forwarded.
- `enhancer`: the AI that rewrites your prompt. Presets: `openai`, `anthropic`,
  `groq`, `openrouter`, `ollama`. Key from `OPENAI_API_KEY` (etc.) or
  `OPENPROMPTER_API_KEY`.
- `server`: bind host/port and the prompt log.

Env vars override the file: `OPENPROMPTER_UPSTREAM_URL`,
`OPENPROMPTER_UPSTREAM_API_KEY`, `OPENPROMPTER_ENHANCER_PROVIDER`,
`OPENPROMPTER_MODEL`, `OPENPROMPTER_API_KEY`, `OPENPROMPTER_TIMEOUT_S`,
`OPENPROMPTER_HOST`, `OPENPROMPTER_PORT`, `OPENPROMPTER_LOG_PATH`.

## Use

Run the proxy:

```bash
openprompter serve
```

Then point any OpenAI-compatible client at it:

```
Base URL: http://127.0.0.1:8787/v1
```

Every request is forwarded untouched, except `POST /v1/chat/completions`: the
last user message is rewritten by the enhancer before it is sent upstream. If
the enhancer fails or times out, the original prompt is forwarded.

Enhance a single prompt:

```bash
openprompter enhance "make a website for my bakery"
# or
echo "fix this bug" | openprompter enhance
```

## Notes

- Each enhancement is logged to `~/.local/share/openprompter/enhancements.jsonl`
  (original + enhanced prompt), created with `0600` permissions. Disable with
  `"log_enabled": false` or change `log_path`.
- The proxy binds `127.0.0.1` only; a non-loopback host requires
  `--allow-remote`.
- Inbound API is OpenAI-compatible; the upstream must be OpenAI-style
  (`upstream.style: "openai"`).

## License

MIT
