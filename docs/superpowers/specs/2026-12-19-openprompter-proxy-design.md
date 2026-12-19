# OpenPrompter proxy v1: design

Date: 2026-12-19
Status: revised after builder check, awaiting approval

## Intent and why

The user wants every prompt they send to an AI automatically rewritten into a
clearer, more professional prompt before the model sees it, using a configurable
AI API. An MCP server cannot do this: MCP exposes a tool that the agent may call
only *after* the prompt has already arrived. To enhance every prompt, the
enhancer must sit on the path between the user's client and the LLM API. v1 is
therefore a local proxy.

## Goals

- Always-on enhancement for any client that speaks the OpenAI Chat Completions
  API, streaming and non-streaming.
- Enhancer backend configurable: any OpenAI-compatible API or Anthropic's
  Messages API. `openprompter/config.py` already has presets for openai,
  anthropic, groq, openrouter and ollama.
- Never break a request: on any enhancer error, timeout or empty output, forward
  the original request untouched.
- Transparent: record original and enhanced prompts locally so the user can see
  what was actually sent.
- Reusable core: config and enhancer live in the Python package, so a CLI, MCP
  server or OpenCode plugin can wrap the same core later.

## Non-goals

- No web UI, prompt library, evals, arena or multi-round optimization. That is
  the linshenkx/prompt-optimizer territory.
- No MCP server in v1.
- No Anthropic-format *inbound* API in v1. Anthropic is supported only as an
  enhancer backend; inbound is OpenAI-compatible.
- No auth or multi-user support: the proxy binds loopback only.

## Constraints

- Python >= 3.10 (existing `pyproject.toml`).
- Loopback binding by default (`127.0.0.1`); API keys come from the environment
  and are never logged.
- Every user message costs one extra LLM call. The enhancer call has a short
  configurable timeout (default 8 s) and a hard fallback to the original prompt.

## Approaches considered

1. **MCP on-demand** - the original request. Rejected: the user wants it always
   on, and MCP cannot intercept a prompt before it is sent.
2. **OpenCode plugin** - automatic inside OpenCode only, and depends on which
   hooks the plugin API exposes. Rejected for v1; kept as a possible later
   wrapper.
3. **Local proxy (chosen)** - client-agnostic, truly every prompt, and the
   enhancer core stays reusable for the other wrappers.

## How it works

`openprompter serve` starts an HTTP server on `127.0.0.1:8787` (port
configurable).

```
client ──► OpenPrompter proxy ──► upstream LLM API
                 │
                 └──► enhancer AI API (rewrite last user message)
```

- **Inbound**: `POST /v1/chat/completions` (OpenAI-compatible). All other paths
  (`GET /v1/models`, etc.) are forwarded to the upstream unchanged.
- **Pipeline per request**:
  1. Parse the JSON body. If it is not a chat completion, or has no user
     message, forward unchanged.
  2. Find the last message with `role == "user"`. If `content` is a string,
     enhance it. If it is a list of parts, concatenate the text parts, make one
     enhancer call, and write the result back as a single text part in place of
     the old text parts, preserving non-text parts (images, etc.) and order.
  3. Call the enhancer API with a system prompt that rewrites the prompt while
     preserving intent, language, constraints, code, names and numbers, and
     forbidding invented requirements. Output is the rewritten prompt only.
  4. Replace the message content with the enhanced prompt and forward the
     request to the configured upstream.
  5. Stream the upstream response back to the client as-is (SSE passthrough);
     non-streaming responses are returned as-is, including upstream error
     status codes and bodies.
  6. Append `{timestamp, model, enhancer_model, duration_ms, status, original,
     enhanced}` to `~/.local/share/openprompter/enhancements.jsonl`
     (configurable, can be disabled). `status` is one of
     `enhanced | skipped | fallback_timeout | fallback_error | fallback_empty`.
- **Fallback**: enhancer timeout, error, empty/whitespace output, or malformed
  JSON forwards the original body. Output wrapped in code fences or quotes is
  stripped before use.
- **Recursion guard**: both the upstream call and the enhancer call go directly
  to their configured URLs, never through the proxy. At startup, a target URL
  that resolves to the proxy's own bind host and port is rejected.

## Configuration

Namespaced keys in `.openprompter.json`, overridable by environment variables:

```json
{
  "upstream": {
    "base_url": "https://api.openai.com/v1",
    "api_key": null,
    "extra_headers": {}
  },
  "enhancer": {
    "provider": "openai",
    "model": null,
    "api_key": null,
    "timeout_s": 8,
    "enabled": true,
    "min_chars": 0,
    "max_prompt_chars": 12000,
    "skip_regexes": []
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8787,
    "log_enabled": true,
    "log_path": "~/.local/share/openprompter/enhancements.jsonl"
  }
}
```

- Environment: `OPENPROMPTER_UPSTREAM_URL`, `OPENPROMPTER_UPSTREAM_API_KEY`,
  `OPENPROMPTER_ENHANCER_PROVIDER`, `OPENPROMPTER_MODEL`,
  `OPENPROMPTER_API_KEY`, `OPENPROMPTER_TIMEOUT_S`, `OPENPROMPTER_HOST`,
  `OPENPROMPTER_PORT`, `OPENPROMPTER_LOG_PATH`.
- Backward compatibility: existing top-level keys (`provider`, `api_url`,
  `model`, `api_key`) map to the enhancer section.
- `upstream.base_url` is a base URL. A trailing `/chat/completions` is stripped
  if given.

## Error handling and edge cases

- Malformed JSON, non-chat bodies, no user message, empty/whitespace content or
  no text parts: forward unchanged.
- Upstream errors (non-streaming): forward status and body unchanged.
- SSE passthrough: drop hop-by-hop headers, `Host`, `Accept-Encoding`,
  `Content-Length` and `Content-Encoding` (httpx decompresses); forward the
  status code. A client disconnect cancels the upstream stream.
- Enhancer responses: OpenAI-style `choices[0].message.content` and
  Anthropic-style content blocks are both parsed; a 200 response with an
  error-shaped body counts as `fallback_error`.
- Anthropic enhancer calls use `x-api-key`, `anthropic-version`, a top-level
  `system` and a required `max_tokens`.
- Prompts longer than `max_prompt_chars` are skipped (logged as `skipped`).

## Security

- Binds `127.0.0.1` by default; a non-loopback `host` is refused unless
  `--allow-remote` is passed explicitly.
- API keys only from env or config file; never logged.
- The log file is created with mode `0600` (directory `0700`) because it stores
  full prompts. Logging can be disabled.

## Decisions made in this design (adjustable)

- **Upstream auth precedence**: if `upstream.api_key` is configured it
  overrides the client's `Authorization` header; otherwise the client's own
  header is forwarded. Startup does not require an upstream key.
- **Upstream must be OpenAI-style** in v1. `serve` refuses to start if the
  configured upstream preset has a non-OpenAI style (e.g. anthropic).
- Inbound protocol is OpenAI-compatible only in v1.
- Streaming is passed through, not buffered; enhancement happens before the
  upstream call.
- Only the last user message is enhanced.
- Default is to always enhance; skipping is opt-in via config
  (`min_chars`, `max_prompt_chars`, `skip_regexes` with `re.search`
  skip-on-match).
- If `enhancer.enabled` is false, no enhancer key is required and the proxy is a
  pure passthrough.
- CLI: `openprompter serve` and `openprompter enhance "<prompt>"` (the one-shot
  command prints the result, or the original prompt on enhancer failure, and is
  useful for testing and the later MCP wrapper).
- HTTP stack: `httpx` + Starlette + `uvicorn` (plan-level call; the project's
  first dependencies, plus a pytest extra).
- Tests: pytest with a fake upstream and a fake enhancer via
  `httpx.MockTransport`: non-chat path passthrough, no user message, string
  content, content array with an image, enhancer timeout/error/empty → original
  forwarded, SSE chunk passthrough, skip rules, logging on/off, and recursion
  rejection.

## What is left to the builder

- The exact enhancer system prompt and output cleanup.
- Very long prompts, tool messages and other edge cases beyond those above.
