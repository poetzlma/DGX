# Gateway setup for clients

**Audience: anyone (or any agent) configuring a client against this gateway.**
Everything needed to get a working, correctly-tuned connection is here — and
nothing about the serving infrastructure behind it, deliberately. If you are
operating the stack rather than calling it, see
[operations.md](operations.md) instead.

*Current as of 2026-12-19. The served model changes every few weeks; the
machine-readable version of this page is [`deployed.yaml`](../deployed.yaml)
(`live:` block), and it is the tiebreaker if the two ever disagree.*

## Connection

```
Base URL   https://<gateway-host>/v1          — host supplied with your key
API        OpenAI-compatible (chat completions, streaming, tool calls)
Auth       Authorization: Bearer <your key>   — issued per client by the operator
Model      spark-code-vision
```

`<gateway-host>` is not published here; you receive it together with your key.
Everything below is independent of it.

**That is the only model id the gateway serves.** As of 2026-08-17 the six
legacy aliases (`deepseek-v4-flash-0731`, `deepseek-v4-flash-ds4`,
`laguna-s-2.1`, `nemotron-3-puzzle-75b`, `qwen3.6-27b`, `qwen3.6-35b-a3b`) are
**retired** — they now return HTTP 400, and every key is scoped to
`spark-code-vision` (renamed 2026-09-07 from `qwen3.8-27b`; the old id was a deprecated alias until 2026-12-22 and is now refused, [§51](decisions.md#51-the-route-is-spark-code-vision-qwen38-27b-was-the-name-of-a-model-we-no-longer-serve-2026-09-07)) alone. If your client still sends one of those names, change the
model id; there is no alias to fall back on.

**What you're talking to:** since **2026-12-24 23:16**, as a trial,
**Mistral 5 Nano**, a reasoning model, served under the same
`spark-code-vision` model id (DeepSeek-V4.1 served it from 12-21 to 12-24).
Rules that changed with the model:

- thinking arrives in both **`reasoning`** and **`reasoning_content`**;
- thinking is on by default and is heavy: about four fifths of the output
  characters in real traffic. Switch it off with
  `chat_template_kwargs: {"enable_thinking": false}` or
  `reasoning_effort: "none"`;
- the context limit is **262,144** tokens (it was 524,288);
- up to **8** requests run at once; more wait in a queue. Each stream slows
  down as others run: about 81 tok/s alone, about 30 with eight;
- if you send no output limit the engine allows 4,096 tokens — set
  `max_completion_tokens` yourself (value carried over from the v6 engine,
  not re-checked on v10);
- conversations **with images are cached** like text ones: the first turn of
  a long conversation takes 5-25 s (20 s at 118k tokens), later turns about a second, up to the
  full context length (verified at 177k tokens);
- `/v1/chat/completions` and `/v1/messages` answer; **`/v1/responses` does
  not** (404).

Unchanged: images work (PNG and WebP verified, up to 65,536 image tokens per
request), tool calls use the same wire format (`finish_reason: tool_calls`).
Responses report `"model": "nemochonk"`. The gateway replaces an image with a
short text note once the model has answered three times since it was sent.

```sh
GATEWAY=https://<gateway-host>   # as supplied with your key
KEY=<your key>

curl "$GATEWAY/v1/chat/completions" \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d '{
    "model": "spark-code-vision",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 4000,
    "stream": true
  }'
```

## The five settings that matter

Defaults tuned for hosted APIs are wrong here in ways that don't look like
configuration errors. Set these explicitly.

| Setting | Value | What goes wrong otherwise |
|---|---|---|
| **Context window** | `262144` | A client that declares more gets a 400 when it fills up. The largest prompt actually run here is 178k tokens. |
| **Request timeout** | **≥ 1200 s** | Long fresh prompts take time before the first token, and when several clients send them at once they wait for each other. A 60–120 s timeout aborts *after* the expensive work is done, and the retry repeats it. (Not yet re-measured on the current engine.) |
| **Reasoning field** | read **both** `reasoning` and `reasoning_content` | This engine sends both. The field name has flipped at engine swaps before. A client reading only one field silently shows empty responses. |
| **`max_tokens`** | ≥ 4000 for real work | Thinking is charged against the same budget. Too small a budget can be spent entirely on reasoning, returning empty content with `finish_reason: length` (seen here at 300 and once at 3,000). |
| **`reasoning_effort`** | omit, or `none` / `low` / `medium` / `high` / `xhigh` / `max` | All are accepted. `none` switches thinking off; the effect of the others was not measured. |
| **Concurrent requests** | **≤ 4 per client** | The engine accepts 8 in flight in total and **queues** the rest; eight fresh long prompts at once waited up to 38 s for the first token. Keep prompt prefixes stable across parallel calls. |

Sampling: when you send nothing the engine applies `temperature 0.7`,
`top_p 0.95` (read on the v6 engine, not re-checked on v10). (Hosted-API generics
such as `temperature 0.0` measurably degraded the previous model; not
measured for this one.)

Streaming is supported and recommended: on a long prompt it's the difference
between watching progress and guessing whether you're hung. Reasoning streams
incrementally — you see thinking tokens within a second, not buffered to the end.

## Symptom → cause

| What you see | What it is | What to do |
|---|---|---|
| `200` with empty `content` | Thinking consumed the whole budget, or you're reading the wrong field | Raise `max_tokens`; read `reasoning` (or `reasoning_content`) |
| `200` with empty `content`, no reasoning and `completion_tokens: 0` | The engine could not process the prompt (an image it cannot decode, more than 65,536 image tokens) and reports it as an empty answer | Check the image format and count; when streaming, the reason is in an `error` event inside the stream |
| Time-to-first-token suddenly a minute or more | Several fresh long prompts arrived together and are queued behind each other's prefill | Reduce fan-out; keep prefixes stable so the cache absorbs the repeat work; don't lower the timeout |
| `"model": "nemochonk"` in responses | The engine's own name for the `spark-code-vision` route (earlier engines reported DeepSeek or Qwen names) | Nothing — keep sending `spark-code-vision` |
| `400` mentioning the maximum context length | The prompt is over 262,144 tokens | Compact the conversation |
| First request slow, later ones fast | Cold start, plus prompt-prefix caching that makes repeated prefixes far cheaper (a 100k-token conversation with screenshots: 25–57 s cold, 1–4 s per turn after) | Keep prompt prefixes stable across turns; don't reshuffle system context or rewrite earlier images |
| Image requests behave differently than last month | Vision depends on which engine holds the route | Images are accepted (`image_url` with data URIs; PNG and WebP verified 12-21 on the current engine); check `deployed.yaml` `vision:` before relying on it |
| Brief `503`s that clear on their own | A transient server-side condition with automatic recovery | Retry with backoff; it self-heals within a couple of minutes |
| `404` or an error naming an unknown model | That model id isn't served | Use `spark-code-vision` |
| An error on a model id you found in the docs | Every other id in the repo is **historical** — `spark-code-vision` is the only one served | Use `spark-code-vision` |
| An authorization-style error on a model that exists | Your key isn't scoped to that model | Ask the operator to add it |
| `GET /v1/models` seems to be missing models | **This endpoint returns only what *your key* is allowed to use — not the full roster.** | Don't infer availability from it; ask the operator |

That last row is worth internalizing: an agent debugging a client here once
concluded the canonical model wasn't published, because its key's allowlist
happened to contain two other ids. The endpoint is a permissions view, not a
catalog.

## Asking for a change

Requests the operator can action: a new key, adding a model to your key's
allowlist, or raising a rate/budget limit. Include the client name and the model
id you want. Adding a model to a key does not create capacity that isn't there —
if a route isn't currently served, access won't make it work.
