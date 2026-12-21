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
`spark-code-vision` (renamed 2026-09-07 from `qwen3.8-27b`; the old id is still mapped as a deprecated alias, [§51](decisions.md#51-the-route-is-spark-code-vision-qwen38-27b-was-the-name-of-a-model-we-no-longer-serve-2026-09-07)) alone. If your client still sends one of those names, change the
model id; there is no alias to fall back on.

**What you're talking to:** since **2026-12-21**, Mistral 5 **Nano** (95B MoE,
~7B active), a reasoning model, on a different engine (spark.cu) than the two
days before, served under the same `spark-code-vision` model id. Rules that
changed with the engine:

- thinking **can be switched off**: send `reasoning_effort: "none"` or
  `chat_template_kwargs: {"enable_thinking": false}`. Neither returns 400 any
  more, and unknown effort values are accepted;
- thinking arrives in **both** `reasoning` and `reasoning_content` (same
  text — do not add them up);
- the context limit is a hard **262,144** tokens; a longer prompt gets
  HTTP 400;
- if you send no sampling settings you get temperature 0.7, top_p 0.95 and
  at most 4,096 output tokens — set `max_completion_tokens` yourself;
- only `/v1/chat/completions` (and `/v1/messages`); there is no
  `/v1/responses`.

Unchanged: concurrent requests queue above 4, images work (PNG and WebP verified; JPEG is supported by the decoder but was not tested),
tool calls use the same wire format (`finish_reason: tool_calls`), responses
report `"model": "nemochonk"`.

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
| **Context window** | `262144` | A client that declares less silently wastes most of the window. The current engine would accept more (up to 1 048 576), but nothing beyond short prompts has been tested on it here — stay at 262 144 until this page says otherwise. |
| **Request timeout** | **≥ 1200 s** | Long fresh prompts take time before the first token, and when several clients send them at once they wait for each other. A 60–120 s timeout aborts *after* the expensive work is done, and the retry repeats it. (Not yet re-measured on the current engine.) |
| **Reasoning field** | read **both** `reasoning` and `reasoning_content` | This engine puts thinking in **`reasoning`**. The field name has flipped at engine swaps before. A client reading only one field silently shows empty responses. |
| **`max_tokens`** | ≥ 2000 for real work | Thinking is charged against the same budget and cannot be turned off. Too small a budget can be spent entirely on reasoning, returning empty content with `finish_reason: length`. |
| **`reasoning_effort`** | omit, or `low` / `high` / `max` | Any other value is rejected with HTTP 400. `low` is the cheapest setting; there is no "off". |
| **Concurrent requests** | **≤ 4 per client** | The engine accepts 4 in flight and **queues** the rest. Keep prompt prefixes stable across parallel calls. |

Sampling: the model's vendor recommends `temperature 1.0`, `top_p 1.0`,
`min_p 0.005`. It has not been verified that the gateway applies these when
you send nothing, so send them explicitly if you care. (Hosted-API generics
such as `temperature 0.0` measurably degraded the previous model; not
measured for this one.)

Streaming is supported and recommended: on a long prompt it's the difference
between watching progress and guessing whether you're hung. Reasoning streams
incrementally — you see thinking tokens within a second, not buffered to the end.

## Symptom → cause

| What you see | What it is | What to do |
|---|---|---|
| `200` with empty `content` | Thinking consumed the whole budget, or you're reading the wrong field | Raise `max_tokens`; read `reasoning` (or `reasoning_content`) |
| `200` with empty `content`, no reasoning and `completion_tokens: 0` | The engine could not process the prompt (an image it cannot decode, more than 65,536 image tokens) and reports it as an empty answer | Check the image format and count; the operator sees the reason as `PREFILL FAILED` in the engine log |
| Time-to-first-token suddenly a minute or more | Several fresh long prompts arrived together and are queued behind each other's prefill | Reduce fan-out; keep prefixes stable so the cache absorbs the repeat work; don't lower the timeout |
| `"model": "nemochonk"` in responses | The engine's own name for the `spark-code-vision` route (earlier engines reported Qwen names) | Nothing — keep sending `spark-code-vision` |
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
