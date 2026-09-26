# Gateway setup for clients

**Audience: anyone (or any agent) configuring a client against this gateway.**
Everything needed to get a working, correctly-tuned connection is here — and
nothing about the serving infrastructure behind it, deliberately. If you are
operating the stack rather than calling it, see
[operations.md](operations.md) instead.

*Current as of 2026-09-03. The served model changes every few weeks; the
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
`spark-code-vision` (renamed 2026-09-07 from `qwen3.8-27b`; the old id is a deprecated alias until 2026-09-21, [§51](decisions.md#51-the-route-is-spark-code-vision-qwen38-27b-was-the-name-of-a-model-we-no-longer-serve-2026-09-07)) alone. If your client still sends one of those names, change the
model id; there is no alias to fall back on.

**What you're talking to:** Qwen3.8-**Flash-Next** (180B MoE, 6B active), a
reasoning model with a **262 144-token** context window, served under the same
`spark-code-vision` model id — since **2026-09-07 on NVIDIA's official NVFP4
checkpoint** (production, no longer a trial). Rules that changed with it:
concurrent requests **queue up to 6** (was 8); tool calls are parsed by
`qwen3_xml` (same wire format, `finish_reason: tool_calls`); a repeated prompt
prefix now returns its first token in well under a second (prefix cache).
Unchanged: images work, thinking is in **`reasoning`** (not
`reasoning_content`). Responses report `"model": "Qwen3.8-Flash-Next-hibrid48-uncensored"`
(since 2026-09-26; `Qwen3.8-Flash-Next-NVFP4` before that) — that is the
engine's own name for the route, not an error. Since 2026-09-26 the route
queues up to **8** concurrent requests and the model runs without built-in
refusals; with thinking on, budget **≥ 10 000 `max_tokens`**.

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
| **Context window** | `262144` | A client that declares less silently wastes most of the window; one that declares more builds prompts the model will refuse, with no warning at config time. |
| **Request timeout** | **≥ 1200 s** | Time-to-first-token is under a second on a cached prefix and ~1 minute on a fresh 100 k prompt — but when several clients send fresh long prompts at once they wait for each other's prefill (four fresh 30 k prompts measured ~1 minute each). A 60–120 s timeout aborts *after* the expensive work is done, and the retry repeats it. |
| **Reasoning field** | read **both** `reasoning` and `reasoning_content` | This engine puts thinking in **`reasoning`**. The one before it used `reasoning_content`, the one before that `reasoning` — it flips at engine swaps (three times this month). A client reading only one field silently shows empty responses. |
| **`max_tokens`** | ≥ 2000 for real work | Thinking is charged against the same budget. Too small a budget can be spent entirely on reasoning, returning empty content with `finish_reason: length`. |
| **Concurrent requests** | **≤ 4 per client** | The engine accepts 8 in flight and **queues** the rest — nothing crashes any more. But per-request speed halves by c=4 and cold long prompts serialise on prefill, so agent fan-out mostly buys latency. Keep prompt prefixes stable so parallel calls hit the cache. |

Leave sampling alone unless you have a reason: the model ships its own
recommended defaults (`temperature 1.0`, `top_p 0.95`, `top_k 20`) and the
gateway does not override them. Sending hosted-API generics (e.g. `temperature
0.0`) measurably degrades this model.

Streaming is supported and recommended: on a long prompt it's the difference
between watching progress and guessing whether you're hung. Reasoning streams
incrementally — you see thinking tokens within a second, not buffered to the end.

## Symptom → cause

| What you see | What it is | What to do |
|---|---|---|
| `200` with empty `content` | Thinking consumed the whole budget, or you're reading the wrong field | Raise `max_tokens`; read `reasoning` **and** `reasoning_content` |
| Time-to-first-token suddenly a minute or more | Several fresh long prompts arrived together and are queued behind each other's prefill | Reduce fan-out; keep prefixes stable so the cache absorbs the repeat work; don't lower the timeout |
| `"model": "Qwen3.8-Flash-Next-hibrid48-uncensored"` in responses | The engine's own name for the `spark-code-vision` route (was `Qwen3.8-Flash-Next-NVFP4` until 09-26) | Nothing — keep sending `spark-code-vision` |
| First request slow, later ones fast | Cold start, plus prompt-prefix caching that makes repeated prefixes far cheaper | Keep prompt prefixes stable across turns; don't reshuffle system context |
| Image requests worked before 08-27, failed until 09-02, work since | Vision depends on which engine holds the route | Images are accepted (`image_url`, data URIs included; verified 09-07 on a chart); check `deployed.yaml` `vision:` before relying on it |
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
