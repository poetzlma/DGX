# DeepSeek Harness (dsh) → DGX gateway

Integration for [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)
(v0.1, released 2026-08-13, MIT) — DeepSeek's open-source agent harness in the
vein of Claude Code, built on the Cordis plugin framework ("everything is a
plugin"). This directory configures it to use **our gateway** instead of
DeepSeek's paid API, with guards for the trial engine's hard concurrency
limit baked in.

**Status: dsh is a developer preview** and its own README warns of
compatibility-breaking changes. The templates here were derived from the
source of `@deepseek-ai/dsh-root` **0.1.2-alpha.1** on 2026-08-27 (the exact
field/plugin names were read from `docs/config-catalog.md` and
`packages/llm/llm-pi-ai/` in that tree, not from prose). If a later dsh
refuses the seeded config, re-check those two places.

Validated end-to-end against the published **dsh 0.1.1-rc.2** the same day: a
`--dump-config` run shows both patch rows landing (`session-title-llm`
disabled, `maxParallelToolCalls: 1`), and a headless-browser session through
the real web UI — "Qwen3.8 Flash-Next (DGX)" selected from the picker's *DGX
Gateway* section, one message sent — reached a mock gateway that asserts
`model == "qwen3.8-27b"` on the wire and streamed `reasoning_content` back,
which rendered in the UI's Think pane.

## Run it

```sh
apps/deepseek-harness/run.sh            # web UI on http://127.0.0.1:3080
apps/deepseek-harness/run.sh --no-open  # over ssh (skip browser launch)
```

Needs Node ^22.19 or ≥24 and network reach to `192.168.1.12:8079`. The script
uses an isolated `DSH_HOME` (`~/.dsh-dgx`) and seeds two files into it on
first run — after that they are yours; the script never overwrites them:

| Seeded file | What it does |
|---|---|
| [`settings.yaml`](settings.yaml) | Declares the `dgx` provider route (`qwen3.8-27b` via the log-proxy on :8079) with every contract deviation corrected — see below. |
| [`cordis.patch.yml`](cordis.patch.yml) | Disables dsh's extra title-generation LLM call and serializes tool calls — the two ways a stock dsh fires **concurrent** requests. |

In the UI, pick **Qwen3.8 Flash-Next (DGX)** in the model picker. The
DeepSeek-branded catalog models (V4 Flash / V4 Pro) also appear because dsh
mounts its native route by default; they need a paid `DEEPSEEK_API_KEY` and
fail with `MISSING_CREDENTIAL` otherwise — ignore them or fund them, either
works beside the DGX route.

## Where to run it — not the DGX, ideally

dsh itself is a light Node process, but it is a **coding agent with shell
access on whatever machine hosts it**. On the DGX that means an agent one
`echo >> config/llama-swap.yaml` away from bouncing the resident (the file is
live-watched) — run it on a workstation and let it reach the gateway over the
LAN. If you do run it on the DGX, point its workspace away from
`~/llm-stack` and treat it like any other operator session.

## How the gateway contract maps (deployed.yaml `live:` → dsh)

| Contract item | Where it landed |
|---|---|
| One route, `qwen3.8-27b` | the only model on the `dgx` route |
| ctx 262144 / out ≤ 32768 | `contextWindow` / `maxTokens` (also the per-request default) |
| timeout ≥ 1200 s | route `timeoutMs` + `streamIdleTimeoutMs` = 1 200 000 ms |
| thinking in `reasoning_content` (flips at swaps — read both) | pi-ai already reads `reasoning_content`, `reasoning`, and `reasoning_text` on every response; nothing to configure |
| thinking always on, no effort control | model declares no `reasoningEfforts` + `supportsReasoningEffort: false` → **no** thinking/effort params ever sent; streamed thinking still renders |
| don't override sampling | dsh sends no temperature/top_p unless explicitly configured — leave it that way |
| no vision | hand-declared models default to text-only; attaching an image is refused client-side |
| `max_tokens`, `system` role (not `max_completion_tokens`, `developer`) | `compat.maxTokensField` + `compat.supportsDeveloperRole` |
| LAN key optional | `apiKeyEnv: DGX_GATEWAY_API_KEY`, exported as `not-needed` by run.sh |

**Public edge:** edit `$DSH_HOME/settings.yaml` — change `baseURL` to the
Cloudflare/LiteLLM edge and `export DGX_GATEWAY_API_KEY=<your key>` before
`run.sh`. Everything else is identical.

## The concurrency-1 story (§47) — read before trusting it

A second in-flight request **aborts the trial engine for every caller**
(~2 min auto-restart). Stock dsh violates that in two places; the seeded
`cordis.patch.yml` closes both:

1. **Session titles.** The web bundle mounts `session-title-first-prompt-llm`,
   which fires an auxiliary LLM call on a session's first prompt — concurrent
   with the agent's own first request, i.e. a guaranteed abort. Disabled;
   titles fall back to the deterministic first-words rule.
2. **Parallel tool calls.** `dsh-agent-loop` defaults to 10 parallel-safe tool
   calls per step, and the subagent tool starts a child LLM loop, so one model
   turn could launch several. Capped at `maxParallelToolCalls: 1`.

**What the patch cannot close:**

- **Subagents / background delegation.** The standard preset ships delegation
  tools. Serial tool calls mean only one is *started* at a time, but a
  subagent handed off to the background runs its own loop while the parent
  continues. Until the trial window ends, don't ask the agent to delegate or
  parallelize; if it starts doing so on its own, stop it.
- **You.** One dsh session streaming + anything else (a second dsh session,
  the phone-chat app, a curl) = two in-flight requests. Same rule as every
  other client on this gateway.

The parked vLLM prod served c=8 (§44), and the ds4-one-spark lane c>1 — after
a rollback both patch entries become unnecessary (but harmless).

## Phone access

`dsh web` binds `127.0.0.1` and hard-refuses `--host 0.0.0.0` for a stated
reason: the UI is **unauthenticated remote code execution** on the host. A
specific address is accepted, so this works on the home LAN if you accept
that trade:

```sh
apps/deepseek-harness/run.sh --host <workstation-lan-ip> --trusted-host <workstation-lan-ip>:3080 --no-open
```

…then open `http://<workstation-lan-ip>:3080` on the phone. Anyone on the
Wi-Fi can drive the agent's shell while that runs. For a chat-only phone
client without that exposure, use [`apps/phone-chat`](../phone-chat/) —
that's what it's for.

## Files

| File | Purpose |
|---|---|
| `run.sh` | Node check, isolated `DSH_HOME` seed, `npx @deepseek-ai/dsh web` |
| `settings.yaml` | Template: the `llm-pi-ai` provider route for the gateway |
| `cordis.patch.yml` | Template: title-LLM off, tool calls serialized |
