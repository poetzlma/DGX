# phone-chat — mobile chat client for the DGX gateway

A single-page, dependency-free chat app you open in the phone's browser and
"Add to Home Screen". It speaks the gateway's OpenAI-compatible API and bakes
in every rule from [docs/gateway-setup.md](../../docs/gateway-setup.md) /
[deployed.yaml](../../deployed.yaml) so a phone can't accidentally take the
engine down:

- **One request in flight, ever.** The send button becomes Stop while a
  response streams; a second send is impossible. (A second in-flight request
  aborts the trial engine for every caller, §47.)
- **Reads thinking from both `reasoning_content` and `reasoning`** — the field
  flips at model swaps — and also routes inline `<think>…</think>` (the ds4
  fork's format) into the thinking pane, so a rollback doesn't blank the app.
- **1200 s first-byte watchdog**, no timeout once streaming — TTFT on a long,
  unseen prompt is minutes by design.
- **`max_tokens` defaults to 32768** (the recommended client cap) and the UI
  warns below 2000, where thinking can eat the whole budget.
- **No sampling params sent** — the engine ships tuned defaults; hosted-API
  generics like `temperature 0` measurably degrade this model.
- **No image input** — the current engine has no vision.
- Thinking streams into a collapsible pane; chats persist in the phone's
  localStorage; light/dark follow the system.

## Run it (on the DGX)

```sh
bin/serve-phone-chat.sh            # http://0.0.0.0:8078
```

or directly: `python3 apps/phone-chat/serve.py [--port 8078] [--upstream 127.0.0.1:8079]`.

Then on the phone (same Wi-Fi / VPN): open **http://192.168.1.12:8078**, and
use the browser menu → **Add to Home Screen** to install it as an app.

`serve.py` is stdlib-only and does two things: serves these static files and
reverse-proxies `/v1/*` to the **log-proxy on :8079** (never :8080 — that
would silently drop observability). The proxy makes every API call same-origin
from the browser's point of view, which sidesteps CORS and mixed-content
entirely. It touches nothing in the serving stack — no config writes, no
engine interaction beyond forwarding requests.

## Using it away from home

In **Settings** (⚙) set *Gateway base URL* to the authed public edge
(Cloudflare/LiteLLM) and paste your Bearer key. The base URL field accepts
either form (`https://host` or `https://host/v1`). Everything else stays the
same — the public edge speaks the identical contract.

## Settings reference

| Field | Default | Notes |
|---|---|---|
| Gateway base URL | *(empty — same origin)* | Empty is correct when opened via `serve.py`. |
| API key | *(empty)* | LAN needs none; the public edge needs a Bearer key. |
| Model id | `qwen3.8-27b` | The only route the gateway serves. The DeepSeek/legacy aliases were retired 2026-08-17 and return HTTP 400. |
| max_tokens | `32768` | Keep ≥ 2000. |
| System prompt | *(empty)* | Sent as the first message when set. Keep it stable across turns — prompt-prefix caching makes repeated prefixes far cheaper. |

## Files

| File | Purpose |
|---|---|
| `index.html` | The whole app — UI, streaming, storage. No build step, no dependencies. |
| `serve.py` | Static file server + `/v1` reverse proxy to the log-proxy (:8079). Stdlib only. |
| `manifest.webmanifest`, `icon.svg` | Add-to-Home-Screen metadata. |
| `sw.js` | App-shell cache. Only active on secure contexts (https/localhost); harmless no-op over LAN http. |
