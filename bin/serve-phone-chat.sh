#!/usr/bin/env bash
# Serve the phone chat client (apps/phone-chat) on :8078.
#
# This is a STATIC file server plus a /v1 reverse proxy to the log-proxy on
# :8079 — it loads no engine, writes no config, and is safe to run beside the
# resident. The proxy exists so the phone browser's API calls are same-origin
# (no CORS / mixed-content), and it forwards to :8079 rather than :8080 so
# per-call logging is preserved (deployed.yaml `gateway:` note).
#
# Port 8078 was picked to sit next to the gateway ports (8079 log-proxy,
# 8080 llama-swap) while colliding with nothing in systemd/ or config/.
#
# Usage:  bin/serve-phone-chat.sh [--port N] [--upstream host:port]
# Then open http://<dgx-lan-ip>:8078 on the phone and Add to Home Screen.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 apps/phone-chat/serve.py "$@"
