#!/bin/bash
# Hold slot for the Qwen3.8-Flash-Next lane (production since 2026-09-07, §50).
# Engine = docker container qwen38-flash-next-one-spark (:8000, --restart
# unless-stopped), started by bin/launch-qwen38-flash-nvidia.sh — NOT llama-swap-
# managed. This script makes sure the engine (and its host-memory watchdog) is
# up, then parks so llama-swap can proxy qwen3.8-27b -> :8000. It is preloaded at
# llama-swap start (hooks.on_startup) so the watchdog is re-armed after a reboot.
# SIGTERM from llama-swap does NOT stop the engine — use
# ~/qwen38-flash-next-one-spark/stop.sh (docker stop; container stays, Exited).
/home/max/llm-stack/bin/launch-qwen38-flash-nvidia.sh >&2 || echo "hold-qwen38-flash-nvidia: launch refused/failed" >&2
exec sleep infinity
