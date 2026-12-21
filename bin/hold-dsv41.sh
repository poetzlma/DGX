#!/bin/bash
# Hold slot for the DeepSeek-V4.1-Flash-1214 one-Spark lane (decisions §55), on route
# spark-code-vision since 2026-12-21.
# Engine = docker container dsv41-1017-exl3-tf (127.0.0.1:8888, no docker restart policy),
# recipe MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark @b08c320 in
# ~/DeepSeek-V4.1-Flash-1214-One-DGX-Spark (TensorFold @83b5b7f1 + 102 patches). NOT
# llama-swap-managed: llama-swap only proxies to it and rewrites the model name.
# Same pattern as the earlier hold scripts: idempotent. Container running -> park.
# Not running (boot, crash, memguard kill) -> run the recipe's ./start.sh, which loads the
# engine (1-2 min with a warm page cache, ~8 min cold) and arms its own watchdog (memguard,
# kills the container at 1.5 GiB MemAvailable). llama-swap preloads this script at startup,
# so this is what brings the lane back after a reboot.
# Refuses to start with < 112 GiB MemAvailable: the model loads 107.6 GiB and the box
# hard-hangs on host OOM (AGENTS.md). SIGTERM from llama-swap does NOT stop the engine.
#
# Settings live in the recipe's scripts/local.sh (differences from the recipe defaults):
#   HOST=127.0.0.1 (no auth on the engine), PARALLEL=2 (default 4), CONTEXT/POOL_TOKENS
#   524288 (default 1048576), DRAFTS=1 and VISION=1 (defaults), AUTO_DOWNLOAD=0.
# Stop:    cd ~/DeepSeek-V4.1-Flash-1214-One-DGX-Spark && ./stop.sh
#          (then this script will NOT restart it until llama-swap re-runs the cmd: a
#          config write, a llama-swap restart, or a reboot)
# Restart: cd ~/DeepSeek-V4.1-Flash-1214-One-DGX-Spark && ./start.sh restart
set -u
RECIPE=/home/max/DeepSeek-V4.1-Flash-1214-One-DGX-Spark
NAME=dsv41-1017-exl3-tf
LOG=/home/max/llm-stack/logs/dsv41/hold-launch.log
mkdir -p "$(dirname "$LOG")"
exec 8>/home/max/llm-stack/logs/dsv41/hold.lock
if flock -n 8; then   # two route ids run this script: only one of them may launch
  if [ "$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)" != "running" ]; then
    for i in $(seq 1 60); do docker info >/dev/null 2>&1 && break; sleep 2; done   # docker may still be starting at boot
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if [ "$avail" -lt 112 ]; then
      echo "[$(date '+%F %T')] hold-dsv41: REFUSING -- MemAvailable ${avail} GiB < 112 GiB (something else holds memory)" | tee -a "$LOG" >&2
    else
      echo "[$(date '+%F %T')] hold-dsv41: container not running, MemAvailable ${avail} GiB -- ./start.sh" >> "$LOG"
      (cd "$RECIPE" && ./start.sh) >> "$LOG" 2>&1 8>&- \
        || echo "[$(date '+%F %T')] hold-dsv41: start.sh failed -- see $LOG" | tee -a "$LOG" >&2
    fi
  fi
  flock -u 8
fi
exec 8>&-
exec sleep infinity
