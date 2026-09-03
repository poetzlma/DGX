#!/bin/bash
# Hold slot for the Qwen3.8-Flash-Next vLLM TRIAL lane v2 (2026-09-02).
# Same pattern as hold-qwen38-flash-next-trial.sh: the engine is the docker
# container qwen38-flash-dgx-trial (:8000, --restart unless-stopped), NOT
# llama-swap-managed. This script only ensures it is up, then parks so
# llama-swap can proxy qwen3.8-27b traffic to :8000. SIGTERM from llama-swap
# does NOT stop the engine — stop it with: docker stop qwen38-flash-dgx-trial.
#
# SAFETY: refuses to start while the ds4 flash container OR the old llama.cpp
# trial container is running (two big engines = host OOM hard-hang).
C=qwen38-flash-dgx-trial
OLD=qwen38-flash-next-trial
FLASH=deepseek-v4-flash-spark-deepseek-v4-flash-1
if [ "$(docker inspect -f '{{.State.Status}}' "$C" 2>/dev/null)" != "running" ]; then
  if [ "$(docker inspect -f '{{.State.Status}}' "$FLASH" 2>/dev/null)" = "running" ] \
  || [ "$(docker inspect -f '{{.State.Status}}' "$OLD" 2>/dev/null)" = "running" ]; then
    echo "hold-qwen38-flash-dgx: REFUSING to start $C while $FLASH/$OLD is running (OOM)" >&2
  else
    docker start "$C" >&2 || echo "hold-qwen38-flash-dgx: cannot start $C (recreate via trial-qwen38-flash-dgx.sh)" >&2
  fi
fi
exec sleep infinity
