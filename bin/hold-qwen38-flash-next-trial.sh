#!/bin/bash
# Hold slot for the Qwen3.8-Flash-Next TRIAL lane (2026-08-27).
#
# Same pattern as hold-ds4-one-spark.sh: the engine is the docker container
# qwen38-flash-next-trial (:8000, --restart on-failure), NOT llama-swap-
# managed. This script only ensures it is up, then parks so llama-swap can
# proxy qwen3.8-27b traffic to :8000. SIGTERM from llama-swap does NOT stop
# the engine — stop it with: docker stop qwen38-flash-next-trial.
#
# SAFETY: refuses to start the trial while the ds4-one-spark flash container
# OR the vLLM trial container (v2, 2026-09-02, §48 — also on :8000) is running
# (two big engines = host OOM hard-hang). Undo the whole trial with
# restore-flash-after-trial.sh + revert llama-swap.yaml.
# SUPERSEDED 2026-09-02 by hold-qwen38-flash-dgx.sh; kept as rollback layer 1.
C=qwen38-flash-next-trial
V2=qwen38-flash-dgx-trial
FLASH=deepseek-v4-flash-spark-deepseek-v4-flash-1
if [ "$(docker inspect -f '{{.State.Status}}' "$C" 2>/dev/null)" != "running" ]; then
  if [ "$(docker inspect -f '{{.State.Status}}' "$FLASH" 2>/dev/null)" = "running" ] \
  || [ "$(docker inspect -f '{{.State.Status}}' "$V2" 2>/dev/null)" = "running" ]; then
    echo "hold-qwen38-flash-next-trial: REFUSING to start $C while $FLASH/$V2 is running (OOM)" >&2
  else
    docker start "$C" >&2 || echo "hold-qwen38-flash-next-trial: cannot start $C (recreate via trial-qwen38-flash-next.sh)" >&2
  fi
fi
exec sleep infinity
