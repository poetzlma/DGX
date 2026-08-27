#!/bin/bash
# Hold slot for the ds4-one-spark EXL3 eval lane (2026-08-21 eval window).
#
# The actual engine is the docker-compose service in ~/ds4-one-spark
# (SparkInfer/EXL3, port 8888) — it is NOT launched or killed by llama-swap.
# This script exists only so llama-swap has a long-running cmd to own while
# it proxies qwen3.8-27b traffic to :8888. It starts the container if it is
# stopped (warm boot ~5-10 min; llama-swap health-checks /v1/models until
# ready, healthCheckTimeout 1800) and then parks.
#
# Being SIGTERM'd by llama-swap does NOT stop the engine. To actually stop
# it: cd ~/ds4-one-spark && ./start.sh down   (do that BEFORE restoring the
# real qwen prod lane — see restore-prod-ds4.sh; two engines = host OOM).
C=deepseek-v4-flash-spark-deepseek-v4-flash-1
if [ "$(docker inspect -f '{{.State.Status}}' "$C" 2>/dev/null)" != "running" ]; then
  docker start "$C" >&2 || echo "hold-ds4-one-spark: cannot start $C" >&2
fi
exec sleep infinity
