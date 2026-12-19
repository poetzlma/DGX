#!/bin/bash
# Hold slot for the Mistral 5 Nano lane (NemoChonk-Nano-95B-A7B-Preview, NVFP4 experts;
# sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark recipe @e83e95a: Mistral vLLM fork @16916ca
# + SM121 patches, image nemochonk-spark:nvfp4). On route spark-code-vision since 2026-12-19.
# Engine = docker container nemochonk (127.0.0.1:8000, --restart unless-stopped, set by the
# recipe start.sh) -- NOT llama-swap-managed. Same pattern as hold-qwen38-flash-hibrid48.sh:
# idempotent; if the container is up it only re-arms the watchdog and parks. Refuses to start
# beside any other engine (two engines = host OOM hard-hang).
# SIGTERM from llama-swap does NOT stop the engine -- use: docker stop -t 60 nemochonk
#
# Differences from the recipe defaults:
#   MEMORY=0.70  recipe: 0.80. House rule (AGENTS.md): 0.80+ has preceded host-OOM hangs on
#                this box. ~59 GiB of weights leave a KV pool of several M tokens at 0.70.
# Everything else = recipe start.sh: mixed NVFP4/FP8 trunk, FP8 head + 2-bit screen, MTP 1,
# adaptive top-k, max-num-seqs 4, max-model-len 1048576, tool/reasoning parser mistral.
# Served model name: nemochonk (llama-swap rewrites the route via useModelName).
# Rollback to Qwen hibrid48: docker stop -t 60 nemochonk; then in config/llama-swap.yaml
# cmd -> bin/hold-qwen38-flash-hibrid48.sh, useModelName -> Qwen3.8-Flash-Next-hibrid48-uncensored.
set -u
RECIPE=/home/max/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark
NAME=nemochonk
MEMWATCH=/home/max/qwen38-flash-next-single-spark/files/memwatch.sh
OTHERS="qwen38-flash-next qwen38-flash-next-one-spark vllm-fn-tp1 qwen38-flash-dgx-trial qwen38-flash-next-trial"

start_memwatch() {
  pgrep -f "memwatch[.]sh $NAME " >/dev/null && return 0
  [ -x "$MEMWATCH" ] || { echo "WARN: $MEMWATCH missing -- no host-memory watchdog" >&2; return 1; }
  nohup bash "$MEMWATCH" "$NAME" 6 >> /home/max/llm-stack/logs/memwatch-$NAME.log 2>&1 < /dev/null &
  echo "memwatch pid $!" >&2
}

if [ "$(docker inspect -f "{{.State.Status}}" "$NAME" 2>/dev/null)" != "running" ]; then
  for o in $OTHERS; do
    [ "$(docker inspect -f "{{.State.Status}}" "$o" 2>/dev/null)" = "running" ] && { echo "hold-nemochonk: REFUSING -- $o is running (two engines = host OOM)" >&2; exec sleep infinity; }
  done
  avail=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo)
  if [ "$avail" -lt 100 ]; then
    echo "hold-nemochonk: REFUSING -- MemAvailable ${avail} GiB < 100 GiB (something else holds memory)" >&2
    exec sleep infinity
  fi
  docker rm "$NAME" >/dev/null 2>&1 || true   # a stopped leftover blocks docker run --name
  (cd "$RECIPE" && PORT=${PORT:-8000} MEMORY=${MEMORY:-0.70} ./start.sh) > /home/max/llm-stack/logs/nemochonk-launch.log 2>&1 \
    || echo "hold-nemochonk: start.sh failed -- see logs/nemochonk-launch.log" >&2
fi
start_memwatch
exec sleep infinity
