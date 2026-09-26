#!/bin/bash
# Launch the Qwen3.8-Flash-Next lane: nvidia/Qwen3.8-Flash-Next-NVFP4 @fab0aecb on the
# gitcommit90 dense-FP8 recipe (~/qwen38-flash-next-one-spark, our fork with the GB10
# fixes in patches/qwen38-flash-next-one-spark/). PRODUCTION since 2026-09-07 (§50).
#
# The container is docker-managed (-d, --restart unless-stopped, set in the recipe's
# start.sh) so it comes back after a reboot without llama-swap or systemd --user.
# This wrapper: refuses beside another engine, starts the container on :8000, and
# attaches the host-memory watchdog (memwatch.sh from the MiaAI recipe clone — GB10
# hard-hangs on host OOM; the watchdog stops the container at MemAvailable < 6 GiB or
# MemFree < 2 GiB while MemAvailable < 10 GiB, 5 consecutive samples).
#
# Differences from the recipe defaults, all measured here 2026-09-07:
#   PORT=8000   llama-swap proxies qwen3.8-27b -> :8000
#   KV_GIB=16   recipe: 28. Boots at 24 and 20 GiB were killed by the watchdog during
#               FlashInfer autotune / CUDA-graph capture (MemFree 1.2-1.5 GiB,
#               MemAvailable 5.9-6.3 GiB): driver footprint = 75 GiB weights + KV +
#               ~13 GiB drafter/graphs/workspaces, plus ~7 GiB container anon.
#               16 GiB -> boot min MemAvailable 7 GiB, steady 12.7 GiB, KV pool
#               554k BF16 tokens = 2.11x a full 262k request.
# Everything else = recipe start.sh: MTP K=3, dense FP8 gdn+attn+lm_head (Marlin
# W8A16), max-num-seqs 6, prefix caching ON (+ disable_eagle_block_drop), piecewise
# CUDA graphs, --no-async-scheduling, BF16 KV, tool parser qwen3_xml, reasoning
# parser qwen3 (field `reasoning`). Served names: Qwen3.8-Flash-Next-NVFP4 and
# Qwen3.8-Flash-Next-NVFP4-dense8 (llama-swap rewrites the route via useModelName).
# Boot: ~85 s warm (compile cache), ~4 min cold. Logs: docker logs $NAME.
set -u
RECIPE=/home/max/qwen38-flash-next-one-spark
NAME=qwen38-flash-next-one-spark
MEMWATCH=/home/max/qwen38-flash-next-single-spark/files/memwatch.sh
OTHERS="qwen38-flash-next vllm-fn-tp1 qwen38-flash-dgx-trial qwen38-flash-next-trial"

start_memwatch() {
  pgrep -f "memwatch[.]sh $NAME" >/dev/null && return 0
  [ -x "$MEMWATCH" ] || { echo "WARN: $MEMWATCH missing — no host-memory watchdog" >&2; return 1; }
  nohup bash "$MEMWATCH" "$NAME" 6 >> /home/max/llm-stack/logs/memwatch-$NAME.log 2>&1 < /dev/null &
  echo "memwatch pid $!"
}

for o in $OTHERS; do
  [ "$(docker inspect -f '{{.State.Status}}' "$o" 2>/dev/null)" = "running" ] && { echo "REFUSING: $o is running (two engines = host OOM)" >&2; exit 1; }
done
if [ "$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)" = "running" ]; then
  echo "$NAME already running"; start_memwatch; exit 0
fi
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -lt 100 ] && { echo "REFUSING: MemAvailable ${avail} GiB < 100 GiB (something else holds memory)" >&2; exit 1; }
cd "$RECIPE" || exit 1
PORT=${PORT:-8000} KV_GIB=${KV_GIB:-16} MODEL_DIR=${MODEL_DIR:-/home/max/models/Qwen3.8-Flash-Next-NVFP4} ./start.sh \
  > /home/max/llm-stack/logs/one-spark-launch.log 2>&1 || { echo "docker run failed:"; tail -5 /home/max/llm-stack/logs/one-spark-launch.log; exit 1; }
sleep 3
[ "$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)" = "running" ] || { echo "container not running after start"; docker logs --tail 20 "$NAME"; exit 1; }
echo "started $NAME (restart=$(docker inspect -f '{{.HostConfig.RestartPolicy.Name}}' "$NAME")); logs: docker logs -f $NAME"
start_memwatch
