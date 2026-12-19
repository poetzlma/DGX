#!/bin/bash
# Hold slot for the Qwen3.8-Flash-Next hibrid48-uncensored lane (bilikaz/qwen38-flash-next-recipe v4,
# myllmbox image v4, vLLM 0.30, MTP K=5). Engine = docker container qwen38-flash-next (:8000),
# started by the recipe's run.sh from ~/qwen38-flash-next-recipe — NOT llama-swap-managed.
# Idempotent: if the container is up it only re-arms the watchdog and parks. Refuses to start
# beside any other Flash-Next engine (two engines = host OOM hard-hang). After a successful boot
# it sets --restart unless-stopped so the engine survives a reboot without llama-swap.
# SIGTERM from llama-swap does NOT stop the engine — use ~/qwen38-flash-next-recipe/stop.sh.
set -u
RECIPE=/home/max/qwen38-flash-next-recipe
NAME=qwen38-flash-next
MEMWATCH=/home/max/qwen38-flash-next-single-spark/files/memwatch.sh
OTHERS="qwen38-flash-next-one-spark vllm-fn-tp1 qwen38-flash-dgx-trial qwen38-flash-next-trial nemochonk"

start_memwatch() {
  pgrep -f "memwatch[.]sh $NAME " >/dev/null && return 0
  [ -x "$MEMWATCH" ] || { echo "WARN: $MEMWATCH missing — no host-memory watchdog" >&2; return 1; }
  nohup bash "$MEMWATCH" "$NAME" 6 >> /home/max/llm-stack/logs/memwatch-$NAME.log 2>&1 < /dev/null &
  echo "memwatch pid $!" >&2
}

if [ "$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)" != "running" ]; then
  for o in $OTHERS; do
    [ "$(docker inspect -f '{{.State.Status}}' "$o" 2>/dev/null)" = "running" ] && { echo "hold-hibrid48: REFUSING — $o is running (two engines = host OOM)" >&2; exec sleep infinity; }
  done
  (cd "$RECIPE" && ./run.sh) > /home/max/llm-stack/logs/hibrid48-launch.log 2>&1 \
    || echo "hold-hibrid48: run.sh failed — see logs/hibrid48-launch.log" >&2
  docker update --restart unless-stopped "$NAME" >/dev/null 2>&1 || true
fi
start_memwatch
exec sleep infinity
