#!/bin/bash
# Supervisor for the spark.cu lane (andginja/spark.cu v6 @37a7432, built at ~/spark.cu-v6):
# Mistral 5 Nano (stock mistralai/NemoChonk-Nano-95B-A7B-Preview checkpoint), profile
# v6-lossless, 127.0.0.1:8001. On route spark-code-vision since 2026-12-21.
# The binary carries LOCAL PATCHES (patches/sparkcu-v6-37a7432-local.patch, apply to a clean
# checkout of 37a7432 and `make -j`): WebP decode, image-token cap 65536, image-aware prefix
# cache + encoded-image LRU, snapshots after partial cache hits, image tokens in usage,
# `[prefill]` / `PREFILL FAILED` log lines. Previous binary: build/spark-cu.prev-20261221.
# Started detached by bin/hold-sparkcu-nano.sh; keeps one engine alive and restarts it
# after a crash (load = ~35 s). The engine has NO auth: it must stay on 127.0.0.1.
#
# Host-memory watchdog built in: MemAvailable < 6 GiB on two checks 3 s apart -> kill -9
# (the box hard-hangs on host OOM, AGENTS.md). Never starts beside the nemochonk
# container or with < 90 GiB MemAvailable.
#
# Differences from the repo's launch.sh defaults:
#   host 127.0.0.1 (default 0.0.0.0), max-seq 262144 (65536), max-batch 4 (16),
#   served name nemochonk (same id the vLLM lane used).
# Stop:  pkill -f sparkcu-nano-supervisor.sh; pkill -TERM -f 'spark.cu-v6/build/spark-cu'
# Rollback to the vLLM lane: stop as above, wait for memory to free, restore
#   config/llama-swap.yaml.bak.20261221-pre-sparkcu (hold-nemochonk then starts the container).
set -u
DIR=/home/max/spark.cu-v6
LOG=/home/max/llm-stack/logs/sparkcu-nano.log
exec 9>/home/max/llm-stack/logs/sparkcu-nano.lock
flock -n 9 || { echo "supervisor already running" >&2; exit 0; }
exec >>"$LOG" 2>&1
export MODEL_DIR=/home/max/models/NemoChonk-Nano-95B-A7B-Preview
export SPARK_HOST=127.0.0.1 SPARK_MAX_SEQ=262144 SPARK_MAX_BATCH=4 SPARK_SERVED_NAME=nemochonk
avail(){ awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
log(){ echo "[supervisor $(date '+%F %T')] $*"; }
while :; do
  if [ "$(docker inspect -f '{{.State.Status}}' nemochonk 2>/dev/null)" = "running" ]; then log "nemochonk container running -- waiting"; sleep 30; continue; fi
  if pgrep -f 'build/spark-cu' >/dev/null; then log "another spark-cu is running -- waiting"; sleep 30; continue; fi
  a=$(avail); if [ "$a" -lt 90 ]; then log "MemAvailable ${a} GiB < 90 -- waiting"; sleep 30; continue; fi
  log "starting v6-lossless (MemAvailable ${a} GiB)"
  "$DIR/scripts/launch.sh" v6-lossless 8001 9>&- &
  E=$!; low=0
  while kill -0 $E 2>/dev/null; do
    a=$(avail); if [ "$a" -lt 6 ]; then low=$((low+1)); else low=0; fi
    if [ $low -ge 2 ]; then log "MemAvailable ${a} GiB -- killing engine"; kill -9 $E; break; fi
    sleep 3
  done
  wait $E; log "engine exited rc=$?"; sleep 10
done
