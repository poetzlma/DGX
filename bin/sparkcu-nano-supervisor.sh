#!/bin/bash
# 2026-12-25 12:31: runs spark.cu v10.1 @824d35f built at ~/spark.cu-v10.1 with
# patches/sparkcu-v10.1-824d35f-local.patch (WebP decode, image-token cap 65536). Fallback:
# the v10.0.2 build in ~/spark.cu-v10 (set DIR back, restart this supervisor). Stop:
#   pkill -f sparkcu-nano-supervisor.sh; pkill -TERM -f 'spark.cu-v10.1/build/spark-cu'
# History below.
# 2026-12-24: now runs spark.cu v10.0.2 (unpatched upstream, built at ~/spark.cu-v10), profile
# v10-lossless with the eagle3_v10_crown drafter, on route spark-code-vision as a TRIAL at the
# operator's request (DeepSeek-V4.1 lane stopped, not deleted: restore = stop this lane, put
# config/llama-swap.yaml.bak.20261224-pre-sparkcu-v10 back, hold-dsv41.sh starts DeepSeek).
# Upstream v10.0.1 carries the image prefix cache and fork-point snapshots that were local
# patches on v6. ONE LOCAL PATCH since 2026-12-25 01:15: WebP decode via system libwebp
# (patches/sparkcu-v10-dd84c5d-local.patch; upstream stb_image has no WebP and answered every
# WebP screenshot with an empty 200). Unpatched binary: build/spark-cu.upstream-20261224.
# 2026-12-25 11:30: two more local patches in the same patch file: image-token cap 8192 -> 65536,
# prefix-snapshot ceiling 65536 tokens / pool/8 -> max_seq / pool/4. Binary before these: build/spark-cu.webp-20261225. Also refuses to start beside ANY running
# docker container. The v6 text below is kept for history.
# Stop:  pkill -f sparkcu-nano-supervisor.sh; pkill -TERM -f 'spark.cu-v10/build/spark-cu'
#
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
DIR=/home/max/spark.cu-v10.1   # 2026-12-25: upstream v10.1 @824d35f + WebP and image-cap patches; previous build: /home/max/spark.cu-v10
LOG=/home/max/llm-stack/logs/sparkcu-nano.log
exec 9>/home/max/llm-stack/logs/sparkcu-nano-v10.lock
flock -n 9 || { echo "supervisor already running" >&2; exit 0; }
exec >>"$LOG" 2>&1
export MODEL_DIR=/home/max/models/NemoChonk-Nano-95B-A7B-Preview
export EAGLE3_FILE=/home/max/models/sparkcu-drafters/eagle3_v10_crown.safetensors
# 2026-12-25: 8 slots (was 4; traffic showed up to 8 requests in flight) and KV pool 1.5M tokens
# (was 1,048,576 = 5.8 GiB; +2.9 GiB) so 8 long sequences plus snapshots fit. Back to 4: MAX_BATCH=4, drop KV_TOKENS.
export SPARK_HOST=127.0.0.1 SPARK_MAX_SEQ=262144 SPARK_MAX_BATCH=8 SPARK_KV_TOKENS=1572864 SPARK_SERVED_NAME=nemochonk
avail(){ awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
log(){ echo "[supervisor $(date '+%F %T')] $*"; }
while :; do
  if [ "$(docker inspect -f '{{.State.Status}}' nemochonk 2>/dev/null)" = "running" ]; then log "nemochonk container running -- waiting"; sleep 30; continue; fi
  if [ -n "$(docker ps -q 2>/dev/null)" ]; then log "a docker container is running ($(docker ps --format '{{.Names}}' | tr '\n' ' ')) -- waiting"; sleep 30; continue; fi
  if pgrep -f 'build/spark-cu' >/dev/null; then log "another spark-cu is running -- waiting"; sleep 30; continue; fi
  a=$(avail); if [ "$a" -lt 90 ]; then log "MemAvailable ${a} GiB < 90 -- waiting"; sleep 30; continue; fi
  log "starting v10-lossless (MemAvailable ${a} GiB)"
  "$DIR/scripts/launch.sh" v10-lossless 8001 9>&- &
  E=$!; low=0
  while kill -0 $E 2>/dev/null; do
    a=$(avail); if [ "$a" -lt 6 ]; then low=$((low+1)); else low=0; fi
    if [ $low -ge 2 ]; then log "MemAvailable ${a} GiB -- killing engine"; kill -9 $E; break; fi
    sleep 3
  done
  wait $E; log "engine exited rc=$?"; sleep 10
done
