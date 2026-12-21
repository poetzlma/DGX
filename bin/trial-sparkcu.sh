#!/bin/bash
# TRIAL launcher for spark.cu (andginja/spark.cu @dfad3e2, built at ~/spark.cu) -- a bare
# C++/CUDA engine for Mistral 5 Nano. A/B against the nemochonk vLLM lane, 2026-12-20.
# NOT on any route: binds 127.0.0.1:8001, no llama-swap entry.
#
# Usage: trial-sparkcu.sh <profile>     profile = lossless | v4-zerofile | v4-crown99 | v4-turbo ...
# Runs in the foreground; a host-memory watchdog kills the engine when MemAvailable
# stays under 6 GiB (the box hard-hangs on host OOM, AGENTS.md).
# Refuses beside the resident container or under 100 GiB MemAvailable.
#
# Differences from the repo's launch.sh defaults:
#   host 127.0.0.1   (default 0.0.0.0; the server has no auth)
#   max-seq 262144   (default 65536) = the published client context
#   max-batch 4      (default 16)    = same in-flight cap as the vLLM lane
#   served name nemochonk            = same model id for both harnesses
set -u
PROFILE=${1:?usage: trial-sparkcu.sh <profile>}
PORT=${PORT:-8001}
if [ "$(docker inspect -f '{{.State.Status}}' nemochonk 2>/dev/null)" = "running" ]; then
  echo "REFUSING: nemochonk container is running (two engines = host OOM)" >&2; exit 1
fi
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -lt 100 ] && { echo "REFUSING: MemAvailable ${avail} GiB < 100" >&2; exit 1; }

export MODEL_DIR=/home/max/models/NemoChonk-Nano-95B-A7B-Preview
export LDLQ_FILE=/home/max/models/spark-cu-ldlq/moe_wht64_ldlq_225.bin
export SPARK_HOST=127.0.0.1 SPARK_MAX_SEQ=${SPARK_MAX_SEQ:-262144} SPARK_MAX_BATCH=${SPARK_MAX_BATCH:-4}
export SPARK_SERVED_NAME=nemochonk
case "$PROFILE" in v4-zerofile|zerofile|lossless|v6-lossless*) unset LDLQ_FILE;; esac

"${SPARKCU_DIR:-/home/max/spark.cu}/scripts/launch.sh" "$PROFILE" "$PORT" &
ENGINE=$!
(
  low=0
  while kill -0 $ENGINE 2>/dev/null; do
    a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if [ "$a" -lt 6 ]; then low=$((low+1)); else low=0; fi
    if [ $low -ge 2 ]; then echo "[watchdog $(date +%T)] MemAvailable ${a} GiB -- killing engine" >&2; kill -9 $ENGINE; pkill -9 -f 'build/spark-cu'; break; fi
    sleep 3
  done
) &
wait $ENGINE
