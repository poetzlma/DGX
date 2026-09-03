#!/usr/bin/env bash
# TRIAL lane v2: Qwen3.8-Flash-Next NVFP4 via patched vLLM (blazux/qwen3.8-Flash-DGX).
# Staged 2026-09-02. Replaces the llama.cpp qwen4exp trial (container
# qwen38-flash-next-trial) with the vLLM recipe: PLE n-gram table mmapped from
# NVMe (weights ~76 GiB resident), MTP=2 spec decode, WORKING prefix caching,
# real concurrency (SEQS>1 — the llama.cpp lane aborted on a 2nd request).
# Expected: prefill 1.5-2k t/s, decode ~26 t/s nvfp4 (vs 21 on llama.cpp lane),
# ~31 t/s later with MODE=hybrid (needs one-time prepare-hybrid.sh, +disk).
#
# Serves host :8000 (same port/alias the llama-swap qwen3.8-27b route proxies
# to) — DROP-IN for the gateway. Boot = ~8-13 min weight load; ready when
# `docker logs -f qwen38-flash-dgx-trial` says "Application startup complete".
#
# Cutover:  1. this script (stops the llama.cpp trial container itself)
#           2. llama-swap.yaml: cmd -> bin/hold-qwen38-flash-dgx.sh (live-watched)
#           3. curl :8000/v1/models + a real completion
# Rollback: docker stop qwen38-flash-dgx-trial && docker start qwen38-flash-next-trial
#           + revert the yaml cmd line.
#
# SAFETY: one big engine at a time (GB10 hard-hangs on host OOM) — stops the
# llama.cpp trial container, refuses to start while the ds4 flash container runs.
set -euo pipefail

REPO=/home/max/qwen3.8-Flash-DGX
NAME=qwen38-flash-dgx-trial
OLD=qwen38-flash-next-trial
FLASH=deepseek-v4-flash-spark-deepseek-v4-flash-1

if [ "$(docker inspect -f '{{.State.Status}}' "$FLASH" 2>/dev/null)" = "running" ]; then
  echo "REFUSING to start while $FLASH is running (host OOM)" >&2; exit 1
fi
if [ "$(docker inspect -f '{{.State.Status}}' "$OLD" 2>/dev/null)" = "running" ]; then
  echo ">>> stopping $OLD (exclusive occupancy + port 8000)"
  docker stop "$OLD"
  sleep 5
fi

# GPU_MEM=0.80: serve.sh's own guidance for a long-running service (0.875
# OOM-killed a 300k prefill with MTP). SEQS=8 per recipe (queueing is silent
# and correct in vLLM, unlike the llama.cpp lane).
NAME="$NAME" PORT=8000 MODE="${MODE:-nvfp4}" GPU_MEM="${GPU_MEM:-0.80}" \
  SEQS="${SEQS:-8}" MTP="${MTP:-2}" PREFIX_CACHE=1 CTX="${CTX:-262144}" \
  "$REPO/scripts/serve.sh"
