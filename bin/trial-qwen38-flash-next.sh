#!/usr/bin/env bash
# TRIAL lane: Qwen3.8-Flash-Next UD-Q4_K_XL via ghcr.io/styles01/qwen38-flash-next:q4
# Runbook: styles01/sparkrun-recipes runbooks/qwen38-flash-next-image.md (fetched 2026-08-27)
#
# ~180B (125B MoE 6B-active + 51B n-gram PLE + 4B MTP). The 51B PLE table is
# pinned to CPU + mmap'd from NVMe (-ot per_layer_token_embd=CPU -lm mmap),
# so steady state is ~95 GiB — EXCLUSIVE occupancy. This script stops the
# ds4-one-spark flash container first (GB10 hard-hangs on host OOM; one big
# thing at a time). Restore with: restore-flash-after-trial.sh
#
# Known limits (runbook, commit 035e227): --parallel 1 ONLY (2nd in-flight
# request aborts), KV must stay f16, no MTP on this GGUF.
set -euo pipefail

MODEL_DIR=/home/max/models/qwen38-flash-next
NAME=qwen38-flash-next-trial
FLASH=deepseek-v4-flash-spark-deepseek-v4-flash-1
V2=qwen38-flash-dgx-trial   # the vLLM trial that superseded this lane (§48), same :8000

ls "$MODEL_DIR"/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf >/dev/null

for other in "$FLASH" "$V2"; do
  if [ "$(docker inspect -f '{{.State.Status}}' "$other" 2>/dev/null)" = "running" ]; then
    echo ">>> stopping $other (exclusive occupancy + port 8000)"
    docker stop "$other"
    sleep 5
  fi
done

docker rm -f "$NAME" 2>/dev/null || true

# image bug: /opt/qwen4exp/bin (sibling .so of llama-server) is missing from
# LD_LIBRARY_PATH — wrap the entrypoint to prepend it.
# --restart on-failure: the engine ABORTS on a 2nd in-flight request
# (--parallel 1, GGML_ASSERT) — auto-restart instead of staying dead
# (~2 min reload from page cache). NOT --rm so `docker start` works.
exec docker run -d --restart on-failure:5 --name "$NAME" \
  --runtime=nvidia --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 0.0.0.0:8000:8000 \
  -v "$MODEL_DIR":/models \
  -e MODEL_DIR=/models \
  --entrypoint sh \
  ghcr.io/styles01/qwen38-flash-next:q4 \
  -c 'export LD_LIBRARY_PATH=/opt/qwen4exp/bin:$LD_LIBRARY_PATH; exec /opt/qwen4exp/launch.sh'
