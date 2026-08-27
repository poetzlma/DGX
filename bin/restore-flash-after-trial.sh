#!/usr/bin/env bash
# Undo trial-qwen38-flash-next.sh: kill the trial container, restart the
# ds4-one-spark flash lane (:8888, gateway routes qwen3.8-27b there via
# llama-swap hold script). Warm boot ~5-10 min.
set -euo pipefail
docker rm -f qwen38-flash-next-trial 2>/dev/null || true
sleep 5
docker start deepseek-v4-flash-spark-deepseek-v4-flash-1
echo "waiting for :8888 /v1/models ..."
for i in $(seq 1 120); do
  curl -sf -o /dev/null http://127.0.0.1:8888/v1/models && { echo READY; exit 0; }
  sleep 10
done
echo "TIMEOUT — check: docker logs --tail 50 deepseek-v4-flash-spark-deepseek-v4-flash-1" >&2
exit 1
