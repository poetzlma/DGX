#!/bin/bash
# Download for the Mia-AiLab one-Spark DeepSeek-V4.1-Flash-1214 trial (2026-12-20):
#   pack (117 GB)  -> ~/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark   (recipe MODEL_DIR)
#   Engram shards 47+48 (203 GB) at the recipe's pinned revision -> ~/models/hf/DeepSeek-V4.1-Flash-1214 (ENGRAM_SOURCE_DIR)
# Resumable; re-run until it prints DSV41 DOWNLOAD COMPLETE.
set -u
REV=1589ebaad349c28fa53ee02584ff0b48c1728522
E=/home/max/models/hf/DeepSeek-V4.1-Flash-1214
declare -A SZ=([model-00047-of-00048.safetensors]=101535150936 [model-00048-of-00048.safetensors]=101537926640)
one(){ f=$1; want=${SZ[$f]}; for t in $(seq 1 60); do have=0; [ -f "$E/$f" ] && have=$(stat -c %s "$E/$f"); [ "$have" -eq "$want" ] && { echo "[$(date +%T)] OK $f"; return 0; }
  echo "[$(date +%T)] FETCH $f have=$((have/1048576))MB"; curl -L --fail -sS -C - --speed-time 60 --speed-limit 1024 -o "$E/$f" "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/$REV/$f" || sleep 5; done; echo "FAIL $f"; return 1; }
one model-00047-of-00048.safetensors & one model-00048-of-00048.safetensors &
/home/max/llm-stack/bin/dl-hf-repo-parallel.sh Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark /home/max/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark 6; rc=$?
wait
ok=1; for f in "${!SZ[@]}"; do [ "$(stat -c %s "$E/$f" 2>/dev/null)" = "${SZ[$f]}" ] || ok=0; done
[ $rc = 0 ] && [ $ok = 1 ] && echo "DSV41 DOWNLOAD COMPLETE $(date +%T)" || echo "DSV41 DOWNLOAD INCOMPLETE rc=$rc engram_ok=$ok"
