#!/bin/bash
# EVAL ONLY -- Qwen3.8-27B NVFP4 with the z-lab DFlash2 drafter instead of the
# native MTP head. NOT production. Prod is bin/launch-vllm-qwen38-prod.sh.
#
# WHY: z-lab shipped a DFlash2 drafter for EXACTLY our prod target
# (z-lab/Qwen3.8-27B-DFlash2). On one H200 they report, against the same native
# MTP head we run in prod:
#
#   task        MTP            DSpark          DFlash2         accept-len MTP->DF2
#   HumanEval   151.9          159.9 (+5.3%)   214.6 (+41%)    3.91 -> 4.39
#   MBPP        153.1          163.3 (+6.7%)   226.9 (+48%)    3.99 -> 4.79
#
# DSpark is in that table AND we measured it here (decisions §44): k=4 gave
# +7.5% over prod MTP on a code prompt where z-lab's H200 shows +5.3%. Their
# MTP-relative deltas therefore transfer to GB10 at roughly 1:1, which is the
# only reason to believe the DFlash2 column is worth a window. Expect less than
# +41%: our verification step dequants 4-bit weights through Marlin, so we pay
# more per verified token than an H200 does with BF16.
#
# ENGINE: vllm-qwen38:dflash2-pr52816, built by patches/dflash2/build.sh.
# vLLM PR #52816 is OPEN and touches ONLY .py files -- no CUDA -- so the image
# is our pinned prod digest with the PR's Python applied on top, NOT a rebuild.
# It carries three deltas, all documented in patches/dflash2/:
#   1. PR #52816 @ 19c93519 (the DFlash2 model + speculator + dispatch)
#   2. benchislett 31840cf3 -- probabilistic-drafting safety. WITHOUT this the
#      PR emits "!!!!!!" / NaN garbage (reported upstream 2026-08-19).
#   3. OUR local delta: the upstream compute_candidates() guard demands an
#      UNQUANTIZED lm_head and our NVFP4 head is FP8, so it hard-fails at
#      startup. See patches/dflash2/local-quantized-lm-head.patch for why the
#      guard is over-strict rather than protective.
#
# CORRECTNESS IS THE POINT OF THIS WINDOW, NOT SPEED. Upstream's own reviewer
# says of this PR: "I'm still not entirely convinced of the correctness of the
# probabilistic code here... we'll probably need heavy full-scale evals to make
# sure it's not biasing or corrupting more subtly." Read the smoke output with
# your eyes before you believe any tok/s number.
#
# ── DELIBERATE DIFFERENCES FROM PROD ─────────────────────────────────────
# SEQS 4 (prod runs 8): DFlash n=15 + seqs=8 DEADLOCKED the laguna lane twice
#            (generation counter frozen while /health stayed 200, so llama-swap
#            never restarted it), and the one published-stable community DFlash
#            config pins seqs=4. Different model+drafter, but the failure is
#            invisible to health checks, so this window does not spend its
#            budget rediscovering it. Raise only after a clean c=4 run.
# N=7:       block_size is 8 IN THE CHECKPOINT (dflash_config.block_size), and
#            upstream pairs it with num_speculative_tokens=7 = block-1. Note
#            §44 found upstream's depth default was NOT optimal here (DSpark
#            k=4 beat k=7/k=14) -- but that was a SEQUENTIAL drafter, where
#            depth costs one forward pass each. DFlash2 drafts the whole block
#            in ONE pass, so depth is nearly free and the k=4 result does not
#            carry over. Sweep N after the baseline lands.
#
# ── DELIBERATELY IDENTICAL TO PROD (do not "improve" these) ──────────────
# UTIL 0.70: 0.80 logged 60x NVRM NV_ERR_NO_MEMORY during warmup -- the
#            precursor to host-OOM hard-hang #3 (power cycle, 2026-08-15).
#            The drafter adds 3.58 GiB of BF16 weights out of THIS budget, so
#            the KV pool shrinks; that is the intended trade, not a reason to
#            raise util.
# kv fp8:    matches prod. speculative_config.kv_cache_dtype is left UNSET on
#            purpose -- dflash/utils.py:41 only overrides the drafter's cache
#            dtype when it is set, and a drafter/target KV mismatch measured
#            0.01% acceptance (6/51,030) on the laguna lane. Leave it alone.
# MARLIN_USE_ATOMIC_ADD=1: SM121 Marlin race that yields INCORRECT OUTPUT
#            rather than an error, sitting in the 4-bit decode path.
#
# Usage:  bin/park-prod-ds4.sh              # park prod FIRST -- two engines OOM-hang
#         bin/eval-qwen38-dflash2.sh        # (N=7 SEQS=4 by default)
#         bin/smoke-qwen38.py --port 9031   # READ THE TEXT
#         bin/bench-fresh-gen.py --port 9031
#         docker rm -f vllm-qwen38-dflash2 ; bin/restore-prod-ds4.sh
set -e
NAME="vllm-qwen38-dflash2"
PORT="${PORT:-9031}"
N="${N:-7}"
SEQS="${SEQS:-4}"
UTIL="${UTIL:-0.70}"
CTX="${CTX:-262144}"
IMAGE="${IMAGE:-vllm-qwen38:dflash2-pr52816}"
TARGET="${TARGET:-/home/max/models/qwen3.8-27b-nvfp4}"
DRAFTER="${DRAFTER:-/home/max/models/qwen3.8-27b-dflash2}"
SPEC="${SPEC:-dflash2}"          # dflash2 | mtp | off  (for same-engine A/B)

# Same guards as the prod launcher: this box hard-hangs on host OOM.
ds4_running=0
pgrep -x ds4-server >/dev/null 2>&1 && ds4_running=1
ss -ltn 2>/dev/null | grep -q ':9010[[:space:]]' && ds4_running=1
if [ "$ds4_running" = "1" ]; then
  echo "REFUSING: ds4 resident on 9010. Two engines OOM-hang this box." >&2; exit 1
fi
others=$(docker ps --format '{{.Names}}' 2>/dev/null | grep vllm | grep -v "^${NAME}$" || true)
[ -n "$others" ] && { echo "REFUSING: another vLLM engine running: $others" >&2; exit 1; }
avail_gb=$(free -g | awk '/^Mem:/{print $7}')
[ "$avail_gb" -lt 60 ] && { echo "REFUSING: only ${avail_gb} GB available." >&2; exit 1; }
[ -f "$DRAFTER/model.safetensors" ] || { echo "REFUSING: no drafter at $DRAFTER (run bin/dl-qwen38-dflash2.sh)" >&2; exit 1; }

case "$SPEC" in
  dflash2) SPEC_ARG=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFTER\",\"num_speculative_tokens\":$N}") ;;
  mtp)     SPEC_ARG=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$N}") ;;
  off)     SPEC_ARG=() ;;
  *) echo "SPEC must be dflash2|mtp|off" >&2; exit 1 ;;
esac
echo "[eval] SPEC=$SPEC N=$N SEQS=$SEQS UTIL=$UTIL CTX=$CTX PORT=$PORT IMAGE=$IMAGE"

docker rm -f "$NAME" 2>/dev/null || true
exec docker run --name "$NAME" \
  --runtime=nvidia --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 0.0.0.0:$PORT:$PORT \
  -v /home/max/.cache/huggingface:/root/.cache/huggingface \
  -v /home/max/models:/home/max/models:ro \
  -e HF_TOKEN_FILE=/root/.cache/huggingface/token \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e TORCH_CUDA_ARCH_LIST=12.1a \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e TORCH_MATMUL_PRECISION=high \
  -e NVIDIA_FORWARD_COMPAT=1 \
  -e NVIDIA_DISABLE_REQUIRE=1 \
  -e VLLM_USE_FLASHINFER_SAMPLER=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \
  --entrypoint vllm \
  "$IMAGE" \
  serve "$TARGET" \
  --served-model-name qwen3.8-27b \
  --host 0.0.0.0 --port $PORT \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization $UTIL \
  --max-model-len $CTX \
  --max-num-seqs $SEQS \
  --max-num-batched-tokens 16384 \
  --kv-cache-dtype fp8 \
  --mamba-cache-dtype float32 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --trust-remote-code \
  --limit-mm-per-prompt '{"image":4,"video":1}' \
  "${SPEC_ARG[@]}"
