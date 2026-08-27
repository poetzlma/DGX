#!/bin/bash
# ============================================================================
# STAGED, NOT PROD-BLESSED. Qwen3.8-27B NVFP4 + z-lab DFlash2 drafter, serving
# the live qwen3.8-27b lane on port 9030 so real traffic can exercise it.
#
# ROLLBACK IS ONE LINE: in config/llama-swap.yaml set
#     cmd: /home/max/llm-stack/bin/launch-vllm-qwen38-prod.sh
# (-watch-config picks it up live; the resident bounces ~10 min). Prod's own
# launcher is UNTOUCHED -- this file is additive on purpose.
#
# ── WHY THIS IS UP (measured 2026-08-19, same image, same flags, SEQS=4,
#    identical smoke warm-up, bench-fresh-gen.py code prompt, 3 runs median,
#    150 s idle, unique prefix per run) ────────────────────────────────────
#   code, c=1        MTP n=3    DFlash2 n=7    delta
#   thinking          21.58        36.71       +70.1 %
#   non-thinking      26.62        43.80       +64.5 %
#   c=4 aggregate     92.31       141.69       +53.5 %
#   c=4 per-request   25.22        38.02       +50.8 %
#   accepted/draft     1.89         3.87       (acceptance length 2.89 -> 4.87)
#
# The MTP arm reproduced decisions §44's prod figures to the decimal (21.58
# thinking / 26.62 vs 26.69 non-thinking), which is what makes the delta
# trustworthy rather than another §44-style warmup artifact. Both arms passed
# smoke 14/14, 0 hard failures.
#
# ── WHAT IS STILL UNPROVEN. READ BEFORE CALLING THIS PROD ────────────────
# 1. LONG CONTEXT IS UNMEASURED. Every number above is a 400-token generation
#    at short context. Our traffic is ~100k:4k. §40 is the cautionary tale:
#    ds4's DSpark won +9.9% short and LOST 8.4% long, and long is what decided
#    it. Until a ~100k bench exists, this lane's value on real traffic is an
#    extrapolation.
# 2. SAMPLING-PATH CORRECTNESS IS AN OPEN UPSTREAM QUESTION. vLLM PR #52816 is
#    unmerged and its reviewer says: "still not entirely convinced of the
#    correctness of the probabilistic code here... we'll probably need heavy
#    full-scale evals to make sure it's not biasing or corrupting more subtly."
#    Greedy is lossless by construction (the target verifies). Our
#    generation_config defaults to temp 1.0 / top_p 0.95, so OUR TRAFFIC IS ON
#    THE PROBABILISTIC PATH. smoke 14/14 excludes gross corruption only.
# 3. Vision drafts TEXT-ONLY ("does not support external multimodal
#    embeddings", logged at load). This is the stack's only vision lane.
# 4. One LOCAL patch to the engine: patches/dflash2/local-quantized-lm-head.patch
#    relaxes an upstream guard so our FP8 lm_head is accepted. Bounded risk --
#    it can shift ACCEPTANCE, never correctness, because the target verifies.
#
# ── SEQS 4 IS A HARD CEILING WHILE THE DRAFTER IS ON ─────────────────────
# Prod runs 8. DFlash n=15 + seqs=8 DEADLOCKED the laguna lane twice: the
# generation counter froze while /health kept returning 200, so llama-swap
# never restarted it and the keepalive could not see it either. Do not raise
# SEQS here without a stall watchdog on generation_tokens_total. It costs
# nothing measured: DFlash2 at c=4 already beats prod-at-seqs-8 aggregate
# (141.69 vs 93.67).
#
# Everything else is byte-identical to launch-vllm-qwen38-prod.sh -- UTIL 0.70
# (0.80 logged 60x NVRM NV_ERR_NO_MEMORY, the precursor to hard-hang #3),
# kv fp8, MARLIN_USE_ATOMIC_ADD=1 (SM121 race yielding WRONG OUTPUT, not an
# error), vision limits, qwen3 reasoning parser, no --generation-config.
# speculative_config.kv_cache_dtype is deliberately UNSET: a drafter/target KV
# mismatch measured 0.01% acceptance (6/51,030) on the laguna lane.
#
# Drafter weights are a LOCAL DIRECTORY, not an HF repo id, so an upstream
# re-push cannot silently change this lane (the 2026-07-28 laguna lesson).
# ============================================================================
set -e
NAME="vllm-qwen38-27b"
PORT="${PORT:-9030}"
N="${N:-7}"
SEQS="${SEQS:-4}"
UTIL="${UTIL:-0.70}"
CTX="${CTX:-262144}"
IMAGE="${IMAGE:-vllm-qwen38:dflash2-pr52816}"
TARGET="${TARGET:-/home/max/models/qwen3.8-27b-nvfp4}"
DRAFTER="${DRAFTER:-/home/max/models/qwen3.8-27b-dflash2}"

ds4_running=0
pgrep -x ds4-server >/dev/null 2>&1 && ds4_running=1
ss -ltn 2>/dev/null | grep -q ':9010[[:space:]]' && ds4_running=1
if [ "$ds4_running" = "1" ]; then
  echo "REFUSING: ds4 resident on 9010. Two engines OOM-hang this box." >&2
  echo "Run bin/park-prod-ds4.sh first." >&2
  exit 1
fi
others=$(docker ps --format '{{.Names}}' 2>/dev/null | grep vllm | grep -v "^${NAME}$" || true)
[ -n "$others" ] && { echo "REFUSING: another vLLM engine running: $others" >&2; exit 1; }
avail_gb=$(free -g | awk '/^Mem:/{print $7}')
[ "$avail_gb" -lt 60 ] && { echo "REFUSING: only ${avail_gb} GB available." >&2; exit 1; }
[ -f "$DRAFTER/model.safetensors" ] || { echo "REFUSING: no drafter at $DRAFTER" >&2; exit 1; }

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
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFTER\",\"num_speculative_tokens\":$N}"
