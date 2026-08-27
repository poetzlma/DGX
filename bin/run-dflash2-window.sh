#!/bin/bash
# Measurement sequence for a DFlash2 eval window. Assumes the lane is already
# up on $PORT (bin/eval-qwen38-dflash2.sh) and prod is parked.
#
# ORDER IS DELIBERATE: correctness first. PR #52816's own reviewer is not yet
# convinced the probabilistic drafting path is unbiased, and the failure mode
# reported upstream ("!!!!!!" / NaN) is a TEXT failure, not an error -- so a
# tok/s number measured before reading the output is worthless.
set -u
PORT="${PORT:-9031}"
TAG="${TAG:-dflash2-n7}"
STACK=/home/max/llm-stack
OUT=$STACK/logs/dflash2-window-$TAG.log
export BENCH_BASE="http://127.0.0.1:$PORT"
export BENCH_MODEL=qwen3.8-27b
export Q38_MODEL=qwen3.8-27b
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT"; }

log "=== 1. smoke (READ THE TEXT -- garbage/NaN is the known upstream failure) ==="
Q38_PORT="$PORT" $STACK/bin/smoke-qwen38.py 2>&1 | tee -a "$OUT" | tail -30

log "=== 2. spec-decode counters BEFORE bench ==="
curl -sf "http://127.0.0.1:$PORT/metrics" | grep -E "spec_decode|num_accepted|num_draft" | tee -a "$OUT"

log "=== 3. fresh-gen, CODE prompt (the prompt class that decides this) ==="
BENCH_PROMPT=code $STACK/bin/bench-fresh-gen.py 2>&1 | tee -a "$OUT" | tail -20

log "=== 4. fresh-gen, PROSE prompt (harder to draft; bounds the downside) ==="
BENCH_PROMPT=prose $STACK/bin/bench-fresh-gen.py 2>&1 | tee -a "$OUT" | tail -20

log "=== 5. acceptance counters AFTER bench (read accepted-per-draft, not rate) ==="
curl -sf "http://127.0.0.1:$PORT/metrics" | grep -E "spec_decode|num_accepted|num_draft" | tee -a "$OUT"

log "=== 6. c=4 aggregate + per-request, CODE ==="
BENCH_PROMPT=code BENCH_C=4 $STACK/bin/bench-concurrent-fresh.py 2>&1 | tee -a "$OUT" | tail -20

log "=== 7. preemptions / deadlock check (laguna's DFlash+seqs deadlock signature) ==="
curl -sf "http://127.0.0.1:$PORT/metrics" | grep -E "num_preemptions|generation_tokens_total|num_requests_running" | tee -a "$OUT"

log "window done -> $OUT"
