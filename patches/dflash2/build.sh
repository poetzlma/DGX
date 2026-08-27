#!/bin/bash
# Rebuild vllm-qwen38:dflash2-pr52816 -- our pinned prod image + DFlash2 support.
#
# vLLM PR #52816 (DFlash2) touches ONLY .py files, so this is NOT a vLLM source
# build (an aarch64/sm_121 rebuild would take hours and would abandon the pinned
# prod digest). Instead we extract the PROD IMAGE'S OWN copies of the 4 modified
# files, apply the PR's hunks to them, add the 3 new files, and COPY the result
# back over dist-packages. Prod's build stays byte-identical apart from these.
#
# Applying the diff (not copying PR-head files wholesale) is deliberate: at the
# time of writing the PR head carried 2 days of unrelated upstream drift, ~64
# lines of it in vllm/config/vllm.py alone. We want DFlash2, not a partial
# upgrade of our pinned engine.
#
# Three deltas, in order:
#   1. pr52816-19c93519-src.diff   PR #52816 head, tests stripped
#   2. speculator-31840cf3.py      benchislett's probabilistic-drafting safety
#      patch. WITHOUT IT THE PR EMITS "!!!!!!" / NaN GARBAGE (upstream 08-19).
#   3. local-quantized-lm-head.patch  OURS. compute_candidates() demands an
#      unquantized lm_head; the drafter ships none so it inherits the TARGET's,
#      and our NVFP4 target head is FP8 -> hard startup failure. See the patch
#      header for why the guard is over-strict rather than protective.
set -eu
BASE="${BASE:-vllm-qwen38:prod-20260816}"
TAG="${TAG:-vllm-qwen38:dflash2-pr52816}"
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mktemp -d)"
SP=/usr/local/lib/python3.12/dist-packages
trap 'rm -rf "$WORK"' EXIT
log(){ echo "[$(date +%H:%M:%S)] $*"; }

log "extracting the base image's own copies of the modified files"
for f in vllm/config/vllm.py vllm/model_executor/models/qwen3_dflash.py \
         vllm/model_executor/models/registry.py \
         vllm/v1/worker/gpu/spec_decode/__init__.py; do
  mkdir -p "$WORK/patched/$(dirname "$f")"
  docker run --rm --entrypoint cat "$BASE" "$SP/$f" > "$WORK/patched/$f"
done

log "applying PR #52816"
( cd "$WORK/patched" && patch -p1 --no-backup-if-mismatch < "$HERE/pr52816-19c93519-src.diff" )

log "applying benchislett 31840cf3 (probabilistic-drafting safety)"
cp "$HERE/speculator-31840cf3.py" \
   "$WORK/patched/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py"

log "applying local delta (quantized lm_head)"
( cd "$WORK/patched" && patch -p1 --no-backup-if-mismatch < "$HERE/local-quantized-lm-head.patch" )

cat > "$WORK/Dockerfile" <<DOCKER
FROM $BASE
COPY patched/vllm/ $SP/vllm/
RUN python3 -c "import compileall,sys; sys.exit(0 if compileall.compile_dir('$SP/vllm/model_executor/models', quiet=2) else 1)"
DOCKER

log "building $TAG"
docker build -t "$TAG" -f "$WORK/Dockerfile" "$WORK"

log "verifying"
docker run --rm --entrypoint python3 "$TAG" -c "
from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM as M
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
import inspect
src = inspect.getsource(M.compute_candidates)
assert 'UnquantizedEmbeddingMethod' not in src, 'local lm_head delta missing'
assert 'SAMPLE_PROBABILISTIC' in inspect.getsource(DFlash2Speculator.__module__ and __import__('vllm.v1.worker.gpu.spec_decode.dflash2.speculator', fromlist=['x'])), 'NaN fix missing'
print('OK: DFlash2 + NaN fix + local lm_head delta all present')
" 2>&1 | grep -v "^INFO\|^W0\|Triton\|vllm._C"
log "done: $TAG"
