# Decision log

Reasons for non-obvious config choices, in roughly the order they were made.
**Numbering is stable and preserved** — launcher scripts and yaml comments
cross-reference entries by §number.


### 1. Solo 27B vs. the retired qwen36 co-resident pair *(superseded 2026-05-17)*

The 27B and 35B-A3B were a co-resident pair (qwen36 group, `swap: false`) until 2026-04-24, then solo 27B was production until 2026-05-17, when the pair config returned in a different form (Intel INT4 dense + RedHatAI NVFP4 MoE). The original 2026-04 split was 27B-dense for deep reasoning + 35B-A3B-MoE for sub-agent fanout; the solo era proved that NVFP4 27B at MTP-3 hits ~149 tok/s aggregate at c=10 alone. The 2026-05-17 return to co-residence trades single-stream peak (29 vs 31 tok/s solo) for zero-swap-latency between the two engines on mixed-model traffic.

### 2. KV cache quantization is mandatory, not optional

Weights + KV share the unified 119 GB. At long context, KV eats the budget.
- vLLM entries: `--kv-cache-dtype fp8` (~lossless on Blackwell, halves KV) where the attention backend supports it. The current dense prod is forced to bf16 KV because FLASH_ATTN doesn't support fp8 KV in the AEON image — that's the trade-off for keeping the DFlash drafter.
- llama.cpp entries: `--cache-type-k q8_0 --cache-type-v q8_0` or `q4_0` for tighter budgets. Q8 is indistinguishable from fp16; q4_0 used on SuperGemma, MiniMax, and agent-mode 122B.

### 3. Qwen3.5 is 262 k native — no YaRN

Earlier configs applied `--rope-scaling '{"rope_type":"yarn",…}'`. Those are Qwen3 params, not Qwen3.5. Qwen3.5 ships 262 k native in `config.json`. Static YaRN scales every request and degrades short-context quality. We removed all `--rope-scaling` for Qwen3.5/3.6 entries.

### 4. Jackrong distill is capped at 32 k

HF model card: SFT at 8 192 tokens. Architecture inherits 262 k positional embeddings, but distilled behavior was only trained ≤8 k. Cap at 32 k (4× SFT, benign extrapolation); recommend base `qwen3.5-35b-a3b` for genuinely long.

### 5. MiniMax M2.7 is full-attention, not linear

Earlier MiniMax-Text-01 used hybrid lightning/linear attention. **M2 series reverted to full softmax attention** (MiniMax's own engineering post). KV cost is now linear in context. With q4_0 KV + flash attention we run 64 k safely.

### 6. `--no-mmap` for llama.cpp on Spark

Default `mmap = true` copies tensors to CUDA via synchronous `cudaMemcpy` per page fault — NVMe hits ~200 MB/s at ~17 % utilization. `--no-mmap` uses `pread()` streaming, ~10× faster on Spark's 6.17 kernel.

### 7. `--load-format fastsafetensors` — considered, not applied

`fastsafetensors` cuts cold load times by 10×+, but the `cu130-nightly` image may or may not ship the package on any given day, and the flag hard-fails on missing. Warm-cache loads complete in ~80 s without it. Revisit if cold-start times become the bottleneck.

### 8. `-fa` flash attention for llama.cpp

Standard best practice on any CUDA-capable llama.cpp. Always on.

### 9. `VLLM_FLASHINFER_MOE_BACKEND=latency` env

Default FlashInfer MoE backend (`throughput`) emits SM120-generic kernels that misbehave on SM12.1 (GB10 chiplet). Force latency backend. Set on every vLLM entry except `qwen3.5-122b-nvfp4` (uses `--moe-backend flashinfer_cutlass` CLI flag instead — §17).

### 10. `--enable-prefix-caching` for vLLM

Single-user workloads reuse the same system prompts repeatedly. TTFT drops on repeated conversations. Applied to all vLLM entries (production dense has a known caveat with INT4+DFlash; verify acceptance metrics if prefix-cache hit rate is suspiciously high).

### 11. Container cleanup in systemd

llama-swap uses `docker run --rm` for clean exits, but an unclean shutdown leaves orphan containers holding GPU memory. `ExecStartPre`/`ExecStopPost` hooks run `docker ps -aq --filter name=llama- | xargs -r docker rm -f` to catch this.

### 12. Service enabled at boot

`systemctl enable llama-swap` — was `disabled` at install. Now auto-starts.

### 13. vLLM image must be `cu130-nightly` for Qwen3.5 MoE / RedHatAI NVFP4 MoE

`vllm/vllm-openai:gemma4-cu130` ships 0.14-branch which doesn't register `Qwen3_5MoeForConditionalGeneration`. The class landed in 0.16+; pull `cu130-nightly`.

### 14. `--max-num-batched-tokens ≥ block_size` for Qwen3.5 / Qwen3.6 hybrid Mamba

Hybrid attention + SSM architectures. With `--enable-prefix-caching`, vLLM enforces `block_size ≤ max_num_batched_tokens`. Default `max_num_batched_tokens=2048` but vLLM resolves `block_size=2096`. Fix: `--max-num-batched-tokens 8192` (or 32768 for the current prod launchers).

### 15. First-run cold load can exceed `VLLM_ENGINE_READY_TIMEOUT_S`

Default 600 s deadline. First load with uncached weights exceeds it. Every vLLM entry sets `-e VLLM_ENGINE_READY_TIMEOUT_S=1800`.

### 16. `--language-model-only` for vision-capable models

Qwen3.5/3.6 repos declare a vision tower in `config.json`; vLLM loads those weights by default. `--language-model-only` skips it. Applied to all text-only Qwen entries.

### 17. `--moe-backend flashinfer_cutlass` for NVFP4 MoE on GB10

FlashInfer's default MoE backend attempts SM 8.0/Ampere tactics that GB10 doesn't support. Applied to `qwen3.5-122b-nvfp4` historically, and to the current `qwen3.6-35b-a3b-nvfp4` MoE.

### 18. `--reasoning-parser qwen3` for Qwen3.5/3.6 chat completions

Qwen3.5/3.6 injects `<think>` blocks. Without a parser, OpenAI clients see raw `</think>` in `message.content`. The parser routes thinking to `message.reasoning_content`. **TTFT cost**: parser buffers the entire `<think>` block before emitting any delta — +3–7 s at short context, negligible at the 60 k+ coding traffic this stack serves. Applied selectively; some entries (DFlash, sakamaki rollback) leave it off because the client parses inline.

### 19. Tokenizer-class patch: `"TokenizersBackend"` → `"Qwen2TokenizerFast"`

Two Qwen3.5 repos ship `tokenizer_class: "TokenizersBackend"` (transformers v5.x). vLLM is pinned <5 and raises `ValueError`. In-place patch of cached `tokenizer_config.json`:

```bash
for model in \
  "Jackrong--Qwen3.5-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled" \
  "RedHatAI--Qwen3.5-122B-A10B-NVFP4"; do
  f=$(find ~/.cache/huggingface/hub/models--${model} -name tokenizer_config.json -path "*/snapshots/*" | head -1)
  [ -f "${f}.bak" ] || cp "$f" "${f}.bak"
  python3 -c "import json; d=json.load(open('$f')); d['tokenizer_class']='Qwen2TokenizerFast'; json.dump(d, open('$f','w'), indent=2, ensure_ascii=False)"
done
```

### 30. ds4 best-config A/B/C — our custom-Q4 decode wins; rebased onto mainline *(2026-06-27)*

Searched for the fastest ds4 config for DeepSeek-V4-Flash on GB10. Ran an A/B/C concurrency matrix (`bin/bench-ds4-matrix.py`, c=1/2/4, 3-run median, idle 90 s, GB10 allocator confounder):

| Config | c=1 | c=2 agg | c=4 agg | peak mem |
|---|---:|---:|---:|---:|
| **A — fork q2 + custom Q4 decode** | **21.3** | 21.3 | 21.3 | ~105 GB |
| B — mainline q2 + MTP draft=4 | 13.8 | 13.8 | 13.8 | ~109 GB |
| C — mainline q2-q4 GGUF (native Q4_K experts) + MTP | 13.5 | 13.5 | 13.5 | 120/121 GB |

Findings: (1) **The two "Q4"s are different mechanisms** — our fork re-quantizes *dense* Q8/F16 weights → Q4_0 *at decode time* (`DS4_CUDA_Q4_DECODE`, the source of 21.3); mainline's Q4 is *routed-MoE experts stored Q4_K in the GGUF*, which never fires on our 2-bit (IQ2_XXS) GGUF. (2) **MTP is a dud on GB10** — B and C ≈ the bare q2 baseline (~13.75); speculation can't help a memory-bandwidth-bound decode. (3) **Native Q4_K experts didn't move decode** (C = B) — expert compute on 6 layers isn't the bottleneck; dense-weight bandwidth is. (4) **ds4 decode does NOT scale with concurrency** — aggregate is flat; c=2/4 just split the fixed throughput. Run ds4 one request at a time. (5) The q2-q4 GGUF barely fits one GB10 (0 headroom) → would OOM on real ~100 k-ctx traffic.

**Action: rebased our 3 custom-Q4 commits onto mainline** (`80ebbc3`, branch `q4-rebase` in worktree `~/ds4-rebase`). Conflicts were additive (upstream's SSD-streaming expert-cache structs/globals + host-register env knob alongside our Q4 cache). Rebuilt (`make cuda-spark`), verified **21.2 tok/s + coherent output**. So the live `deepseek-v4-flash-ds4` lane now runs **our custom-Q4 speed *and* the 225 upstream fixes** (tool-call recovery inside unclosed `<think>`, deterministic batched-prefill attention, SSD expert streaming, `--mtp-draft>2` verify fix). Launcher repointed to `~/ds4-rebase/ds4-server`; rollback = `~/ds4-q4/ds4-server` + `launch-ds4-server.sh.bak.20260627-pre-rebase`. Mainline's own metrics (`metrics_record_complete`) superseded our custom Prometheus patch (dropped; saved at `~/ds4-metrics-endpoint.patch`). **DFlash** (z-lab/ByteDance block-diffusion drafter) is *not* usable on ds4 yet — no V4-Flash drafter weights, no C/CUDA backend; watch `z-lab/dflash`.

`hf download --force` reverts the patch — re-apply if weights are re-fetched.

### 20. MTP speculative decoding for Qwen3.5 / Qwen3.6

Both ship native MTP weights. MTP-1 predicts 1 additional token per step with high acceptance. Added `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` (MoE) or `qwen3_next_mtp`/`qwen3_5_mtp` (dense variants). **Requires `--attention-backend FLASHINFER` on the older NVFP4 paths** — MTP silently disables without it. The current dense prod uses DFlash (different drafter), not MTP — see [models.md](models.md#per-launcher-details). The 122B NVFP4 cannot use MTP — RedHatAI stripped the head during quantization.

### 21. `--attention-backend FLASHINFER` for vLLM on Spark

vLLM may default to FLASH_ATTN on SM121. FlashInfer has optimized kernels for the Blackwell memory hierarchy (+16 % per albond benchmarks). Applied to NVFP4 entries. **The current INT4+DFlash dense prod uses `flash_attn` instead** because DFlash's drafter requires it — that's the load-bearing reason it can't use fp8 KV (FLASH_ATTN doesn't support fp8 KV in this image).

### 22. Gemma 4 switched from vLLM to llama.cpp

Two compounding vLLM bugs:
1. **vLLM #39407/#39049**: `--quantization fp8` produces garbage on all Gemma 4 variants. FP8 checkpoints have activation scales pre-absorbed but vLLM applies dynamic per-token quant on top → logit saturation.
2. **vLLM #38887**: Gemma 4's heterogeneous head dims (256 SWA, 512 global) force TRITON_ATTN fallback, 10–15× slowdown.

llama.cpp has no SM121 kernel compatibility issues. Gemma E4B: 18.5 → 37.9 tok/s (+105 %); Gemma 26B: 37.7 → 58.3 tok/s (+55 %), with 75–83 % less memory.

### 23. `--parallel N` splits context across slots

llama.cpp's `--parallel N` creates N concurrent slots but **divides total `-c` evenly**. So `-c 131072 --parallel 4` = 32 K per slot, not 131 K. Weights are batched across slots (real batching), but each slot gets `total_ctx / N`.

For agent mode: `-c 262144 --parallel 4` = 64 K per slot (reasoning); `-c 65536 --parallel 4` = 16 K per slot (worker).

### 24. Vision via mmproj on Gemma E4B

Gemma 4 E4B supports multimodal via `--mmproj` in llama.cpp. mmproj file adds ~200–500 MB overhead. Standard OpenAI `image_url` content type. Qwen3.5-122B does **not** support vision via llama.cpp — CLIP graph uses unsupported operators (llama.cpp #21268).

### 25. `qwen3.6-35b-a3b` launcher script — drop `--rm` for crash traceability

MoE has been observed silently crashing under sustained AsyncOpenAI workload: vLLM exits status 0, llama-swap logs `<qwen3.6-35b-a3b> process exited but not StateStopping`. With `docker run --rm`, the dead container is wiped before `docker logs` can be read. Two fixes:
1. Drop `--rm` so logs survive the crash.
2. Clean up the named container before respawning (`docker rm -f X 2>/dev/null; exec docker run --name X …`).

llama-swap parses `cmd:` with shellwords (no shell), so compound commands can't live inline. Move to a script file and point yaml at it:

```yaml
qwen3.6-27b-int4-dflash:
  cmd: /home/max/llm-stack/bin/launch-vllm-27b-int4-dflash.sh
```

Apply the pattern to every vLLM container where post-mortem logs matter.

### 26–26d. Pre-2026-05-17 27B production lineage

The 27B has been through five production configs since 2026-04-24:

| Date | Config | Speed | Demoted because |
|---|---|---:|---|
| 2026-04-24 → 2026-04-30 | AlphaOxO NVFP4 + MTP-3 (§26b) | ~19 tok/s c=1 / 149 c=10 | DFlash wins on short-context bench |
| 2026-04-30 → 2026-05-08 AM | AEON-7 NVFP4 + DFlash k=15→k=4 (§26) | 41 tok/s c=1 / 207 c=10 | Drafter style-mismatch on long-context coding (acceptance 6 % @ 100 k) |
| 2026-05-08 AM | Sakamaki NVFP4 + MTP graft n=3 (§26d) | (won A/B; -57 % wall-clock @ 100 k) | `</think>C` truncation in real opencode traffic same day |
| 2026-05-08 PM → 2026-05-17 | Qwen official FP8 + native MTP n=3 (§26c) | 14.8 tok/s c=1 | Bandwidth-bound; INT4 path is +80 % |
| 2026-05-17 → now | Intel/Qwen3.6-27B-int4-AutoRound + z-lab DFlash n=4 (above) | 29 tok/s c=1 | (live) |

The launchers for all five are still on disk. Detailed gotchas for each are inline in the launcher scripts under `bin/launch-vllm-27b-*.sh`.

### 27. llama-swap `-watch-config` hot-reload (2026-04-26)

Runs with `-watch-config` via `/etc/systemd/system/llama-swap.service.d/watch-config.conf` (mirrored in repo at `systemd/llama-swap.service.d/watch-config.conf`). Yaml edits apply in ~1 s **without restarting the proxy** and **without touching running model containers** — no cold-start tax on config changes.

Drop-in contents:

```ini
[Service]
ExecStart=
ExecStart=/home/max/bin/llama-swap -config /home/max/llm-stack/config/llama-swap.yaml -watch-config -listen 0.0.0.0:8080
```

The empty `ExecStart=` line is required to override the unit's original ExecStart. Apply with `sudo install -m 0644 systemd/llama-swap.service.d/watch-config.conf /etc/systemd/system/llama-swap.service.d/watch-config.conf && sudo systemctl daemon-reload && sudo systemctl restart llama-swap`.

Fallback for non-yaml changes: `pkill -9 llama-swap`. SIGTERM (plain `pkill`) is a clean exit so systemd does NOT respawn (`Restart=on-failure`); only SIGKILL or `sudo systemctl restart` works.

### 28. MoE `qwen3.6-35b-a3b` route history *(superseded 2026-05-17)*

From 2026-04-27 → 2026-05-17, the `qwen3.6-35b-a3b` name was an alias on the active 27B entry. The real MoE never cold-started during that window — requests to that name routed to the 27B FP8.

**Since 2026-05-17, the real MoE is back** under the explicit name `qwen3.6-35b-a3b-nvfp4` (co-resident with the dense entry). The legacy `qwen3.6-35b-a3b` alias still points at the **dense** route (preserved for backwards compatibility with old clients). New clients should call `qwen3.6-35b-a3b-nvfp4` explicitly when they want the MoE path.

### 29. `nemotron-3-nano-omni` multimodal slot (2026-04-29)

NVIDIA's Mamba2-Transformer hybrid MoE 30B/3B-active with CRADIO-v4-H vision and Parakeet audio encoders. Swap-exclusive member of `experiments` like the rest.

**Custom image required.** vLLM's audio path needs `av` + `soundfile` + `librosa` at process import time; base `cu130-nightly` ships without them. Hot-installing into a running container leaves a cached `PlaceholderModule` and audio fails. Build a derived image once:

```bash
docker exec vllm-nemotron-omni pip install av soundfile librosa
docker commit vllm-nemotron-omni vllm/vllm-openai:cu130-nightly-omni
```

Other notable flags (full set in the launcher):
- `--max-num-batched-tokens 8192` (Mamba block-size assertion — see §14).
- `--max-num-seqs 8` (concurrency peak at c=8 → 383 tok/s agg; sharp cliff at c=9).
- `--gpu-memory-utilization 0.65` (≈77 GB; multimodal scratch peaks +1.8 GB on 1080p video).
- `--max-model-len 131072` (model native 262 k — conservative; multimodal KV grows fast).
- `--reasoning-parser nemotron_v3` — buffers `<think>` block, +18 s TTFT on reasoning prompts. Drop if interactive UX matters more than parsed `message.reasoning_content`.
- `--kv-cache-dtype fp8`, `--tool-call-parser qwen3_coder`, `--video-pruning-rate 0.5`.

Cold start ~150 s steady state (warm HF cache).

### 31. Concurrency retune — c=1/2/3 @ 131 k for the swap models *(2026-06-27)*

The launcher contexts/concurrency were co-resident-era fossils (`gpu-util 0.40–0.70`, reduced `--max-model-len`, throughput-tuned `--max-num-seqs`). Solo + swap-exclusive, that left 30–70 GB unused on most models. Retuned every model **except `int4-dflash` and `ds4`** to serve **c=1/2/3 at 131 k**, sized by KV math against ~113 GB usable (weights + `seqs × 131 072 × KV/token`):

| Model | Before (len/seqs/util) | After | KV/tok | Max c @ 131 k |
|---|---|---|---|:---:|
| `qwen3.6-35b-a3b-nvfp4` | 80 k / 2 / 0.40 | 131 k / 3 / 0.70 | 145 KB fp8 | c=3 |
| `qwen3.6-27b-fp8` | 200 k / 2 / 0.70 | 131 k / 3 / 0.80 | 145 KB fp8 | c=3 |
| `qwopus3.6-27b-int4-dflash` | 128 k / 8 / 0.85 | 131 k / **2** / 0.85 | 290 KB bf16 | **c=2** |
| `nemotron-3-nano-omni` | 131 k / 8 / 0.65 | 131 k / 8 / 0.72 | 145 KB fp8 | c≥3 (util bump for headroom) |
| `ornith-1.0-35b` | 32 k / 1 slot | `--ctx 393216 --parallel 3` | 125 KB f16 | c=3 |
| `diffusiongemma-26b` | unchanged (131 k / 4 / 0.30) | — | diffusion | c=4 (seqs=4 card-mandatory) |

Excluded by design: **`int4-dflash`** stays single-stream — it's the prefill-bound coding default, and a 131 k prompt already costs ~150 s TTFT, so concurrency would compound that. **`ds4`** stays single-stream — its decode is bandwidth-bound and does **not** scale with concurrency (measured: flat aggregate at c=1/2/4, see §30). **`qwopus` is c=2 only**: its DFlash path forces FLASH_ATTN, which can't do fp8 KV, so each stream's bf16 KV is ~2× heavier and c=3 wouldn't fit. Values are KV-math estimates (±10 % vs vLLM's real block accounting) — verify each loads at the target before trusting c=3 under load.

### 32. Two-tier residents + codeserver copy-back offload *(2026-07-13)*

The Spark's 916 GB NVMe hit 95 %. Rather than delete any of the ~11 dormant eval/rollback models, their weights were moved to **codeserver** (`192.168.1.16`, 1.9 TB, 2.5 GbE) and are pulled back on demand — dropping local usage to ~48 % (**~408 GB freed, nothing deleted**). This also formalized the **two-tier** split implicit since the 2026-07-08 resident-pair revival:

- **Resident tier** (`resident` group, `persistent: true`, co-resident): `nemotron-3-puzzle-75b` + `qwen3.6-35b-a3b-vision` — always local, always loaded. Supersedes the "every model loads solo with the full 119 GB" framing of §1/§31 (which still holds for the dormant pool).
- **Dormant tier** (`experiments` group): weights on codeserver, each slot's `cmd:` wrapped by `bin/copyback-launch.sh` (pull-on-start, evict-on-stop, one-at-a-time via `etc/copyback-models.txt`).

Design choices worth recording: **evict-immediately-after-use** (leanest disk; re-pulls each cold start) was chosen over LRU retention — dormant models are rarely hit, so paying the pull each time beats holding tens of GB resident. **`healthCheckTimeout` raised to 1200 s** so a pull can't trip the health check mid-download (ds4's 85 GB GGUF is a ~13 min pull). **HF-cache blobs are root-owned** (docker populates the cache as root), so `rm` as `max` can't remove them — delete via a throwaway `docker run --rm -v ~/.cache/huggingface:/hf alpine rm -rf /hf/hub/models--…` (no sudo; `max` is in the `docker` group). **New dependency:** dormant models require codeserver online to load; the residents do not. Full writeup: `memory project_weights_offload_codeserver`.

### 33. Laguna S-2.1 is the coding default; v2 "spinquantless" weights *(2026-07-22 / 07-23)*

**poolside/Laguna-S-2.1-NVFP4** (118 B / 8.5 B-active MoE) + its **DFlash NVFP4 drafter** replaced `nemotron-3-puzzle-75b` as coding default on 2026-07-22 — 33 tok/s @100 k beat the 75B's 20, with 3.3× KV concurrency at the full native 256 k window. The old default names (`qwen3.6-27b`, `qwen3.6-35b-a3b`, `nemotron-3-puzzle-75b`) were remapped to it **at the LiteLLM gateway** (llama-swap v201 drops yaml aliases — see [operations.md](operations.md#litellm-integration)). The vision lane went **dark** — no headroom beside solo laguna.

On 2026-07-23 the lane moved to poolside's re-uploaded **"spinquantless norot" weights** (revision `0761412`, launcher `-v2.sh`): re-quantized without SpinQuant rotations, the apparent fix for the looping reports (HF discussions #4–#7, #10 — #11 suggests the original rotate checkpoint never ran correctly on public runtimes). Smoke-verified: looping gone, and DFlash decode *improved* (43–48 tok/s code/math). **Both launchers are revision-pinned** so an upstream re-upload can't silently change prod; v1 (`b482b5d`, original weights) is the one-line rollback. Lesson worth keeping: **never benchmark speculative decoding with a random-text harness** — acceptance collapses on noise and the numbers say nothing about real code traffic.

### 34. Laguna concurrency ceiling — seqs-8 deadlock; qwen co-residency parked *(2026-07-24)*

Dev-box asked for `max-num-seqs` 4 → 8 (DGX issue #2) to serve a multi-agent workload. The day produced four durable findings:

1. **DFlash n=15 + `max-num-seqs 8` deadlocks the vLLM engine core under real traffic** — twice reproduced (~48 k-token prompts, chunked prefill; token counter freezes while `/health` stays 200, so llama-swap never restarts it). A synthetic c=8 probe passed; only the real traffic mix triggers it. Drafterless seqs=8 is stable but ~19 tok/s single-stream vs 43–54 with the drafter — the drafter is worth more than the extra slots. **Community corroboration:** DFlash crashes vLLM outright at the default seqs=256; the one published stable config (MiaAI-Lab) pins seqs=4 / n=7. → `LAG_SEQS=4` is a hard ceiling while `LAG_SPEC=1`. Detection: stall watchdog on `generation_tokens_total` frozen while `num_requests_running > 0`.
2. **Co-residency math for GB10 (measured via 4 crash-loop attempts):** laguna's non-KV footprint is **~70.6 GB** (weights + drafter + runtime), KV costs **38.4 KB/token** fp8, and vLLM refuses to start unless one full `max-model-len` request fits in the KV pool. `util 0.66 / ctx 131072` is the smallest proven laguna shape (leaves ~30 GB for a neighbor).
3. **A second vLLM engine cannot load next to resident laguna.** The qwen 35B-A3B NVFP4 fast lane (`launch-vllm-35b-moe-nvfp4-colag.sh`) ran healthy once at 70 tok/s c=1, but vLLM's **weight-load transient spikes ~5–6 GB above its steady reservation** — MemAvailable hit 1 GB and the OOM guard killed it, twice. Since the **GB10 hard-hangs on host OOM** (no remote recovery), the lane is **parked**: yaml entry removed so nothing can launch it by name. Revival preconditions (in the launcher header): re-shrink laguna to 0.66/131 k *first*, then either `sudo drop_caches` pre-launch or switch the lane to llama.cpp/GGUF (mmap pages are reclaimable, unlike vLLM's anonymous allocation).
4. **Observability gap:** LiteLLM now sends **`/v1/responses`** (Responses API) for laguna traffic; `log-proxy` only parses `/v1/chat/completions`, so per-request logs and `traffic-tui` are currently **blind to prod traffic** (zero files written all morning despite healthy 200s). Until the proxy is extended, judge engine health from vLLM `/metrics` + llama-swap logs, not the proxy tree. A related client-side note: a long thinking generation at 20–26 tok/s legitimately runs 2–4 min — downstream harnesses need timeout budgets that don't misread it as a hang.

Config restored same evening to the proven solo shape: `util 0.85 / ctx 262144 / seqs 4 / DFlash n=15` (KV 856,686 tokens, 54.2 tok/s smoke, 2 h watchdog clean). Full audit trail on DGX issue #2; measured math in the launcher headers and `memory project_coresident_split_20260724`.

### 35. vLLM 0.26.0 trial — reverted; drafter revision pinned *(2026-07-30)*

An upstream-update sweep produced one config fix, two measured rejections, and an instrumentation bug fix. Every number below is from `bin/bench-coding-realistic.py` (13 k / 60 k / 100 k real-traffic buckets) against the live resident.

1. **The DFlash drafter was silently unpinned — now pinned.** The target had `--revision` but `speculative_config` named the drafter bare, so it resolved `main` on every engine start. poolside pushed drafter `4cdcc6e` ("Spinquant removal adaptation", 2026-07-27) and it reached prod unnoticed on the 07-28 bounce. The commit's only substantive change is `rope_theta` 10000 → 500000 — the drafter had shipped with a 50× RoPE-base mismatch against the target since release. **Measured payoff of the fix: none** (100 k decode 33.3 / 33.1 / 32.5 / 32.0 tok/s across four runs spanning both drafters) — the drafter's 6× sliding-window-512 attention bounded the damage. The pin is the real win: no upstream push can silently change prod again (`LAG_DRAFT_REV` to override).
2. **vLLM v0.26.0 trialled and reverted.** Thesis: decode is already healthy (accept_len 4.31 vs poolside's ~3.1 reference) but 100 k prefill eats half the wall clock (64 s TTFT @~1560 tok/s), so 0.26.0's MoE kernel work (`fused_topk_bias`, 1.5–2×) was the target. Result: TTFT unimproved at every context (13 k actually +20 %), acceptance *down* (accept_len 4.31 → 3.70), and spec-decode + FlashInfer forces `cudagraph_mode` FULL_AND_PIECEWISE → PIECEWISE on 0.26.0. sm_121 itself was fine on the stock `v0.26.0-aarch64-ubuntu2404` image (FlashInfer resolves `arch=sm121`, ~10 min cold start, no AEON build needed) — the image *works*, it just isn't better. Rollback = the yaml `cmd:` line.
3. **`speculative_config.kv_cache_dtype` (0.26.0's #48787) is catastrophic here — the drafter's KV dtype must MATCH the target's.** Giving the BF16 drafter bf16 KV against the fp8-KV target dropped acceptance to **6 tokens of 51,030 drafted (0.01 %, accept_len 1.002)** — every draft rejected, spec-decode reduced to pure overhead — and cost 22.7 % of the KV pool. Not documented in the PR or the vLLM recipe, which cite it as a free acceptance win for exactly this setup. `LAG_SPEC_KV` stays unset.
4. **`repetition_penalty=1.15` rejected as a looping mitigation.** HF #16 (runaway reasoning, upstream-open, reproduces with DFlash off) reports it as the strongest mitigation; A/B'd here with thinking on (`bin/ab-laguna-reppen.py`, 3 repro prompt classes × 2 penalties × 2 reps): rp=1.15 drove 5/6 runs into the length cap, produced the only genuine 12-gram loop of the day, and cost 32 % throughput. rp=1.0: 0/6 runaway, 0/6 looped. Community mitigations don't transfer — measure before adopting.
5. **Instrumentation: laguna emits `reasoning`, not `reasoning_content`.** The poolside_v1 parser names the thinking field `reasoning` in both the final message and streaming deltas. `log-proxy` matched only `reasoning_content`, so `ttft_s` started at the first *content* token — thousands of tokens late on every thinking response — and `reasoning_chars` was always 0. Fixed (both spellings accepted); **`ttft_s`/`reasoning_chars` in proxy logs before 2026-07-30 are unusable for laguna.** Corollary: a `reasoning_chars=0` row is now meaningful — laguna genuinely skips thinking on some requests.
6. **Bench-noise honesty:** single-fire buckets carry real variance — a "+43 % at 60 k" from the rope-fixed drafter evaporated on the next run, and the KV pool varies run-to-run on identical config (821,116 vs 858,126 tokens on consecutive v0.25.1 starts), so pool size does not discriminate between versions. Decision-grade comparisons need 3-run medians (same rule as the GB10 allocator confounder, §30).

### 36. ds4 is the coding default; laguna pulled *(2026-08-01)*

`deepseek-v4-flash-0731` replaced `laguna-s-2.1` as the **resident coding default** — user's call after judging laguna unacceptable in real use. The failure that ended it is not one the throughput benches could see: laguna **plans forever without committing to an action** (~2000 plans generated for a single task, never acting; the HF Laguna-S-2.1 "runaway reasoning" issue #16 that §35 already documents as upstream-open and drafter-independent). `bin/probe-commits-to-action.py` was written that day to make that behavior measurable rather than anecdotal.

Not a co-residency split: laguna needs ~113 GB of the 121 GB unified pool and ds4 needs ~86 GB, so this is a **straight replacement**. Same day, the lane was promoted to the **official DeepSeek-V4-Flash-0731 weights** (antirez re-quant, imatrix recalibrated on 0731 — 202,100 chunks vs 90,042 for the preview) after verifying they load unmodified on the pinned binary: smoke 9/10, prefill/decode at parity with the preview (404 t/s @2 k, 19–20 t/s), disk-KV prefix hit worth **6.3× TTFT**. The `sm_121` rebuild of the binary was measured **worse** (−3…−6 % prefill, −2…−4 % decode) — it ships sm_75 cubins and runs via driver JIT, which is correct here.

**What the swap costs, measured on this box** (`logs/ds4-0731-window-*`):

| | laguna + DFlash | ds4 0731 |
|---|---:|---:|
| decode @100 k | 33 tok/s | 14.3 tok/s |
| decode @2 k | ~45 tok/s | 19.4 tok/s |
| TTFT @100 k | ~64 s | 370 s cold / ~60 s warm prefix |
| concurrency | 3.28× KV pool at 256 k | **none** — prefills serialize |
| max ctx | 262 144 | 131 072 |

The concurrency line is the operational risk for resale traffic: ds4 is single-stream **by design** (upstream calls it planner-only for that reason) — measured c=4 aggregate is **0.92× of c=1**, fully serialized, `tok_per_step` 1.000. In exchange: no runaway-planning failure mode, a 304 B model instead of 118 B-A8.5 B, and a disk-KV prefix cache that survives restarts (load-bearing at ~100 k:4 k traffic).

Mechanics of the cutover: all six ds4-backed route names (`laguna-s-2.1`, `qwen3.6-27b`, `qwen3.6-35b-a3b`, `nemotron-3-puzzle-75b`, `deepseek-v4-flash-ds4`, and the real key `deepseek-v4-flash-0731`) resolve to the one engine **at the LiteLLM gateway** — clients kept working unchanged. The keepalive cron switched `laguna-keepalive.sh` → `bin/ds4-keepalive.sh`. **Rollback is no longer one command:** `config/llama-swap.yaml.bak.20260801-prelaguna-swap` restores the config, but the laguna target weights were **deleted 2026-08-02** to reclaim disk (the 4.2 GB DFlash drafter is still cached), so a rollback re-downloads 67 GiB — budget ~1 h, not 10 min. `nemotron-3-puzzle-75b` (the §33 rollback) and the Hy3 295 B eval weights were deleted in the same pass.

### 37. ds4 quant eval; the upstream host-registration OOM hard-hang *(2026-08-02)*

Two higher-bpw candidates were evaluated against the IQ2_XXS production quant, and the box was hard-hung once in the process.

1. **The ds4 engine's quant layout is hard-pinned, not a preference.** `ds4.c` accepts only IQ2_XXS / Q2_K / Q4_K experts + Q8_0 shared-expert + F16 router. **No unsloth `UD-*` quant can ever load on it** (bf16 router, q6_k shexp, iq3_xxs/iq2_xs experts are all rejected). So unsloth's `UD-IQ3_XXS` (104 GB, 3.06 bpw) had to be evaluated on **llama.cpp** instead — and mainline llama.cpp has had `deepseek4` support since 2026-06-29, which makes the old `~/llama.cpp-gx10-dsv4` fork obsolete for this: the fork runs DSV4 ops **CPU-only**, ~10× slower. On mainline it measured **473 t/s prefill / 16.2 t/s decode @2 k** — beats the then-prod prefill at +1 bpw, costs ~20 % decode. Not promoted (it cannot serve the ds4 lane at all), but it is the reference point that made §39's mainline cutover look worth trying.
2. **Upstream antirez/ds4 `54b36ed` OOM'd the machine.** Its no-copy host registration of the 80 GiB model mmap **fails on this box**, and the fallback is a *device-side copy* — doubling real footprint against a *planned* 93.92 GiB. Result: host OOM, hard hang, **power cycle** (GB10 has no remote recovery from host OOM). `bin/launch-ds4-upstream-q4k.sh` is now guarded behind `ALLOW_OOM_RISK=1`.

The eval machinery from that day is kept because it is what made the window safe: **`bin/park-prod-ds4.sh` / `restore-prod-ds4.sh`** (points the live model's `cmd:` at `bin/eval-window-blocked.sh` *and* clears the `on_startup` preload, so neither a stray request nor a llama-swap reload can spawn a second ~90 GB engine — this is what let the box come back cleanly from the power cycle), **`bin/mem-watchdog.sh`** (SIGKILLs a runaway engine before it hangs the host — contrast the *reload*-based §41 watchdog), and **`bin/pardl.py`** (HF CDN gives ~9–16 MB/s single-stream from here; 4 parallel ranges gets ~33 MB/s, and egress is a hard ~32 MB/s ceiling, so quant downloads are serialized, never concurrent).

### 38. Gateway pricing for the ds4 lane; the silent zero-spend window *(2026-08-03)*

ds4 is priced at **$0.10 / 1M input, $0.40 / 1M output** — cost recovery (roughly power + Spark amortization; DeepSeek's own flash tier is ~3× that). Everything else stays at $1.00 / $5.00.

Two things worth keeping:

- **Price every alias, not just the real key.** All six ds4-backed `model_name` entries carry the same rate. Pricing only `deepseek-v4-flash-ds4` would have reported **$0**, because live clients call `deepseek-v4-flash-0731` and `laguna-s-2.1`. Corollary hazard: a price left behind on a route that now points at a *different* engine bills the wrong rate silently — re-check `deployed.yaml` pricing whenever the resident changes.
- **Pricing had silently vanished for two months.** Every request from 2026-06-01 to 08-03 recorded `spend=0` with non-zero `prompt_tokens`; the backfill was **+$60.04**. The check that catches it: after *any* gateway change, query for rows with `spend = 0 AND prompt_tokens > 0`. Note that ds4's disk-KV cache hits are **not** discounted — the engine does not report cached-token counts in `usage`, so LiteLLM cannot see them. Traffic is ~45:1 prefill-heavy, so input cost dominates revenue.

### 39. ngc-shj fork to antirez mainline: 2.33x prefill for 18% less decode *(2026-08-06)*

The lane moved off the ngc-shj Q4 fork (prod since §30/2026-05-18) onto **antirez/ds4 mainline `b030961`**. Mainline's aligned-artifact repack + vendored mmq prefill tier removes the i-quant dequant wall the lane had sat behind since May. Same GGUF, same prompts, `--temp 0`:

| | ngc-shj fork | mainline b030961 |
|---|---:|---:|
| prefill @34.6 k coding ctx | 368 t/s | **857 t/s** (2.33×) |
| prefill shape | decayed 401 → 349 | flat ~850 from 2 k to 32 k |
| decode @34.6 k | 17.38 t/s | 14.18 t/s (−18 %) |

Net win because the lane is prefill-bound: mainline wins whenever `prompt/output > ~8.4`, and our traffic is ~25:1. **Also gained:** §37's host-registration hard-hang is structurally gone — mainline leaves the model mmap unpinned, so there is no 80 GiB registration to be declined and no device-copy fallback.

Consequences that bit or nearly bit:

- **Two fork-only env vars are gone.** `DS4_CUDA_Q4_DECODE` (the whole source of the fork's decode advantage) and `DS4_CUDA_Q8_F16_CACHE_RESERVE_MB` do not exist upstream. The reserve override is *unnecessary* now: mainline special-cases hosts with ≥112 GiB total and defaults to a 512 MiB reserve, so the 5 %-of-total default that forced §30's override is gone.
- **`--warm-weights` was removed** — the lane refuses to start if you re-add it. Obsolete anyway: mainline eagerly builds ~78.7 GiB of aligned CUDA artifacts at load (~22 s).
- **Thinking moved to `reasoning_content`** (the fork emitted it inline in `content`). log-proxy already splits that field, but on a tight `max_tokens` the whole budget can go to thinking and `content` comes back **empty** — measured: `max_tokens=300` → 0 chars, `finish=length`; `max_tokens=2000` → real code. Same class of failure as the Qwen3.6 thinking issue, same fix (bigger client budget).
- **The only local delta is the Prometheus `/metrics` endpoint** (187 additive lines, `~/ds4-metrics-endpoint-b030961.patch`), now under a neutral **`ds4:`** namespace instead of `vllm:` — upstream would not take a vllm-branded one. `bin/stack/engine.py` aliases `ds4:` → `vllm:` so every existing consumer keeps working. Re-apply the patch after any upstream pull.
- **Disk-KV gets its own directory per engine.** On-disk KV format compatibility across engines is unverified, so each binary points at its own `--kv-disk-dir`; the previous engine's warm cache stays intact for rollback. Cost is a cold prefix cache after each cutover.

DSpark speculative decode was rejected here: **23–24 % slower** at both context lengths on coding prompts, greedy-only, +6 GB. That rejection was **overturned four days later** — see §40.

### 40. Entrpi/ds4 fork is production; DSpark measured twice *(2026-08-10)*

Production is the **Entrpi/ds4 fork v0.5.6.2** (`~/entrpi-src`, launcher `bin/launch-ds4-entrpi.sh`). Measured against mainline `84cc882`, same GGUF (hard-linked, one inode — the fork's copy costs no disk), server harness, decode timed first→last token so prefill is excluded:

| | mainline | Entrpi v0.5.6.2 |
|---|---:|---:|
| decode @34.6 k coding ctx | 14.10 t/s | **19.55 t/s** (1.39×) |
| decode short | 17.95 t/s | 20.14 t/s (1.12×) |
| TTFT @34.6 k | 40.2 s | 32.7 s (1.23×) |

Quality gate: `bin/smoke-ds4-0731.py` scored **10/10** (prod scored 9/10). The weights are the only thing that did not change — kernels, sampling and tool-call handling are all fork code. Boot is ~90 s vs mainline's ~27 s (the fork builds its aligned artifacts in-process); the installer also produced a resident `ds4_weight_server` that could cut this to seconds over IPC — not wired up, worth doing if this lane persists. **Rollback is one line** in `llama-swap.yaml` back to `bin/launch-ds4-server.sh`; that script and the mainline binary are untouched.

**`--no-spec` is deliberate.** The fork's own DSpark drafter is a **net loss at long context here**: 17.90 vs 19.55 plain (−8.4 %, reproduced), while winning +9.9 % on short prompts. Our traffic is ~100 k:4 k, so long-context behavior decides it. The counters were *healthy while losing* (accept_ratio 0.64–0.68, `tok_per_step` 2.5, 0 quench events) — a break-even/scheduling issue, not a broken drafter.

**§39's DSpark rejection was wrong, and was reversed the same day.** Mainline `0e89a0e` fixed an accept-replay bug; re-tested on `~/ds4-mainline-0810`, the −23 % became **+11.5 % (server) / +14.8 % (CLI)** on long coding context. The lesson is about *when* a rejection expires: a measured "slower" verdict on a moving upstream is only valid against the commit it was measured on. It changes nothing operationally — fork-plain still beats mainline-with-DSpark — but the entry it invalidated was four days old.

Still unproven under real traffic on this engine: disk-KV behavior at 131 k and opencode tool-call parsing.

### 41. The 256 K context outage; a memory floor that refuses instead of shrinking *(2026-08-10)*

Same day as §40, `--ctx` was raised 131072 → **262144** and it took the lane **hard-down for ~35 minutes**: 33 refusals, **zero completions**, ~50 ms HTTP 503 each, straight to the customer. Reverted to 131072; **do not re-apply**.

The reasoning for the bump was that KV slabs are **demand-mapped** (boot log: *"comp/index slabs demand-mapped, virtual 2238 MiB/bank, floor 97.8 MiB/bank"*), so a deep budget is virtual and backed only as contexts actually grow — "nearly free." **The virtual budget is free; the backing is not, and nothing caps its growth.** Real traffic grew the slabs until the engine's 116.9 GiB allocation left `MemAvailable` at **1.7 GiB** against `--mem-floor-gb 8`. From there every deep admission was unfundable (`ds4.c:35841`), and each rejected job bounced to the serial path where the deep-serial guard (`ds4_server.c:15708`, `DS4_SERVER_SERIAL_MAX_TOKENS`, default 65536) refused it 503 — because our coding prompts are 65–100 k tokens.

Three durable lessons:

1. **`--mem-floor-gb` is enforced at admission, not by shrinking.** It correctly refused to fund work — the 503s *are* the floor working. It protects the box from the §37 host-OOM hard-hang; it does **not** protect the lane from becoming unservable. Both are true. And it does not self-recover: the guard's comment assumes a transient memory dip, but once the slabs have grown `MemAvailable` never climbs back.
2. **Every health signal was green.** Process alive, `/v1/models` answering, no OOM, no kernel event, `ds4_cont_batch_failures_total` 0, `ds4_requests_inflight` 0 — while `ds4_requests_total{outcome="completed"}` sat frozen at 58 and `{outcome="refused_deep_serial"}` climbed 12 → 33. That signature — **refusals rising while completions stay flat** — is now the trigger for **`bin/ds4-degraded-watchdog.sh`** (cron `*/2`, two curls when healthy). Its action is a **reload, not a kill**: the floor breach is latched, not fatal, and unloading releases the grown slabs (measured 20 s to recover, artifacts already built, disk-KV prefix cache survives). Low `MemAvailable` alone is deliberately *not* a trigger — it dips legitimately under healthy load, and reloading then would destroy live work. `bin/ds4-keepalive.sh` cannot cover this: it only acts when the engine is **gone**.
3. **Do not retry deep ctx without a cap on backed slab growth** (or a floor breach that *evicts* rather than refuses). Raising ctx alone just moves the cliff — at 131072 the live margin over the 8 GiB floor is only ~1.1–1.8 GiB, thinner than the slab growth observed that day (871 pages ≈ 5.2 GiB), so recurrence is possible; **140 k is not a safe intermediate step.** Concurrency is not a reason to want it either (c=4 measured 0.92× of c=1, §36), and upstream's own data near 248 k is ~146 ms/token (~7 t/s). Upstream ships `-c 262144` as the `ds4-serve` default and documents 524288 as deepest tested — neither on a 119 GiB box holding a 116 GiB resident.

## §42 Qwen3.8-27B NVFP4 is the coding default; ds4 dormant (2026-08-16)

Cut over 2026-08-16 ~14:15 during a zero-traffic window. Resident:
`unsloth/Qwen3.8-27B-NVFP4` (22.4 GB compressed-tensors mixed quant) on vLLM
pinned image `vllm-qwen38:prod-20260816` (= nightly-aarch64 @ sha256:677afd5b…),
port 9030, launcher `bin/launch-vllm-qwen38-prod.sh` — every flag justified in
its header. All seven gateway route names resolve to it; ds4 stays DORMANT
(defined in llama-swap but cmd-blocked; weights + disk-KV intact; rollback =
`bin/rollback-to-ds4.sh`, which stops qwen FIRST — order is load-bearing).

Why (measured, this box, fixed streaming harness in `bin/bench-deep.py`):

| | qwen3.8 NVFP4 (MTP n=3) | ds4 Entrpi (incumbent) |
|---|---|---|
| decode @~34k | ~23 t/s (probe interp.) | 18.0 |
| decode @141k sustained | 10.5–11.1 (median c=1) | n/a — ctx caps at 131k |
| ctx | 262144 (verified @259,778) | 131072 (§41 forbids raising) |
| cold TTFT @~100–141k | ~165 s | ~370 s |
| c=4 @120k | works; 14.1 t/s agg | prefill-serialised |
| answer discipline | 84–124 tok, stops | ate a full 1024 budget thinking |
| smoke | 13/14, 0 hard fails | 10/10 (its own gate) |

Key findings that shaped the config, in one place:
- **MTP n=3 is the single biggest lever** (+25–50% vs n=1; 83–90% draft
  acceptance). No DFlash/Eagle drafter exists for 3.8; the native head ships in
  both the BF16 and NVFP4 weights (15 `mtp.*` tensors, separate
  `model_mtp.safetensors` in the unsloth repo).
- **NVFP4 wins by bandwidth, not FP4 compute.** sm_121 runs Marlin
  dequant→BF16; the chip has FP4 silicon but no vLLM path uses it yet. FP8 is
  −30% (community-measured on this exact pair, vLLM 0.27.1); BF16 is ~2.6× the
  bytes; AutoRound MixedInt4 ties decode but −30% prefill (kept on disk as the
  quality fallback, smoke 13/14).
- **`UTIL=0.70`, not 0.85.** 0.80+ makes NVRM log `NV_ERR_NO_MEMORY` during
  warmup — the precursor signature of the 2026-08-15 host-OOM hard-hang (power
  cycle #3). The keepalive greps the kernel journal for it every 5 min.
  `free`'s "available" is NOT the safety metric; NVRM errors are.
- Aggregate decode is flat past c=2 (13.8–14.1 t/s @120k) — bandwidth wall,
  same as §36-era findings. SEQS=4 kept for KV/queueing, not throughput.
- No `--reasoning-parser`: thinking arrives inline in `content` (clean on
  0.27.2, no tag leak). Parser buffering vs clean-content A/B still open.

Bench integrity note: every number above postdates fixing a harness bug where
TTFT was measured on `content` deltas only — on thinking models that collapsed
the decode window and inflated tok/s (ds4's own 19.55 was mildly affected;
re-measured 18.0). Contended-engine runs (two matrix instances) were discarded;
`bench-qwen38-matrix.sh` now takes an flock and refuses a busy engine.

### §42 addendum — recipe-alignment round (same day)

After the official vLLM recipe went live, three deltas were tested and ALL
adopted, plus vision:
- **Vision enabled** (`--limit-mm-per-prompt '{"image":4,"video":1}'`, dropped
  `--language-model-only`): image canary correct, NO 3.6-style thinking spiral
  (73 tok on an image answer), text decode unchanged. First vision in the stack
  since 2026-08-01. Encoder costs ~35k tokens of KV pool.
- **`--kv-cache-dtype fp8`** (recipe): required dropping the flash_attn pin —
  vLLM auto-picks FLASHINFER, which also autotunes fp4 GEMMs. KV pool 812k →
  **1,521,344 tokens** (5.8× full-256k) and long-ctx decode jumped 13.2 →
  **22.9 t/s @141k** (+73%; halved KV reads). Short ctx +20-25% too.
- **`--reasoning-parser qwen3`** (recipe): the 3.6-era buffering is gone —
  reasoning streams incrementally (first delta 0.16 s, 33 chunks before
  content). NOTE the API contract: thinking arrives in **`reasoning`**, not
  `reasoning_content` (ds4 used the latter; log-proxy reads both). A first
  diagnostic misread this as "parser swallows reasoning" by checking only
  reasoning_content — the exact feedback_reasoning_field_name trap.
- **Dropped `--generation-config vllm`** (bug): it silently replaced the
  model's recommended sampling (temp 1.0/top_p 0.95/top_k 20) with vLLM
  generics. Copy-through from the 3.6 lanes.

Final prod figures (single-run probe; c-sweep medians pending re-run on this
config): 26.8 @2k / 22.7 @60k / 22.9 @141k decode, prefill ~2,100→790 by ctx,
cold TTFT 178 s @141k. Recipe flags NOT adopted: none — but note the recipe's
`--reasoning-parser qwen3` field-name behavior above before writing clients.

## §43 One model, one route: aliases retired and keys re-scoped (2026-08-17)

The docs, the gateway catalog, and the loaded engine had drifted into three
different answers, and an agent configuring a client could pick any of them.

**What was wrong.** `deployed.yaml` still described ds4 as the resident in its
header (`context_window: 131072`, "vision DARK", thinking in `content`) while
its own `model_list` 200 lines below routed everything to `qwen3.8-27b`.
`docs/gateway-setup.md` — the page AGENTS.md marks safe to hand to an outside
agent — was wrong on model id, context window, vision, and concurrency.
`AGENTS.md` carried a hard rule forbidding the 262144 context that production
was running. The gateway advertised **18 routes of which 7 worked**; the other
11 returned `could not find suitable inference handler`. And no API key was
scoped to `qwen3.8-27b` at all, so the canonical id the docs recommended worked
for nobody.

**What changed.**
- `deployed.yaml` restructured: a `live:` block that is the complete client
  contract, and a `not_serving:` block that answers nothing. No route's
  behaviour can be inferred from history any more.
- `model_list` pruned 18 → **1**. Aliases `deepseek-v4-flash-0731`,
  `deepseek-v4-flash-ds4`, `laguna-s-2.1`, `nemotron-3-puzzle-75b`,
  `qwen3.6-27b`, `qwen3.6-35b-a3b` are gone.
- All **12 API keys** re-scoped to `models: ["qwen3.8-27b"]`. Four had been on
  `all-team-models` with no team, which resolves *permissively* — they could
  call anything, including the dead routes.

**Why not keep the aliases.** They were the reason the catalog lied. `/v1/models`
is filtered per key, so scoping every key to one model makes the catalog, the
allowlist, and the engine agree by construction — there is no second place for
the truth to drift to. The cost is real and was accepted: four clients that
still sent legacy names broke at cutover and needed a one-line config change.

**Verified after the change:** `/v1/models` returns exactly `qwen3.8-27b`; a
call on it succeeds; `deepseek-v4-flash-0731` returns 400; billing reconciles
exactly (59 pt + 27 ct = $0.0000167 at $0.10/$0.40 per 1M).

**Contract gotcha re-confirmed here:** thinking arrives in `reasoning`. The live
response has no `reasoning_content` key at all — a client reading only that
field gets silence, not an error.

**Rollback:** key state is backed up as JSON (token hash + models per alias) at
`~/private-backups/litellm-keys-20260817-pre-single-route.json` — deliberately
OUTSIDE this repo, which is being prepped to go public;
`deployed.yaml` and `litellm-config.yaml` have `.bak-20260817-*-pre-single-route`
copies on .7. Re-adding a route now takes three edits — `model_list`,
`llama-swap.yaml`, and the key allowlist. Miss the third and the failure looks
like an auth error, not a routing one.

**Noted, not fixed:** ds4-era spend rows were under-priced (08-13: $0.0277 on
4.19 M prompt tokens, ~15× low against the documented $0.10/1M). qwen3.8 rows
are correct. Also, the repo disagrees with itself on traffic shape — §38/`deployed.yaml`
say ~45:1 prompt-to-output, §39/README say ~25:1. Neither is measurable from the
current logs: proxy meta carries bytes, not tokens.

### §42 addendum 2 — the prod decode figures re-measured as medians (2026-08-17)

§42's addendum recorded `26.8 @2k / 22.7 @60k / 22.9 @141k` and flagged itself
as a "single-run probe; c-sweep medians pending re-run on this config". This is
that re-run, and **26.8 did not reproduce**.

Harness `bin/bench-fresh-gen.py` (new): single stream, 400 output tokens, short
prompt, 3 runs, median, 150 s idle between runs, unique prefix per run so
prefill is never a prefix-cache replay. Decode window is
`completion_tokens / (last_token − first_token)` where a token-bearing delta
counts if it carries **either** `reasoning` or `content` — the §42 harness bug
was counting `content` only, which collapses the window on a thinking model and
inflates tok/s. That is the most likely source of the 26.8.

```
thinking      18.01  (17.89, 18.01, 18.60)   <- tight, real
non-thinking  16.62  (14.34, 16.62, 16.73)   <- run 1 cold-ish outlier
```

Treat **18.0 tok/s** as the honest single-stream fresh-generation number for
prod, not 26.8. The 60 k/141 k points have not been re-measured as medians yet
and should be assumed similarly optimistic.

Two external recipes measured on the same chip, for calibration:

| recipe | fresh gen 400 tok | notes |
|---|---:|---|
| ours: unsloth NVFP4 + MTP n=3 | **18.01** | this measurement |
| MiaAI-Lab SGLang, MTP | 16.9 / 21.0 | thinking / non-thinking, their bench |
| 0xBakeer vLLM, NVFP4 + DSpark k=7 | 29.23 | **same weights, same engine family** |
| 0xBakeer vLLM, NVFP4 + DSpark k=14 | 29.55 | edit-heavy 72.6–75.0 |

So SGLang is roughly a wash (we win on thinking, lose on non-thinking), while
DSpark on our own engine claims ~1.6× on fresh generation and far more on
edit-heavy work — the shape our ~100k:4k coding traffic actually has. Eval
launcher staged at `bin/eval-qwen38-dspark.sh`; runbook `~/sglang-eval/RUNBOOK.md`.

**Open, and worth fixing regardless of the benchmark:** that recipe calls
`VLLM_MARLIN_USE_ATOMIC_ADD=1` non-optional on SM121 — a Marlin race that
produces *incorrect output rather than an error*. Our 4-bit weights dequantize
through Marlin, and prod sets the flag nowhere. A race is intermittent, so the
launcher header's "output verified clean" does not clear it.

## §44 Speculative-decoding bake-off: DSpark k=4 is the best draft depth, SGLang's DGX Spark config will not run here (2026-08-17)

Two community recipes for this exact model+chip were evaluated against prod
across three eval windows. Net outcome: **one correctness fix adopted, no
performance change adopted, both external recipes rejected.**

### The harness, and the confound that nearly invalidated everything

`bin/bench-fresh-gen.py` (new): single stream, 400 output tokens, 3 runs,
median, 150 s idle, unique prefix per run. `bin/bench-concurrent-fresh.py` (new)
reports aggregate AND per-request at c=N, because a draft-depth knob trades one
for the other.

**Prompt content is part of the measurement, not decoration.** The same engine
and config measured 14.05 tok/s on a prose prompt and 28.23 on a code prompt —
a 2x swing — because speculative acceptance tracks output predictability. The
first half of this investigation used prose and concluded DSpark was a large
loss; on code it is a small win. Both external repos benchmark *code*
generation. Always state the prompt class next to a spec-decode number.

### Draft depth: shallow wins, and the acceptance *rate* is a trap

Code prompt, c=1, median, all with the two env vars set:

| config | thinking | non-thinking | accept rate | accepted/draft |
|---|---:|---:|---:|---:|
| prod: MTP n=3 | 21.58 | 26.69 | — | — |
| MTP n=3 + env vars | 20.23 | 26.73 | 62.8 % | 1.89 |
| DSpark k=2 | 19.85 | 22.20 | 68.0 % | 1.36 |
| **DSpark k=4** | 25.13 | **28.72** | 49.9 % | **2.00** |
| DSpark k=7 | — | — | 13.2 %(prose) | 0.92 (prose) |
| DSpark k=14 | 20.79 | 28.23 | 15.3 % | 2.14 |

c=4, code, non-thinking: k=4 **97.92** agg / 25.52 per-req; prod 93.67 / 25.13;
MTP+env 91.50 / 24.71; k=2 78.60 / 20.19.

**Read accepted-per-draft, not accept rate.** On prose, k=7 and k=14 both
yielded ~0.92 tokens per draft — doubling depth bought nothing and doubled draft
compute, which is why k=14 was the slowest config tested. k=2 is too shallow
(1.36). The optimum is k=4, consistent with MTP n=3 working well. Upstream's
default block size of 7 is NOT optimal here.

**Verdict: DSpark k=4 is +7.5 % at c=1 and +4.5 % agg at c=4 over prod — NOT
adopted.** That margin is close to the run-to-run spread this box shows, it adds
a 2.6 GB drafter to keep revision-pinned, and the drafter logs
`does not support external multimodal embeddings`, so image requests would draft
text-only — a real cost now that vision is on. Revisit only with a confirmation
run. Drafter kept cached at `Doopeworld/Qwen3.8-27B-DSpark-vLLM`.

### RETRACTED: the "+16 % from env vars" claim

An earlier prose comparison showed prod 18.01 vs MTP+env-vars 21.06 and was
reported as a 16 % win. It is not real. On the code prompt the same pair
measures 26.69 vs 26.73, and at c=4 the env-var build is *slower* (91.50 vs
93.67). The 21.06 came from a freshly started engine whose three runs trended
upward (17.75, 21.06, 23.78) — warmup, not the flag. Lesson repeated from §42:
never compare across engine instances of different age on this box.

### VLLM_MARLIN_USE_ATOMIC_ADD=1 — ADOPTED, as correctness only

Added to `bin/launch-vllm-qwen38-prod.sh`, live 2026-08-17. There is a race in
the Marlin kernel on SM121 that yields **incorrect output rather than an error**,
and our 4-bit weights dequantize through Marlin, so it sat in prod's decode path
unset. Measured performance impact: none (see retraction above). Adopted purely
because a race is intermittent — the launcher's prior "output verified clean"
note was never evidence of absence. `VLLM_USE_FLASHINFER_MOE_FP4=0` was NOT
adopted: vLLM logs it as an unknown env var on this build, and the model is dense.

### SGLang's official cookbook config does not run on this box

`docs.sglang.io` cookbook, hw=dgx-spark quant=nvfp4 tier=low-latency
ssmDtype=float32, both spec variants. It hardcodes `--mem-fraction-static 0.95`.
Both loads died ~5 min in, each preceded by NVRM `NV_ERR_NO_MEMORY` bursts; a
watchdog in `~/sglang-eval/launch-cookbook.sh` killed the container on the first
warning, so the box did not hang. Consistent with the fact that **no `dgx-spark`
cell in that cookbook is marked `verified:true`** while h200/rtx6000/rtx5090/
gb300 all are.

Retesting at a lower mem-fraction was declined: it would no longer be their
config, and SGLang's best published figure (21.0 tok/s) is well under our
measured 28.72, so shrinking its KV pool cannot close the gap.

One SGLang flag has no vLLM equivalent and is the only mechanism by which it
could win on this hybrid-GDN model: `--enable-linear-replayssm-spec` (replays
linear-attention state during speculation instead of allocating per-draft
slots). Confirmed absent from vLLM: `SpeculativeConfig` mentions no
replay/linear/ssm/mamba, and `MambaConfig` exposes only backend,
enable_stochastic_rounding, stochastic_rounding_philox_rounds, ssu_algorithm.
Also note `MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark` deviates from the cookbook on
three axes (extra_buffer_lazy instead of extra_buffer, bf16 instead of float32
SSM, and no replayssm flag), so its 16.9/21.0 figures likely understate SGLang.

### OPEN: NVRM warnings at UTIL 0.70, which §42 says should be clean

§42 states 0.70 gives "0 hits" and only 0.80+ logs NVRM. Not true today. Prod
warmup at 0.70 logged **108+21 events at 15:24 and 66 at 15:44**, while eval
engines at the same 0.70 earlier logged only 8 and 2. The bursts appear only
*after* ~62 GB of artifacts (a 38.6 GB image + 24 GB of weights) had been pulled
into page cache — the hang-#3 shape, but from the download's residue rather than
an active download. The artifacts were deleted (109 -> 169 GB free). **Unverified
hypothesis; confirm on the next natural prod restart before trusting 0.70 as a
clean baseline again.** If bursts persist with a cold page cache, the safe-util
figure in §42 is wrong and needs re-deriving.

### Fixed in passing: park-prod-ds4.sh could not park the current resident

It matched only `launch-ds4-*.sh`, so after the 2026-08-16 cutover it silently
matched nothing — and its verify grep still PASSED, because the dormant ds4
entry already read `eval-window-blocked.sh`. It also cleared a preload hardcoded
to `deepseek-v4-flash-0731` (live: `qwen3.8-27b`) and killed only `ds4-server`
processes, never the vLLM container. Now: blocks every `launch-*` cmd, verifies
no launcher line survives, clears whatever preload names, and removes `vllm-*`
containers. Dry-tested against a config copy before use. Three windows opened
and closed on it since, each restoring config+crontab byte-identical.

### §44 addendum — max-num-seqs 4 -> 8 (2026-08-17, KEPT)

Raised in `bin/launch-vllm-qwen38-prod.sh` and kept after a live coding-agent
test. Code prompt, non-thinking, `bin/bench-concurrent-fresh.py`:

| c | aggregate tok/s | per-request tok/s |
|---|---:|---:|
| 1 | 26.69 | 26.69 |
| 4 | 93.67 | 25.13 |
| 8 | **167.25** | 22.09 |

**6.3x aggregate for a 17 % per-request cost, and still climbing at c=8** — so 8
is not demonstrably the ceiling either. `request_success_total` advanced and
`num_requests_waiting` stayed 0, i.e. all eight streams genuinely completed.

**Raising seqs is nearly free on this model**, which is why the memory risk was
low: the KV pool is allocated ONCE at startup and, on this hybrid-GDN model, the
SSM state is paged *inside* it (vLLM forces attention block size to 1664 tokens
so the attention page >= the mamba page). Measured cost of 4 -> 8: pool
1,528,920 -> 1,527,405 tokens (-1,515) and peak activation 4.53 -> 4.88 GiB.
vLLM also re-profiles at startup and shrinks the pool to fit, so it self-limits
rather than growing into the host.

**The laguna SEQS=8 deadlock did NOT reproduce.** That failure (token counter
frozen while `/health` returned 200, twice, on laguna+DFlash) was the main reason
to fear this change. Different model and drafter; c=8 completed cleanly here. The
precedent is still worth knowing because it is invisible to health checks —
if completions stall while the process looks healthy, roll back first
(`~/rollback-seqs4.sh`, one line + engine recycle) and diagnose after.

**Bounds on the result:** measured at short/moderate context. The pool fits 5.83
requests at the FULL 262144, so c=8 crosses that and eight near-max prompts will
preempt/recompute; at ~100 k prompts it fits ~15, and real traffic is ~100 k.
`num_preemptions_total` was 0 throughout — that is the metric to watch.

Corrected in the client contract as a result: `deployed.yaml`
`max_concurrent_requests` 4 -> 8, and `docs/gateway-setup.md` no longer tells
clients to cap at 1-2. That guidance came from the "flat past c=2" figure, which
was measured at 120 k and was never a general law.

### §44 addendum 2 — RETRACTED: the page-cache explanation for NVRM at UTIL 0.70

§44 hypothesised that the NVRM `NV_ERR_NO_MEMORY` bursts during prod warmup at
UTIL 0.70 came from ~62 GB of eval artifacts sitting in page cache. **That is
wrong.** The artifacts were deleted (109 -> 169 GB free) and the very next prod
warmup still logged **43 events**. Tally for the day: 6 / 8 / 2 on eval engines,
then 108+21, 66, and 43 on prod warmups.

So prod warmup at 0.70 does produce NVRM bursts on this box, which contradicts
§42's claim that 0.70 yields "0 hits" and only 0.80+ is dangerous. The box has
not hung and steady state is clean, but **the safe-util figure the whole stack is
pinned to rests on a claim that is not holding.** Still open. Worth deriving
properly: what distinguishes the eval-launcher warmups (2-8 events) from the prod
warmups (43-108) when both run UTIL 0.70 on the same image and weights? The
launchers differ only in port, container name, and served-model-name.

## §45 DFlash2 is LIVE-STAGED on the qwen3.8 lane: +64% c=1 / +54% c=4 on code, unmerged PR (2026-08-19)

z-lab shipped a DFlash2 drafter for exactly our prod target
(`z-lab/Qwen3.8-27B-DFlash2`), which retires the prod launcher's standing note
that "no DFlash/Eagle drafter exists for 3.8". Measured here, adopted as a
STAGED live lane -- not prod-blessed.

### The A/B, and why it is trustworthy this time

Same image, same flags, `SEQS=4` both arms, identical smoke warm-up before
either bench, `bin/bench-fresh-gen.py` code prompt, 3 runs median, 150 s idle,
unique prefix per run. §44's retraction (a "+16%" that was engine warmup) is the
reason both arms were warmed identically and neither number is cross-image.

| code prompt | MTP n=3 | DFlash2 n=7 | delta |
|---|---:|---:|---:|
| c=1 thinking | 21.58 | **36.71** | +70.1 % |
| c=1 non-thinking | 26.62 | **43.80** | +64.5 % |
| c=4 aggregate | 92.31 | **141.69** | +53.5 % |
| c=4 per-request | 25.22 | **38.02** | +50.8 % |
| accepted / draft | 1.89 | **3.87** | acceptance length 2.89 -> 4.87 |

**The MTP arm reproduced §44's prod figures to the decimal** (21.58 thinking;
26.62 vs 26.69 non-thinking). That is the control that makes the delta real, and
it incidentally proves `SEQS` 8 -> 4 costs nothing at these shapes. Both arms:
smoke 14/14, 0 hard failures. 0 preemptions at c=4.

For scale: DSpark k=4, which §44 rejected as "not enough to cut over", was
+7.5 %. This is a different order of magnitude, and it is the first change to
this lane that beats the run-to-run spread by a wide margin.

Per-position acceptance decayed 908 / 787 / 689 / 600 / 515 / 430 / 383 -- position
6 still lands 42 % of position 0, so depth 7 is earning its keep and the §44
"shallow wins" result does NOT carry over. That result was about a SEQUENTIAL
drafter where each extra token costs a forward pass; DFlash2 drafts the whole
block in one pass, so depth is nearly free. Sweeping N down would be the wrong
instinct here.

### The engine: a patched image, not a rebuild

PR #52816 is OPEN and touches ONLY .py files, so `vllm-qwen38:dflash2-pr52816`
is our pinned prod digest with the PR's Python applied on top -- no aarch64
source rebuild, and prod's build stays byte-identical apart from the delta.
Rebuild with `patches/dflash2/build.sh`. Three stacked deltas:

1. **PR #52816 @ 19c93519**, applied as a DIFF against the image's own files
   rather than copying PR-head files wholesale -- the PR head carried 2 days of
   unrelated upstream drift, ~64 lines of it in `vllm/config/vllm.py`.
2. **benchislett 31840cf3**, probabilistic-drafting safety. WITHOUT IT THE PR
   EMITS `!!!!!!` / NaN GARBAGE (reported upstream the same day).
3. **Our local delta** (`patches/dflash2/local-quantized-lm-head.patch`). The
   drafter ships NO `lm_head` and NO `embed_tokens`, so `load_dflash_model`
   binds the TARGET's head into it -- and our NVFP4 target quantises `lm_head`
   to FP8, which upstream's `compute_candidates` guard rejects outright. The
   guard is over-strict, not protective: two lines below it, it calls
   `quant_method.apply(lm_head, hidden, bias)`, byte-for-byte the call the
   target's own `LogitsProcessor._apply_head` makes on every decode step. An
   FP8 head is already proven on that exact path. Verification still runs
   against the unmodified target, so a quantised candidate score can shift
   ACCEPTANCE, never correctness. Upstream corroboration: the same guard was
   reported rejecting an INC target whose head was not even quantised.

### Costs and what is still unproven

- **Long context is UNMEASURED.** Every number is a 400-token generation at
  short context; our traffic is ~100k:4k. §40 is the precedent that matters:
  ds4's DSpark won +9.9 % short and LOST 8.4 % long, and long decided it. This
  is the gap that stands between staged and prod.
- **Sampling-path correctness is an open upstream question.** Greedy is lossless
  by construction. The reviewer's doubt is about the probabilistic selector plus
  rejection sampling, and our `generation_config` defaults to temp 1.0 / top_p
  0.95 -- our traffic is on that path. smoke 14/14 excludes gross corruption only.
- **Vision drafts text-only** ("does not support external multimodal
  embeddings", logged at load) on the stack's only vision lane. Same cost §44
  cited against DSpark, but vision is live now.
- **KV pool -332k tokens** (1,522,859 -> 1,190,463 at util 0.70) for the
  drafter's 3.58 GiB. Still 4.54x full-256k requests.
- **`SEQS=4` is a hard ceiling while the drafter is on** -- DFlash n=15 + seqs=8
  deadlocked laguna twice with the token counter frozen behind a 200 /health.
  Costs nothing measured (c=4 DFlash2 aggregate 141.69 already beats
  prod-at-seqs-8's 93.67), but seqs=8 + DFlash2 is untested and there is still
  no stall watchdog on `generation_tokens_total`.

### Operational state

`config/llama-swap.yaml` points `qwen3.8-27b` at
`bin/launch-vllm-qwen38-dflash2-live.sh` (port 9030, served-model-name
unchanged, so all seven gateway routes and `qwen38-keepalive.sh` work
untouched). **`bin/launch-vllm-qwen38-prod.sh` is functionally UNMODIFIED** (one
comment-only correction: its "no DFlash/Eagle drafter exists for 3.8" note is
now false):
rollback is one line in the yaml back to it, live via `-watch-config`, ~10 min
bounce. Drafter weights are a LOCAL DIRECTORY, so no upstream re-push can
silently change this lane (the 2026-07-28 laguna lesson).

Two stale scripts were fixed in passing, both silent-failure bugs from the
qwen3.8 cutover: `park-prod-ds4.sh` stripped only `ds4-keepalive` from cron and
so would have let `qwen38-keepalive.sh` resurrect prod mid-eval next to the eval
engine, and `restore-prod-ds4.sh` woke `deepseek-v4-flash-0731` on port 9010 and
therefore always reported STILL-DOWN, making a failed restore look identical to
a healthy one.


## §46 Eval window: ds4-one-spark EXL3 lane on the qwen3.8 route (2026-08-21)

Opened a park-prod window (`bin/park-prod-ds4.sh`, pointer in
`etc/eval-window.current`) and put the DeepSeek-v4-Flash-One-DGX-Spark lane
(SparkInfer/EXL3, docker compose in `~/ds4-one-spark`, port 8888, 384k ctx,
DSpark on, ~44 tok/s c=1) on the `qwen3.8-27b` route via
`bin/hold-ds4-one-spark.sh` — the hold-script pattern: llama-swap owns a
`sleep infinity` and proxies to a docker-managed engine it does not launch or
kill. Exclusive occupancy; restoring prod requires stopping the container
FIRST (`cd ~/ds4-one-spark && ./start.sh down`, then
`bin/restore-prod-ds4.sh`). Benchmarking was left to the operator; this entry
records the wiring, not a verdict.

## §47 Qwen3.8-Flash-Next trial is on the qwen3.8 route — KEPT for now (2026-08-27)

Deployed the styles01/sparkrun-recipes runbook `qwen38-flash-next-image.md`
(commit 035e227): unsloth Qwen3.8-Flash-Next UD-Q4_K_XL (~104 GiB, ~180B =
125B MoE 6B-active + 51B n-gram PLE + 4B MTP) in the
`ghcr.io/styles01/qwen38-flash-next:q4` container (llama.cpp qwen4exp fork,
PR #27742), port :8000, 262k ctx. The 51B PLE table is CPU-pinned + mmap'd
from NVMe, steady state ~95 GiB — EXCLUSIVE occupancy;
`bin/trial-qwen38-flash-next.sh` stops the ds4-one-spark container first and
`bin/hold-qwen38-flash-next-trial.sh` refuses to start the trial while it
runs (GB10 hard-hangs on host OOM). Undo:
`docker stop qwen38-flash-next-trial`, revert the yaml block, then
`bin/restore-flash-after-trial.sh`.

Measured 21.3 tok/s decode @700-tok coding gen (runbook claims 19-22 ✓);
prefill at depth untested. **Operator decision 2026-08-27: keep it as the
`qwen3.8-27b` route for now** — clients hit it transparently, same
hold-script pattern as §46.

Hard limits (runbook-verified): `--parallel 1` ONLY — a second in-flight
request ABORTS the engine (`--restart on-failure:5` brings it back in ~2 min;
set client concurrency to 1); KV stays f16; no MTP on this GGUF. Image bug:
`/opt/qwen4exp/bin` is missing from LD_LIBRARY_PATH — the trial script wraps
the entrypoint to prepend it. Thinking model: small max_tokens disappears
into `reasoning_content` (same as Qwen3.6, §-see qwen36 notes).

Same-day disk cleanup, 78→409 GB free: deleted 11 retired containers,
~150 GB dead images (re-pullable), and ALL dormant ds4 rollback GGUFs
(`~/ds4/gguf`, `~/entrpi-gguf` incl. the DSpark drafter). **rollback-to-ds4.sh
and launch-ds4-entrpi.sh are dead until re-download** (`dl-*` scripts). Kept:
ds4-one-spark (116G), all qwen3.8-27b quants, prod + dflash2 vLLM images.

## §48 Flash-Next moves to patched vLLM — `madvise(MADV_RANDOM)` on the PLE mmap is the whole speedup (2026-09-02)

The §47 lane had three pain points that no runbook fix addressed: `--parallel 1`
(a second request *aborted* the engine), no working prefix cache, and no MTP —
21 t/s solo on an engine whose paying traffic is ~100 k : 4 k with a
load-bearing prefix. A 2026-09-02 survey found three ways out, all single-GB10:
**(1)** the vLLM recipe `blazux/qwen3.8-Flash-DGX` — patched official Flash-Next
vLLM image, mmaps the 51B n-gram PLE table from NVMe, working prefix cache
(carries the Mamba-state prefix-cache fix), real concurrency, 262 k native;
**(2)** the SGLang recipe `azampatti/GB10-3.8-Flash-Next` — fastest solo decode
(35–44 t/s) but ctx capped at 200 k and single-concurrency; **(3)** stay on
llama.cpp and wait for the MTP draft-head PR #27836 (+35–41 %, unmerged).
Chose (1) for the traffic shape; (2) remains the answer if solo speed ever
matters more than concurrency + prefix hits.

**What runs.** `RadixArk/Qwen3.8-Flash-Next-NVFP4` (rev `7b71922`, 126 G in the
HF cache) on the image `qwen38-flash-dgx`, built from `~/qwen3.8-Flash-DGX`
@209646c (base `vllm/vllm-openai:qwen38-flash-next`, pinned by digest
`fc120ece…`) plus our one patch (below). Container `qwen38-flash-dgx-trial`,
host **:8000** — same port the §47 lane used, so the llama-swap block only
changed its `cmd:` to `bin/hold-qwen38-flash-dgx.sh` and gained
**`useModelName: qwen3.8-flash-next`**: vLLM 404s on the route alias, where
llama.cpp ignored the `model` field entirely. Recipe knobs: `MODE=nvfp4`,
`GPU_MEM=0.80` (the recipe's own long-running-service guidance — 0.875 OOM-killed
a 300 k prefill with MTP on), `SEQS=8`, `MTP=2`, `PREFIX_CACHE=1`, `CTX=262144`;
that expands to `--max-num-seqs 8 --enable-prefix-caching --enable-chunked-prefill
--max-num-batched-tokens 8192 --speculative-config '{"method":"mtp",
"num_speculative_tokens":2}' --reasoning-parser qwen3 --tool-call-parser
qwen3_coder`, PIECEWISE cudagraphs (sizes 1…48), `kv auto`. Launcher:
`bin/trial-qwen38-flash-dgx.sh` (stops the llama.cpp trial container, refuses to
start beside the ds4-one-spark container). Boot: 79.4 GiB of weights in 621 s,
KV pool 15.2 GiB = **535 874 tokens** (2.04× a full 262 k request), ~12 min to
"Application startup complete". Three one-off NVRM `NV_ERR_NO_MEMORY` lines
during weight load / graph capture, then silence — the same benign pattern as
the EXL3 lane (§46), and none during the concurrency sweep. Host: 107 GB used of
121, ~13 GB "available". The AGENTS rule "never above 0.70" was written for the
27B vLLM prod launcher; this lane runs the recipe's 0.80 by design and is
watched for the NVRM signature instead.

**It was slow, and the hardware was not the reason.** First numbers (c=1,
unique prompts): decode **15.6–17 t/s** — *below* the llama.cpp lane's 21.3 —
and prefill **~420 t/s** on unique 10 k prompts against the recipe's claimed
1500–2000. The engine's own stats line pinned it: ~65 ms per PLE gather op
(~70 rows → ~1 ms/row = serialised NVMe page faults), ~99 major faults per
step, ~20 MB of the 48 GiB table resident per shard, PSI full-stall 19 % of
wall, and **12.3 GiB of NVMe reads per 300-token answer**. In isolation each
160 B row read cost **82 KiB** of I/O. The recipe's `np.memmap` of the table
never calls `madvise(MADV_RANDOM)`, so every row fault dragged in the device
readahead window and evicted the hot rows from the ~18 GiB of page cache that
fits next to a ~100 GiB resident engine. Red herring on the way: our own
`nvme-readahead.service` (2026-04-14, `read_ahead_kb=8192`) — resetting it to
128 live changed **nothing** by itself. Fix in the code, not in sysfs.

**The patch** (`patches/qwen38-flash-dgx/ple-mmap-madv-random.patch`, one hunk in
`src/vllm_ple_mmap.py`): after each shard's memmap is created,
`self.mm[idx]._mmap.madvise(mmap.MADV_RANDOM)`; `VLLM_PLE_MMAP_RANDOM=0` restores
stock behaviour. Image rebuilt `d5d3528f10db` (2026-09-02 13:52), container
relaunched. Same prompts, same c=1: decode **24.6 / 27.4 / 29.6 / 24.4 t/s**
(was 15–17; llama.cpp lane 21.3), prefill on unique 10.6 k prompts
**1312 / 1808 / 1841 t/s** (was ~420), disk reads **785 MiB for 7 runs** (was
330 GiB for 5), PLE gather 3–4 ms/op (was 65), TTFT 0.3 s on short prompts. The
lane now meets or beats the recipe's claims. Worth an upstream PR to blazux;
generalised in the operating rule *any mmap'd lookup table on this box needs
MADV_RANDOM — measure the engine's `read_bytes` per request before blaming NVMe*.

**Concurrency sweep** (patched image, SEQS 8, MTP 2, `/no_think`, 400-tok
answers, unique prompts, 0 NVRM warnings):

| prompt | c=1 | c=2 | c=4 | c=8 |
|---|---:|---:|---:|---:|
| ~40 tok, per stream | 27.9 | 21–23 | 17–19 | 14–15 |
| ~40 tok, aggregate | 27.9 | 41.6 | 66 | 105 |
| ~40 tok, TTFT | 0.3 s | | | 1.4 s |
| ~30 k tok cold, per stream | 27 (TTFT 16.6 s ≈ 1800 t/s prefill) | | 6.5–17.6 (TTFT **59–67 s**) | |

Reading: aggregate scales ~3.8× at c=8 on short prompts, but **four cold 30 k
prompts serialise behind each other's prefill** (~1800 t/s shared) and chunked
prefill starves the stream already decoding (aggregate incl. wait: 17.9 t/s).
For our 100 k-prefix traffic, concurrency pays only when the prefix cache hits
— which it now does (pre-patch: 10.6 k prompt 34 s → 11.8 s → 9.5 s on repeat).

**Client contract, verified against the gateway 2026-09-03** (the §47 banner is
wrong on every line): thinking is back in **`reasoning`** (the `qwen3` parser's
field — the llama.cpp lane used `reasoning_content`; the flip count this month
is three, clients must read both); **tool calling works** (auto tool choice +
`qwen3_coder` parser, `finish_reason: tool_calls`, arguments parsed); **images
work** (`Qwen4ExpForConditionalGeneration` loads its vision encoder; a 1×1 red
PNG answered "Red") — vision is back on the stack after being dark since 08-27;
**concurrency is a queue again**, up to 8 in flight; sampling defaults come from
the model's `generation_config.json` (temp 1.0 / top_p 0.95 / top_k 20), which
vLLM applies by default.

**Host side, still open.** `/swap.img` (16 G, Ubuntu default) holds 5–7.5 G incl.
~5 G of the vLLM processes on the *same NVMe as the table*; `vm.swappiness` is
60. Suggested: swappiness 10 now, `swapoff` only at the next engine restart with
headroom. `nvme-readahead.service` is still **enabled**, so `read_ahead_kb`
returns to 8192 on reboot — harmless to this lane now that the mapping is
MADV_RANDOM, and still useful for GGUF loads, so left alone. Disk 129 G free.

**Rollback, four layers, in order** (each assumes the previous engine is stopped
— one big engine at a time): (1) the llama.cpp lane is kept as a stopped
container — `docker stop qwen38-flash-dgx-trial && docker start
qwen38-flash-next-trial`, yaml `cmd:` → `hold-qwen38-flash-next-trial.sh`, drop
`useModelName`; (2) `bin/restore-flash-after-trial.sh` → ds4-one-spark EXL3
lane :8888 (§46) — now removes *both* trial containers; (3)
`bin/restore-prod-ds4.sh` → the parked vLLM qwen3.8 prod :9030 (§42) — now stops
the trial + EXL3 containers itself before waking prod; (4) `rollback-to-ds4.sh`
is dead until the GGUFs are re-downloaded (§47).

**Not yet tried:** `MODE=hybrid` (recipe: +~20 % decode via fp8 side layers;
one-time `prepare-hybrid.sh`, +13 G disk), `VLLM_PLE_MMAP_PREWARM=1` (streams
the table once at boot), `GPU_MEM=0.75` to leave more page cache (shrinks KV),
`VLLM_PLE_MMAP_FAST_ROWS=0`. **Status: trial, kept on the route by operator
decision like §47.** Not prod-blessed: nothing past 30 k has been measured on
this engine, and quality against the parked 27B prod has not been evaluated on
real traffic.

## §49 Flash-Next trial v3: the MiaAI-Lab single-Spark recipe — faster, then quietly worse (2026-09-05 → 09-07)

On 2026-09-05 the §48 lane (blazux recipe, RadixArk NVFP4, 24–30 t/s) was
swapped for `MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark` @203834c (AGPL,
created 09-04), serving `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` = a mirror of
`local-inference-lab`'s "work in progress" export: routed experts NVFP4, **every**
dense side layer / shared expert / vision MXFP8, the 51B n-gram PLE table
re-quantised to **NVFP4** (26.8 GiB vs 51 GB FP8), MTP experts W4A16. Same base
image as blazux (`vllm/vllm-openai:qwen38-flash-next`), but the table went
through vLLM's native PLE CPU-offload worker as a pre-packed 27 GB mmap
(`~/.cache/vllm/ple_cache`, MADV_RANDOM), FULL decode CUDA graphs, MTP 3, FP8 KV.
Container `vllm-fn-tp1` :8000, `GMU 0.780`, host reserve 26 GiB, memwatch
watchdog. Gotcha on the way in: vLLM offline mode resolves the repo through the
hub cache and needs `refs/main`; our flat curl download lacked it (first launch
died with `LocalEntryNotFoundError`).

**Measured 09-05 (c=1, temp 0, `/no_think`, unique prompts):** code 400 tok
**41.8 / 40.3 t/s** (blazux 24–30), prose 30.9, cold 67 k prefill **1917 t/s**
(TTFT 35 s), c=4 short **96 agg** (blazux 66), KV **16.6 GiB FP8 = 1 002 764
tokens** (3.8× a full request), MTP-3 acceptance 60 % → ~2.8 tok/step. Prefix
caching **worked** despite the recipe's own issue #6 (67 k repeat TTFT 35 → 4.5 s,
cache-hit answers exact). Vision, tools, gateway all verified. It was the fastest
single-Spark Flash-Next we had run.

**Why it lasted two days.** A 09-07 sweep of everything published since 09-05
(Radar105, tonyd2wild TP1, gitcommit90, bilikaz/myllmbox, the NVIDIA forum) turned
up the quality signal we had flagged as "unvetted" on day one: in the recipe's
own forum thread the blazux tool-eval author ranked it *blazux NVFP4 > blazux
hybrid > MiaAI (best throughput, compromised quality)* — "responses less
reliable, reasoning less consistent, noticeably worse" — a second user reverted
for the same reason, and an independent verification repo reproduced its c=1
claim at only 70–76 %. Our own same-harness A/B (below, §50) then caught it in
the act: on a trivial `parse_duration` task the model dithered on one example
string for 18 k characters of reasoning until it hit the 6000-token cap and
emitted no code. A 4-bit n-gram table is where that money was saved. **Deleted
09-07** (container, 99 GB checkpoint, packed table, hold script) after §50 went
live; the recipe clone stays only because its `files/memwatch.sh` is the
host-memory watchdog every lane on this box now uses.

## §50 Qwen3.8-Flash-Next on NVIDIA's official NVFP4 + dense FP8 is PRODUCTION — quality over speed, and it turned out faster anyway (2026-09-07)

**Decision.** Run the checkpoint with documented quality:
`nvidia/Qwen3.8-Flash-Next-NVFP4` @`fab0aecb` (ModelOpt MSE-calibrated experts,
NVIDIA's own 9-benchmark table within 0.7 pt of FP8, PLE table kept FP8) via
`gitcommit90/qwen38-flash-next-nvfp4-one-spark` — the only single-Spark recipe
that published a fidelity check (KL 0.040 / top-1 agreement 0.886 vs BF16 over
2 019 positions) and the one whose speed lever is the same as blazux hybrid:
dense GDN/attention/lm_head projections cast to FP8 (Marlin W8A16) **at load**,
which is where 67 % of the decode step went on this checkpoint (9.5 GB of BF16
dense weights per token). Native MTP K=3, prefix caching, C6, BF16 KV, disk-
streamed PLE via a `preadv` thread pool, piecewise CUDA graphs, async scheduling
**off** (the recipe reproduced a spec-decode race under C2+ with penalties /
`min_tokens`). The alternative with equal quality and zero download — blazux
hybrid on the RadixArk weights still on disk — stays as the rollback.

**Disk.** 55 GB free before; the box was 815 GB used of which the live model was
147 GB. Deleted with operator sign-off: the 27B rollbacks (nvfp4/bf16/fp8/
autoround/dflash2 + two pinned images), every ds4 lane (`~/ds4-one-spark` 116 G,
build trees, entrpi), the llama.cpp Flash-Next GGUF (104 G) + styles01 image, the
rejected Qwen3.6-35B, retired drafters — **493 GB free**; then the Mia lane (§49)
→ 473 GB free with the new checkpoint (124 GB) in place. Kept: RadixArk 126 G +
`qwen38-flash-dgx` image (rollback), dormant copy-back lanes on codeserver. The
launchers for deleted lanes were removed from `bin/` in the same commit;
`rollback-to-ds4.sh`, `restore-prod-ds4.sh`, `cutover-qwen38.sh` and friends are
history now, not tools.

**The recipe did not build or boot on a GB10 as published — five fixes, in
`patches/qwen38-flash-next-one-spark/`:** (1) the pinned vLLM nightly ships CUDA
13 as pip wheels, so `cusparse.h` lives under `dist-packages/nvidia/cu13/include`
and the extension build died — `CPATH`/`LIBRARY_PATH`; (2) the Dockerfile's
trailing `|| true` had turned that failure into a "successful" image without the
extension — made loud; (3) full ExLlamaV3 @e648f1a does not compile on aarch64
(`__builtin_cpu_supports` in the AVX probes) and the overlay imports exactly one
function from it, so a CPU-only `exllamav3_ext` shim ships `ngram_gather_cpu`
verbatim (MIT) — verified bit-exact against a synthetic table, 0.07 ms/call
warm; (4) the drafter still crashed at load with the exact error the recipe's
overlay claims to fix (`mtp.layers.48.mlp.experts has no parameter
w2_weight_scale_inv`): instrumenting the overlay showed the nightly resolves the
drafter experts' algo as **`FP8_PB_WO`**, its name for `FP8_BLOCK_SCALES`, so
the overlay's string match never fired and the drafter fell back to BF16 —
match both (same root cause as the forum's "modelopt.py line 1780 FP8_PB_WO"
fix); (5) `KV_GIB` 28 → **16**: boots at 24 and 20 GiB were killed by the
watchdog during FlashInfer autotune / graph capture (MemFree 1.2–1.5 GiB,
MemAvailable 5.9–6.3 GiB). The ledger from the watchdog samples: driver 108 GiB
(75 GiB weights + 20 KV + ~13 drafter/graphs/workspaces) + 7 GiB container anon
on a 121.6 GiB box. At 16 GiB: boot minimum 7 GiB available, steady **12.7 GiB**
(Mia idled at 16.5), KV **554 044 BF16 tokens = 2.11×** a full 262 k request.
Warm boot to `/health` **85 s** (compile cache), cold ~4 min. Benign: vLLM warns
"no KV cache group could be identified as the draft model's" (overlay fix 4a
does not take here) but prefix caching works through `disable_eagle_block_drop`
— 64 000 hits / 130 125 queries after the harness.

**A/B, same harness, same box, thinking ON, temp 0** (`bin/ab-flash-quality.py`:
six coding tasks graded by *executing* the returned code against fixed asserts,
a tool call, a 64 k three-needle retrieval cold + warm, c=1/c=4 decode; JSON in
`logs/ab-flash-{mia,nvidia}-*.json`):

| | Mia (§49) | NVIDIA + dense FP8 |
|---|---:|---:|
| graded tasks passed | 7 / 8 | **8 / 8** |
| median code decode, thinking on | 37.5 t/s | **45.4 t/s** (40–54) |
| reasoning tokens, refactor task (same answer) | 1 895 | **917** |
| tool call (name + args) | pass | pass |
| 64 k needles, cold / warm | 3/3 · 3/3 | 3/3 · 3/3 |
| cold prefill @64 k | 1 807 t/s | 1 782 t/s |
| **warm TTFT, 64 k repeat** | 2.25 s | **0.41 s** |
| decode at 64 k depth | 55.3 | **60.5** |
| c=1 / c=4 aggregate, `/no_think` | 41.7 / 114.5 | **46.2 / 120.5** |

Every task used fewer reasoning tokens for a correct answer. The failed Mia task
is the forum's "reasoning less consistent" made measurable. Vision verified
through the gateway (a 116 KB bar chart: title, both axes and all six bar values
read exactly; 3 191 prompt tokens, 10 s). Recipe smoke test PASS.

**Client contract** (`deployed.yaml` is authoritative): route id unchanged;
responses now report `"model": "Qwen3.8-Flash-Next-NVFP4"` (was
`qwen3.8-flash-next`); thinking in **`reasoning`** (unchanged since 09-02);
tools via the `qwen3_xml` parser (was `qwen3_coder`), `finish_reason: tool_calls`
verified; **max 6 in flight** (was 8), extra requests queue; KV 554 k tokens so
two full-context requests fit, not three; no `/no_think` needed for speed but
`reasoning_effort: low` is the recipe author's agent default.

**Made permanent.** Container `qwen38-flash-next-one-spark` runs `-d --restart
unless-stopped` with rotated json logs (recipe `start.sh` patch 5), so
docker.service brings it back after a reboot without user-systemd linger (which
this host does not have). `bin/launch-qwen38-flash-nvidia.sh` refuses beside
another engine or under 100 GiB free, launches, and arms the watchdog;
`bin/hold-qwen38-flash-nvidia.sh` is the llama-swap `cmd:` **and is preloaded**
at llama-swap start so the watchdog is re-armed after a reboot too. Rollback =
the §48 blazux lane: RadixArk weights + `qwen38-flash-dgx` image are on disk;
`docker update --restart unless-stopped qwen38-flash-dgx-trial && docker start
qwen38-flash-dgx-trial` after stopping this container, yaml `cmd:` →
`hold-qwen38-flash-dgx.sh`, `useModelName` → `qwen3.8-flash-next`.

**Open.** No multi-hour soak yet; nothing past 64 k measured on this engine;
FP8 KV untested (recipe ships BF16; the pool would roughly double); vision only
probed, not benchmarked; the four upstream prefix-cache PRs Radar105 backports
(#53798, #54076, #55390, #54713) are not in this build — the 250 k branch/
retrieval cache suite is unqualified here. Worth sending upstream: fixes 1–4 to
gitcommit90 (the recipe cannot have booted on a fresh GB10 as published), the
`FP8_PB_WO` MoE dispatch to vLLM.

## §51 The route is `spark-code-vision` — `qwen3.8-27b` was the name of a model we no longer serve (2026-09-07)

**Problem.** The only route the gateway serves was called `qwen3.8-27b`, after the
27B dense model it carried from the 08-16 cutover (§42). That model left the route
on 08-27 and its weights were deleted this morning (§50); the route has served
Qwen3.8-Flash-Next (180B MoE, 262 k context, vision) for eleven days under a name
that says "27B". Every config, log directory, spend report and doc line carried
the misdirection, and responses reporting `model: Qwen3.8-Flash-Next-NVFP4` made
the mismatch visible to every client. Operator's call: rename to a model-agnostic
id — the box's coding + vision route, whatever engine holds it.

**Done, in this order (each step verified before the next):**
1. `config/llama-swap.yaml`: model block renamed `spark-code-vision`; a second
   block `qwen3.8-27b` points at the same hold script / container as a
   deprecated alias for direct :8079/:8080 clients (llama-swap `aliases:` do
   not route — feedback_llama_swap_alias_reload); both in the `resident` group,
   preload `spark-code-vision`. Live-watched → applied on save; both ids
   answered through log-proxy within seconds (per-request logs now land under
   `logs/proxy/<date>/spark-code-vision/`).
2. `deployed.yaml`: `live.model_id: spark-code-vision`, `aliases:
   [qwen3.8-27b]` with a removal target of **2026-09-21**, `model_list` with
   both names on `openai/spark-code-vision` and the **same price on both**
   ($0.10 / $0.40 per 1M — a route without a price bills zero silently, §38).
3. `.7` (cockroach `infra/`): drift check first (re-merged the old manifest ==
   live `litellm-config.yaml`, no hand-edits to preserve), backups
   `*.bak-20260907-094900`, manifest + merged config copied, `docker compose up
   -d --force-recreate --no-deps litellm` (never `docker restart`), healthy in
   40 s, `/v1/models` → both ids.
4. **All 12 API keys** were scoped to `qwen3.8-27b` alone; `/key/update` added
   `spark-code-vision` to each (verified: 0 keys missing the new name). Spend
   history stays under the old name; new rows book under whichever id the
   client sends.
5. Completions through LiteLLM under both ids, billing rows non-zero for the
   new id, public edge `llm.poetzl.org` up.

**Client contract.** Send `"model": "spark-code-vision"`. `qwen3.8-27b` keeps
working until 2026-09-21, then returns an unknown-model error like the six
names retired 08-17. Responses still report the engine's own name,
`Qwen3.8-Flash-Next-NVFP4`. Nothing else changed. Test-script defaults
(`smoke-qwen38.py`, `bench-fresh-gen.py`) follow the new id.

**Retire the alias (2026-09-21):** drop the `qwen3.8-27b` block from
llama-swap, the second `model_list` entry from `deployed.yaml`, re-merge and
recreate LiteLLM, `/key/update` each key to `["spark-code-vision"]`, and check
`logs/proxy/<date>/qwen3.8-27b/` is empty for a week first.

## §52 The route serves the abliterated hibrid48 checkpoint on the bilikaz/myllmbox v4 recipe — speed lane, refusals removed, NVIDIA lane parked as rollback (2026-09-26)

**Decision (operator's call).** `spark-code-vision` now serves
`myllmbox/Qwen3.8-Flash-Next-hibrid48-uncensored` — Qwen3.8-Flash-Next with
OrcaRouter's abliterated (refusal-removed) body, myllmbox's NVFP4 experts /
GDN / lm_head / PLE table — on `bilikaz/qwen38-flash-next-recipe` tag **v4**
(image `myllmbox/qwen38-flash-next-vllm:v4`, digest `51629f43…`, vLLM 0.30 +
patches + a closed-source PLE table library). The gated HF repo was accepted
by the operator; the recipe's README scopes the checkpoint to private use
behind the operator's own moderation. The §50 NVIDIA lane is the rollback.

**What runs.** Container `qwen38-flash-next` (:8000, `--restart
unless-stopped`), clone `~/qwen38-flash-next-recipe`, weights 102 G under its
`models/`, 31 G table map under its `cache/` (built once, 202 s). Recipe
config kept except: KV pool **20 G bf16 = 615 348 tokens** (recipe 27 G — we
keep ~18 GiB host margin for `memwatch.sh`, GB10 hard-hangs on host OOM),
**max-num-seqs 8** (recipe 16), CUDA-graph capture sizes to 48, served name
`Qwen3.8-Flash-Next-hibrid48-uncensored`. MTP **K=5** with probabilistic draft
sampling + block verification, block-size 1632, Marlin MoE, async scheduling
ON, cpuset on the X925 cores. Host: `vm.compaction_proactiveness=0`
(persisted in `/etc/sysctl.d/99-myllmbox-compaction.conf`; the recipe measured
~10 % from it). llama-swap: `bin/hold-qwen38-flash-hibrid48.sh` (idempotent,
refuses beside any other Flash-Next container, re-arms memwatch),
`useModelName` → the new served name; backup
`config/llama-swap.yaml.bak.20260926-pre-hibrid48`. The old launcher's
`OTHERS` list gained the new container name so the two lanes refuse each other.

**Measured at cutover (same box, temp 0 unless noted):**

| | hibrid48-uncensored v4 | NVIDIA §50 lane |
|---|---|---|
| c=1 code, thinking off | **72.6** tok/s | 46.2 |
| c=1 code, thinking on | 50–53 | 40–54 |
| c=4 aggregate, thinking off | **130.6** | 120.5 |
| KV pool | 615 k tokens (2.35×) | 554 k (2.11×) |
| boot | ~7.5 min first (map build) / ~4 min | 85 s warm / 4 min cold |
| steady MemAvailable | ~18 GiB | ~12.7 GiB |

Tools (`qwen3_xml`, `finish_reason: tool_calls`), vision (two-colour image
read correctly through llama-swap), thinking in **`reasoning`**, gateway
completion billed (spend > 0) — all verified 2026-09-26 21:1x. Thinking-on
answers ran 3.5 k–8.8 k reasoning tokens with **no loop** (12-gram repeat ≤3)
but a 4 k `max_tokens` request ended in `length` with empty content: clients
using thinking need ≥ 10 k `max_tokens`. Three `NV_ERR_NO_MEMORY` lines during
the weight load only (same boot pattern as §50), none since.

**Not done / caveats.** `bin/ab-flash-quality.py` graded suite not run against
this lane; no long-context (>64 k) or soak test; the image carries a binary we
cannot audit and needs `--security-opt seccomp=unconfined`; recipe `stop.sh`
**removes** the container (`docker rm -f`; weights + map stay, `run.sh`
rebuilds in ~4 min). `gateway-setup.md` / `deployed.yaml` comments still say
the engine answers as `Qwen3.8-Flash-Next-NVFP4` — it now answers as
`Qwen3.8-Flash-Next-hibrid48-uncensored`.

**Rollback to §50 (NVIDIA lane, container `qwen38-flash-next-one-spark`,
Exited, restart=no):** `docker stop qwen38-flash-next && pkill -f
"memwatch.sh qwen38-flash-next "`, then `docker update --restart
unless-stopped qwen38-flash-next-one-spark && bin/launch-qwen38-flash-nvidia.sh`,
then restore `config/llama-swap.yaml` from the `.bak.20260926-pre-hibrid48`
(live-watched = the route flip). ~2 min warm.

## §53 The route serves Mistral 5 Nano (NVFP4) on the sojufx recipe — operator's call, smoke-tested only (2026-12-19)

**Decision (operator's call).** `spark-code-vision` now serves **Mistral 5
Nano** — `NemoChonk-Nano-95B-A7B-Preview` (95B MoE, ~7B active, released
2026-12-16/17) from the community checkpoint
`sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` (routed experts in NVFP4), on
the recipe `sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark` @`e83e95a`:
Mistral's vLLM fork `mistral/Mistral5-NemoChonk-Preview` @`16916ca` plus the
recipe's two patch sets (SM121 support, "Florian ports"), built locally as
image `nemochonk-spark:nvfp4` (49 GB). NVFP4 was chosen because it is the
format GB10 accelerates natively and the recipe reported the best
single-Spark throughput of the day-three options. The Qwen hibrid48 lane
(§52) is the rollback.

**What runs.** Container `nemochonk` (`127.0.0.1:8000` — loopback only,
unlike the Qwen lanes' `0.0.0.0`; `--restart unless-stopped`), clone
`~/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark`, weights 62 G in
`~/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4` (fetched with
`bin/dl-hf-repo-parallel.sh`, sizes verified against the HF listing; **no
revision pin** — the recipe does not pin one). Recipe defaults kept — mixed
NVFP4/FP8 trunk, FP8 output head with 2-bit screen, b12x decode MoE, MTP
depth 1 with a 32K-vocab drafter head, adaptive top-k experts,
`max-num-seqs 4`, `max-model-len 1048576`, tool/reasoning parser `mistral` —
**except `--gpu-memory-utilization 0.70`** (recipe 0.80), per the house rule
that 0.80+ has preceded host-OOM hangs here. At 0.70 the KV pool is
**3,953,482 tokens** (3.77x a full 1M request). llama-swap:
`bin/hold-nemochonk-nano.sh` (same pattern as the hibrid48 hold script:
idempotent, refuses beside any Qwen container or under 100 GiB
MemAvailable, re-arms `memwatch.sh`), `useModelName` → `nemochonk`; backup
`config/llama-swap.yaml.bak.20261219-pre-nemochonk`. The hibrid48 hold
script's `OTHERS` list gained `nemochonk`, and `qwen38-flash-next` was set
to `--restart no`, so the two lanes cannot come up side by side.

**Vetting before the build.** `build.sh`, `start.sh`, the Dockerfile, both
FlashInfer patch scripts and the q2head sources were read in full; both
patch diffs were scanned for network, subprocess and file access (only
`os.environ` reads found). Not audited: the base image
(`lmsysorg/sglang@sha256:ee7b5f2e…`, pinned by digest), the vLLM wheel from
`wheels.vllm.ai`, Mistral's fork itself, and the numerical correctness of
the kernels.

**Measured at cutover (this box, one run each — not a benchmark):**

| | Mistral 5 Nano (this lane) |
|---|---|
| c=1 code decode, 700 tokens, temp 0, thinking on (default `high`) | 65.3 tok/s, TTFT 0.31 s |
| first boot (weights from page cache, FlashInfer JIT, graphs) | 510 s |
| weight load | 59.16 GiB in 46 s |
| steady host memory | driver ~86 GiB, MemAvailable ~30 GiB |
| `NV_ERR_NO_MEMORY` during load/warmup | 0 new |
| build | 77 min wall (50 min of it the base-image pull), FlashInfer MoE compile ~12 min |

Verified through llama-swap (:8080) and the log-proxy (:8079), and one chat
completion through the LiteLLM edge with a scoped key: chat, a tool call
(`finish_reason: tool_calls`, arguments parsed), a solid-colour PNG data URI
read correctly, streaming, thinking in **`reasoning`**.

**Client-visible changes (breaking for some clients).**
- max **4** in flight (was 8); the rest queue.
- Thinking **cannot be switched off**. `reasoning_effort` accepts only
  `low | high | max` (default `high`); any other value — including the
  Qwen-era `medium` / `xhigh` — returns **HTTP 400**.
- `chat_template_kwargs` returns **HTTP 400** ("chat_template is not
  supported for Mistral tokenizers"), so `enable_thinking: false` now fails
  instead of being honoured.
- Responses report `"model": "nemochonk"`.
- Engine context is 1,048,576; the published client setting stays 262,144
  until a long-context test has run here.

**Not done / caveats.**
- **Licence.** The weights ship under the *Mistral 5 Ecosystem Open-Weight
  License*. Its section 2 requires a separate commercial licence from
  Mistral before any use if the licensee "operates a Model as a Service
  business", defined as giving third parties inference access (e.g. via API)
  with meaningful control over the inputs; section 3 exempts only temporary
  internal evaluation that does not expose the model to third parties.
  Operator's statement (2026-12-19): the route is used by the operator alone
  and nothing is sold, so no third party gets access and the clause is not
  triggered. Re-read the licence before ever handing a key to anyone else.
- `bin/ab-flash-quality.py` graded suite not run; no long-context (the
  recipe author tested to 60k, nothing above ~1k here), no concurrency and no
  soak test. The recipe's own numbers (70.8 tok/s c=1, 164.7 at c=4,
  perplexity 4.30 vs 4.14 BF16) are the author's, on 0.80.
- The default mixed NVFP4/FP8 trunk trades a little quality for speed;
  `TRUNK=fp8` is the recipe's lower-drift setting (not tried).
- Preview model on a three-day-old single-author recipe (7 stars at cutover).
- The FlashInfer `fp4_gemm` JIT result lives in the container's writable
  layer: `docker restart`/reboot keep it, `docker rm` + re-create repeats
  the ~8.5 min first boot. Stop with `docker stop -t 60 nemochonk`, not `rm`.
- Gateway price was left at the Qwen rate ($0.10 / $0.40 per 1M) — re-check
  per §38.
- Route downtime for the cutover: 15:10 → 16:37 (weights download + build
  ran with the old engine stopped, per the one-big-consumer rule).

**Rollback to §52 (hibrid48, container `qwen38-flash-next`, Exited,
restart=no; weights + table map still on disk):** `docker stop -t 60
nemochonk`, wait for `memwatch.sh nemochonk` to exit, then restore
`config/llama-swap.yaml` from the `.bak.20261219-pre-nemochonk` (live-watched
= the route flip; the hibrid48 hold script re-creates the container via the
recipe's `run.sh`, ~4 min, and sets its restart policy back).

## §54 The route serves Mistral 5 Nano on spark.cu v6-lossless — faster single-stream, patched here for real traffic (2026-12-21)

**Decision (operator's call, after an A/B).** `spark-code-vision` moved from
the vLLM container of §53 to **spark.cu** — `andginja/spark.cu` v6 @`37a7432`,
a single C++/CUDA binary with no Python, on the **stock**
`mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint, profile `v6-lossless`.
The v4 build of the same engine had been tried the evening before and not
deployed (cold long-prompt prefill about three times slower than vLLM); v6
shipped overnight with a new prefill path. Operator: "if v6 is better bring
this one live", then, when replaying real traffic turned up bugs, "switch
it, we treat this as bugs we fix after deployment". The §53 container is
the rollback.

**A/B, same harness, one run each** (`bin/ab-flash-quality.py` with
`AB_EFFORT=high`, first 200 GSM8K test questions; raw output in
`logs/sparkcu-ab/` on the box, not in git):

| | vLLM lane §53 (12-20) | spark.cu v4 `lossless` (12-20) | spark.cu `v6-lossless` (12-21) |
|---|---|---|---|
| graded suite | 8/8 | 8/8 | 8/8 |
| GSM8K, first 200 | 193 | 193 | 196 |
| code decode c=1, median | 73 tok/s | 83 | 90 |
| c=4 aggregate | 156.5 tok/s | 126.5 | 131 |
| 69k-token cold prompt, TTFT | 23.0 s | 65.4 s | 18.5 s |
| GPU memory / MemAvailable | 86 GiB / ~29 GiB | — | 64 GiB / ~45 GiB |

The other v4 profiles (12-20): `v4-zerofile` 8/8, 190, 90 tok/s, 165 at
c=4, 15 GiB MemAvailable; `v4-crown99` 7/8; `v4-turbo` 6/8 with repetition
loops and a refused 35k needle prompt. Not carried forward.

"Lossless" is the author's label: expert weights stay in the checkpoint's
native MXFP4, but the non-expert weights are quantised (INT4 / FP8) and the
top 8 of 10 routed experts are used. Author's figure: KL 0.036 against the
BF16 + MXFP4 reference.

**What runs.** Binary `~/spark.cu-v6/build/spark-cu` (git worktree of
`~/spark.cu` at `37a7432` plus the local patch below), weights 56 GiB in
`~/models/NemoChonk-Nano-95B-A7B-Preview` (fetched with
`bin/dl-hf-repo-parallel.sh`, sizes checked against the HF listing, no
revision pin), `127.0.0.1:8001`. Settings that differ from the repo's
`launch.sh` defaults: host `127.0.0.1` (default `0.0.0.0`, and the server
has **no auth**), `max-seq 262144` (65536), `max-batch 4` (16), served name
`nemochonk` (unchanged from §53 so clients see the same id). KV pool
1,048,576 tokens, MTP depth 3, vision on. Loads in ~35 s.

The engine is not a container, so nothing restarts it by itself:
`bin/sparkcu-nano-supervisor.sh` is a detached loop that starts it,
restarts it after an exit, kills it when MemAvailable stays under 6 GiB,
and refuses to start beside the `nemochonk` container or under 90 GiB
MemAvailable. `bin/hold-sparkcu-nano.sh` is the llama-swap `cmd` (starts the
supervisor if it is not running, then parks). Backup of the previous
config: `config/llama-swap.yaml.bak.20261221-pre-sparkcu`.

**Local patch — `patches/sparkcu-v6-37a7432-local.patch`.** The synthetic
A/B found none of the following; replaying 2026-12-20 requests from
`logs/proxy/` found all of them. 535 of 831 requests that day carried an
image somewhere in the conversation (median about 137k tokens).

| Found | Effect before | Patch |
|---|---|---|
| No WebP decoder (stb_image only); 59 of 842 requests carried WebP | empty answer, HTTP 200, 0 completion tokens | fall back to the system `libwebp.so.7` |
| Hard cap of 8,192 image tokens per request | same silent empty answer for multi-screenshot conversations | cap 65,536 |
| Prefix cache skipped whenever a request has an image | every turn re-prefilled the whole prompt: 66–70 s for a 100k-token conversation with five screenshots | cache keys carry a content hash per image; encoded images kept in an LRU |
| No snapshot saved after a partial cache hit (text too) | each later turn re-prefilled everything after one old snapshot | a tail snapshot is saved on every turn that adds 256+ tokens |
| `usage.prompt_tokens` counted one token per image | 91,625 reported where the vLLM lane reported 100,728 | expanded count: 100,533 |
| Prefill errors are dropped by the HTTP layer | — | reason logged as `PREFILL FAILED` (the client still gets an empty 200) |

Also added: one `[prefill] T= cached= img= shared_with_prev= ms=` line per
request in `logs/sparkcu-nano.log`; `shared_with_prev` far above `cached`
means the cache is missing something it should hit.

**Measured after the patch** (live engine, replayed real turns): the same
100k-token image request repeated, 6 s (was 66–70 s); ten consecutive real
turns of one image conversation, 1.2–3.7 s each once warm, with `cached`
advancing every turn; the cold first turn of such a conversation, 25–57 s
(image prompts prefill at roughly 1,800 tok/s against 3,700 for text).
Same-sized different images with identical text are told apart. Three
"remember these codes" chains gave the same answers through chained
snapshots as from a cold start. Suite re-run on the patched binary: 7/8 —
`json_struct` listed only the users with errors; that task flips with the
prompt nonce (9 of 12 pass on the patched build). Not compared against the
unpatched binary.

**Client-visible changes against §53.**
- Thinking **can be switched off** again: `reasoning_effort: none` or
  `chat_template_kwargs: {enable_thinking: false}`. `chat_template_kwargs`
  no longer returns 400, and unknown effort values (`medium`, `xhigh`) are
  accepted instead of rejected.
- Thinking arrives in **both** `reasoning` and `reasoning_content`.
- Engine context is 262,144 (was 1,048,576); a longer chat-completions
  prompt gets HTTP 400.
- Engine defaults when the client sends nothing: temperature 0.7,
  top_p 0.95, max output 4,096 tokens.
- No `/v1/responses`. All 1,103 requests of the 30 hours before the switch
  were `/v1/chat/completions`.
- Unchanged: route id, `"model": "nemochonk"` in responses, max 4 in
  flight, tools, vision.

**Not done / caveats.**
- A failed prefill (image that cannot be decoded, over-long image prompt)
  still returns an **empty 200**, not an error.
- `/v1/messages` returns 200 on context overflow.
- c=4 aggregate is below the vLLM lane (131–137 vs 156.5 tok/s).
- The client rewrites old screenshots to "[n images omitted: provider image
  limit]" near the start of the conversation; that changes the prefix and
  forces a cold prefill (true on any engine).
- One-day-old release of a single-author engine, carrying five local
  changes to its cache and vision paths. No soak test; no real traffic had
  reached it when this was written.
- Not vetted: the engine source beyond the parts patched here.
- The licence note of §53 applies unchanged (same model).
- Route downtime: 05:37 → ~06:05 for the A/B and switch, then a few minutes
  for a side-port test and five engine restarts of ~40 s while patching.
- The same morning the DeepSeek-V4.1 one-Spark trial was **parked**
  (operator). Its overnight download had livelocked: after a relaunch two
  `curl` workers wrote each file, the files overshot and were restarted 78
  times. Partial files are in `~/models/hf/`.

**Rollback to §53 (vLLM, container `nemochonk`, stopped, kept):**
`pkill -f sparkcu-nano-supervisor.sh; pkill -TERM -f 'spark.cu-v6/build/spark-cu'`,
wait for memory to free, then restore `config/llama-swap.yaml` from
`.bak.20261221-pre-sparkcu` (live-watched = the route flip;
`bin/hold-nemochonk-nano.sh` starts the container and re-arms `memwatch.sh`).
There is no layer behind §53: every Qwen lane was deleted on 2026-12-20.
To go back one step only — the engine before the cache patches —
`build/spark-cu.prev-20261221` is the binary with just the WebP, cap and
logging changes.

## §55 The route serves DeepSeek-V4.1-Flash-1214 on the Mia-AiLab one-Spark recipe — operator's call after one evening's trial, Mistral deleted (2026-12-21)

**Decision (operator's call).** `spark-code-vision` moved from Mistral 5 Nano
on spark.cu (§54, that morning) to **DeepSeek-V4.1-Flash-1214** on the
`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` recipe @`b08c320`
(ashhart/TensorFold @`83b5b7f1` + the recipe's 102 patches, EXL3 experts at
1.55 bpw, 107.6 GiB loaded). Operator, in order: "I really don't like the
Mistral", "delete the Mistral rollback", after the first results "it looks
really good", and finally "make it the new default ... get rid of Mistral
weights for now, this model was shit in comparison". There was **no A/B and
no graded suite**; the judgement is the operator's, on a smoke test, a replay
of real requests and an evening of use.

**What runs** (`scripts/local.sh` in the recipe dir; everything else is the
recipe default):

| Setting | Recipe default | Here | Why |
|---|---|---|---|
| `HOST` | 0.0.0.0 | 127.0.0.1 | the engine has no auth |
| `PARALLEL` | 4 | 2 | operator: "pin the lane to two requests", after free memory dipped to 3.3 GiB with four slots |
| `CONTEXT`, `POOL_TOKENS` | 1,048,576 | 524,288 | +0.9 GiB; largest real prompt that day was 86k |
| `DRAFTS` | 1 | 1 | first boot ran 0 for margin; on again once 8-9 GiB free was measured |
| `VISION` | 1 | 1 | first boot ran 0; native encoder costs nothing idle |

The recipe's three host prerequisites are **not** met, because they need
sudo: headless boot, the `spark-attic` daemon (+2 GiB of display carveout)
and `vm.watermark_boost_factor=0`. The operator's position: fine for now,
that is the option if memory becomes a problem.

**Measured here, 2026-12-21, single runs unless noted:**

| | drafts off, 4 slots | drafts on, 2 slots (as deployed) |
|---|---|---|
| MemAvailable after load | 8.1 GiB | 4.8 GiB |
| lowest MemAvailable under load | — | 3.3 GiB at c=1 with 4 slots; 4.5 and 4.9 GiB at c=2 with 2 slots |
| code decode, c=1 | 28 tok/s | 64 and 68 tok/s |
| 76k cold prompt | 51 s, needle found | — |
| load time | 450 s cold | 98 s with a warm page cache |

Replay of real requests from `logs/proxy/2026-12-21/spark-code-vision/`
(25 at c=1, 9 at c=2): 34 of 34 answered, none empty, every tool call a
known tool with valid JSON, median decode 48 tok/s, median 306 completion
tokens of which 78% thinking. Output-token totals were close to Mistral's
on the same requests (12.2k vs 10.2k over 18 comparable).

**What the replay found, all still open:**

- **No prefix cache for a conversation that contains an image.** A follow-up
  turn on a 63k two-image conversation was read from token 0 and both images
  encoded again (7 s each): 53 s to the first token, every turn. Text-only
  conversations resume from the session cache in 1-4 s. About 64% of that
  morning's requests carried an image. spark.cu had the same gap until we
  patched it (§54); here it is unpatched.
- **Heavy thinking.** `--reasoning-effort high` is the server default. A
  trivial "predict the user's next message" side request spent 3,973
  thinking tokens (130 s; Mistral 7 s). On a tiny synthetic image prompt one
  of two runs thought for the whole 3,000-token budget and returned empty
  content (upstream issue #7); none of the 34 real requests did.
- **Concurrent cold prompts serialise**: two 60-70k image prompts together
  took 64 s and 121 s to the first token.
- **One NVRM `NV_ERR_NO_MEMORY` line under load** (23:12:33, first c=2
  replay), beyond the one or two each boot logs. Not repeated in the heavier
  test that followed.

**Not vetted:** the 102 engine patches and the base image (the Dockerfile's
fetches are pinned by hash). Upstream open issues at the time: #7 thinking
loop, #6 GPU fault on the first tool request after a retrieval, #1 HTTP 500
on some long prompts, #10 tool names over 64 characters rejected. None was
hit here.

**No rollback.** The same evening the operator had the vLLM Mistral lane
(§53: container, image, 62 G checkpoint) and then the spark.cu weights (§54:
59 G) deleted. The Qwen lanes went on 12-20. What remains of §54 is the
engine build `~/spark.cu-v6`, its patch and scripts. If this lane fails, the
route is down until something is downloaded again.

**After a reboot** llama-swap preloads the route, `bin/hold-dsv41.sh` sees
no container and runs the recipe's `./start.sh` (it refuses under 112 GiB
MemAvailable). Written and tested only for the already-running case; a real
reboot has not been done.

**Lessons from the setup:** `dl-dsv41-1214.sh` run twice put two `curl -C -`
writers on each file and corrupted the partials (livelock, 78 restarts) —
never start it while another is alive. `tf-dsv41-engram-pack` on a local
source dir needs `config.json` and `model.safetensors.index.json` beside the
two shards, or it fails with a bare `FileNotFound`. Changing drafts, slots or
vision rebuilds the kernel assets before loading (~8 min, route down). A
`max_tokens` of 300 in a smoke request on a thinking model returns an empty
answer that reads like a server limit; use thousands.

**Addendum 2026-12-22: the `qwen3.8-27b` alias is retired.** Operator: "we
retire the Qwen line ... get rid of the legacy thing also on the LLM
gateway". Removed from `config/llama-swap.yaml` (with the
`deepseek-v4-flash-0731` tombstone), from `deployed.yaml`'s `model_list`,
from the LiteLLM config on the gateway host (backups `*.bak-20261222-*`,
container recreated with `docker compose up -d --force-recreate litellm`)
and from the 12 scoped keys (key list backed up in `infra/backups/` first;
two keys on `all-team-models` untouched). Gateway spend logs for the last 90
days: 293 requests used the old id, the last real ones on 2026-10-27
(`mac-code-client`, `max_code_devserver`, `opencode_windows`, `chris_coding`)
plus three zero-cost ones from `MAC_keychain` on 2026-12-20. A client still
configured with the old id now gets HTTP 401 from the gateway (400 from
llama-swap on the LAN). Verified with a temporary scoped key: the new id
answers, the old one is refused, and the spend row is priced.


**Addendum 2026-12-22: cached prompt tokens are billed at the full input
price.** Unlike the earlier engines, this one reports
`prompt_tokens_details.cached_tokens`, and LiteLLM bills those at
`cache_read_input_token_cost` — which was unset, so cached prompt tokens
were free. From the cutover until the fix the gateway billed about a tenth
of list price (22:00 hour local: $0.0265 billed against $0.3126 at list;
before the cutover spend equalled list exactly). The standing check
(`spend = 0 AND prompt_tokens > 0`) does **not** catch this: no row was zero.
Operator: "we don't discount cache". `cache_read_input_token_cost:
0.0000001` added to the route in `deployed.yaml`, gateway config regenerated
and the container recreated. Verified with a temporary key: the same 3,173
token prompt sent twice, the second with 3,168 cached tokens, both billed at
exactly list price. Check after any engine change: compare `sum(spend)` with
`sum(prompt_tokens)*in + sum(completion_tokens)*out` for the first hour.
The under-billed rows of that window were not backfilled.


## §56 The route serves Mistral 5 Nano again, on spark.cu v10-lossless — operator's trial, patched from one night of real traffic, DeepSeek stopped but kept (2026-12-24/25)

**Decision (operator's call, a trial).** On 2026-12-24 23:16 `spark-code-vision`
moved from DeepSeek-V4.1-Flash-1214 (§55) to **Mistral 5 Nano on
andginja/spark.cu v10.0.2** (@`dd84c5d`, profile `v10-lossless`, stock
`mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint downloaded again, the
upstream `eagle3_v10_crown` drafter). Operator: "put spark.cu v10-lossless on
the route i will try it". Earlier the same day a Hy4.1-Flash trial was run and
rejected (38 tok/s code against DeepSeek's 64-68; its weights are deleted).

**Why it was worth trying.** Measured the same evening with DeepSeek stopped
(harness in `~/Hy4.1-Flash-NVFP4-DGX-Spark/build/ab/`):

| | spark.cu v10-lossless | DeepSeek-V4.1 (§55) |
|---|---|---|
| closed-loop agent tasks (2 runs x 6) | 12/12 | 12/12 |
| mean turns / tool calls per task | 6.7 / 13.9 | 7.2 / 8.3 |
| mean time per task | 14.9 s | 28.3 s |
| replay of 30 real steps | 0 errors, 1 malformed tool call, median decode 79 tok/s | reference |
| same first tool as DeepSeek | 17 of 30 | — |

Caveats from that replay: in 7 of 30 steps Mistral stopped and answered or
asked the user where DeepSeek called a tool, and it wrote 2.4x the thinking
text per step. Nobody graded which behaviour was right.

**What runs.** `bin/hold-sparkcu-nano.sh` (the llama-swap cmd) starts
`bin/sparkcu-nano-supervisor.sh`, which keeps one engine alive on
127.0.0.1:8001 (no auth), served name `nemochonk`, max-seq 262,144,
**8 slots**, KV pool 1,572,864 tokens (8.7 GiB), vision on, kills the engine
at under 6 GiB MemAvailable and refuses to start beside any docker container.
Load takes 30-40 s. GPU 75.4 GiB at load, 79.6 GiB ready, 90 GiB after a
night; MemAvailable 38 GiB at start, 27 GiB the lowest seen.

**What one night of real traffic showed (898 requests, 12-24 18:00 → 12-25 10:00).**
Every item was invisible to the A/B above and was found by reading
`logs/proxy/`:

| Finding | Size | State |
|---|---|---|
| WebP images answered with an empty 200 (`stb_image failed`), client retry storms | 364 of 491 requests between 23:54 and 01:15 | patched 01:15 (libwebp fallback, as on v6) |
| More than 8,192 image tokens answered with an empty 200 | 38 requests after the WebP patch; one 4-image session retried 34 times and never got through | patched 12-25 ~11:10 (cap 65,536) |
| Prefix cache never above 65,437 tokens (`kSnapshotTokenBudget = 65536`, and pool/8) | 171 of 330 answered requests were longer; median time to first token 10 s at 65-100k, 28 s above 100k; one 178k session waited 34 min in total | patched 12-25 ~11:10 (ceiling = max-seq, pool/4) |
| Up to 8 requests in flight against 4 slots | 38 arrivals found 4 or more already running | 8 slots since 12-25 ~11:10 |
| Six 502s in 8 s at 00:15 | once | not investigated |

All three source patches are in `patches/sparkcu-v10-dd84c5d-local.patch`
(apply to a clean checkout of `dd84c5d`, `make -j`). Binaries kept beside the
live one in `~/spark.cu-v10/build/`: `spark-cu.upstream-20261224` (unpatched),
`spark-cu.webp-20261225` (WebP only).

**Verified after the patches by replaying real requests on :8001.** The
4-image 114k request that had failed now answers (37 s cold, 0.08 s to first
token when repeated). Consecutive turns of the 178k session: 176,428 of
177,312 tokens cached, 0.7-0.9 s to first token (was 59 s). Eight different
real 20-55k conversations at once, warm: 0 errors, 3,609 tokens in 19.3 s
(187 tok/s in total, about 30 per stream); four at once: 129 tok/s in total.
Eight **cold** prompts at once waited up to 51 s for the first token.

**Other numbers from the night.** Decode, measured from the proxy log: median
81 tok/s alone, 54 with one other request running, 42 with two. 79% of output
characters were thinking. 10 requests carried tool-call arguments that were
not valid JSON. 5 answers ended at the length limit.

**Client-visible changes against §55.** Responses carry `"model":
"nemochonk"`; thinking is in both `reasoning` and `reasoning_content`;
context limit 262,144 (was 524,288); 8 in flight (was 2); `/v1/responses`
returns 404 on this engine (`/v1/chat/completions` and `/v1/messages`
answer); every `reasoning_effort` value from `none` to `max` is accepted;
`chat_template_kwargs: {"enable_thinking": false}` switches thinking off;
conversations with images are cached. Cached prompt tokens are reported and
billed at the full input rate as before.

**The proxy's image rewrite is still on and now costs more than it saves.**
`bin/log-proxy.py` (changed 12-24 for the DeepSeek lane, committed with this
entry) replaces an image with a text note after 3 assistant replies, because
DeepSeek's cache stopped at the first image. spark.cu caches images, so the
rewrite only changes the prompt at the first image and forces one cold
re-read per session (6 such turns in the 9 hours after 01:16). It stays on
only because turning it off needs `LOGPROXY_IMAGE_KEEP_TURNS=0` in the
systemd unit (sudo). The same change added `cached_tokens`,
`reasoning_tokens`, `session_id`, `turn`, `images_total`/`images_omitted` and
`in_flight_at_arrival` to each request's `meta.json` — the fields this entry
was written from.

**Open.**
- Memory growth is not explained: the engine went from 79.6 to 90 GiB in a
  night with a 5.8 GiB pool. 27 GiB free is far from the kill line, but
  nobody has watched it for a full day with the larger pool.
- Six full-length (262k) sequences fit in the pool; eight at once would evict
  snapshots and can fail with `Paged KV pool exhausted`.
- A prefill error is still an empty 200 with the reason only inside the SSE
  stream; check `.resp.txt` for `"error"`.
- No graded suite and no GSM8K run on v10; no soak.
- The comment block above the route in `config/llama-swap.yaml` still
  describes DeepSeek (the file is live-watched; it was not touched for a
  comment).

**Upgrade to upstream v10.1 the same day (12-25 12:31).** Upstream released
v10.1 @`824d35f` that morning: a new long-context prefill path, the
snapshot ceiling lifted with the same rule as the local patch
(`min(max_seq, pool/4)`), a guard for an out-of-bounds access on slots 4 and
above, and a fix for thinking text leaking into the answer when the thinking
budget ends. Built in its own worktree `~/spark.cu-v10.1` with the two
patches still needed (WebP, image-token cap:
`patches/sparkcu-v10.1-824d35f-local.patch`); the supervisor's `DIR` selects
the build, and the v10.0.2 build in `~/spark.cu-v10` is the fallback. The
same replay as above, before → after:

| Check | v10.0.2 | v10.1 |
|---|---|---|
| 118k text prompt, cold, time to first token | 36.3 s | 20.0 s (about 5,900 tok/s) |
| 114k prompt with 4 images, cold | 37.4 s | 22.4 s |
| 50k new tokens on a cached 126k | 31.4 s | 9.7 s |
| cached turns at 125-177k | 0.7-0.9 s | 0.3-0.4 s |
| 8 warm conversations at once | 187 tok/s total | 192 tok/s total |
| 8 cold prompts at once, worst time to first token | 51 s | 38 s |
| 4 warm conversations at once | 129 tok/s total | 129 tok/s total |

0 errors; memory unchanged (90.3 GiB GPU after the tests, 27 GiB free). The
proxy's image rewrite was switched off at ~11:50 (commit `f95b36d`), so the
item above about it is closed. No real traffic had reached v10.1 when this
was written.

**Going back to DeepSeek (§55).** Nothing of it was deleted except the
container, which its `./stop.sh` removes: weights, the packed Engram tables,
the image and the recipe directory are on disk. Stop the supervisor and the
engine (`pkill -f sparkcu-nano-supervisor.sh; pkill -TERM -f
'spark.cu-v10/build/spark-cu'`), wait for memory to come back, then
`cp config/llama-swap.yaml.bak.20261224-pre-sparkcu-v10 config/llama-swap.yaml`
— `bin/hold-dsv41.sh` then starts the container (1-8 min).
