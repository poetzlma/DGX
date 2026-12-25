# Spark LLM Stack

Production LLM serving on a single **NVIDIA DGX Spark (GB10, 119 GB unified memory)**: an OpenAI-compatible gateway serving real, paid coding traffic since April 2026. One box, **one model, one route** — call `http://192.168.1.12:8079/v1` with `"model": "spark-code-vision"` (route renamed 2026-09-07 from `qwen3.8-27b`, which is still mapped as a deprecated alias — [§51](docs/decisions.md#51-the-route-is-spark-code-vision-qwen38-27b-was-the-name-of-a-model-we-no-longer-serve-2026-09-07)). That is the entire public surface: the gateway serves exactly the model that is loaded — today Mistral 5 Nano on the spark.cu engine ([§54](docs/decisions.md#54-the-route-serves-mistral-5-nano-on-sparkcu-v6-lossless--faster-single-stream-patched-here-for-real-traffic-2026-12-21), model since [§53](docs/decisions.md#53-the-route-serves-mistral-5-nano-nvfp4-on-the-sojufx-recipe--operators-call-smoke-tested-only-2026-12-19)) — and every API key is scoped to it alone. Everything else in this repo is either a rollback lane (Qwen hibrid48 first, then the NVIDIA and blazux/RadixArk lanes — all stopped, on disk), dormant copy-back lanes whose weights live on codeserver, or history. Nothing can load beside the resident: it holds ~86 GB of driver memory out of 121, and a second engine hard-hangs the box.

> **Serving since 2026-12-24 23:16 as a trial (§56 in [docs/decisions.md](docs/decisions.md)):** the `spark-code-vision` route is backed by **Mistral 5 Nano on spark.cu v10.1** (upgraded from v10.0.2 on 12-25), profile `v10-lossless` (stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint, bare C++/CUDA engine on 127.0.0.1:8001, two local patches), started by `bin/hold-sparkcu-nano.sh`. 8 slots, 262,144 context, vision on. Measured here: 12/12 closed-loop agent tasks in 14.9 s each (DeepSeek 12/12 in 28.3 s), median 81 tok/s decode alone in real traffic, 192 tok/s in total across 8 warm real conversations, 178k-token turns cached to within 900 tokens, a cold 118k prompt in 20 s. Found and patched from one night of real traffic: WebP images, a cap of 8,192 image tokens, a prefix cache that stopped at 65k tokens (the last now fixed upstream). Not done: graded suite, soak, a full day of memory watching. **Rollback is DeepSeek-V4.1 (§55)**: stopped, everything still on disk.
>
> **History — serving 2026-12-21 morning → evening ([§54](docs/decisions.md#54-the-route-serves-mistral-5-nano-on-sparkcu-v6-lossless--faster-single-stream-patched-here-for-real-traffic-2026-12-21)):** the `spark-code-vision` route is backed by **Mistral 5 Nano** (stock `mistralai/NemoChonk-Nano-95B-A7B-Preview`) on **spark.cu v6** (`v6-lossless`, a C++/CUDA binary at `~/spark.cu-v6`, 127.0.0.1:8001), kept alive by `bin/sparkcu-nano-supervisor.sh`. Same-harness A/B against the vLLM lane: 8/8 both, 90 vs 73 tok/s code decode, 18.5 vs 23 s on a 69k cold prompt, 131 vs 156.5 tok/s at c=4. The binary carries a [local patch](patches/sparkcu-v6-37a7432-local.patch) for what replaying real traffic found: WebP images, an image-token cap, and a prefix cache that skipped image conversations. Weights deleted 2026-12-21.

> **History — serving 2026-12-19 → 12-21 ([§53](docs/decisions.md#53-the-route-serves-mistral-5-nano-nvfp4-on-the-sojufx-recipe--operators-call-smoke-tested-only-2026-12-19)):** the `spark-code-vision` route is backed by **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B-Preview`, 95B MoE, ~7B active) with NVFP4 experts, in the docker-managed container `nemochonk` (127.0.0.1:8000), via the [sojufx recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark) on Mistral's vLLM fork, at `--gpu-memory-utilization 0.70`. Cut over on a smoke test only: 65 tok/s code decode on one run, tools + a trivial image + streaming verified, **no graded suite, long-context or soak test yet**. The model licence has a Model-as-a-Service clause — not triggered while the operator is the only user (operator's statement, §53); re-check before giving anyone else a key. Client contract changes: max **4** in flight, thinking always on, `reasoning_effort` only `low|high|max`, `chat_template_kwargs` rejected, responses report `"model": "nemochonk"`. Rollback: the Qwen hibrid48 lane (§52), stopped, on disk. [`deployed.yaml`](deployed.yaml) carries the full contract.

> **History — production 2026-09-07 → 09-26 ([§50](docs/decisions.md#50-qwen38-flash-next-on-nvidias-official-nvfp4--dense-fp8-is-production--quality-over-speed-and-it-turned-out-faster-anyway-2026-09-07)):** the `spark-code-vision` route is backed by **Qwen3.8-Flash-Next** (180B MoE, 6B active) — NVIDIA's official NVFP4 checkpoint with dense side layers cast to FP8 at load, native MTP K=3, prefix caching — in the docker-managed container `qwen38-flash-next-one-spark` (:8000), via the [gitcommit90 recipe](https://github.com/gitcommit90/qwen38-flash-next-nvfp4-one-spark) plus [our five GB10 fixes](patches/qwen38-flash-next-one-spark/). Same-harness A/B against the 09-05 MiaAI trial engine: 8/8 vs 7/8 graded coding tasks, 45 vs 37.5 tok/s median code decode, c=4 aggregate 120 vs 114, warm 64k TTFT 0.4 vs 2.25 s. Client contract: responses report `"model": "Qwen3.8-Flash-Next-NVFP4"`, max 6 in flight, thinking in **`reasoning`**, vision + tools verified. [`deployed.yaml`](deployed.yaml) carries the full contract. The 27B vLLM prod, the ds4 lanes and the llama.cpp trial were **deleted** 09-07; the only rollback is the blazux/RadixArk lane (§48), kept on disk.

The defining constraint: weights, KV cache, speculative drafter, and the host OS all share one 119 GB unified-memory budget on a bandwidth-bound SoC — and a host OOM **hard-hangs the machine** with no remote recovery (it has, three times — latest 2026-08-15). Most of what's in this repo is measured answers to *what fits, what it costs, and whether it's worth it* — including the experiments that failed. The [decision log](docs/decisions.md) (56 entries) records both.

## Architecture

```mermaid
flowchart LR
    C[clients] --> L["LiteLLM<br/>(edge · auth · alias map)"]
    L --> P["log-proxy :8079<br/>(per-request logs)"]
    P --> S["llama-swap :8080<br/>(route + hot-swap)"]
    S --> R["resident engine<br/>route spark-code-vision<br/>(current holder: see banner / deployed.yaml)"]
    S -. cold load, one at a time .-> D["dormant engine :90xx<br/>~11 eval/rollback models"]
    W[("codeserver<br/>weight archive · 409 GB")] -. "rsync on demand,<br/>evict after use" .-> D
```

Two tiers:

- **Resident** — a single always-loaded coding default on the route `spark-code-vision`: **Mistral 5 Nano on spark.cu v10-lossless** (§56, a trial since 2026-12-24), held via a llama-swap *hold script* (`bin/hold-sparkcu-nano.sh`, preloaded at startup): the engine is a plain process that llama-swap proxies to but does not manage; the hold script starts `bin/sparkcu-nano-supervisor.sh` when it is not running, and the supervisor restarts the engine after a crash and is the host-memory watchdog (kill at under 6 GiB); `useModelName` rewrites the route to the engine's `nemochonk`. About 80 GiB at load, 90 GiB after a night, 27 GiB the lowest host headroom seen. The previous resident, DeepSeek-V4.1-Flash-1214 (§55), is stopped and kept as the rollback. It is the **only** name the gateway serves (the deprecated alias `qwen3.8-27b` was removed on 2026-12-22): the six legacy aliases (`laguna-s-2.1`, `qwen3.6-27b`, `qwen3.6-35b-a3b`, `nemotron-3-puzzle-75b`, `deepseek-v4-flash-*`) were retired on 2026-08-17 and now return HTTP 400. Route history: 27B vLLM prod 08-16 ([§42](docs/decisions.md#42-qwen38-27b-nvfp4-is-the-coding-default-ds4-dormant-2026-08-16)) → Flash-Next trials on llama.cpp (§47), blazux vLLM (§48), MiaAI (§49) → Flash-Next on the NVIDIA checkpoint (§50) → Flash-Next hibrid48 (§52) → Mistral 5 Nano (§53, §54) → DeepSeek-V4.1 (§55) → Mistral 5 Nano on spark.cu v10 (§56). The 27B and ds4 lanes were deleted 09-07.
- **Dormant** — ~11 eval/rollback models whose weights live **off-box** and rsync back on demand (1–3 min for most), serve swap-exclusively, then evict. The Spark's NVMe went 95 % → 48 % used without deleting a single model.

Full topology, groups, and copy-back mechanics: [docs/operations.md](docs/operations.md).

## Engineering notes

The parts of this stack that were *earned* rather than configured:

- **Speculative decoding is measured, not assumed.** The coding default has been through eleven production configs since April 2026, each promoted or demoted on real-traffic-shaped A/Bs (13 k / 60 k / 100 k prompt buckets, per-position acceptance scraped from the engine). Standing findings: drafter acceptance collapses on random-text harnesses (never bench spec-decode with synthetic noise), draft positions 7–14 still carry 17 % of accepted tokens on code (so n=15 beats the community's n=7), the drafter's KV dtype must match the target's — a mismatch measured **0.01 % acceptance** ([§35](docs/decisions.md#35-vllm-0260-trial--reverted-drafter-revision-pinned-2026-07-30)) — and a drafter can be a *net loss* while every counter looks healthy, which is why the **ds4** lane ended up on `--no-spec` ([§40](docs/decisions.md#40-entrpids4-fork-is-production-dspark-measured-twice-2026-08-10)). The qwen3.8 prod lane went the other way: its native MTP head at n=3 was its single biggest lever (+25–50 % decode, 83–90 % draft acceptance) — until z-lab shipped a DFlash2 drafter for it, which measured **+64 % c=1 on code** over that MTP config in a same-image A/B and is staged (not prod-blessed: long-ctx and sampling-path correctness unproven) as its own launcher ([§45](docs/decisions.md#45-dflash2-is-live-staged-on-the-qwen38-lane-64-c1--54-c4-on-code-unmerged-pr-2026-08-19)).
- **Upgrades must pay rent — and rejections expire.** vLLM v0.26.0 was trialled against the prefill bottleneck and reverted the same day ([§35](docs/decisions.md#35-vllm-0260-trial--reverted-drafter-revision-pinned-2026-07-30)). The ds4 engine cutover was the opposite call, taken with eyes open: **2.33× prefill for −18 % decode**, which nets out only because the traffic is ~25:1 prompt-to-output ([§39](docs/decisions.md#39-ngc-shj-fork-to-antirez-mainline-233x-prefill-for-18-less-decode-2026-08-06)). And a speculative-decode path rejected as 23 % *slower* was re-measured four days later at **+11.5 % faster** after an upstream bug fix — a verdict against a moving upstream is only valid against the commit it was measured on ([§40](docs/decisions.md#40-entrpids4-fork-is-production-dspark-measured-twice-2026-08-10)).
- **Unified-memory co-residency has real math.** Measured on the way to a parked two-engine config: a vLLM resident's non-KV footprint was ~70.6 GB, KV cost 38.4 KB/token, and a second engine's *weight-load transient* spiked ~5–6 GB above steady state — enough to trip the host-OOM floor on a machine that hard-hangs ([§34](docs/decisions.md#34-laguna-concurrency-ceiling--seqs-8-deadlock-qwen-co-residency-parked-2026-07-24)). The current resident is ~90 GB against 121 GB, so model changes here are straight replacements, not splits — and an eval window means *parking* prod, mechanically, so no stray request can spawn a second engine ([§37](docs/decisions.md#37-ds4-quant-eval-the-upstream-host-registration-oom-hard-hang-2026-08-02)).
- **Failure modes are first-class documentation.** The engine-core deadlock at `max-num-seqs 8` + DFlash (token counter frozen while `/health` returns 200), the sm_121 Marlin-kernel garbage-output bug and its CUTLASS workaround, the GB10 allocator confounder that fakes 44× decode swings between bench runs, an upstream host-registration path that doubled real memory and **power-cycled the box** — all reproduced, written down, and wired into config guards rather than left as tribal knowledge.
- **Green health checks can lie, so alert on the work, not the process.** A 256 K context bump grew demand-mapped KV slabs until the engine's own memory floor refused every deep request: **33 refusals, zero completions, ~35 minutes**, while the process was alive, `/v1/models` answered, and the failure counters read 0. The detection that was missing — *refusals rising while completions stay flat* — now runs from cron every 2 minutes and reloads rather than kills ([§41](docs/decisions.md#41-the-256-k-context-outage-a-memory-floor-that-refuses-instead-of-shrinking-2026-08-10)).
- **Supply-chain hygiene, learned the honest way.** All model weights are revision-pinned — including the speculative drafter, after an upstream re-upload reached production silently on a routine restart. The failure window and the fix are both in [§35](docs/decisions.md#35-vllm-0260-trial--reverted-drafter-revision-pinned-2026-07-30).

## Models

Compact view — the full matrix with launchers, memory, and per-model footnotes is in [docs/models.md](docs/models.md).

| Route (`model`) | Tier | Use it for | tok/s | Max ctx | Engine |
|---|---|---|---:|---:|---|
| **`spark-code-vision`** | **resident** | **coding — default. Mistral 5 Nano on spark.cu v10-lossless (§56, trial) — 8 slots, vision + tools on, thinking on by default, in `reasoning` and `reasoning_content`** | 81 median alone in real traffic | 262 k | spark.cu v10.1 + 2 local patches |
| *(same route)* Qwen3.8-Flash-Next hibrid48-uncensored | stopped 12-19 | the 09-26 → 12-19 lane (§52) — **the rollback**: container stopped, weights + table map on disk, restore the yaml backup | 50–73 | 262 k | vLLM 0.30 (bilikaz v4 recipe) |
| *(same route)* Qwen3.8-Flash-Next on NVIDIA's NVFP4 | stopped 09-26 | the 09-07 → 09-26 production lane (§50) — second rollback layer, on disk | 40–54 (median 45) | 262 k | vLLM nightly (gitcommit90 recipe + our patches) |
| *(same route)* blazux/RadixArk Flash-Next | stopped 09-05 | the 09-02 → 09-05 trial v2 (§48) — the only rollback: weights + image on disk, one `docker start` + two yaml lines | 24–30 | 262 k | vLLM (blazux patched) |
| *(same route)* MiaAI Flash-Next | **deleted 09-07** | the 09-05 → 09-07 trial v3 (§49): fastest before §50 but quality-compromised (4-bit PLE table) | 42 | 262 k | vLLM (MiaAI recipe) |
| *(same route)* llama.cpp Flash-Next, 27B vLLM prod, ds4-one-spark EXL3 | **deleted 09-07** | trial v1 (§47), the 08-16 prod (§42), the EXL3 eval lane (§46) — weights, images and launchers removed; git history has the configs | — | — | — |
| `deepseek-v4-flash-0731` | deleted | the 08-01 → 08-16 default; GGUFs deleted 08-27, engine builds + launchers deleted 09-07; route retired 08-17 (tombstone block in llama-swap) | 18 | 131 k | ds4 (C/CUDA) |
| `laguna-s-2.1` | retired route | weights **deleted** 08-02; name returns 400 since 08-17 | — | — | — |
| `nemotron-3-puzzle-75b` | retired route | weights **deleted** 08-02; name returns 400 since 08-17 | — | — | — |
| `qwen3.6-35b-a3b-vision` | dark | superseded — the resident does vision since 08-16 | 56 | 131 k | vLLM |
| `qwen3.6-27b-int4-dflash` | copy-back | coding — rollback target | 29 | 120 k | vLLM |
| `qwen3.6-35b-a3b-nvfp4` | copy-back | coding, long-ctx throughput | 56 | 131 k | vLLM |
| `qwen3.6-27b-nvfp4` | copy-back | coding — 256 k ctx lane | 31 | **256 k** | vLLM |
| `qwen3.6-27b-nvfp4-vision` | copy-back | vision at 256 k ctx | 31 | **256 k** | vLLM |
| `ornith-1.0-35b` | copy-back | agentic coding (thinking) | 77 | 131 k | llama.cpp |
| `qwopus3.6-27b-int4-dflash` | copy-back | coding — Opus-distilled | 39 | 131 k | vLLM |
| `qwen3.6-27b-fp8` | copy-back | quality baseline | 21 | 131 k | vLLM |
| `nemotron-3-nano-omni` | copy-back | multimodal (image/audio/video) | 56 | 131 k | vLLM |
| `cosmos3-nano-omni` | copy-back | image/video *generation* | ~6 s/img | — | vLLM-Omni |
| `diffusiongemma-26b` | copy-back | speed / non-coding (diffusion LLM) | 116 | 131 k | vLLM |
| `deepseek-v4-flash-ds4` | retired route | the ds4 lane's older name; returns 400 since 08-17 | — | — | — |

Two caveats the table can't carry. **Only the top row answers today** — `config/llama-swap.yaml` is in locked mode and exposes only the resident; every `copy-back` and `dark` row above will fail until `config/llama-swap.full.bak` is restored ([operations.md](docs/operations.md#groups-resident--experiments)). And **concurrency depends on which engine holds the slot**: the current engine (Mistral 5 Nano, §53) queues above **c=4** and has not been benchmarked under load here; the 09-02 blazux trial engine queued up to **c=8** — aggregate 27.9 → 41.6 → 66 → 105 tok/s at c=1/2/4/8 on short prompts, but cold long prompts serialise on prefill (4×30 k = 59–67 s TTFT), so fan-out only pays on prefix-cache hits (§48). The 08-27 llama.cpp lane was **c=1, hard** — a second request aborted it (§47). The parked 27B vLLM prod: c=8 with aggregate still climbing when measured — 26.7 → 93.7 → 167.3 tok/s at c=1/4/8 on code, 6.3× for a 17 % per-request cost ([§44](docs/decisions.md#44-speculative-decoding-bake-off-dspark-k4-is-the-best-draft-depth-sglangs-dgx-spark-config-will-not-run-here-2026-08-17) — at ordinary prompt sizes; the KV pool fits ~5.8 requests at the full 262 k). The ds4-era "prefills serialize" rule ([§36](docs/decisions.md#36-ds4-is-the-coding-default-laguna-pulled-2026-08-01)) applies only if you roll back to ds4.

Client-facing contract (model id, context window, the `reasoning` field name, timeouts): [docs/gateway-setup.md](docs/gateway-setup.md) in prose, [`deployed.yaml`](deployed.yaml) `live:` block machine-readable.

## Quickstart

```sh
curl http://192.168.1.12:8079/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "spark-code-vision",
  "messages": [{"role": "user", "content": "hi"}]
}'
# Resident models answer immediately. A copy-back model first rsyncs its weights
# from the archive host — set client timeout ≥ 1200 s (matches llama-swap healthCheckTimeout).
# :8079 is the logged path (log-proxy → llama-swap); :8080 hits the gateway directly.
```

```sh
curl -s http://192.168.1.12:8080/v1/models | jq -r '.data[].id'   # list routes
curl -s http://192.168.1.12:8080/running                          # which model is hot
python3 bin/bench-models.py                                       # full characterisation sweep
```

Day-2 operations (logs, rollback, force-unload): [docs/operations.md](docs/operations.md) · adding a model: [docs/models.md](docs/models.md#adding-a-model).

## Hardware

- **NVIDIA DGX Spark (GB10)** — Grace/Blackwell SoC, compute capability **12.1** (the GB10 chiplet — often mis-detected as generic-Blackwell SM120, which is how the Marlin garbage-output bug happens).
- **119 GB unified memory** — no separate VRAM; CPU and GPU share physical DRAM over NVLink-C2C. `--gpu-memory-utilization 0.85` ≈ 101 GB — but production runs **0.70**: 0.80+ logged 60× NVRM `NV_ERR_NO_MEMORY` during warmup, the precursor to power cycle #3 ([§42](docs/decisions.md#42-qwen38-27b-nvfp4-is-the-coding-default-ds4-dormant-2026-08-16)).
- **Native FP4/FP8 matmul** — production leans on both (NVFP4 weights via CUTLASS, fp8 KV).
- **Single NVMe** — multi-GB/s sequential, but default llama.cpp mmap paths cap at ~200 MB/s; `--no-mmap` recovers it ([§6](docs/decisions.md#6---no-mmap-for-llamacpp-on-spark)).

## Repo map

```
bin/        launchers (one script per model, header-documented), bench suite,
            log-proxy, copyback-launch.sh, TUIs
config/     llama-swap.yaml (ACTIVE — live-watched: edits ARE deployments) + full-roster backup
deployed.yaml   the live client contract (`live:` block) + LiteLLM model_list
            for the edge gateway; everything under `not_serving:` is history
systemd/    service units (llama-swap, log-proxy, stack-api)
etc/        chat templates, copy-back eviction manifest
docs/       everything below
logs/       gateway logs, per-request proxy triples, timestamped bench JSON
```

| Doc | Contents |
|---|---|
| [AGENTS.md](AGENTS.md) | Start here if you're an agent working on this repo — what to read per task, and the hard rules |
| [docs/gateway-setup.md](docs/gateway-setup.md) | **Point clients here** — connection, model id, the five settings that matter, symptom → cause. Consumer-facing: no infrastructure detail |
| [docs/models.md](docs/models.md) | Full model matrix, what each model is for, per-launcher configuration + why |
| [docs/operations.md](docs/operations.md) | Gateway, two-tier groups, weight offload/copy-back, runbook, rollback, troubleshooting |
| [docs/decisions.md](docs/decisions.md) | Decision log §1–§53 — every non-obvious choice, with the measurements behind it |
| [docs/benchmarks.md](docs/benchmarks.md) | Bench tooling + the historical archive of each production era |
| [docs/qwen3.6-27b-dflash.md](docs/qwen3.6-27b-dflash.md) | Deep dive: DFlash speculative decoding on the dense 27B |
| [docs/deepseek-v4-flash.md](docs/deepseek-v4-flash.md) | Deep dive: DeepSeek V4-Flash on the ds4 C/CUDA engine |

---

*Currently serving (since 2026-12-24 23:16, §56, a trial): the `spark-code-vision` route is backed by **Mistral 5 Nano** — stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` on andginja/spark.cu v10.1 @`824d35f`, profile `v10-lossless`, with `patches/sparkcu-v10.1-824d35f-local.patch` (WebP decode, image-token cap 65,536), 127.0.0.1:8001, started by `bin/hold-sparkcu-nano.sh`. Settings (`bin/sparkcu-nano-supervisor.sh`): 8 slots, max-seq 262,144, KV pool 1,572,864 tokens. Thinking in `reasoning` and `reasoning_content`. DeepSeek-V4.1-Flash-1214 (§55) is stopped and is the rollback. The paragraphs below are history.*

*Previously (2026-12-21 morning → evening, §54): the `spark-code-vision` route is backed by **Mistral 5 Nano** — stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95B MoE, ~7B active) on spark.cu v6 @`37a7432` + `patches/sparkcu-v6-37a7432-local.patch`, profile `v6-lossless` (native MXFP4 experts top-8, INT4/FP8 elsewhere, MTP depth 3), binary `~/spark.cu-v6/build/spark-cu` under `bin/sparkcu-nano-supervisor.sh`, 127.0.0.1:8001, `max-seq 262144`, `max-batch 4`, KV pool 1M tokens, vision on, tools on, thinking in `reasoning` and `reasoning_content` (can be disabled). Measured here, one run: 8/8 graded suite, 90 tok/s code decode, 131 tok/s at c=4, 18.5 s TTFT on a 69k cold prompt, warm 100k-token image turns 1–4 s. llama-swap rewrites the route to the engine's `nemochonk` via `useModelName`. Rollback: the vLLM container of §53 (stopped) — see §54.*

*Previously (2026-12-19 → 12-21, §53): the `spark-code-vision` route is backed by **Mistral 5 Nano** — `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` (95B MoE, ~7B active, routed experts NVFP4, mixed NVFP4/FP8 trunk, FP8 head with 2-bit screen, MTP depth 1) in the docker-managed `nemochonk` container (image `nemochonk-spark:nvfp4` = Mistral's vLLM fork @`16916ca` + the sojufx recipe @`e83e95a`, 127.0.0.1:8000, `--restart unless-stopped`), engine `ctx 1048576` (published client window 262144), `max-num-seqs 4`, `--gpu-memory-utilization 0.70`, KV pool 3.95M tokens, vision on, tools on (`mistral`), thinking always on in `reasoning`. Measured here: 65 tok/s code decode on one 700-token run, 0.31 s TTFT, 510 s first boot — nothing else yet. llama-swap rewrites the route to the engine's `nemochonk` via `useModelName`. Rollback: the Qwen hibrid48 lane (§52) — `docker stop -t 60 nemochonk`, then restore `config/llama-swap.yaml.bak.20261219-pre-nemochonk`. `llama-swap.yaml` is live-watched, so yaml edits are production deployments.*
