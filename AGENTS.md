# Working in this repo (agent entry point)

This repo operates a **live, paid LLM serving stack** on one DGX Spark (GB10,
119 GB unified memory). Nothing here is a sandbox: `config/llama-swap.yaml` is
watched, so **editing it deploys**, and the box **hard-hangs on host OOM** with
no remote recovery (it has, three times — each needing a physical power cycle;
latest 2026-08-15: engine warmup at 0.85 util beside a 30 GB download. The
kernel journal logs NVRM `NV_ERR_NO_MEMORY` minutes before the hang — check it
after every engine launch; `free`'s "available" will look fine right up to the
end. One big memory consumer at a time.)

Read [README.md](README.md) first for the architecture, then the page below that
matches your task. Prefer reading the repo over asking, and prefer
`git log`/[docs/decisions.md](docs/decisions.md) over assuming a number in prose
is current.

| Task | Read |
|---|---|
| Configure a **client**, pick a model id, debug a client-side failure | **[docs/gateway-setup.md](docs/gateway-setup.md)** — self-contained and safe to hand to an outside agent |
| What the machine-readable contract says (routes, ctx, pricing, concurrency) | **[deployed.yaml](deployed.yaml)** — the `live:` block at the top is the whole client contract; everything under `not_serving:` is history and answers nothing today |
| Why anything is configured the way it is | [docs/decisions.md](docs/decisions.md) (§1–§48, numbering is stable and cross-referenced from launchers) |
| Change/inspect the running stack, roll back, troubleshoot | [docs/operations.md](docs/operations.md) |
| Per-model and per-launcher detail | [docs/models.md](docs/models.md) |
| Benchmark something | [docs/benchmarks.md](docs/benchmarks.md) — includes the traps that make numbers lie |
| The production engine's history and constraints | [docs/deepseek-v4-flash.md](docs/deepseek-v4-flash.md) |

**Launcher scripts are primary documentation.** Each `bin/launch-*.sh` header
carries the measured reasoning for its flags, including what was tried and
rejected. Read the header before changing a flag; if you change one, update the
header in the same edit.

## Hard rules

- **Know which engine is resident before applying the rules below (since
  2026-12-24 23:16, §56, a trial).** Today it is **Mistral 5 Nano on spark.cu
  v10.1, profile v10-lossless** — a plain process (`~/spark.cu-v10.1/build/spark-cu`,
  127.0.0.1:8001, 8 slots, max-seq 262144, vision on), kept alive by
  `bin/sparkcu-nano-supervisor.sh`, which `bin/hold-sparkcu-nano.sh` (the
  llama-swap cmd) starts when it is not running — so **any write to
  `config/llama-swap.yaml` or a llama-swap restart re-launches a stopped
  lane**. About 80 GiB at load, 90 GiB after a night, lowest MemAvailable
  seen 27 GiB: a source build beside it is fine (done twice), a second
  engine or container is not, and the supervisor refuses to start while any
  docker container runs. The server has **no auth**: it must stay on
  127.0.0.1. The binary carries local patches
  (`patches/sparkcu-v10.1-824d35f-local.patch`; the v10.0.2 build in
  `~/spark.cu-v10` is the fallback, selected by `DIR` in the supervisor); build a new one in its own
  directory (`make BUILD_DIR=build-x spark-cu`) and copy it over
  `build/spark-cu` only with the engine stopped. Settings are environment
  variables in the supervisor: **a running supervisor keeps its old
  values**, so changing slots or pool means restarting the supervisor, not
  only the engine. Stop: `pkill -f sparkcu-nano-supervisor.sh; pkill -TERM -f
  'spark.cu-v10.1/build/spark-cu'`. Restart the engine only: `pkill -TERM -f
  'spark.cu-v10.1/build/spark-cu'` (back in about 45 s). **Rollback is the
  DeepSeek-V4.1 lane (§55)**: stopped, weights, Engram tables, image and
  recipe dir on disk — steps in §56. DeepSeek leaves only ~5 GiB free when
  loaded, so the two can never run together. The Flash-Next numbers further
  down describe **deleted** Qwen lanes; the memory and no-second-engine
  rules apply unchanged.

- **Judge an engine by replaying real requests, not only by the graded
  suite (§54).** `logs/proxy/<date>/spark-code-vision/*.req.json` holds real
  request bodies. On 12-21 the suite passed 8/8 while replay showed empty
  answers for WebP images and no prefix cache for the 64% of requests that
  carry an image. The same replay on the DeepSeek lane (§55) found that it
  has no prefix cache for image conversations either. On 12-25 one night of
  logs on spark.cu v10 (§56) showed three more limits no test had hit: WebP,
  a cap of 8,192 image tokens, a cache ceiling at 65k tokens. A failed
  prefill is a **200 with an empty answer**; grep `.resp.txt` for `"error"`
  and read `cached_tokens` against `prompt_tokens` in `meta.json`.

- **Do not bench or fan out against the live route casually (trial window v2,
  §48).** Since 2026-09-02 the Flash-Next engine on `qwen3.8-27b` is vLLM with
  `max-num-seqs 8`: extra requests **queue** — the 08-27 "a second request
  aborts the engine" rule is gone. But every request you send shares one
  engine with paying traffic: concurrent *cold* long prompts serialise on
  prefill (4×30 k measured 59–67 s TTFT for everyone in the batch), and a
  bench that misses the prefix cache is a slowdown for real users. Use unique
  prompts for measurements (prefix cache + page cache both poison repeats),
  keep c≤4, and do it when `/running` shows the lane idle. Metadata GETs
  (`/v1/models`) are free. **If the llama.cpp lane (§47) is ever restored,
  the hard c=1 rule returns with it** — check `deployed.yaml`
  `max_concurrent_requests` first.
- **Do not probe unknown gateway endpoints against the live stack.**
  `GET :8080/unload` unloads the running model and returns `200` — it reads like
  a status check and is not one.
- **Do not edit `config/llama-swap.yaml` casually.** It is live-watched: any
  write bounces the resident (~10 min). That includes a `git checkout`, `merge`,
  or `stash` that touches the file.
- **Do not load a second large engine beside the resident.** It holds ~90 GB of
  121 GB. Park production first (`bin/park-prod-ds4.sh`), which also clears the
  startup preload so a stray request cannot spawn one. Host OOM is unrecoverable
  remotely.
- **Do not raise the resident's `--gpu-memory-utilization` above 0.70.** 0.80+
  logged 60× NVRM `NV_ERR_NO_MEMORY` during warmup — the precursor to power
  cycle #3 ([§42](docs/decisions.md#42-qwen38-27b-nvfp4-is-the-coding-default-ds4-dormant-2026-08-16)).
  That number is for the 27B vLLM prod launcher. The §48 Flash-Next trial
  lane runs the recipe's **0.80** by design (79 GiB of weights need it; three
  one-off NVRM lines at boot, silent after, 107/121 GB used) — do not raise
  *that* either, and check `journalctl -k | grep NV_ERR_NO_MEMORY` after any
  relaunch.
  (The old "never exceed 131 k context" rule was a *ds4* memory-floor
  constraint, [§41](docs/decisions.md#41-the-256-k-context-outage-a-memory-floor-that-refuses-instead-of-shrinking-2026-08-10).
  It binds again only after a rollback — the current resident serves the full
  262 144 by design.)
- **Do not conclude a route is missing from `GET /v1/models`.** That endpoint is
  filtered by the calling key's allowlist. Check `deployed.yaml` instead.
- **Do not trust a single benchmark run.** GB10 decode swings ~44× on allocator
  state alone — 3-run medians, idle 2–3 min between runs — and never bench
  speculative decoding with random text (acceptance collapses on noise).
- **Check the HF cache before proposing a download**
  (`ls ~/.cache/huggingface/hub/`). Several models listed in the docs have had
  their weights deleted to reclaim disk; the docs say so per model, and a
  "rollback" for those means a multi-GB re-download, not a config swap.

## Facts that go stale fastest

The resident model, its engine, and the tok/s numbers have all changed multiple
times per month. Before relying on any of them, confirm against:

```sh
curl -s http://127.0.0.1:8080/running        # what is actually loaded
grep -A3 '^models:' config/llama-swap.yaml   # what the live config declares
git log --oneline -15                        # what changed recently
```

Prose in `README.md` and `docs/` is kept current at commit time; where it
disagrees with the three commands above, the commands win — and the prose is a
bug worth fixing in the same session.
