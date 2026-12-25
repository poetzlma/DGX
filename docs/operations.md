# Operations

Gateway topology, the two-tier resident/dormant mechanics, weight offload,
day-2 runbook, rollback procedures, and troubleshooting. Model-level detail:
[models.md](models.md) · why things are configured this way: [decisions.md](decisions.md).

## Gateway

| Field | Value |
|---|---|
| Public URL | `http://192.168.1.12:8079/v1` (log-proxy → llama-swap) |
| Direct (no log-proxy) | `http://192.168.1.12:8080/v1` |
| Gateway software | [llama-swap](https://github.com/mostlygeek/llama-swap) (`~/bin/llama-swap`) |
| Auth | none (trusted LAN) |
| Model list | `GET /v1/models` |
| Currently hot | `GET /running` |
| Web UI | `http://192.168.1.12:8080/ui` |
| Hot config reload | `-watch-config` enabled — yaml edits apply in ~1 s, no restart |

### Groups: `resident` + `experiments`

Two llama-swap groups (`config/llama-swap.full.bak`):

- **`resident`** (`swap: false, exclusive: false, persistent: true`) — a **single** always-on model on the route `spark-code-vision` (renamed 2026-09-07 from `qwen3.8-27b`; the old id was removed everywhere on 2026-12-22). **Since 2026-09-07 the slot is production Qwen3.8-Flash-Next on NVIDIA's NVFP4 checkpoint** ([§50](decisions.md#50-qwen38-flash-next-on-nvidias-official-nvfp4--dense-fp8-is-production--quality-over-speed-and-it-turned-out-faster-anyway-2026-09-07)) via the *hold-script pattern*: the `cmd:` is `bin/hold-qwen38-flash-nvidia.sh`, which calls `bin/launch-qwen38-flash-nvidia.sh` (starts the docker-managed engine container `qwen38-flash-next-one-spark` on :8000 if it is not running, refuses beside another engine, arms the host-memory watchdog) and then `sleep infinity` — llama-swap proxies to the container but does not launch or kill it, so SIGTERM from a config reload does **not** stop the engine (`~/qwen38-flash-next-one-spark/stop.sh` does). The block carries `useModelName: Qwen3.8-Flash-Next-NVFP4` because vLLM 404s on the route alias. The `on_startup` preload lists `spark-code-vision` again (since 09-07) so the hold script — and with it the watchdog — comes up with llama-swap after a reboot; the container itself is restarted by docker.service (`--restart unless-stopped`). Trial history on the slot: llama.cpp 08-27 (§47), blazux vLLM 09-02 (§48), MiaAI 09-05 (§49). `ttl: 0` — no idle unload; `healthCheckTimeout: 1800` covers cold starts. (Previous eras are preserved as config backups: `llama-swap.yaml.bak.20260801-prelaguna-swap` (solo laguna), `…20260722-prelaguna` (the `nemotron-3-puzzle-75b` + `qwen3.6-35b-a3b-vision` pair split `0.55`/`0.28`), and `llama-swap.full.bak` (full roster).)
- **`experiments`** (`swap: true, exclusive: true`) — the dormant pool. **At most one** member loads at a time; requesting a different one unloads the current and cold-loads the next. Each is a [copy-back model](#weight-offload--codeserver-copy-back): its weights rsync from codeserver first (+1–3 min, ~13 min for ds4), then the engine cold-loads (1–10 min vLLM, ~30–105 s for llama.cpp/ds4 binaries). `ttl: 3600`.

> **⚠️ Swap-exclusive vs. itself, not vs. residents.** The `experiments` group only unloads *other experiments members* — it never evicts the resident. The resident holds ~104 GB of driver memory on a 121 GB box, so nothing else fits beside it, and **the GB10 hard-hangs on host OOM** with no remote recovery (it has, three times — latest 2026-08-15). Do not co-load by hand: **stop the resident engine first** (`~/qwen38-flash-next-one-spark/stop.sh`; the hold script and every launcher in this repo refuse to start beside another engine container), run the eval, then `bin/launch-qwen38-flash-nvidia.sh`. The old `park-prod-ds4.sh` / `restore-prod-ds4.sh` pair was deleted 2026-09-07 with the ds4 lane. See [decision §37](decisions.md#37-ds4-quant-eval-the-upstream-host-registration-oom-hard-hang-2026-08-02) and [Troubleshooting](#troubleshooting).

> **⚠️ Active config is in LOCKED MODE.** `config/llama-swap.yaml` (the live config) currently exposes **only `spark-code-vision`**, plus a deliberately cmd-blocked `deepseek-v4-flash-0731` rollback entry — the dormant pool is not loadable from it. Every route in `deployed.yaml` marked `NOT SERVING` will fail until this is restored. The full roster lives in `config/llama-swap.full.bak`; restore it (`cp config/llama-swap.full.bak config/llama-swap.yaml`, `-watch-config` picks it up) to re-enable the copy-back models — but note it still declares the **pre-laguna** resident pair (`qwen3.6-35b-a3b-vision` + `nemotron-3-puzzle-75b`), and the 75B's weights were deleted 2026-08-02, so restoring it wholesale would put a re-download in the startup path. **Editing the live yaml bounces the resident** (~10 min reload) — the preload hook + cron watchdogs auto-recover, but treat any yaml write as a production restart.

---

## Weight offload — codeserver copy-back

The Spark's 916 GB NVMe was filling (95%). Dormant model weights now live **off-box on codeserver** (`192.168.1.16`, a 1.9 TB LAN host reached over 2.5 GbE) under `~/llm-weights-archive/` (~409 GB), and are **pulled back on demand** the moment llama-swap starts that slot — dropping the Spark to **~48% used** at the time (85% today, after the 2026-08 ds4 quant evals staged ~170 GB of GGUFs locally). Only the resident's weights plus the keep-local set stay permanently on NVMe.

**How a dormant model loads.** Each `experiments` slot's `cmd:` in `llama-swap.full.bak` is wrapped by [`bin/copyback-launch.sh`](../bin/copyback-launch.sh):

```
copyback-launch.sh <local_path> <remote_relpath> <real_launch_script>
```

On start it (1) **evicts every other managed model** listed in `etc/copyback-models.txt` — enforcing *one dormant model on NVMe at a time* and self-healing if a prior slot was SIGKILL'd before it could clean up; (2) **rsyncs** the weights from `codeserver:~/llm-weights-archive/<remote_relpath>` if they aren't already local (`--partial` resumes an interrupted pull; a failed pull is removed, not left corrupt); (3) runs the real launcher with `TERM`/`INT` forwarded; (4) on stop, **evicts** the weights again (evict-immediately-after-use — leanest disk, re-pulls each cold start).

**The manifest** `etc/copyback-models.txt` is the eviction guard: one absolute weight path per line. **Keep-local paths are deliberately absent** so they can never be evicted — the resident's GGUFs under `~/ds4/gguf` and `~/entrpi-gguf` (removed from the manifest 2026-08-13, when it became clear a copy-back launch would have evicted the engine-rollback weights), the `qwen3.6-35b-a3b-vision` weights, and the z-lab DFlash drafter. **Anything promoted to resident must be taken off this list in the same change.**

**Archive layout** (`codeserver:~/llm-weights-archive/`):

```
hub/models--<org>--<name>   # HF-cache models → restore to ~/.cache/huggingface/hub/
qwopus/Qwopus3.6-27B-v2-int4-AutoRound
ornith/ornith-1.0-35b
ds4/gguf                    # ~85 GB — kept in the archive, but no longer
                            # copy-back-managed: ds4 is the resident since
                            # 2026-08-01 and its weights stay local
cosmos3-models/Cosmos3-Nano
```

**Operational notes:**

- `healthCheckTimeout` **must exceed** the pull+load time, or llama-swap kills the slot mid-download. It is `1800` (30 min) in the live config — raised from 1200 for the ds4 resident's cold start; `llama-swap.full.bak` still says 1200, which is enough for every copy-back lane.
- **New dependency:** dormant models require **codeserver online** to load — a failed pull exits non-zero and the slot won't start. The resident has no such dependency. Weights exist *only* on codeserver now (local copies were deleted after verification).
- The pull path uses SSH key auth to a bare host (no credentials in-repo). The codeserver address defaults to the LAN IP but is overridable via the **`COPYBACK_REMOTE`** env var (and `COPYBACK_ARCHIVE_ROOT` for the archive path) in `bin/copyback-launch.sh` — set it in the systemd env or launcher if you'd rather not hardcode internal topology.


## Runbook

```sh
# Service
sudo systemctl start|stop|restart|status llama-swap

# Gateway logs
tail -f ~/llm-stack/logs/llama-swap.log
tail -f ~/llm-stack/logs/llama-swap.err

# Resident slot (route spark-code-vision) — since 2026-12-24 23:16 (§56, a trial):
# Mistral 5 Nano on spark.cu v10-lossless, a plain process on 127.0.0.1:8001 (no
# auth), 8 slots, kept alive by bin/sparkcu-nano-supervisor.sh. llama-swap only
# proxies to it; bin/hold-sparkcu-nano.sh (the llama-swap cmd) starts the
# supervisor when it is not running.
tail -f ~/llm-stack/logs/sparkcu-nano.log           # supervisor + engine log
grep 'supervisor' ~/llm-stack/logs/sparkcu-nano.log | tail   # starts, exits, memory kills
curl -s http://127.0.0.1:8001/health                # {"status":"ok","ready":true,"model":"nemochonk"}
grep -E 'MemAvailable' /proc/meminfo                # 38 GiB after load, 27 lowest seen; supervisor kills at 6
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader   # 79.6 GiB ready, 90 GiB after a night
journalctl -k --since -1h | grep -c NV_ERR_NO_MEMORY # 0 so far on this lane
# Restart the engine only (route down ~45 s; the supervisor starts it again):
pkill -TERM -f 'spark.cu-v10.1/build/spark-cu'
# Change slots / KV pool / max-seq: edit the export line in
# bin/sparkcu-nano-supervisor.sh, then restart BOTH (a running supervisor keeps
# its old environment):
pkill -f sparkcu-nano-supervisor.sh; pkill -TERM -f 'spark.cu-v10.1/build/spark-cu'
# ...wait for the engine to exit, then:
setsid nohup ~/llm-stack/bin/sparkcu-nano-supervisor.sh >/dev/null 2>&1 < /dev/null &
# New engine binary: build in its own directory, swap with the engine stopped.
(cd ~/spark.cu-v10.1 && make -j6 BUILD_DIR=build-x spark-cu)     # ~6 min, fine beside the live engine
# Live build: v10.1 @824d35f in ~/spark.cu-v10.1 + patches/sparkcu-v10.1-824d35f-local.patch.
# Fallback: the v10.0.2 build in ~/spark.cu-v10 (three local patches,
# patches/sparkcu-v10-dd84c5d-local.patch) — set DIR back in the supervisor and
# restart the supervisor. A new upstream version: git worktree add ~/spark.cu-vX <tag>
# from ~/spark.cu-v10, apply the patch, make, point DIR at it.
# What the traffic looks like (fields added to meta.json on 12-24):
#   cached_tokens vs prompt_tokens, ttft_s, session_id, turn, images_total,
#   images_omitted, in_flight_at_arrival. A failed prefill is a 200 with an
#   empty answer: grep -l '"error"' logs/proxy/<date>/spark-code-vision/*.resp.txt
# Replay real requests against the lane (the check that found its gaps, §54-§56):
#   logs/proxy/<date>/spark-code-vision/*.req.json -> POST to 127.0.0.1:8001
#   with "model": "nemochonk"
# The proxy's image rewrite (images older than N replies become a text note, built
# for DeepSeek) is OFF by default in bin/log-proxy.py since 12-25; this engine
# caches images. For the DeepSeek lane set LOGPROXY_IMAGE_KEEP_TURNS=3. Code or
# setting changes take effect at: sudo systemctl restart log-proxy

# Dormant (copy-back) engines — a container exists only while that model is loaded.
# Names follow each launcher's --name (vllm-qwen-27b-int4-dflash, vllm-qwen-27b-fp8,
# vllm-nemotron-omni, ds4-server, …). List whatever is live with `docker ps`.

# State inspection
curl http://192.168.1.12:8080/running
curl http://192.168.1.12:8080/v1/models
docker ps --filter name=vllm- --filter name=llama- --filter name=ds4-

# Force-unload the current experiments-group model (residents are unaffected)
curl -X POST http://192.168.1.12:8080/unload

# Copy-back inspection: archive contents + which dormant weights are staged locally now
ssh 192.168.1.16 'du -sh ~/llm-weights-archive/*'
cat etc/copyback-models.txt   # the managed paths (at most one exists locally at a time)
```

### Roll the coding default back

```sh
# CURRENT STATE (since 2026-12-24 23:16, §56): the route serves Mistral 5 Nano on
# spark.cu v10-lossless (127.0.0.1:8001). THE ROLLBACK IS DeepSeek-V4.1-Flash-1214
# (§55): stopped on 12-24, nothing deleted but the container (its ./stop.sh
# removes it) — weights, Engram tables, image and recipe dir are on disk.
pkill -f sparkcu-nano-supervisor.sh; pkill -TERM -f 'spark.cu-v10.1/build/spark-cu'
# wait until MemAvailable is back above 110 GiB (DeepSeek needs 107.6), then:
cp config/llama-swap.yaml.bak.20261224-pre-sparkcu-v10 config/llama-swap.yaml
# llama-swap reloads, bin/hold-dsv41.sh runs the recipe's ./start.sh (1-8 min).
# DeepSeek has no cache past the first image: set LOGPROXY_IMAGE_KEEP_TURNS=3
# (default in bin/log-proxy.py) and sudo systemctl restart log-proxy.
# Then put §55's numbers back in deployed.yaml and the client guide (context
# 524288, 2 slots, reasoning_content only).
# The Qwen lanes named below were all DELETED on 2026-12-20; the text is history.
# Behind it sit the layers described below, written 2026-09-07 — read "the
# route serves" there as "the NVIDIA lane (§50) served":
# STATE AS OF 2026-09-07 (§50): the route serves production Flash-Next on
# NVIDIA's NVFP4 checkpoint (container qwen38-flash-next-one-spark). There is
# ONE rollback layer left — the blazux/RadixArk trial v2 lane (§48), weights +
# image on disk. Each step assumes the previous engine is STOPPED (two engines
# = host OOM hard-hang):
#   1. ~/qwen38-flash-next-one-spark/stop.sh
#   2. docker update --restart unless-stopped qwen38-flash-dgx-trial
#      && docker start qwen38-flash-dgx-trial        # ~12 min cold boot
#   3. config/llama-swap.yaml: cmd -> bin/hold-qwen38-flash-dgx.sh,
#      useModelName -> qwen3.8-flash-next (live-watched: this IS the deploy)
#   Client deltas: max 8 in flight, model "qwen3.8-flash-next" in responses,
#   tool parser qwen3_coder, 24-30 tok/s.
# Everything older — llama.cpp trial v1, the 27B vLLM prod (:9030), ds4-one-
# spark EXL3, the ds4/entrpi GGUF lanes — was DELETED 2026-09-07 together with
# its launchers (rollback-to-ds4.sh, restore-prod-ds4.sh, cutover-qwen38.sh,
# park-prod-ds4.sh, launch-ds4-*.sh, trial-qwen38-flash-next.sh, …). Reviving
# any of them is a re-download plus `git show` of the launcher, not a script.
# The tiers below date from the ds4 era (pre-2026-08-16) and sit BEHIND those
# steps. ⚠ Tiers 1–2 now ALSO need re-downloads: the ds4 + entrpi GGUFs were
# deleted 2026-08-27 (§47) — bin/dl-* scripts re-fetch them.

# TIER 1 — ENGINE ROLLBACK, one line, no download (Entrpi fork -> antirez mainline):
#   in config/llama-swap.yaml point the deepseek-v4-flash-0731 cmd: at
#   bin/launch-ds4-server.sh. Same weights (hard-linked GGUF), different binary.
#   Costs ~28% decode, gains 2.33x prefill and ~27s boot. The yaml edit IS the
#   cutover (live-watched, ~10 min bounce). See decisions §39/§40.
#   Each engine keeps its OWN --kv-disk-dir, so the prefix cache goes cold on
#   the switch and refills; that is expected, not a fault.
#
# TIER 2 — WEIGHTS ROLLBACK: bin/launch-ds4-server.sh.bak.20260801-preview
#   restores the pre-0731 preview quant, BUT that GGUF was evicted on 2026-08-02
#   — it is an ~87 GB re-download now, not a script swap.
#
# TIER 3 — LEAVE ds4 ENTIRELY (back to laguna): restore
#   config/llama-swap.yaml.bak.20260801-prelaguna-swap, swap the keepalive cron
#   back to bin/laguna-keepalive.sh, AND re-download poolside/Laguna-S-2.1-NVFP4
#   (67 GiB, revision 07614121 — deleted 2026-08-02). Budget ~1 h. The DFlash
#   drafter (4.2 GiB) is still cached. Know why you are doing it: laguna was
#   pulled for planning without committing to an action, not for speed (§36).
#
# TIER 4 — further back (dense Qwen 27B): repoint the gateway names at
#   qwen3.6-27b-int4-dflash. It is a copy-back model, so its first load pulls
#   ~18 GB from codeserver (~2 min) — pre-stage by hitting it once.
#
# WHERE to change route names: llama-swap v201 drops yaml aliases on
# -watch-config reload, so the authoritative alias->model map lives at the
# LiteLLM gateway (deployed.yaml on cockroach / 192.168.1.7), NOT in
# config/llama-swap.yaml. All six ds4-backed names are mapped there, each with
# its own price block — a route repointed at a different engine keeps the OLD
# price until you fix it (§38).
```

## LiteLLM integration

Points at the log-proxy on `:8079` so every request lands in `~/llm-stack/logs/proxy/{date}/{model}/`. `deployed.yaml` in this repo is a drop-in `model_list` for LiteLLM. Minimum per-entry:

```yaml
model_list:
  - model_name: qwen3.6-27b                       # what clients call (legacy alias)
    litellm_params:
      model: openai/deepseek-v4-flash-0731        # resolve the alias to the real key HERE
      api_base: http://192.168.1.12:8079/v1
      api_key: none
      timeout: 1200                               # ≥ cold-load + copy-back pull
      input_cost_per_token: 0.0000001             # price EVERY alias, not just the real key
      output_cost_per_token: 0.0000004            #   (§38 — an unpriced route reports $0)
litellm_settings:
  request_timeout: 1200
```

Client-side settings (context window, timeouts, in-flight limit, reasoning field, `max_tokens`) live in **[gateway-setup.md](gateway-setup.md)** — that page is written to be handed to an outside client or agent, so it carries no internal addresses, capacities, or procedures. Keep it that way when editing it. Internal callers use `http://192.168.1.12:8079/v1` directly; the same five settings apply.

**Key scopes are part of the contract — and `/v1/models` lies about the roster.** LiteLLM filters `GET /v1/models` by the calling key's `models` allowlist, so a client (or an agent debugging one) sees *its own scope*, not what the gateway serves. A key scoped to two routes reports two models at `<gateway-host>` while the gateway is exposing 17 — which reads exactly like "the canonical route isn't published," and isn't. Probe with an unscoped key before concluding a route is missing.

Consequently **every entry in a key's allowlist must be a route that can actually be served.** As of **2026-08-17 that is exactly one name**: `spark-code-vision`. The gateway's `model_list` was pruned from 18 routes to 1, and all 12 API keys were re-scoped to that single model, so the catalog, the allowlists, and the loaded engine now agree. Anything else returns HTTP 400 (`could not find suitable inference handler`).

> **Re-adding a route takes three edits, not one:** an entry in `deployed.yaml`'s `model_list`, the model actually loadable in `config/llama-swap.yaml`, **and** the name added to whichever keys should reach it. Miss the third and the client gets an auth-shaped error that looks nothing like a routing problem.

Audited and cleaned 2026-08-13: six keys carried dead routes (`qwen3.6-35b-a3b-vision`, dark since 07-22; `deepseek-v4-flash` retired 06-27; `deepseek-v4-pro`, which never existed; and the whole Qwen3.5/gemma/minimax generation). Audit with:

```sh
# on cockroach (.7) — flags allowlist entries that are not servable
curl -s -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  'http://127.0.0.1:4000/key/list?return_full_object=true&size=100' | jq -r \
  '.keys[] | select((.models // []) - ["deepseek-v4-flash-0731","deepseek-v4-flash-ds4","laguna-s-2.1","nemotron-3-puzzle-75b","qwen3.6-27b","qwen3.6-35b-a3b","all-team-models"] | length > 0) | "\(.key_alias): \(.models)"'
```

Back up before editing (`/key/list` → `infra/backups/`, `chmod 600`); `POST /key/update` accepts the hashed token from that listing, and `models` is **replaced**, not merged. Verify with a throwaway scoped key (`/key/generate` with `duration`, then `/key/delete`) rather than by asking a paying client to retry.

**Billing check after any gateway change:** query for rows with `spend = 0 AND prompt_tokens > 0`. Pricing silently vanished for two months (2026-06-01 → 08-03, backfilled +$60.04), and because six route names resolve to one engine, pricing only the real key reports $0 for every alias clients actually call ([decision §38](decisions.md#38-gateway-pricing-for-the-ds4-lane-the-silent-zero-spend-window-2026-08-03)). Never `docker restart litellm` on cockroach — its baked `--apply-only` command crash-loops; use `docker compose up -d --force-recreate litellm`.

The `openai/<key>` string in `litellm_params.model` must exactly match the key under `models:` in the active llama-swap config — that's how llama-swap routes and decides which backend to swap in. **Resolve aliases at this gateway layer** (map `qwen3.6-27b` → the real model name): llama-swap v201 drops yaml `aliases:` on `-watch-config` reload, so the LiteLLM `model_list` is the reliable place to pin them.


## Files

```
~/llm-stack/
├── config/
│   ├── llama-swap.yaml             # ACTIVE config — LOCKED MODE (resident only; live-watched = deploy)
│   └── llama-swap.full.bak         # full roster (resident + experiments groups) — restore to unlock
├── deployed.yaml                   # client contract + LiteLLM model_list + lane history (updated 2026-12-21)
├── patches/
│   ├── sparkcu-v10.1-824d35f-local.patch # RESIDENT (§56) — WebP decode, image-token cap 65,536
│   ├── sparkcu-v10-dd84c5d-local.patch # fallback build v10.0.2 — the same two plus prefix snapshots up to max-seq (upstream since v10.1)
│   ├── sparkcu-v6-37a7432-local.patch # history (§54, weights deleted) — WebP, image-token cap, image-aware prefix cache, usage, logging
│   ├── qwen38-flash-next-one-spark/   # PROD — our 5 GB10 fixes to the gitcommit90 recipe + the ngram_gather shim
│   ├── qwen38-flash-dgx/              # rollback lane — MADV_RANDOM patch for the blazux recipe (§48)
│   └── dflash2/                        # history — DFlash2 drafter patches for the deleted 27B lane (§45)
├── bin/
│   ├── launch-qwen38-flash-nvidia.sh   # RESIDENT — start the prod container (:8000, KV 16 GiB, arms the watchdog)
│   ├── hold-dsv41.sh                   # ROLLBACK (§55) — llama-swap cmd: start the DeepSeek container if it is not running, then sleep
│   ├── dl-dsv41-1214.sh                # download for the §55 lane (never run two at once)
│   ├── hold-sparkcu-nano.sh            # RESIDENT (§56) — llama-swap cmd: ensure the spark.cu supervisor, then sleep
│   ├── sparkcu-nano-supervisor.sh      # RESIDENT (§56) — keeps the spark.cu v10 engine alive on :8001 (8 slots), host-memory watchdog
│   ├── hold-nemochonk-nano.sh          # history (§53, container + weights deleted) — llama-swap cmd: ensure the nemochonk container + watchdog, then sleep
│   ├── hold-qwen38-flash-nvidia.sh     # llama-swap cmd for the route: ensure engine + watchdog, then sleep
│   ├── ab-flash-quality.py             # same-harness A/B: graded coding tasks, tool call, 64k needles, c=1/c=4
│   ├── smoke-qwen38.py                 # correctness smoke (template, thinking budget, tools, retrieval)
│   ├── trial-qwen38-flash-dgx.sh       # ROLLBACK lane — (re)create the blazux/RadixArk container (§48)
│   ├── hold-qwen38-flash-dgx.sh        # llama-swap cmd for the rollback lane
│   ├── eval-window-blocked.sh          # tombstone cmd: a retired route name fails loudly instead of spawning an engine
│   ├── dl-hf-repo-parallel.sh          # 8-connection HF fetcher (~28-30 MB/s; one connection is ~5)
│   ├── dl-hf-repo.sh                   # single-stream variant
│   ├── pardl.py                        # resumable parallel-range downloader
│   ├── gguf-head.py                    # dump GGUF metadata from a PARTIAL download
│   ├── copyback-launch.sh              # copy-back/dormant-tier wrapper: rsync weights from codeserver, run, evict
│   ├── mem-watchdog.sh                 # SIGKILL a runaway engine before it hard-hangs the box (manual/eval use)
│   ├── ds4-keepalive.sh, ds4-degraded-watchdog.sh, ds4-test-window.sh   # ds4-era cron/window tools — lane deleted 09-07, kept as reference
│   ├── probe-commits-to-action.py      # does the lane commit to an action, or plan forever? (why laguna was pulled)
│   ├── launch-vllm-laguna-s21-nvfp4{,-v2}.sh, smoke-laguna-v2.py   # retired default — Laguna (weights deleted 08-02)
│   ├── launch-vllm-35b-moe-nvfp4-colag.sh # PARKED — qwen 35B fast lane sized to co-reside with laguna (§34)
│   ├── launch-vllm-nemotron-puzzle-75b-mtp.sh # dark — weights deleted 08-02
│   ├── launch-vllm-qwen-fast.sh        # dark — 35B vision (unsloth NVFP4-Fast; weights deleted 09-07)
│   ├── launch-vllm-27b-int4-dflash.sh   # copy-back — Qwen3.6 rollback default (Intel INT4 + DFlash n=4)
│   ├── launch-vllm-35b-moe-nvfp4.sh     # copy-back — 35B MoE throughput (RedHatAI NVFP4 + MTP n=1)
│   ├── launch-llamacpp-35b-moe-vision.sh # alt vision impl (unsloth GGUF + mmproj, llama.cpp)
│   ├── launch-vllm-27b-nvidia-nvfp4{,-vision}.sh # copy-back — Qwen3.6 NVIDIA NVFP4 256k lane (+ vision twin)
│   ├── launch-vllm-27b-qwen-fp8.sh      # copy-back — was prod 2026-05-08 → 2026-05-17
│   ├── launch-vllm-qwopus-int4-dflash.sh # eval — Opus-distilled 27B (INT4 + DFlash)
│   ├── launch-ornith.sh                 # eval — Ornith-1.0-35B MoE (llama.cpp)
│   ├── launch-vllm-diffusiongemma-nvfp4.sh # eval — Google diffusion LLM
│   ├── launch-vllm-cosmos3-nano-omni.sh # eval — Cosmos3-Nano image/video generation
│   ├── launch-vllm-27b-{int4-autoround,sakamaki-mtp,dflash,nvfp4,clean-dflash}.sh, launch-vllm-qwen.sh   # retired Qwen3.6 variants
│   ├── launch-vllm-nemotron-omni.sh     # dormant — multimodal omni
│   ├── bench-{parallel,mixed,bigctx-concurrency,coding-realistic,coding-conc,deep,models,concurrency,concurrency-sweep,context-sweep,compare-deep,fresh-gen,concurrent-fresh}.py   # bench harnesses
│   ├── bench-multimodal-{smoke,large}.py # multimodal benches
│   ├── bench-qwen38-matrix.sh           # 27B-era matrix driver (lane deleted; reference)
│   ├── log-proxy.py                     # systemd-managed; on :8079 in-path of LiteLLM → llama-swap
│   ├── stack-{api,status,tui}           # cockpit / metrics
│   └── traffic-tui                      # rich TUI for proxy traffic
├── systemd/
│   ├── llama-swap.service               # main unit (ExecStartPre/Post cleanup hooks)
│   ├── llama-swap.service.d/
│   │   └── watch-config.conf            # drop-in: enables -watch-config
│   ├── log-proxy.service                # systemd-managed log-proxy
│   └── stack-api.service                # systemd-managed stack-api
├── etc/
│   ├── qwen3.6-chat-template-froggeric.jinja  # chat template used by Qwen3.6 entries
│   └── copyback-models.txt                    # copy-back eviction manifest (dormant weight paths)
├── docs/
│   ├── gateway-setup.md                 # CONSUMER-FACING client setup (no infra detail — safe to share)
│   ├── models.md                        # full model matrix + per-launcher details
│   ├── operations.md                    # this file
│   ├── decisions.md                     # decision log (§1–§48)
│   ├── benchmarks.md                    # bench tooling + historical archive
│   ├── qwen3.6-27b-dflash.md            # deep DFlash writeup
│   └── deepseek-v4-flash.md             # ds4 deep writeup
├── venv/                                # python + huggingface_hub + hf_transfer
├── logs/
│   ├── llama-swap.{log,err}             # gateway std{out,err} (resident engine's stdout lands here too)
│   ├── ds4-keepalive.log                # engine-gone watchdog
│   ├── ds4-degraded-watchdog.{log,state} # up-but-refusing watchdog (state = last counter snapshot)
│   ├── ds4-0731-window-<stamp>/         # unattended eval-window output (smoke + bench)
│   ├── proxy/{date}/{model}/            # per-request triples from log-proxy
│   ├── bench-deep-latest.json           # symlink to latest deep bench
│   └── bench-*.json                     # timestamped runs
├── AGENTS.md                            # agent entry point — what to read per task, hard rules
└── README.md                            # front door — architecture, highlights, quickstart

~/bin/llama-swap                                            # gateway binary
/etc/systemd/system/llama-swap.service                      # main unit
/etc/systemd/system/llama-swap.service.d/watch-config.conf  # hot-reload drop-in
~/.cache/huggingface/hub/                                   # model weights
~/.cache/huggingface/token                                  # HF auth, chmod 600
```

## Troubleshooting

| Symptom | Root cause | Fix |
|---|---|---|
| Gateway down after reboot | Service not enabled | `sudo systemctl enable llama-swap` |
| **Resident answers `/v1/models` but every real request 503s in ~50 ms** | ds4 memory floor latched: demand-mapped KV slabs grew until `MemAvailable` fell under `--mem-floor-gb`, so deep admissions are unfundable and bounce to the 64 k deep-serial guard (§41) | `bin/ds4-degraded-watchdog.sh` (cron `*/2`) reloads the lane automatically — ~20 s, prefix cache survives. Confirm with `ds4_requests_total{outcome="refused_deep_serial"}` rising while `{outcome="completed"}` stays flat. **Never "fix" this by raising `--ctx`** |
| Resident vanished (crash, power cycle) | Engine died; the `on_startup` preload only covers service start | `bin/ds4-keepalive.sh` (cron `*/5`) pokes llama-swap to relaunch. Cold start ~10 min — the keepalive request carries a 1500 s timeout so a real customer doesn't pay for it |
| Box hard-hung, needs a power cycle | Host OOM — an engine's *real* footprint exceeded its planned one (§37: upstream ds4's host-registration fallback made a device-side copy and doubled a planned 93.9 GiB) | No remote recovery exists — prevention only. Keep `--mem-floor-gb`, run `bin/mem-watchdog.sh` during evals, and **park prod** (`bin/park-prod-ds4.sh`) before loading anything large: a cleared `on_startup` preload is why the box came back cleanly last time |
| Resident has no `docker logs` | It's a native binary (ds4), not a container | Its stdout/stderr go to `logs/llama-swap.log`; state via `curl :9010/v1/models` and `:9010/metrics` |
| Engine "up" but tokens frozen (`/health` still 200, requests hang) | vLLM engine-core deadlock — seen with DFlash drafter + `max-num-seqs 8` under real traffic (§34) | `docker rm -f vllm-laguna-s21` (llama-swap relaunches via preload/cron). Detect with a stall watchdog: `generation_tokens_total` unchanged for minutes while `num_requests_running > 0`. Keep `LAG_SEQS ≤ 4` with the drafter |
| Co-resident engines won't both load | Insufficient GPU memory | Lower `--gpu-memory-utilization` on one engine; verify with `nvidia-smi --query-compute-apps` |
| A heavy dormant model OOMs on cold start | The resident is holding ~86 GB of 121 GB | The `experiments` group is swap-exclusive vs itself but **not** vs the resident — anything over ~30 GB will not fit beside it. Park the resident (`bin/park-prod-ds4.sh`) rather than racing it; do **not** rely on the eval model's own guard |
| Dormant model won't load, `pull failed` in logs | codeserver (`192.168.1.16`) unreachable, or SSH key not loaded | `ssh 192.168.1.16 true` to check; dormant models require codeserver online. Residents are unaffected |
| Dormant model load times out | Pull + engine load exceeded `healthCheckTimeout` | Raise `healthCheckTimeout` in `llama-swap.yaml` (live config is 1800 s); the biggest copy-back pull is ~20 GB / ~3 min, but a cold vLLM load can add 10 min |
| Local disk fills despite offload | A SIGKILL'd dormant model left stale weights | Next managed launch self-evicts them; or `rm -rf` the stale path from `etc/copyback-models.txt` manually |
| Both engines decode at half-speed | Single-GPU SM contention from concurrent compute | Expected — serialize the workload if sustained dual-engine load matters |
| `kv_cache_dtype not supported` on FLASH_ATTN | Backend doesn't support fp8 KV in this image | Use `--kv-cache-dtype auto` (bf16) — or switch to FLASHINFER backend |
| INT4+DFlash hangs at CUDA-graph capture | FULL graph mode + INT4-GPTQ + DFlash | Force `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'` |
| 502 with `upstream command exited prematurely` | Orphan container holds port / VRAM | `docker rm -f vllm-<name>`; systemd unit handles via `ExecStartPre` |
| SIGKILL leaves orphan container | llama-swap's `healthCheckTimeout` kill doesn't trigger service cleanup | `docker rm -f <name>` manually; bump `healthCheckTimeout` |
| CUDA OOM on backend start | Previous container still resident | same as above; verify with `docker ps` |
| 122B NVFP4 fails with `Free memory ... less than desired GPU memory utilization` | Residual memory from prior models on unified memory | Lower `--gpu-memory-utilization` to 0.80 |
| Cold load 5× slower than expected | Default mmap path on Spark | ensure `--no-mmap` (llama.cpp) or `--load-format fastsafetensors` (vLLM) |
| 502 on first call, fine after | Model still loading | wait; watch `docker logs` for startup complete |
| `AssertionError: In Mamba cache align mode` | Qwen3.5 / Nemotron-Omni + prefix caching needs larger batch | `--max-num-batched-tokens 8192` |
| `PlaceholderModule should not be used` (audio path) | vLLM cached the missing-module placeholder before `av`/`soundfile` were installed | Rebuild the omni image with deps baked in — hot-install + restart isn't enough |
| `TimeoutError: VLLM_ENGINE_READY_TIMEOUT_S` | 600 s default too short for large models | `-e VLLM_ENGINE_READY_TIMEOUT_S=1800` |
| `ValueError: Tokenizer class TokenizersBackend` | Repo exported on transformers v5 | patch cached `tokenizer_config.json` to `"Qwen2TokenizerFast"` (see decision log §19) |
| Vision / audio missing on omni | vLLM's media path needs `av` / `soundfile` at import time | Use the custom `cu130-nightly-omni` image (decision log §29) |
| Flood of `Skipping tactic` / `Failed to initialize cutlass` | FlashInfer MoE autotuner on GB10 | expected, non-fatal — use `--moe-backend flashinfer_cutlass` to skip |
