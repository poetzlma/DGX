# Handoff, 2026-12-20 evening: spark.cu trial done, DeepSeek one-Spark trial in preparation

Written 21:55. Pick up from "Next steps" below.

> **Superseded 2026-12-21 (decisions §54).** spark.cu **v6** was A/B'd and put on
> the route that morning; the "not deployed" result below is about the v4 build.
> The DeepSeek trial was **parked** by the operator and its download stopped: it
> had livelocked overnight (two `curl` workers per file after the 21:50 relaunch,
> 78 restarts, pack at 15 of 117 GB; Engram shards at 110 of 203 GB, resumable).
> Before resuming, make sure no old `dl-hf-repo-parallel.sh` workers are alive.
> `nemochonk` is now the stopped rollback container, not the live lane.

> **Closed 2026-12-21 evening (decisions §55).** The DeepSeek trial was resumed and
> put on the route; both Mistral lanes and their weights were deleted. This file is
> history: `nemochonk` no longer exists and the steps below are done.

## State right now

- **Route `spark-code-vision`: live** on Mistral 5 Nano, container `nemochonk` (127.0.0.1:8000), watchdog
  `memwatch.sh nemochonk` armed, 29 GiB MemAvailable, 0 NVRM errors. It was down 19:38-21:11 for the spark.cu trial.
- **No local fallback exists any more.** All Qwen lanes were deleted today on the operator's instruction
  (NVIDIA §50 checkpoint, RadixArk/blazux cache, hibrid48 §52 recipe dir + container + image, the old one-spark and
  dgx-trial containers/images). `~/qwen38-flash-next-single-spark/files/memwatch.sh` was kept: nemochonk's hold
  script uses it. `docs/decisions.md`, `AGENTS.md` and `config/llama-swap.yaml` comments still name those lanes as
  rollbacks: stale, not yet fixed.
- **Running detached (survive the session):**
  - `bin/dl-dsv41-1214.sh` -> log `logs/dsv41/download.log`. Pack (117 GB) to
    `~/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`, Engram shards 47+48 (203 GB, revision `1589ebaa`) to
    `~/models/hf/DeepSeek-V4.1-Flash-1214`. ~26-32 MB/s, expect done around 00:30-01:00. Resumable: re-run the
    script until it prints `DSV41 DOWNLOAD COMPLETE`.
  - `scripts/prepare-tp1.sh` in `~/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` -> log `logs/dsv41/prepare-build.log`.
    Pulls `nvcr.io/nvidia/pytorch:26.07-py3` and builds the TensorFold engine image. Started with
    `MODEL_DIR=/nonexistent-until-download-done` so it stops on purpose at the weights step ("MODEL_DIR is missing").
- **Disk:** 595 G free at 21:50, before the download (-320 GB).
- **Uncommitted in this repo:** `bin/ab-flash-quality.py` (new `AB_EFFORT`), `bin/trial-sparkcu*.sh`,
  `bin/dl-dsv41-1214.sh`, this file.

## spark.cu A/B result (finished, not deployed)

andginja/spark.cu @dfad3e2, built at `~/spark.cu`. One run each. Raw results: `logs/sparkcu-ab/`,
`logs/ab-flash-*-20261220-*.json`.

| | Our suite | GSM8K first 200 | Code c=1 | c=4 agg | 69k cold prefill |
|---|---|---|---|---|---|
| nemochonk vLLM lane | 8/8 | 193 | 73 tok/s | 156.5 | 23.0 s |
| spark.cu `lossless` | 8/8 | 193 | 83 | 126.5 | 65.4 s |
| spark.cu `v4-zerofile` | 8/8 | 190 | 90 | 165.1 | 64.3 s |
| spark.cu `v4-crown99` | 7/8 | 194 | 95 | 170.3 | 65.4 s |
| spark.cu `v4-turbo` | 6/8 | 190 | 103 | 181.5 | 63.8 s |

- `v4-turbo` failures were real breakdowns (repetition loop, ran to the token cap, refused a 35k needle prompt).
  `v4-crown99`'s one failure was a defensible reading of an ambiguous prompt.
- All profiles: about 3x slower on cold long prompts; `/v1/messages` returns 200 on context overflow; no
  `/v1/responses`; no auth. `v4-zerofile` left only 15 GiB MemAvailable.
- Trial weights deleted. Harness note: `ab-flash-quality.py` double-counts thinking chars on engines that emit
  both `reasoning` and `reasoning_content`.
- Open idea from this: try `MTP=2` on the nemochonk lane (one setting in the recipe `start.sh`, costs a container
  re-create = ~8.5 min first boot).

Also desk-checked and dropped: sxuff/mistral5-flash-single-spark (base commits not public, 109 GiB loaded,
~31 tok/s claimed).

## DeepSeek-V4.1-Flash-1214 on one Spark (Mia-AiLab recipe): plan

Recipe `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` @b08c320, engine TensorFold @83b5b7f1 + 102 patches,
port 8888, container name `dsv41-1017-exl3-tf`. Pack = experts at 1.55 bpw, 107.6 GiB loaded. MIT licence.

**Operator decisions already given (2026-12-20):** no A/B, just try to run it; attempt the reduced boot at a
~5-6 GiB memory margin, accepting that a hang needs a power cycle.

**Why reduced:** the full recipe expects a headless box, the `spark-attic` daemon (+2 GiB display carveout) and
`vm.watermark_boost_factor=0`. This box is on `graphical.target` with GDM, has no spark-attic, the sysctl is
15000, and the agent has no sudo. `kho=off` is already on the kernel command line.

**`scripts/local.sh` (already written):** `HOST=127.0.0.1`, `AUTO_DOWNLOAD=0`, `DRAFTS=0`, `VISION=0`,
`CONTEXT=524288`, `POOL_TOKENS=524288`. Expect ~29 tok/s c=1. The recipe's own watchdog (`memguard`) kills the
container at 1.5 GiB MemAvailable.

**Not vetted:** the 102 engine patches, the base image. The Dockerfile was read: every fetch is pinned by hash.

**Known open issues upstream:** thinking can loop on one sentence until the token cap (#7); a GPU fault on the
first tool request after a retrieval (#6); HTTP 500 on some long prompts (#1); tool names over 64 chars rejected
(#10). An independent reproduction (#11) confirms 38 tok/s c=1 / 82 agg c=4 with 5.4 GiB free on a dedicated
headless box in the full configuration.

## Next steps

1. Check `logs/dsv41/download.log` ends with `DSV41 DOWNLOAD COMPLETE`; if not, re-run `bin/dl-dsv41-1214.sh`.
2. **Verify the files before use.** One pack file (`routed-15.safetensors`) was restarted after the downloader
   found it oversized when the job was relaunched. Run `sha256sum -c --quiet SHA256SUMS` in the pack dir and
   compare the two Engram shards against `external_engram.sha256` in the pack.
3. Check `logs/dsv41/prepare-build.log`: the image build should have ended at "MODEL_DIR is missing". If the
   build itself failed, fix that first.
4. Run `./scripts/prepare-tp1.sh` (no MODEL_DIR override): packs the Engram tables (+189 GiB into
   `~/.cache/dsv41-tensorfold/`) and builds the runtime assets. Unknown whether the asset step needs the GPU; if it
   does, stop nemochonk first. Afterwards the raw shards in `~/models/hf/DeepSeek-V4.1-Flash-1214` can be deleted.
5. Wait for an idle lane, then `docker stop -t 60 nemochonk` (route down). Do NOT `docker rm` it.
6. `./start.sh` in the recipe dir. Watch `journalctl -k | grep NV_ERR_NO_MEMORY` and MemAvailable through the
   load. If it refuses with `PoolDoesNotFit` or the guard fires, the remaining levers need sudo: headless mode +
   reboot, spark-attic, `vm.watermark_boost_factor=0`.
7. Smoke test on 127.0.0.1:8888 (chat, tool call, a long prompt), then `bin/ab-flash-quality.py` for a first look.
8. To go back: `./stop.sh` in the recipe dir, wait for memory to free, `docker start nemochonk`, re-arm
   `memwatch.sh nemochonk 6` if it is not running, check `curl 127.0.0.1:8000/v1/models`.
9. If it stays: wire it into `config/llama-swap.yaml` (live-watched) and `deployed.yaml`, and fix the stale
   rollback text in `docs/decisions.md` / `AGENTS.md`.
