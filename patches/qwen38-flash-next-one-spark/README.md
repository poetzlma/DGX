# Qwen3.8-Flash-Next one-Spark recipe — our delta (2026-09-07)

Upstream: [gitcommit90/qwen38-flash-next-nvfp4-one-spark](https://github.com/gitcommit90/qwen38-flash-next-nvfp4-one-spark)
@ `9ac6b8e` (Apache-2.0). Local clone with these commits applied: `~/qwen38-flash-next-one-spark`.
The recipe serves `nvidia/Qwen3.8-Flash-Next-NVFP4` @ `fab0aecb` on vLLM nightly `8a728663`
with dense side layers cast to FP8 at load, native MTP K=3, prefix caching and a disk-streamed
PLE table. As published it neither built nor booted on a GB10 — decisions §50 has the story.

| patch | what | why |
|---|---|---|
| 0001 | `Dockerfile`: `CPATH`/`LIBRARY_PATH` → `dist-packages/nvidia/cu13/{include,lib}`; drop the `\|\| true` that swallowed a failed `pip install` | the nightly base ships CUDA 13 as pip wheels, so `cusparse.h` is not under `/usr/local/cuda`; attempt 1 "succeeded" without the extension |
| 0002 | `runtime/ngram_gather/`: CPU-only `exllamav3_ext` shim exposing only `ngram_gather_cpu` (verbatim from ExLlamaV3 `ngram.cu`, MIT) | full ExLlamaV3 @e648f1a does not compile on aarch64 (`__builtin_cpu_supports` in `avx2_target.cpp`); the overlay imports exactly this one function |
| 0003 | self-test imports `torch` before the extension | `libc10.so` is only findable after torch loads |
| 0004 | `runtime/overlays/mtp/mtp.py`: dispatch `FP8_PB_WO` as well as `FP8_BLOCK_SCALES` | the nightly renames the drafter experts' algo when the draft quant config is built, so the overlay's fix never fired → BF16 drafter → `w2_weight_scale_inv` crash at load |
| 0005 | `start.sh`: `docker run -d --restart unless-stopped` + rotated json logs instead of `--rm` | survive reboots via docker.service (no user-systemd linger here) |

Copies of the shim source (`ngram_gather.cpp`, `setup.py`) sit next to the patches. Rebuild:
`cd ~/qwen38-flash-next-one-spark && ./build.sh` (image `qwen38-flash-next-one-spark:8a728663-k3`,
~2 min on cached layers). Launch through `bin/launch-qwen38-flash-nvidia.sh`, not the recipe's
`start.sh` directly — the wrapper carries `PORT=8000`, `KV_GIB=16` (recipe: 28; 24 and 20 were
killed by the host-memory watchdog on this box) and starts the watchdog.
