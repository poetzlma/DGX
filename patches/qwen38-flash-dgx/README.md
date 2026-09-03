# qwen38-flash-dgx — local patches on top of blazux/qwen3.8-Flash-DGX

Image `qwen38-flash-dgx` (the §48 trial engine on the `qwen3.8-27b` route) is
built from a clone of https://github.com/blazux/qwen3.8-Flash-DGX at commit
`209646c` (`~/qwen3.8-Flash-DGX`) with the patch below applied. The Dockerfile
starts from `vllm/vllm-openai:qwen38-flash-next` pinned by digest
(`fc120ece…`) and layers the recipe's own .py patches; ours is one more.

| File | What |
|---|---|
| `ple-mmap-madv-random.patch` | `src/vllm_ple_mmap.py`: `madvise(MADV_RANDOM)` on every PLE table shard after `np.memmap`. Without it each 160 B row fault pulled the readahead window — 82 KiB/row, 12 GiB of NVMe reads per 300-token answer, decode 16 t/s instead of 25–30, prefill 420 t/s instead of ~1800 ([§48](../../docs/decisions.md#48-flash-next-moves-to-patched-vllm--madvisemadv_random-on-the-ple-mmap-is-the-whole-speedup-2026-09-02)). `VLLM_PLE_MMAP_RANDOM=0` restores stock behaviour. |

Rebuild (≈1 min — it is a .py overlay on the official image, not a vLLM build):

```sh
cd ~/qwen3.8-Flash-DGX
git checkout 209646c
git apply ~/llm-stack/patches/qwen38-flash-dgx/ple-mmap-madv-random.patch
docker build -t qwen38-flash-dgx .
# then relaunch: ~/llm-stack/bin/trial-qwen38-flash-dgx.sh  (docker rm the old
# container first; the script refuses while another big engine is up)
```

Live image as of 2026-09-02: `d5d3528f10db`. Not yet upstreamed — it should be.
