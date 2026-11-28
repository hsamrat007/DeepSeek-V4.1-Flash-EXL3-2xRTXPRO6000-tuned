# DeepSeek-V4.1-Flash EXL3 on 2× RTX PRO 6000: tuned for concurrency

A drop-in overlay for [Diffbot's DeepSeek-V4.1-Flash EXL3 3-bit recipe](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000)
(vLLM, tensor parallel 2, CPU expert mode). It keeps Diffbot's weights, Docker image and serve script, changes 8 files, adds
2 new ones, and ships a tuned config. Same model, same accuracy, more tokens per second, and up to 32 requests at once
instead of 8.

Total decode throughput with code prompts (512-token answers) on the same machine:

| Concurrent requests | Diffbot defaults, CPU mode¹ | This overlay | Change |
|---:|---:|---:|---:|
| 1 | 254 tok/s | 282 tok/s | +11% |
| 4 | 532 | 645 | +21% |
| 8 | 736 | 937 | +27% |
| 16 | 253 | 1,198 | 4.7× |
| 32 | 325 | 1,450 | 4.5× |

¹ Measured with `MAX_NUM_SEQS` raised from the recipe's 8 to 32 so that more than 8 streams run at all. At the default of 8,
extra requests wait in the queue; with 32 allowed, the stock settings collapse above 8 streams (120-325 tok/s).

Accuracy is unchanged: GSM8K-200 197 and 196 (the recipe's published gate is 197/200), HumanEval 160 and 161 of 164,
needle-in-a-haystack found at 100K, 250K and 448K tokens, tool calls and image input pass. Full numbers, method and raw logs:
[results/RESULTS.md](results/RESULTS.md).

Measured on: 2× RTX PRO 6000 Blackwell Server Edition (96 GB, PCIe), AMD EPYC 9B45 (48 cores / 96 threads), 354 GB RAM,
42 cores in the two CPU expert pools (~300 GB/s measured host-RAM read). Diffbot's reference host is a 96-core Threadripper
PRO; the gains here come mostly from removing CPU-pool and scheduling bottlenecks, so expect different numbers on other CPUs.

This project is not affiliated with Diffbot or DeepSeek.

## What changed and why

Profiling showed where time went at each load; every change below fixes one measured bottleneck. Each is behind its own
switch (all off in the recipe's defaults); `config/tuned.env` turns them on.

**CPU expert pool**
- **Cost-weighted work split** (`EXL3_CPU_EXPERTS_ROWCOST=50`, `cpuexp/cpuexp_rt.cpp`). Each pool thread got the same number
  of weight bytes, but an expert used by several tokens costs more per byte than a one-token expert, so the threads holding
  the busy experts set the pace (thread skew was 430-580 µs of a 600-790 µs phase). Thread boundaries now split the summed
  cost. CPU job time, measured offline on synthetic decode jobs: 4 streams 339 → 299 µs, 16 streams 879 → 611 µs (-30%),
  32 streams 2,258 → 1,314 µs (-42%). Results equal the old split to 5e-6 relative (float summation order).
- **fp16 results** (`EXL3_CPU_EXPERTS_RES16=1`, `cpuexp_rt.cpp` + `cpuexp/cpuexp_gpu.cu`). The pool's result rows cross PCIe
  as fp16 (clamped to ±65504) instead of fp32, halving the bytes the GPU's combine kernel waits on.

**Concurrency**
- **32 sequences** (`MAX_NUM_SEQS=32`, graph capture sizes to 128 tokens, larger flat-MoE and CPU-pool token limits, a 960-slot
  VRAM cache for host experts).
- **Dead padding rows** (`DS41_PAD_DEAD=1`, `patches/vllm/dspark/n216_hooks.py`). Decode CUDA graphs exist only for some batch
  sizes, so smaller batches are padded. The padding rows carried stale inputs and routed to random experts, many of them on the
  CPU pool: 9 requests padded to a 12-request graph decoded at ~59 ms/step against ~44 ms for 12 real requests. Padding rows
  are now marked dead with the recipe's own dead-row gate and skip the experts. Real rows are untouched.

**Speculative decoding**
- **Draft length by load** (`SPEC_SCHEDULE`, `serve/serve.sh`): vLLM's `num_speculative_tokens_per_batch_size`. Sweeps picked
  7 draft tokens at 1-4 running requests, 5 at 5-8 and 3 at 9-32.
- **Graph lookup fix** (`DS41_DYNSD_GRAPHS=1`, `patches/vllm/sitecustomize.py`). With a draft schedule, vLLM's graph lookup has
  gaps (e.g. 9 requests at k=3 ran without CUDA graphs) and captures graphs no tier can use. The hook keeps only usable graphs
  and rebuilds the lookup per tier. Every batch size 1-32 then replays a FULL graph (`tests/test_dynsd_graphs.py`).
- **Draft only what is verified** (`DS41_DSPARK_TIERS=1`, `patches/vllm/dspark/speculator.py`). The DSpark drafter always
  drafted the maximum and the runner dropped the tail. Now each draft length has its own drafter graphs.
- **Long-context switch** (`DS41_SD_LONG_CTX=32000`, `DS41_SD_LONG_TABLE`). Long drafts cost at long context: four 46K-token
  streams fell from 501 to 456 tok/s with k=7. When running requests average more than 32K tokens, 2-8 requests use the
  table's shorter drafts (499.5 tok/s).

**Dense layers**
- **One-pass FP8 GEMV** (`DS41_DENSE_PY=.../sm120_dense3.py`, new Triton kernel `_gemvx_kernel`). All rows in one program, and
  the split-K reduction fused in: the last program of each output tile sums the partial results in fixed order and re-arms a
  per-stream counter, so no separate reduce kernel. Used only for the 13 (shape, row count) entries where it measured at least
  3% faster (`kernels/sm120_dense3_table.json`): 4-14% faster at 1-16 rows, up to 1.5× at 112-128 rows. Outputs match the
  recipe's kernel within one bf16 rounding step and are deterministic across replays.
- **Row limits**: GEMV up to 128 rows for the dense layers and the grouped `wo_a` projection (`DS41_DENSE_GEMV_MAX`,
  `DS41_WOA_GEMV_MAX`), 64-row chunks for the lm_head (`DS41_DENSE_SPLIT_ROWS`, `DS41_LMHEAD_GEMV_MAX`).

**Host**
- `systemd/pin-host-threads.sh` pins vLLM's EngineCore and API server off the CPU pool cores once the server is up. Left
  unpinned they can land on a pool core and stall that pool's barrier.

How much each step added, and the A/B of the kernel changes, is in [results/RESULTS.md](results/RESULTS.md).

## Install

**Shortcut: the full pack.** [hsam007/DeepSeek-V4.1-Flash-EXL3-2xRTXPRO6000-tuned](https://huggingface.co/hsam007/DeepSeek-V4.1-Flash-EXL3-2xRTXPRO6000-tuned)
on Hugging Face holds Diffbot's complete pack (weights copied unchanged from `df0e545f`, SHA-256 identical) with this overlay
already applied to `recipe/`. Download it, build the image, kernels and CPU runtime, and serve with `config/tuned.env`; its
model card has the commands. The steps below are for a Diffbot pack you already have.

You need Diffbot's pack, its image and its kernels first, exactly as their README describes. This overlay changes nothing in
the image.

```bash
# 1. Diffbot's pack (weights + recipe/) at the revision this overlay was built on
hf download diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000 --revision df0e545faadd14f8becaee09334b40870a8de141 \
   --local-dir /srv/dsv41/models/DeepSeek-V4.1-Flash-1017-EXL3-3bpw
cd /srv/dsv41/models/DeepSeek-V4.1-Flash-1017-EXL3-3bpw/recipe
bash docker/build.sh            # serving image dsv41-flash-1017-exl3-3bpw-sm120
bash kernels/build.sh           # recipe kernels, about 6 minutes

# 2. this overlay: checks the 8 files it replaces, keeps *.pre-tuned backups, rebuilds the CPU runtime in the image
git clone https://github.com/hsamrat007/DeepSeek-V4.1-Flash-EXL3-2xRTXPRO6000-tuned
cd DeepSeek-V4.1-Flash-EXL3-2xRTXPRO6000-tuned
./install.sh /srv/dsv41/models/DeepSeek-V4.1-Flash-1017-EXL3-3bpw/recipe
bash /srv/dsv41/models/DeepSeek-V4.1-Flash-1017-EXL3-3bpw/recipe/cpuexp/check_host.sh   # is this CPU a fit (AVX-512, cores, bandwidth)?

# 3. serve
sudo mkdir -p /etc/dsv41 && sudo cp config/tuned.env /etc/dsv41/service.env   # edit PACK, CACHE_DIR, API_KEY, CONTAINER_MEM
set -a; . /etc/dsv41/service.env; set +a
bash $PACK/recipe/serve/serve.sh    # OpenAI-compatible API on 127.0.0.1:8000, model deepseek-v4.1-flash; boot ~15 min
```

`install.sh` stops before changing anything if a file it replaces is not Diffbot's `df0e545f` version; for another revision,
apply `diffs/*.diff` by hand (`patch -p2` from the pack folder). `./uninstall.sh <recipe>` restores the originals.

### Run it as a service

```bash
sudo cp systemd/deepseek-v41-exl3.service /etc/systemd/system/      # set User= and the pack path in it
sudo mkdir -p /etc/systemd/system/deepseek-v41-exl3.service.d
sudo cp systemd/pin.conf /etc/systemd/system/deepseek-v41-exl3.service.d/
sudo install -m 755 systemd/pin-host-threads.sh /usr/local/sbin/
sudo systemctl daemon-reload && sudo systemctl enable --now deepseek-v41-exl3
```

`tools/boot_or_revert.sh <known-good env>` watches a restart and puts a known-good env file back if the engine fails to start.

## Live tuning

The draft length per batch size and the draft-row skip thresholds can be changed on a running server, without the ~15-minute
restart. Write a file into `CACHE_DIR` on the host (the container's `/root/.cache`):

```bash
echo "1:7,2:7,3:5,4:5" > $CACHE_DIR/ds41_sd_override.txt    # requests:draft length, up to DS41_LIVE_SD_UPTO (8) requests
echo "1:0.1,2:0.2"     > $CACHE_DIR/ds41_n216_alpha.txt     # requests:skip threshold
echo reset             > $CACHE_DIR/ds41_sd_override.txt    # back to the boot schedule
```

Draft lengths must be ones the boot schedule uses (7, 5 or 3 with `tuned.env`). The scheduler re-reads the file every 64 steps
and logs `[ds41-live-sd]`; the alpha file is re-read every 200 steps (`[n216] live alpha B`). `tools/live_sweep.py` writes the
files, waits for the log line and benchmarks each setting; that is how the schedule in `tuned.env` was picked.

## Tried and not used

- **GPU reading host experts over PCIe** alongside the CPU pool (`experiments/hyb_append.py`): the GPU takes ~430 µs per host
  expert (~15 GB/s per 8 SMs) against ~80 µs on the CPU pool, and it takes SMs from the main MoE kernel.
- **Programmatic dependent launch** for the dense GEMV (`experiments/test_pdl_gemv.py`): about 1%.
- **More threads in the mHC pre-norm kernel** (`experiments/test_mhc.py`): no gain.
- **Retuning the GEMV for back-to-back layer execution** (`tools/chain_tune.py`): 1-3%.
- **A single 64-row MMA variant of the new GEMV** at 32-64 rows: 0-13% slower than the recipe's two-MMA kernel.
- **Moving the shared expert** into the CPU-wait window: the profile shows it already overlaps on vLLM's aux stream.
- **Retiling the MoE kernel**: it already reads expert weights at ~88% of DRAM bandwidth.

At 1-4 requests the GPU is busy 90-95% of each step. What is left is ~35 small kernels per layer with about 4 µs of launch gaps
per layer; the next real gain needs fusing those, not tuning them.

## Tests and tools

Run inside the serving image (`docker run --rm --network none -e CUDA_VISIBLE_DEVICES= -v <recipe>:/opt/recipe:ro -v $PWD:/repo:ro --entrypoint python3 dsv41-flash-1017-exl3-3bpw-sm120 ...`):

| Test | Checks |
|---|---|
| `tests/test_dynsd_graphs.py <sitecustomize.py> '[[1,4,7],[5,8,5],[9,32,3]]' 7 32 '<capture sizes>'` | every batch size gets a FULL graph of the right tier (stock vLLM shows the gaps) |
| `tests/test_dspark_tiers.py <speculator.py> ...`, `tests/test_dspark_tiers_flow.py <speculator.py>` | per-tier drafter graphs and the propose/capture flow (with `DS41_DSPARK_TIERS=1`) |
| `tests/test_live_sd.py <sitecustomize.py>` | live draft-length file and the long-context switch |
| `tests/test_weigh.cpp` | the cost-weighted split against a brute-force reference, 200K random jobs (build line in the file) |
| `tests/test_res16_e2e.py <libdir> <cpus>` | GPU publish → CPU pool → GPU combine with fp16 vs fp32 results (needs a GPU) |
| `tests/check_dense3.py <sm120_dense3.py> <table>` | new GEMV vs the recipe's on every dense shape and many row counts (needs a free GPU) |

`tools/`: `conc_sweep.py` (the throughput sweep behind the tables), `ctx_bench.py` (long context), `live_sweep.py`,
`profile_decode.sh` + `trace_steps.py` (torch-profiler capture and per-step critical path), `cpuexp_bench.py` + `cpuexp_ab.sh`
(CPU pool benchmark without a GPU), `dense3_tune.py` / `dense_tune.py` / `chain_tune.py` (GEMV tuning), `boot_or_revert.sh`.

## Layout

| Path | Contents |
|---|---|
| `overlay/` | the 10 files `install.sh` copies, at their paths inside the recipe |
| `diffs/` | every changed file as a diff against Diffbot's `df0e545f`, plus `sm120_dense3.py` against `sm120_dense2.py` |
| `config/` | `tuned.env` (the measured configuration), `recipe-cpu-defaults.env` (the baseline) |
| `systemd/` | example unit, thread-pinning drop-in and script |
| `tests/`, `tools/`, `experiments/` | see above |
| `results/` | `RESULTS.md` and the raw benchmark logs |

## License and credits

Built on [Diffbot's recipe](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000) and everything it
credits: DeepSeek (the model), turboderp (ExLlamaV3), vcruz305 and Mia's AI Lab (vllm-exl3), sfxnz, coolbho3k, AtomicChat,
kyuz0, and the vLLM and FlashInfer teams.

- New code in this repository is MIT ([LICENSE](LICENSE)).
- Files modified from Diffbot's recipe stay MIT, Copyright (c) 2026 Diffbot ([LICENSES/MIT-Diffbot.txt](LICENSES/MIT-Diffbot.txt)).
- `overlay/patches/vllm-exl3/exl3_cpu_speedups3.py` derives from vllm-exl3 and is **AGPL-3.0-only**
  ([LICENSES/AGPL-3.0.txt](LICENSES/AGPL-3.0.txt)), as in Diffbot's recipe.
- `overlay/patches/vllm/dspark/speculator.py` is a vLLM file with changes, Apache-2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)).

Details per file: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The weights are DeepSeek's (MIT) as packaged by Diffbot
and are not part of this repository.
