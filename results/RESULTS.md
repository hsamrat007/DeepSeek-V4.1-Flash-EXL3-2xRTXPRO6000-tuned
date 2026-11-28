# Results

All numbers come from one machine, 2026-11-28: 2× RTX PRO 6000 Blackwell Server Edition (96 GB, PCIe), AMD EPYC 9B45
(48 cores / 96 threads), 354 GB RAM, Diffbot's pack at `df0e545f` with `CPU_EXPERTS=1`. Raw logs are in `raw/`.

## Method

- **Throughput sweep** (`tools/conc_sweep.py`): N simultaneous streaming requests, each a different code-writing prompt
  (27 prompt tokens), 512 output tokens, temperature 0, `ignore_eos`, thinking off, 2 repeats. Per-stream decode tok/s =
  (tokens − 1) / (last token time − first token time); the aggregate is the sum over streams. Prompts and settings are the
  same for every configuration.
- **Long context, agent turns, fan-out, needles, tools, images**: Diffbot's own `bench/validate.sh` suite.
- **Quality**: Diffbot's `bench/quality-probe.py`: GSM8K first 200 and HumanEval 164, thinking off, greedy.
- Run-to-run noise on the sweep is about ±2-3%; single differences smaller than that are not meaningful.

## Throughput, baseline vs this overlay

Aggregate decode tok/s. Baseline = `config/recipe-cpu-defaults.env` with `MAX_NUM_SEQS=32` (`raw/results-base32.txt`);
tuned = `config/tuned.env` (`raw/results-final2.txt`).

| Streams | 1 | 2 | 4 | 6 | 8 | 9 | 12 | 16 | 20 | 24 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 254 | | 532 | | 736 | 127 | 120 | 253 | 186 | 169 | 325 |
| Tuned | **282** | **429** | **645** | **805** | **937** | | | **1,198** | | | **1,450** |

The baseline collapses above 8 streams: its CUDA graphs, fast paths and CPU-pool limits are sized for 8 sequences, and
larger decode steps fall off them (the GPU reports 98-100% busy while throughput drops). With its default `MAX_NUM_SEQS=8`,
requests 9 and up simply wait.

## How each step moved the numbers

Aggregate decode tok/s on the same sweep. Each row includes the rows above it.

| Stage | 1 | 4 | 8 | 16 | 32 | Log |
|---|---:|---:|---:|---:|---:|---|
| Baseline (recipe defaults, 32 sequences allowed) | 254 | 532 | 736 | 253 | 325 | `results-base32.txt` |
| 32 sequences with the scheduling fixes: draft schedule 5 / 3, graph lookup fix, drafter tiers, dead padding rows, GEMV row limits, CPU schedule 2, 960-slot host-expert cache, thread pinning | 256 | 572 | 840 | 1,129 | 1,089 | `results-seq32b.txt` |
| + cost-weighted CPU pool split | 255 | 576 | 867 | 1,185 | 1,323 | `results-ws50.txt` |
| + one-pass GEMV, fp16 CPU results | 257 | 589 | 852 | 1,198 | 1,369 | `results-k3.txt` |
| + 7 drafts at 1 request | 270 | 592 | 849 | 1,194 | 1,445 | `results-k7.txt` |
| + draft schedule 7 / 5 / 3 at 1-4 / 5-8 / 9-32, long-context switch (final) | 282 | 645 | 937 | 1,198 | 1,450 | `results-final2.txt` |

Before the cost-weighted split, throughput was flat at ~1,100 tok/s from 16 to 32 streams with the GPU waiting on the CPU
pool; the split raised 32 streams from 1,089 to 1,323 tok/s. At 1-8 streams the draft length matters most.

## Long context, agents, 1M tokens (final configuration)

From `raw/suite2-final2.txt` and `raw/results-ctx1m-final.txt`:

| Test | Result |
|---|---|
| Decode, 1 stream, 2K / 46K-token prompt | 201 / 210 tok/s (46K: median of 10) |
| Decode, 4 streams of 46K tokens | 499.5 tok/s aggregate (median of 3; 456 without the long-context switch) |
| Fresh prefill, 40K tokens | 14,500-14,700 tok/s |
| Agent turns (34K cached + 6K new + 300 out), 1 / 4 sessions | 274 / 511 tok/s decode, TTFT 0.65 / 1.75 s |
| Fan-out, 20 agents × 3 turns | 57.7 s wall, 60/60 completed |
| 1M-token prompt (999K tokens) | TTFT 78 s (12,800 tok/s prefill), decode 143 tok/s, peak 96.8 GB per GPU, no errors |

## Quality

| Configuration | GSM8K-200 | HumanEval-164 | Answers cut at 4,096 tokens |
|---|---|---|---|
| Final (`raw/quality-final2.txt`) | 197, 196 | 160, 161 | 0 |
| Same schedule without the new GEMV and fp16 results (`raw/quality-Fp.txt`) | 196, 196 | 159, 159 | 1 |
| Recipe's published gate | 197 | 97.0% (159) | |

Needles at 100K, 250K and 448K tokens found; tool-call test and image tests pass (`raw/validate-suite-final.txt`). Greedy
decoding occasionally loops on one question until the token limit; which question depends on the batch composition, and it
happened with and without the kernel changes.

## Draft length sweeps (live knobs)

Aggregate tok/s, 384-token code answers, 3 rounds per point, set through the live files (`tools/live_sweep.py`):

| Draft length | 1 stream | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| 7 | 272 | 441 | 549 | 633 |
| 5 | 266 | 424 | 547 | 628 |
| 3 | 237 | 379 | 493 | 570 |

| Draft length | 5 streams | 6 | 7 | 8 | 10 |
|---|---:|---:|---:|---:|---:|
| 7 | 684 | 791 | 812 | 879 | 878 |
| 5 | 718 | 796 | 817 | 889 | 892 |
| 3 | 635 | 715 | 777 | 812 | 918 |

At 12 and 16 streams k=3 was best (1,016 / 1,203 vs at most 938 / 1,089). Hence 7 / 5 / 3 at 1-4 / 5-8 / 9-32 requests.
Skip thresholds (alpha) for draft rows: the recipe's `1:0.1,2:0.2` was as good as or better than every alternative tried.

## Component measurements

**CPU pool, cost-weighted split** (`tools/cpuexp_bench.py`, both pools at once, synthetic decode jobs, no GPU), mean µs per job:

| Load | Equal-bytes split | Cost-weighted (`ROWCOST=50`) |
|---|---:|---:|
| 1 stream | 176 | 172 |
| 4 streams | 339 | 299 |
| 16 streams | 879 | 611 |
| 32 streams | 2,258 | 1,314 |

`ROWCOST` 50 / 100 / 150 were within 2% of each other. Jobs with one row per expert are unchanged.

**One-pass GEMV** (`tests/check_dense3.py`, 8 dense shapes × 16 row counts, weights read from DRAM, CUDA graph replays):
4-14% faster at 1-16 rows, up to 1.5× at 112-128 rows on the large shapes, equal elsewhere; 1.078× summed over all cases.
End to end, together with fp16 CPU results: +6% at 1 stream, within noise at 2-32 streams (`raw/results-Fp.txt` vs
`raw/results-final2.txt`).

## Raw files

| File | Configuration |
|---|---|
| `results-base32.txt` | recipe defaults + `MAX_NUM_SEQS=32` |
| `results-seq32b.txt` | 32 sequences with the scheduling fixes, before the CPU split |
| `results-ws50.txt` | + cost-weighted CPU split |
| `results-k3.txt` | + one-pass GEMV and fp16 CPU results |
| `results-k7.txt` | + 7 drafts at 1 request |
| `results-Fp.txt`, `quality-Fp.txt` | final schedule without the GEMV / fp16 changes (A/B) |
| `results-final2.txt`, `quality-final2.txt`, `suite2-final2.txt` | final configuration (`config/tuned.env`) |
| `validate-suite-final.txt`, `results-ctx1m-final.txt` | final schedule before the long-context switch (single-request tests are unaffected by it) |
