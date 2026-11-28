# Third-party code and licenses

This repository is an overlay for Diffbot's DeepSeek-V4.1-Flash EXL3 recipe
([diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000)
@ `df0e545f`). Several files are that recipe's files with changes; they keep their original licenses. Diffbot's own
`THIRD_PARTY_NOTICES.md` (in the pack's `recipe/` folder) lists the upstream projects behind them.

| File | Origin | License |
|---|---|---|
| `overlay/serve/serve.sh` | Diffbot recipe, changed (`SPEC_SCHEDULE`) | MIT, Copyright (c) 2026 Diffbot (`LICENSES/MIT-Diffbot.txt`) |
| `overlay/kernels/sm120_dense.py` | Diffbot recipe, changed (`DS41_DENSE_SPLIT_ROWS`) | MIT, Copyright (c) 2026 Diffbot |
| `overlay/kernels/sm120_dense3.py` | Diffbot's `sm120_dense2.py` (lines 1-254, unchanged) + new one-pass GEMV | MIT, Copyright (c) 2026 Diffbot (dense2 part) and this repository (`LICENSE`) |
| `overlay/kernels/sm120_dense3_table.json` | new | MIT (`LICENSE`) |
| `overlay/patches/vllm/sitecustomize.py` | Diffbot recipe (itself derived from the sfxnz recipe, MIT), changed | MIT, Copyright (c) 2026 Diffbot; sfxnz recipe MIT |
| `overlay/patches/vllm/dspark/n216_hooks.py` | Diffbot recipe, changed | MIT, Copyright (c) 2026 Diffbot |
| `overlay/patches/vllm/dspark/speculator.py` | vLLM's `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py` with Diffbot's and this repository's changes | Apache-2.0, Copyright contributors to the vLLM project (`LICENSES/Apache-2.0.txt`) |
| `overlay/patches/vllm-exl3/exl3_cpu_speedups3.py` | vllm-exl3 plugin module as patched by Diffbot ([vcruz305/vllm-exl3](https://github.com/vcruz305/vllm-exl3), with MIT/Apache notices from Mia's AI Lab and Turboderp), changed | **AGPL-3.0-only** (`LICENSES/AGPL-3.0.txt`) |
| `overlay/cpuexp/cpuexp_rt.cpp`, `overlay/cpuexp/cpuexp_gpu.cu` | Diffbot recipe, changed | MIT, Copyright (c) 2026 Diffbot |
| `diffs/` | differences against the files above | same as the file each diff applies to |
| everything else (`install.sh`, `uninstall.sh`, `config/`, `systemd/`, `tests/`, `tools/`, `experiments/`, docs) | this repository | MIT (`LICENSE`) |

The AGPL-3.0 applies to `exl3_cpu_speedups3.py` and its diff only. If you serve a modified version of it over a network,
the AGPL requires offering that modified source to its users.

Not included: the model weights (DeepSeek's, MIT, packaged by Diffbot), the vLLM image, ExLlamaV3, FlashInfer and CUTLASS.
Diffbot's recipe fetches or builds them.
