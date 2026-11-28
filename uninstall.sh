#!/usr/bin/env bash
# Undo install.sh: put back the <file>.pre-tuned copies, remove the two new files, rebuild the recipe's CPU runtime.
#   ./uninstall.sh <pack>/recipe [--no-build]
set -euo pipefail
[[ $# -ge 1 ]] || { sed -n '2,3p' "${BASH_SOURCE[0]}"; exit 1; }
RECIPE=$(cd "$1" && pwd)
BUILD=1; [[ ${2:-} == --no-build ]] && BUILD=0
for p in serve/serve.sh kernels/sm120_dense.py patches/vllm/sitecustomize.py patches/vllm/dspark/n216_hooks.py \
         patches/vllm/dspark/speculator.py patches/vllm-exl3/exl3_cpu_speedups3.py cpuexp/cpuexp_rt.cpp cpuexp/cpuexp_gpu.cu; do
  if [[ -f $RECIPE/$p.pre-tuned ]]; then mv "$RECIPE/$p.pre-tuned" "$RECIPE/$p"; echo "  restored $p"; fi
done
for p in kernels/sm120_dense3.py kernels/sm120_dense3_table.json; do
  if [[ -f $RECIPE/$p ]]; then rm "$RECIPE/$p"; echo "  removed  $p"; fi
done
if [[ $BUILD == 1 ]]; then bash "$RECIPE/cpuexp/build.sh"; fi
echo "uninstall.sh: done. Serve with the recipe's own settings (remove the tuned.env switches from your env file)."
