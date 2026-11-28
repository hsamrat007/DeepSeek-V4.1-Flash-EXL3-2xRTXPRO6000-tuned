#!/usr/bin/env bash
# Install this overlay into Diffbot's recipe folder and rebuild the CPU expert runtime.
#
#   ./install.sh <pack>/recipe [--no-build]
#
# <pack> is diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000 downloaded at revision df0e545f (the revision this overlay
# was built and measured on). The script:
#   1. checks every file it will replace: it must be Diffbot's df0e545f version (or already this overlay's), otherwise it stops
#      before changing anything (apply diffs/ by hand for another revision);
#   2. keeps each replaced file as <file>.pre-tuned and copies in the overlay (8 changed files, 2 new ones);
#   3. runs the recipe's own cpuexp/build.sh, which compiles the CPU runtime inside the serving image for this host's CPU
#      (docker/build.sh must have built the image first). --no-build skips this step.
# Every change is off until its switch is set, so the recipe's own defaults behave as before. config/tuned.env turns them on.
# ./uninstall.sh <pack>/recipe puts the original files back.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ $# -ge 1 ]] || { sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 1; }
RECIPE=$(cd "$1" && pwd)
BUILD=1; [[ ${2:-} == --no-build ]] && BUILD=0
[[ -f $RECIPE/serve/serve.sh && -f $RECIPE/cpuexp/build.sh && -f $RECIPE/patches/vllm/sitecustomize.py ]] \
  || { echo "install.sh: $RECIPE is not the recipe folder of the Diffbot pack (no serve/serve.sh, cpuexp/build.sh)" >&2; exit 1; }

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

# recipe-relative path, sha256 of Diffbot's file at df0e545f ("new" = the file does not exist upstream)
FILES=(
  "serve/serve.sh 21f71fee33c3a08221f7ef20db9573878eb2b088821745fc9f3e59c18f5ab9a3"
  "kernels/sm120_dense.py de5da50e008478b08f773418459a30942124b1462cce0e9b5ccfa01c91bb7d37"
  "patches/vllm/sitecustomize.py 98e4320d1fd87f4d81659b1aeb5f54dcd9c4d3ff533f640b633202fc2da62fb4"
  "patches/vllm/dspark/n216_hooks.py b7353d11cba01a57cf2360844e13dcb8741f2e962674287504b179b78fc627b9"
  "patches/vllm/dspark/speculator.py 5f4f5a4451182f649e31394b5a626b999ca463f2a660a49e2d2292e6b5997ca0"
  "patches/vllm-exl3/exl3_cpu_speedups3.py 37b356c2c0279bd405587b8eb9ba2288a609ec105edd0469873990563d8a26bf"
  "cpuexp/cpuexp_rt.cpp 3a6f85c6951fdd8ebf4c667ad98531d7b9d23a3b5ca04c98519b4883378aae3e"
  "cpuexp/cpuexp_gpu.cu 1dc54d636f8b174daeca56e459d360d6df1bc97b5d29771b8dea194d1524455c"
  "kernels/sm120_dense3.py new"
  "kernels/sm120_dense3_table.json new"
)

# pass 1: check everything before touching anything
todo=()
for e in "${FILES[@]}"; do
  p=${e%% *}; base=${e##* }; dst=$RECIPE/$p; src=$HERE/overlay/$p
  [[ -f $src ]] || { echo "install.sh: overlay/$p missing from this checkout" >&2; exit 1; }
  if [[ -f $dst && $(sha "$dst") == "$(sha "$src")" ]]; then
    echo "  already installed  $p"; continue
  fi
  if [[ $base == new ]]; then
    [[ -e $dst ]] && { echo "install.sh: $p exists but is not this overlay's version; move it away first" >&2; exit 1; }
  elif [[ ! -f $dst || $(sha "$dst") != "$base" ]]; then
    echo "install.sh: $p is not Diffbot's df0e545f version (changed upstream or edited locally)." >&2
    echo "            Nothing was changed. Apply diffs/$(echo "$p" | tr / _).diff by hand (patch -p2 from the pack folder)." >&2
    exit 1
  fi
  todo+=("$p")
done

# pass 2: back up and copy
for p in ${todo[@]+"${todo[@]}"}; do
  dst=$RECIPE/$p
  [[ -f $dst ]] && cp -p "$dst" "$dst.pre-tuned"
  cp "$HERE/overlay/$p" "$dst"
  echo "  installed          $p"
done

if [[ $BUILD == 1 ]]; then
  echo "install.sh: building the CPU expert runtime (cpuexp/build.sh, about a minute)"
  bash "$RECIPE/cpuexp/build.sh"
  grep -E "sources_sha256" "$RECIPE/cpuexp/build/BUILD_INFO" || true
else
  echo "install.sh: skipped the CPU runtime build; run  bash $RECIPE/cpuexp/build.sh  before serving with CPU_EXPERTS=1"
fi
cat <<EOF

Done. Next:
  cp $HERE/config/tuned.env /etc/dsv41/service.env     # set PACK, CACHE_DIR and API_KEY in it
  set -a; . /etc/dsv41/service.env; set +a; bash $RECIPE/serve/serve.sh
or install the systemd unit in $HERE/systemd/ (README.md, "Run it as a service").
EOF
