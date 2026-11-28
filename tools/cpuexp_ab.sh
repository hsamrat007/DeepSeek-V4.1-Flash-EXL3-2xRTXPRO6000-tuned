#!/usr/bin/env bash
# Two concurrent CPU-pool bench processes (rank-0 and rank-1 pools), in the serving image, no GPU.
# Usage: RECIPE=<pack>/recipe cpuexp_ab.sh <tag> <libdir inside container, e.g. /opt/recipe/cpuexp/build> [extra bench args...]
# POOL0/POOL1 = the two pools' cores, MAIN0/MAIN1 = a core for each bench's main thread. The defaults are our 48-core host's
# layout with the server's own pool leaders (CPUs 0 and 24) left out; set them for your topology (cpuexp/check_host.sh).
set -u
TAG=$1; LIB=$2; shift 2
R=${RECIPE:?set RECIPE=<pack>/recipe}
IMG=dsv41-flash-1017-exl3-3bpw-sm120
B=${OUT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
curl -s http://127.0.0.1:8000/metrics | grep -E "^vllm:num_requests_running" | sed "s/^/[before] /"
T0=$(python3 -c "import time; print(time.time()+20)")
for rk in 0 1; do
  CP=$([[ $rk == 0 ]] && echo "${POOL0:-1-6,8-14,16-22}" || echo "${POOL1:-25-30,32-38,40-46}")
  sudo docker run --rm --network none --entrypoint python3 -v $R:/opt/recipe -v $B:/bench -e CUDA_VISIBLE_DEVICES= $IMG \
    -I /bench/cpuexp_bench.py $LIB $CP /bench/cpuexp-$TAG-r$rk.json --start-at $T0 --main-cpu $([[ $rk == 0 ]] && echo ${MAIN0:-55} || echo ${MAIN1:-79}) "$@" > $B/cpuexp-$TAG-r$rk.log 2>&1 &
done
wait
curl -s http://127.0.0.1:8000/metrics | grep -E "^vllm:num_requests_running" | sed "s/^/[after] /"
for rk in 0 1; do echo "== r$rk"; grep -vE "^\[cpuexp" $B/cpuexp-$TAG-r$rk.log | tail -8; done
