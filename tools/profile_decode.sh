#!/usr/bin/env bash
# Profile steady-state decode at N concurrent streams with vLLM's torch profiler (server must run with --profiler-config,
# torch_profiler_dir=/root/.cache/prof -> host $CACHE_DIR/prof). Usage: profile_decode.sh <tag> <streams> [seconds]
# Output: $OUT_DIR/prof-<tag>-c<streams>.txt (load result + the profiler's CUDA-time tables of both ranks).
# Env: ENV_FILE (the server's env file, default /etc/dsv41/service.env: API_KEY, CACHE_DIR), OUT_DIR (default .)
set -u
TAG=${1:?tag}; N=${2:?streams}; SECS=${3:-3}
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a; . "${ENV_FILE:-/etc/dsv41/service.env}"; set +a
PD=$CACHE_DIR/prof; OUT=${OUT_DIR:-.}/prof-$TAG-c$N.txt; FLAG=/tmp/prof-flag-$TAG-$N
sudo rm -rf "$PD" 2>/dev/null; rm -f "$FLAG"
H=(-H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json")
python3 -I "$D/load_n.py" "$N" 1500 "$FLAG" > /tmp/prof-load-$TAG-$N.txt 2>&1 &
LP=$!
for i in $(seq 1 240); do [[ -f $FLAG ]] && break; sleep 0.5; done
sleep 2   # past the first decode steps
curl -s -X POST "${H[@]}" http://127.0.0.1:8000/start_profile -o /dev/null -w "start %{http_code}\n" > /tmp/prof-http-$TAG-$N.txt
sleep "$SECS"
curl -s -X POST "${H[@]}" http://127.0.0.1:8000/stop_profile -o /dev/null -w "stop %{http_code}\n" >> /tmp/prof-http-$TAG-$N.txt
wait $LP
{
  echo "tag=$TAG streams=$N window=${SECS}s"; cat /tmp/prof-http-$TAG-$N.txt; cat /tmp/prof-load-$TAG-$N.txt | tail -3
  for f in $(sudo find "$PD" -type f | sort); do echo "== $f ($(sudo stat -c %s "$f") B)"; done
  for f in $(sudo find "$PD" -type f -name "*.txt" | sort); do echo "===== $f"; sudo head -80 "$f" | cut -c1-200; done
  T=$(sudo find "$PD" -type f -name "*rank0*trace.json" | head -1)
  if [[ -n $T ]]; then
    sudo cp "$T" /tmp/prof-trace-$$.json && sudo chmod 644 /tmp/prof-trace-$$.json
    echo "===== timeline (rank 0)"; python3 "$D/trace_steps.py" /tmp/prof-trace-$$.json 2
    rm -f /tmp/prof-trace-$$.json
  fi
} > "$OUT" 2>&1
echo DONE >> "$OUT"
