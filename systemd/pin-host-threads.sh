#!/usr/bin/env bash
# Pin vLLM's EngineCore and API server off the CPU-expert pool cores (and their SMT siblings).
# The vllm-exl3 plugin (EXL3_CPU_EXPERTS_ISOLATE=1) already restricts the TP worker threads to the CPUs outside the pools;
# EngineCore and the API server keep the full 0-N mask and can land on a pool core, which stalls that pool's barrier.
# Started (as root) by the systemd drop-in deepseek-v41-exl3.service.d/pin.conf; waits for the server, then copies the
# workers' CPU mask onto EngineCore and the API server. Logs to the journal (tag dsv41-pin).
set -u
log() { logger -t dsv41-pin "$*"; }
PORT=${PORT:-8000}
deadline=$(( $(date +%s) + 3600 ))
until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
  (( $(date +%s) > deadline )) && { log "server not healthy after 60 min, giving up"; exit 0; }
  sleep 15
done
sleep 5
wpid=$(pgrep -f "VLLM::Worker_TP" | head -1)
[[ -n $wpid ]] || { log "no VLLM::Worker_TP process found, nothing to do"; exit 0; }
FREE=$(grep Cpus_allowed_list "/proc/$wpid/status" | cut -f2)
ALL=$(grep Cpus_allowed_list /proc/1/status | cut -f2)
if [[ -z $FREE || $FREE == "$ALL" ]]; then log "workers are not isolated (mask '$FREE'), CPU experts probably off; nothing to do"; exit 0; fi
for p in $(pgrep -f "VLLM::EngineCore") $(pgrep -x vllm); do
  if taskset -a -p -c "$FREE" "$p" >/dev/null 2>&1; then
    log "pinned pid $p ($(cat /proc/$p/comm), $(ls /proc/$p/task | wc -l) threads) to $FREE"
  else
    log "failed to pin pid $p"
  fi
done
