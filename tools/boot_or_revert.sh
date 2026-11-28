#!/usr/bin/env bash
# Watch a (re)boot of deepseek-v41-exl3.service; if the engine fails to start, restore a known-good service.env and restart.
# Usage: boot_or_revert.sh <known-good env file>   Env: UNIT, ENV_FILE (the unit's EnvironmentFile), LOG
set -u
GOOD=${1:?known-good env}; U=${UNIT:-deepseek-v41-exl3.service}; E=${ENV_FILE:-/etc/dsv41/service.env}; LOG=${LOG:-./boot_or_revert.log}
SINCE=$(systemctl show $U -p ActiveEnterTimestamp --value); t0=$(date +%s)
echo "$(date -u) watching boot since $SINCE, fallback $GOOD" >> $LOG
while true; do
  if curl -sf -o /dev/null http://127.0.0.1:8000/health; then echo "$(date -u) healthy" >> $LOG; exit 0; fi
  if journalctl -u $U --since "$SINCE" -o cat --no-pager | grep -qE "Engine core initialization failed|CUDA out of memory|OutOfMemoryError" \
     || ! systemctl is-active -q $U || (( $(date +%s) - t0 > 2400 )); then
    echo "$(date -u) boot FAILED -> restoring $GOOD and restarting" >> $LOG
    journalctl -u $U --since "$SINCE" -o cat --no-pager | grep -E "Error|error" | tail -5 >> $LOG
    sudo cp -p $E $E.failed-$(date +%H%M); sudo cp -p "$GOOD" $E; sudo systemctl restart $U
    echo "$(date -u) restarted with $GOOD" >> $LOG; exit 1
  fi
  sleep 15
done
