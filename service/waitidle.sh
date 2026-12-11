#!/bin/bash
# WAITIDLE = block until every 310P3 chip reports near-zero HBM use.
#
# Why this exists: `docker rm -f` returns immediately, but the Ascend driver
# does NOT release the killed process's HBM (and presumably its ACL graph/event
# resources) that fast -- after stopall removed win71e, npu-smi still showed
# 15-20 GB held per chip 6 seconds later, and only 8 minutes later was every
# chip back to its ~1.4 GB idle baseline. Every one of my chained stages starts a
# new serve seconds after the previous one was removed, so the new engine sees a
# box with far less free HBM than 43 GB per chip and dies in graph capture with
#   capture_end 507903 / rtEventRecord: no event resource
# That is the likeliest explanation for win65/66/67 failing at capture sizes
# that had worked hours earlier, and it is fixed by waiting, not by a reboot.
MAX=${1:-480}
S() { printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
t0=$(date +%s)
while :; do
  used=$(S npu-smi info 2>/dev/null | grep -oE "[0-9]+ ?/ ?4[0-9]{4}" | awk -F'[ /]+' '{print $1}' | sort -n | tail -1)
  [ -z "$used" ] && used=0
  now=$(date +%s)
  if [ "$used" -lt 2500 ]; then
    echo "waitidle: chips idle (max HBM used=${used}MB) after $((now-t0))s"
    exit 0
  fi
  if [ $((now-t0)) -gt "$MAX" ]; then
    echo "waitidle: TIMEOUT, box still busy (max HBM used=${used}MB) after ${MAX}s"
    exit 1
  fi
  echo "waitidle: max HBM used=${used}MB, t=$((now-t0))s"
  sleep 20
done
