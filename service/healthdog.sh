#!/bin/bash
# Health + correctness watchdog for the frozen Qwen4 service (port 8019).
#
# Why /health alone is not enough: today the service came up "healthy" but the
# model emitted garbage ('(((((' , MTP acceptance 1.00, 15/16 quality failures)
# because it had been started while the Ascend driver still held the previous
# container's HBM/event ids. A liveness probe cannot see that; a canary prompt
# can.
#
# Installed as a systemd timer (every 5 min). Never touches the machine when a
# campaign serve (win87*/q4mm*) owns the chips -- those are the same 8 chips and
# restarting the frozen service into them would just fail.
#
# usage: bash healthdog.sh            (one check; state kept in STATE)
P=/home/user/qwen4-port
PORT=${PORT:-8019}
SVC=qwen4-310p
STATE=/run/qwen4-healthdog.fails
mkdir -p $P/q4service
log() { echo "$(date -u '+%F %T') $*" >> $P/q4service/healthdog.log; }

other=$(sudo docker ps --format "{{.Names}}" 2>/dev/null | grep -cE "^(win87|q4mm)" || true)
if [ "$other" != "0" ]; then
  log "SKIP: $other campaign serve(s) own the chips"
  exit 0
fi

# --- load-window guard -------------------------------------------------------
# Weights load takes ~8-10 min (74 GB) before the port even binds. A canary
# probe inside that window fails by construction ("resp=" empty), and restarting
# then creates a self-sustaining loop -- observed 02:26/02:36/02:41 on 12-11,
# three restarts in 15 min, none of which ever reached a serving state.
LOADING=${LOADING:-1500}
started=$(sudo docker inspect -f '{{.State.StartedAt}}' $SVC 2>/dev/null)
case "$started" in
  ""|0001-01-01*)
    log "RESTART no container exists"
    sudo systemctl restart $SVC; echo 0 > $STATE; exit 0 ;;
esac
st=$(date -d "$started" +%s 2>/dev/null || echo 0)
age=$(( $(date +%s) - st ))
if [ "$age" -lt "$LOADING" ]; then
  log "SKIP container age ${age}s < ${LOADING}s (still loading; port may not bind yet)"
  exit 0
fi

ans=$(curl -s -m "${CANARY_T:-180}" "http://127.0.0.1:$PORT/v1/completions" \
      -H 'Content-Type: application/json' \
      -d '{"model":"Qwen4","prompt":"What is 17*23? Answer with just the number.","max_tokens":16,"temperature":0}' \
      2>/dev/null | tr -d '\n')
case "$ans" in
  *391*) log "OK  canary=391"; echo 0 > $STATE; exit 0 ;;
esac

# Saturation is not death (12-13).  With the partial-prefill cap
# (Q4_MAX_PARTIAL_PREFILLS=1) a short request can legitimately wait behind ONE long
# prefill -- a 200K prompt needs ~250 s -- so the old 60 s canary timeout plus two
# strikes restarted a *healthy but busy* engine at 00:29 and destroyed an in-flight
# concurrency probe.  Only count a failure when /health also fails or the engine is
# idle; the poisoned-garbage mode this watchdog was written for answers fast and wrong
# while idle, so it is still caught.
hcode=$(curl -s -o /dev/null -w "%{http_code}" -m 10 "http://127.0.0.1:$PORT/health" 2>/dev/null)
busy=$(curl -s -m 10 "http://127.0.0.1:$PORT/metrics" 2>/dev/null \
       | grep -E "^vllm:num_requests_(running|waiting)" | awk '{s+=$2} END {printf "%d", s+0}')
if [ "$hcode" = "200" ] && [ "${busy:-0}" -gt 0 ]; then
  log "SATURATED canary slow/empty but /health=200 busy=${busy} (in-flight work, not restarting)"
  echo 0 > $STATE
  exit 0
fi

fails=$(cat $STATE 2>/dev/null || echo 0)
fails=$((fails + 1))
echo $fails > $STATE
brief=$(echo "$ans" | head -c 120)
log "FAIL #$fails canary_missing_391 health=$hcode busy=${busy:-?} resp=${brief}"
if [ "$fails" -ge "${STRIKES:-3}" ]; then
  log "RESTART $SVC after $fails consecutive failures"
  sudo systemctl restart $SVC
  echo 0 > $STATE
fi
