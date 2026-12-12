#!/bin/bash
# SOAK = durability of the fix under the shape the service will actually see.
# verify5 proved one 200K needle passes; this hammers the ALIVE release service
# (:8019, no restart) with the sequence that used to poison an engine:
#   44K x4 back-to-back (different payload variants), interleaved with N=2/N=4
#   concurrency bursts, then 120K and 200K twice each, then a score gate.
# Pass = every 44K/120K/200K needle matches character-for-character AND the
# 11-token canary stays correct after every request AND the service never needs
# a restart (uptime monotonic, health 200 throughout).
P=/home/user/qwen4-port
PORT=${PORT:-8019}
BASE=http://127.0.0.1:$PORT/v1
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
{
  echo "=== soak start $(date -u) port=$PORT ==="
  for i in $(seq 1 60); do
    code=$(curl -s -o /dev/null -w "%{http_code}" -m 10 http://127.0.0.1:$PORT/health 2>/dev/null)
    [ "$code" = "200" ] && break
    sleep 20
  done
  echo "health=$code; service since: $(systemctl show -p ActiveEnterTimestamp --value qwen4-310p)"
  canary(){ curl -s -m 60 "$BASE/completions" -H 'Content-Type: application/json' \
    -d '{"model":"Qwen4","prompt":"Q: What is 17*23? A:","max_tokens":24,"temperature":0}' \
    | head -c 120; echo; }
  echo "--- unit uptime before: $($S docker inspect -f '{{.State.StartedAt}}' qwen4-310p 2>/dev/null) ---"
  echo "--- 1) 44K x4 (variants 0..3), canary after each ---"
  for V in 0 1 2 3; do
    printf "  [44K v%s] " $V
    timeout 600 python3 $P/score_q4c.py "$BASE" --needle-tokens 44000 --needle-variant $V --skip-cases --max-tokens 224 2>&1 | tail -1 | cut -c1-150
    printf "    canary: "; canary
  done
  echo "--- 2) concurrency burst N=2/N=4 (should not disturb state) ---"
  python3 $P/bench_q4.py $PORT --n 2,4 --maxtok 96 --longtok 512 2>&1 | grep -E "N=" | cut -c1-150
  echo "--- 3) 120K x2, 200K x2 ---"
  for V in 0 1; do
    for L in 120000 200000; do
      printf "  [%s v%s] " $L $V
      timeout 900 python3 $P/score_q4c.py "$BASE" --needle-tokens $L --needle-variant $V --skip-cases --max-tokens 224 2>&1 | tail -1 | cut -c1-150
      printf "    canary: "; canary
    done
  done
  echo "--- 4) quality gate after all that ---"
  python3 $P/score_q4c.py "$BASE" --skip-needle --max-tokens 224 2>&1 | tail -1
  echo "--- 5) mm colour QA (vision must survive long-context traffic) ---"
  python3 -I $P/q4mmprobe.py "$BASE" --reps 1 2>&1 | tail -3
  echo "--- verdict $(date -u) ---"
  echo "unit uptime after:  $($S docker inspect -f '{{.State.StartedAt}}' qwen4-310p 2>/dev/null)"
  echo "alive=$(systemctl is-active qwen4-310p) restarts=$(systemctl show -p NRestarts --value qwen4-310p)"
  echo "kv/metrics:"; curl -s -m 20 http://127.0.0.1:$PORT/metrics 2>/dev/null | grep -E "kv_cache_usage|num_requests_failed_total|prefix_cache" | head -5
  echo "healthdog:"; tail -6 $P/healthdog.log 2>/dev/null
  echo "=== soak done $(date -u) ==="
} > $P/soak_$PORT.txt 2>&1
