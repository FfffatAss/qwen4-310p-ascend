#!/bin/bash
# Re-verify the promoted release after the healthdog misfire: warm speed band first,
# then the concurrency storm, then speed + quality again, then the cap's own counters.
P=/home/user/qwen4-port
log(){ echo "$(date -u '+%F %T') $*"; }

for i in $(seq 1 60); do
  c=$(curl -s -o /dev/null -w "%{http_code}" -m 5 http://127.0.0.1:8019/health 2>/dev/null)
  [ "$c" = "200" ] && break
  sleep 20
done
log "health=$c after ${i} polls"

echo "=== METRIC NAMES (healthdog's saturation check depends on these) ==="
curl -s -m 10 http://127.0.0.1:8019/metrics 2>/dev/null | grep -E "^vllm:num_requests" | cut -c1-60

echo "=== BENCH (before storm) ==="
python3 $P/bench_q4.py 8019 --n 1,2,4 --maxtok 96 --longtok 512 2>&1 | tail -8

echo "=== CONCURRENCY PROBE on the release ==="
bash $P/q4conc2probe.sh http://127.0.0.1:8019/v1 --go 2>&1 | tail -22

echo "=== health after storm ==="
log "health=$(curl -s -o /dev/null -w "%{http_code}" -m 5 http://127.0.0.1:8019/health) alive=$(systemctl is-active qwen4-310p)"

echo "=== BENCH (after storm) ==="
python3 $P/bench_q4.py 8019 --n 1,2,4 --maxtok 96 --longtok 512 2>&1 | tail -8

echo "=== SCORE ==="
python3 $P/score_q4c.py http://127.0.0.1:8019/v1 --skip-needle --max-tokens 224 2>&1 | tail -3

echo "=== Q4PP counters on the release ==="
grep -h "Q4PP GATE" $P/q4service/serve.log | tail -1
grep -hoE " npre=[0-9]+ ndec=[0-9]+ deferred=[0-9]+" $P/q4service/serve.log | sort | uniq -c | sort -rn | head -8
echo RECHECK_DONE
