#!/bin/bash
# Concurrent long-context probe, used as PROBE_CMD inside a window.
# conc-long on the release showed: sequential 200K is fine (SOAK, 44Kx4 + 120K +
# 200K all PASS, zero restarts) but TWO concurrent long prefills still go wrong:
#   120K || 120K -> one PASS, one garbage;  200K || 44K -> engine died
#   (RemoteDisconnected, then Connection refused, SCORE 0/16, MM 0/4)
# So the OOB row fix was necessary but not sufficient: the remaining mechanism
# shows up when two long prefills share a scheduler step (num_prefills=2).
# This probe reproduces exactly that, in two stages, and prints one line per
# request plus a canary after each stage.
P=/home/user/qwen4-port
BASE=${1:-http://127.0.0.1:8075/v1}
canary(){ curl -s -m 60 "$BASE/completions" -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4","prompt":"Q: What is 17*23? A:","max_tokens":24,"temperature":0}' \
  | head -c 110; echo; }
needle(){ # $1=tokens $2=variant $3=tag
  timeout 900 python3 $P/score_q4c.py "$BASE" --needle-tokens $1 --needle-variant $2 \
    --skip-cases --max-tokens 224 2>&1 | tail -1 | sed "s/^/  [$3] /" | cut -c1-165; }

echo "--- C1) two long prefills IN PARALLEL (120K v0 || 120K v1) ---"
needle 120000 0 "120K-a" &
needle 120000 1 "120K-b" &
wait
printf "  canary: "; canary
echo "--- C2) 200K || 44K in parallel ---"
needle 200000 2 "200K" &
needle 44000 2 "44K" &
wait
printf "  canary: "; canary
echo "--- C3) three 120K in parallel (over-subscribed; queue/preempt is fine, corruption is not) ---"
needle 120000 3 "x0" &
needle 120000 4 "x1" &
needle 120000 5 "x2" &
wait
printf "  canary: "; canary
echo "--- C4) score gate after the storm ---"
python3 $P/score_q4c.py "$BASE" --skip-needle --max-tokens 224 2>&1 | tail -1
echo "PROBE_DONE $(date -u)"
