#!/bin/bash
# CONC4 probe -- for the THRESHOLD variant of the partial-prefill cap.
# chain59 measured the trade honestly: Q4_PP_LONG_TOKENS=1024 restored N=4 to
# 106.6 tok/s (cap-only: 62.2) but reintroduced the corruption -- the 200K needle
# FAILED in S1 (200K||1K) and in S3 (200K||44K, where only the 44K's <1024-token
# TAIL could overlap), and the score battery dropped to 15/16.  So the threshold
# must be small enough that any allowed overlap is bounded to chunks far below the
# lethal magnitudes, while still freeing the 11-token/1K-class requests.
# Stages here deliberately probe BOTH the allowed-mixing regime and the classic
# lethal shapes.
P=/home/user/qwen4-port
BASE=${1:-http://127.0.0.1:8075/v1}
canary(){ curl -s -m 120 "$BASE/completions" -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4","prompt":"Q: What is 17*23? A:","max_tokens":24,"temperature":0}' \
  | head -c 110; echo; }
needle(){ # $1=tokens $2=variant $3=tag
  timeout 900 python3 $P/score_q4c.py "$BASE" --needle-tokens $1 --needle-variant $2 \
    --skip-cases --max-tokens 224 2>&1 | tail -1 | sed "s/^/  [$3] /" | cut -c1-165; }

echo "--- S0) 200K || 120tok (the mixing this threshold ALLOWS, tiny side) ---"
needle 200000 0 "200K-s0" &
needle 120 5 "120" &
wait
printf "  canary: "; canary
echo "--- S1) 200K || 1K ---"
needle 200000 3 "200K" &
needle 1000 4 "1K" &
wait
printf "  canary: "; canary
echo "--- S2) 120K || 120K ---"
needle 120000 0 "120K-a" &
needle 120000 1 "120K-b" &
wait
printf "  canary: "; canary
echo "--- S3) 200K || 44K (chain59's failure: only the 44K tail could mix) ---"
needle 200000 2 "200K" &
needle 44000 2 "44K" &
wait
printf "  canary: "; canary
echo "--- S4) three 120K over-subscribed ---"
needle 120000 0 "x0" &
needle 120000 1 "x1" &
needle 120000 2 "x2" &
wait
printf "  canary: "; canary
echo "--- S5) 200K || 10 short QA in parallel (mixing stress, both sides correct) ---"
timeout 900 python3 $P/score_q4c.py "$BASE" --needle-tokens 200000 --needle-variant 6 \
  --skip-cases --max-tokens 224 2>&1 | tail -1 | sed 's/^/  [200K-s5] /' | cut -c1-165 &
for k in $(seq 1 10); do
  curl -s -m 300 "$BASE/completions" -H 'Content-Type: application/json' \
    -d '{"model":"Qwen4","prompt":"Q: What is 17*23? A:","max_tokens":16,"temperature":0}' \
    | grep -o 391 | head -1 | sed "s/^/  qa$k: /" &
done
wait
echo "--- S6) score battery after the storm ---"
python3 $P/score_q4c.py "$BASE" --skip-needle --max-tokens 224 2>&1 | tail -1
echo "PROBE_DONE $(date -u)"
