#!/bin/bash
# CONC5 probe -- for the v3 ("pure step") cap.
# v3 rule: a step may carry either ONE long prefill (long = TOTAL prompt >=
# Q4_PP_LONG_TOKENS, classified statically so a long request's tail can never
# escape metering -- the exact hole that made chain59's threshold=1024 fail) or
# any number of short prefill chunks, never a mix.
# So the new permissiveness to test is SHORT||SHORT, and the new safety claim to
# test is that long||anything stays serialized.  T0 first: the same needle size
# ALONE, so a small-prompt failure can be told apart from a concurrency failure
# (chain60's S0 `120tok` needle failed; a ~140-token "needle" is a degenerate
# prompt and may simply be answered wrong regardless of concurrency).
P=/home/user/qwen4-port
BASE=${1:-http://127.0.0.1:8075/v1}
SHORT=900
canary(){ curl -s -m 120 "$BASE/completions" -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4","prompt":"Q: What is 17*23? A:","max_tokens":24,"temperature":0}' \
  | head -c 110; echo; }
needle(){ # $1=tokens $2=variant $3=tag
  timeout 900 python3 $P/score_q4c.py "$BASE" --needle-tokens $1 --needle-variant $2 \
    --skip-cases --max-tokens 224 2>&1 | tail -1 | sed "s/^/  [$3] /" | cut -c1-165; }

echo "--- T0) control: one SHORT needle alone (baseline correctness at this size) ---"
needle $SHORT 0 "short-alone"
echo "--- T1) 8 SHORT needles in parallel (the class v3 newly lets share a step) ---"
for k in 0 1 2 3 4 5 6 7; do needle $SHORT $((k + 1)) "s$k" & done
wait
printf "  canary: "; canary
echo "--- T2) 200K || 44K (both long -> must serialize) ---"
needle 200000 2 "200K" &
needle 44000 2 "44K" &
wait
printf "  canary: "; canary
echo "--- T3) 120K || 120K ---"
needle 120000 0 "120K-a" &
needle 120000 1 "120K-b" &
wait
printf "  canary: "; canary
echo "--- T4) three 120K over-subscribed ---"
needle 120000 0 "x0" &
needle 120000 1 "x1" &
needle 120000 2 "x2" &
wait
printf "  canary: "; canary
echo "--- T5) 200K long || 8 short (shorts must wait, nobody starves, both correct) ---"
timeout 900 python3 $P/score_q4c.py "$BASE" --needle-tokens 200000 --needle-variant 6 \
  --skip-cases --max-tokens 224 2>&1 | tail -1 | sed 's/^/  [200K-t5] /' | cut -c1-165 &
for k in 0 1 2 3 4 5 6 7; do needle $SHORT $((k + 10)) "t5s$k" & done
wait
printf "  canary: "; canary
echo "--- T6) score battery after the storm ---"
python3 $P/score_q4c.py "$BASE" --skip-needle --max-tokens 224 2>&1 | tail -1
echo "PROBE_DONE $(date -u)"
