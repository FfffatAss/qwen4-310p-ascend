#!/bin/bash
# Localise the long-context fault boundary. Two data points bracket it already
# (32,526 PASS / ~61,000 aicore RmsNorm fault), so a coarse->fine ladder in ONE
# serve is the cheapest way to learn which limit is being crossed: 4096-multiples,
# 2^16, 1800-block x tokens-per-block, or a workspace constant.
# Stops at the first request that kills the engine (health != 200 afterwards).
P=/home/user/qwen4-port
BASE=${1:-http://127.0.0.1:8033/v1}
ROOT=${BASE%/v1}
for N in ${LENS:-40000 48000 52000 56000 58000 60000}; do
  echo "--- ctx $N ---"
  python3 $P/score_q4c.py "$BASE" --needle-tokens $N --skip-cases --max-tokens 224 2>&1 | tail -1
  code=$(curl -s -o /dev/null -w "%{http_code}" -m 10 "$ROOT/health" 2>/dev/null)
  echo "  health_after=$code"
  if [ "$code" != "200" ]; then echo "  DEAD at $N -> boundary is in ($((N/2)), $N]"; break; fi
done
