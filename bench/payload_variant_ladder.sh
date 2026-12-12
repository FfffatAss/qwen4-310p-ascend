#!/bin/bash
# Needle probe with per-request payload variants: SEQ entries are <tokens:variant>.
#
# Purpose: win42 showed 44,714 PASS followed by an IDENTICAL 44,714 request that
# returned garbage, and every later request (including an 11-token canary) stayed
# garbage.  Two very different causes look the same until you change the payload:
#   * "a long request poisons the engine"      -> the variant also fails
#   * "the same long prompt twice" (content /
#     block-hash reuse)                        -> the variant passes
BASE=${1:-http://127.0.0.1:8070/v1}
ROOT=${BASE%/v1}
P=/home/user/qwen4-port
for spec in ${SEQ:-44000:0 44000:1}; do
  N=${spec%%:*}; V=${spec##*:}
  echo "--- needle $N variant $V $(date -u +%H:%M:%S) ---"
  python3 $P/score_q4c.py "$BASE" --needle-tokens $N --needle-variant $V --skip-cases --max-tokens 224 2>&1 | tail -1
  code=$(curl -s -o /dev/null -w "%{http_code}" -m 10 "$ROOT/health" 2>/dev/null)
  echo "  health_after=$code"
  can=$(curl -s -m 60 "$BASE/completions" -H 'Content-Type: application/json' \
    -d '{"model":"Qwen4","prompt":"Q: What is 17*23? A:","max_tokens":8}' 2>/dev/null | head -c 160)
  echo "  canary=$can"
  if [ "$code" != "200" ]; then echo "  DEAD after $N v$V"; break; fi
done
