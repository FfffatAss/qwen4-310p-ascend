#!/bin/bash
# CERTIFICATION battery for the release serve -- one serve, all four acceptance
# items, ordered safest-first. Differs from q4verify2.sh: the needle ladder stops
# at 70000 (verified-correct ceiling is 71,114 tokens; beyond ~85K the stack faults),
# and the multimodal colour QA now runs against the SAME serve, so ①②③④ are all
# certified in one weight load.
P=/home/user/qwen4-port
PORT=${1:-8019}
{
  echo "=== verify3 start $(date -u) port=$PORT ==="
  for i in $(seq 1 120); do
    code=$(curl -s -o /dev/null -w "%{http_code}" -m 10 "http://127.0.0.1:$PORT/health" 2>/dev/null)
    [ "$code" = "200" ] && break
    sleep 10
  done
  echo "health=$code after up to 1200s"
  [ "$code" != "200" ] && { echo "ABORT: not healthy on $PORT"; exit 1; }
  echo "--- release config as seen by the engine ---"
  grep "non-default args" $P/q4service/serve.log | tail -1 | tr "," "\n" \
    | grep -E "model|quantization|max_model_len|num_gpu_blocks|max_num_batched|capture_sizes|language_model|speculative|gpu_memory|max_num_seqs" | head -14
  echo "--- 0) canary ---"
  curl -s -m 60 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
    -d '{"model":"Qwen4","prompt":"What is 17*23? Answer with just the number.","max_tokens":16,"temperature":0}' | head -c 200
  echo
  echo "--- 1) ④ multimodal colour QA (first: it is the shortest) ---"
  python3 -I $P/q4mmprobe.py "http://127.0.0.1:$PORT/v1" --reps 1 2>&1 | tail -9
  echo "--- 2) prefill sweep ---"
  python3 $P/prefillsweep.py $PORT --lens 4096,8192,16384 2>&1 | tail -4
  echo "--- 3) ① decode bench N=1,2,4 ---"
  python3 $P/bench_q4.py $PORT --n 1,2,4 --maxtok 96 --longtok 512 2>&1 | tail -5
  echo "--- 4) quality gate (max_tokens=224 x2, 512 x1) ---"
  for m in 224 224 512; do
    printf "  [score %s] " $m
    python3 $P/score_q4c.py "http://127.0.0.1:$PORT/v1" --skip-needle --max-tokens $m 2>&1 | tail -1
  done
  echo "--- 5) ② context ladder (within the admitted ceiling) ---"
  for NLEN in 8000 32000 60000 70000; do
    printf "  [needle %s] " $NLEN
    python3 $P/score_q4c.py "http://127.0.0.1:$PORT/v1" --needle-tokens $NLEN --skip-cases --max-tokens 224 2>&1 | tail -1
    echo "    health_after=$(curl -s -o /dev/null -w '%{http_code}' -m 10 http://127.0.0.1:$PORT/health)"
  done
  echo "--- 6) ② admission guard: a request over MAXLEN must 400, not kill us ---"
  python3 $P/score_q4c.py "http://127.0.0.1:$PORT/v1" --needle-tokens 90000 --skip-cases --max-tokens 64 2>&1 | tail -1
  echo "    health_after=$(curl -s -o /dev/null -w '%{http_code}' -m 10 http://127.0.0.1:$PORT/health)"
  echo "--- 7) ③ concurrency N=4 (in-graph) then N=8 (out-of-graph) ---"
  python3 $P/bench_q4.py $PORT --n 8 --maxtok 96 --longtok 512 2>&1 | tail -2
  echo "    alive=$(systemctl is-active qwen4-310p)"
  echo "=== verify3 done $(date -u) ==="
} > $P/verify3_$PORT.txt 2>&1
