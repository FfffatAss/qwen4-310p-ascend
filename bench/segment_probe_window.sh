#!/bin/bash
# Root-cause window probe: reproduce the corrupting shape (two long partial prefills in
# one step) while the GDN/QSA segment probes print.  Sequence matters:
#   P1  sequential pair   -> known-GOOD baseline: every step carries ONE prefill segment
#   P2/P3 concurrent pair -> the failing shape: steps carry TWO segments
# The offline comparison then reads SEG/CGDR lines for the same token ranges and asks
# what changed in cu_seqlens / chunk_idx / pool rows (the kernel sources say the only
# plausible mechanism is fwd_h's SPLIT_N split crossing a segment boundary).
P=/home/user/qwen4-port
BASE=${1:-http://127.0.0.1:8075/v1}
canary(){ curl -s -m 120 "$BASE/completions" -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4","prompt":"Q: What is 17*23? A:","max_tokens":24,"temperature":0}' \
  | grep -o 391 | head -1; }
needle(){ # $1=tokens $2=variant $3=tag
  timeout 900 python3 $P/score_q4c.py "$BASE" --needle-tokens $1 --needle-variant $2 \
    --skip-cases --max-tokens 224 2>&1 | tail -1 | sed "s/^/  [$3] /" | cut -c1-160; }

echo "--- P1) sequential 120K x2 (baseline: one segment per step) ---"
needle 120000 0 "seq-a"
needle 120000 1 "seq-b"
printf "  canary: "; canary
echo "--- P2) 120K || 120K (the corrupting shape) ---"
needle 120000 2 "c1-a" &
needle 120000 3 "c1-b" &
wait
printf "  canary: "; canary
echo "--- P3) 120K || 120K again (different variants, reproducibility) ---"
needle 120000 4 "c2-a" &
needle 120000 5 "c2-b" &
wait
printf "  canary: "; canary
echo "--- P4) 44K || 44K (two shorts that are still 'long' vs the 1024 threshold) ---"
needle 44000 0 "s1-a" &
needle 44000 1 "s1-b" &
wait
printf "  canary: "; canary
echo "--- probe line counts (machine-side log) ---"
for f in $P/q4_gdnseg.txt $P/q4_qsa_stream.txt; do
  printf "%s SEG=%s CGDR=%s POOL1D=%s INSTALL=%s QSA=%s QSA_INSTALL=%s\n" "$(basename $f)" \
    "$(grep -c 'SEG ' $f 2>/dev/null)" "$(grep -c 'CGDR ' $f 2>/dev/null)" \
    "$(grep -c 'POOL1D' $f 2>/dev/null)" "$(grep -c 'INSTALL' $f 2>/dev/null)" \
    "$(grep -c 'QSA ' $f 2>/dev/null)" "$(grep -c 'QSA_INSTALL' $f 2>/dev/null)"
done
echo "PROBE_DONE $(date -u)"
