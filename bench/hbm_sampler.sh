#!/bin/bash
# HBM sampler, v2: v1's `sed -n "/Device ID/,/^$/p"` matched nothing, so the log
# had timestamps only. Dump the plain npu-smi table (parse offline) instead of
# guessing its section markers.
P=/home/user/qwen4-port
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
for i in $(seq 1 200); do
  echo "=== $(date -u '+%F %T')"
  S npu-smi info 2>/dev/null | grep -E "^[|+-]|[ ]HBM|[0-9]+ +[0-9]+/[0-9]+" | head -24
  sleep 10
done
