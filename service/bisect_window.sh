#!/bin/bash
# WIN35 = one line of the long-context regression bisect.
#
# Fact that started it (12-12 log archaeology): on 12-09 the 203,114-token needle
# PASSED six times in win82_decA/grpwy8/grpmaxmc3 with THIS image, this
# checkpoint, MAXLEN 262,144, BLOCKS 1800, CAPS [1,8].  On 12-11 the same request
# returns '(((+++' garbage and today's release table dies at 90,000.  The mount
# table is the only thing that changed, so the wall is a regression I introduced.
#
# Everything here is pinned to the 12-09 measurement shape on purpose: plain W8A8
# checkpoint, --language-model-only (win48k_bs always passes it), graph ON,
# CAPS [1,8].  The only free variable comes from the caller:
#   TAG            variant id (a/b/c/d)
#   VARIANT_MOUNTS mount table for that variant
#   VARIANT_ENV    env for that variant
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
NAME=q4bis${TAG:?}; PORT=${PORT:-8056}
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
exec >>$P/win35$TAG.out 2>&1
echo "=== win35$TAG open $(date -u) mounts=$VARIANT_MOUNTS ==="
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then echo "ABORT: port $PORT busy"; exit 1; fi
[ -f "$VARIANT_MOUNTS" ] || { echo "FATAL: missing $VARIANT_MOUNTS"; exit 1; }
CHECK_FILES="$VARIANT_CHECKS" MOUNTS_FILE="$VARIANT_MOUNTS" \
MODEL=$W8 QUANT=ascend NAME=$NAME PORT=$PORT \
MOUNTS_FILE=$VARIANT_MOUNTS LOG=$P/bisect$TAG.log MAXLEN=262144 BLOCKS=1800 GMEM=0.90 \
GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
SPEC='{"method":"mtp","num_speculative_tokens":1}' \
EXTRA_ENV="$VARIANT_ENV" \
SWEEP_ARGS="--lens 4096" BENCH_ARGS="--n 1 --maxtok 32 --longtok 64" \
SCORE_ARGS="--skip-needle --max-tokens 32" \
PROBE_CMD="bash $P/q4bisectprobe.sh" PROBE_ARGS="--go" \
LENS="86000 130000 203000" WAIT=60 \
  bash $P/win48k_bs.sh
echo "--- verdict $TAG $(date -u) ---"
grep -E "NEEDLE|DEAD|health_after|probe_exit|mount_problems|MISMATCH|NOT-IN-TABLE|HOST-MISSING" \
  $P/bisect$TAG.log 2>/dev/null | tail -20
S docker rm -f $NAME >/dev/null 2>&1
echo "=== win35$TAG closed $(date -u) ==="
