#!/bin/bash
# WIN36 = one cumulative-behaviour line: same pinned measurement shape, but the
# ladder and the probe are now caller-controlled, and every line carries an HBM
# sample so "leak / fragmentation" is measured rather than assumed.
#
# Why the change of plan: bisect lines a, b and c (12-09 table, first-half revert,
# second-half revert) all returned EXACTLY 87,350 PASS / 130,000 DEAD with
# mount_problems=0.  Reverting either half reproduces the whole table's behaviour,
# which is impossible if a mount in one half caused it.  What those three lines
# share, and what the 12-09 203,114 PASS did NOT have, is a big request in front
# of the measured one: stage decA ran a single needle request on a fresh engine.
# So the variable is not the table -- it is prior long requests.  win36 measures
# that directly.
#
# Caller sets: TAG, PORT, VARIANT_MOUNTS, VARIANT_ENV, VARIANT_CHECKS, and
# optionally VARIANT_LENS (default "130000 130000 130000"), VARIANT_SPEC, VARIANT_PROBE.
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
NAME=q4cum${TAG:?}; PORT=${PORT:-8063}
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
exec >>$P/win36$TAG.out 2>&1
echo "=== win36$TAG open $(date -u) mounts=$VARIANT_MOUNTS lens=\"${VARIANT_LENS:-130000 130000 130000}\" spec=${VARIANT_SPEC:-default} ==="
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then echo "ABORT: port $PORT busy"; exit 1; fi
[ -f "$VARIANT_MOUNTS" ] || { echo "FATAL: missing $VARIANT_MOUNTS"; exit 1; }
SPECUSE='{"method":"mtp","num_speculative_tokens":1}'
# explicit markers instead of unset-vs-empty (a shell trap: ${VAR-default}
# treats "" as SET, which silently disabled MTP on every row that meant "default")
if [ "$VARIANT_SPEC" = off ]; then SPECUSE=""; elif [ -n "$VARIANT_SPEC" ] && [ "$VARIANT_SPEC" != mtp ]; then SPECUSE="$VARIANT_SPEC"; fi
CHECK_FILES="$VARIANT_CHECKS" MOUNTS_FILE="$VARIANT_MOUNTS" \
MODEL=$W8 QUANT=ascend NAME=$NAME PORT=$PORT \
MOUNTS_FILE=$VARIANT_MOUNTS LOG=$P/cumu36$TAG.log MAXLEN=262144 BLOCKS=1800 GMEM=0.90 \
GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
SPEC="$SPECUSE" \
EXTRA_ENV="$VARIANT_ENV" \
SWEEP_ARGS="--lens 4096" BENCH_ARGS="--n 1 --maxtok 32 --longtok 64" \
SCORE_ARGS="--skip-needle --max-tokens 32" \
PROBE_CMD="bash ${VARIANT_PROBE:-$P/q4cumuprobe.sh}" PROBE_ARGS="--go" \
LENS="${VARIANT_LENS:-130000 130000 130000}" WAIT=60 \
  bash $P/win48k_bs.sh
echo "--- verdict $TAG $(date -u) ---"
grep -E "NEEDLE|DEAD|health_after|probe_exit|mount_problems|MISMATCH|NOT-IN-TABLE|HOST-MISSING" \
  $P/cumu36$TAG.log 2>/dev/null | tail -16
grep -E "^=== [0-9]{4}-" $P/hbm_cumu.log 2>/dev/null | head -3
grep -cE "^=== " $P/hbm_cumu.log 2>/dev/null | sed "s/^/hbm_samples=/"
S docker rm -f $NAME >/dev/null 2>&1
echo "=== win36$TAG closed $(date -u) ==="
