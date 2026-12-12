#!/bin/bash
# CHAIN55 = the SECOND half of the long-context bug: concurrency.
#
# SOAK proved sequential safety (44K x4 variants + 120K + 200K all PASS, no
# restarts). conc-long then showed:
#   120K || 120K -> p0 PASS(169s), p1 GARBAGE
#   200K || 44K  -> engine DIED (RemoteDisconnected -> Connection refused),
#                  SCORE 0/16, MM 0/4, service had to restart
# So fixing the out-of-bounds state row was necessary but NOT sufficient: the
# remaining mechanism needs two long prefills sharing one scheduler step.
#
# row1 = DIAGNOSTIC: release mounts + the win49 STEP/DIFF probe (Q4_POOLDIFF=1,
#        no wiping) + the concurrent probe. STEP lines print per-step
#        npre / has_init / own=<all state rows of the batch>, which is what tells
#        us what a num_prefills=2 step actually hands the kernels.
# row2 = MITIGATION TEST, code-free: BLOCKS 1000 -> 600 makes the KV pool 230,400
#        tokens, so two 120K (or 200K+44K) can NO LONGER be admitted together --
#        the scheduler must serialize long prefills, removing the failing shape
#        while still admitting a single 200K request. Also cheaper (state rows
#        = 600 => 2.5 GB instead of 4.18 GB).
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
BASE_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=off Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain55.log; }
# --- anti-double-arm guard (12-12: I armed this chain twice; two win48k_bs
# instances fought over the same container names/ports/log files: docker name
# Conflict, 'mounts=86' (doubled), interleaved lines) ---
if [ "$(pgrep -fc "bash /home/user/qwen4-port/q4chain55.sh")" -gt 1 ]; then
  echo "another chain55 is already running; refusing to double-arm" >&2
  exit 1
fi
: > $P/chain55.out        # never grep a stale 'closed' marker from a previous run
exec >>$P/chain55.out 2>&1

runrow(){
  local TAG=$1 BLOCKS=$2 PORT=$3 MOUNTS=$4 EXE=$5
  local NAME="q4c55$TAG"
  echo "=== chain55 row $TAG $(date -u) BLOCKS=$BLOCKS mounts=$MOUNTS extra='$EXE' ==="
  if ss -ltn 2>/dev/null | grep -q ":$PORT "; then log "ABORT row $TAG: port $PORT busy"; return 1; fi
  MOUNTS_FILE=$P/$MOUNTS \
  CHECK_FILES="$(cat $P/$MOUNTS.checks 2>/dev/null)" \
  MODEL=$W8 QUANT=ascend NAME=$NAME PORT=$PORT \
  LOG=$P/c55$TAG.log MAXLEN=262144 BLOCKS=$BLOCKS GMEM=0.90 \
  GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
  SPEC='{"method":"mtp","num_speculative_tokens":1}' \
  EXTRA_ENV="$BASE_ENV $EXE" \
  SWEEP_ARGS="--lens 4096" BENCH_ARGS="--n 1 --maxtok 32 --longtok 64" \
  SCORE_ARGS="--skip-needle --max-tokens 224" \
  PROBE_CMD="bash $P/q4conc2probe.sh" PROBE_ARGS="--go" WAIT=60 \
    bash $P/win48k_bs.sh
  echo "--- row $TAG verdict $(date -u) ---"
  grep -E "\[120K|\[200K|\[44K|\[x|canary|^SCORE|PROBE_DONE|DEAD|out of memory|ErrCode|507015" \
    $P/c55$TAG.log 2>/dev/null | tail -16 | cut -c1-185
  S docker rm -f $NAME >/dev/null 2>&1
  log "chain55 row $TAG finished"
}

log "chain55 armed: diag (probe, BLOCKS=1000) then mitigation (BLOCKS=600)"
S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p
bash $P/waitidle.sh 420 || log "WARN chips not idle before diag"
rm -f $P/q4_pf.txt
runrow diag 1000 8087 mounts195poolfix.txt "Q4_POOLDIFF=1"
echo "--- diag STEP signatures ---"
grep -E "^STEP" $P/q4_pf.txt 2>/dev/null | awk '{print $4, $5, $6, $7, $8, $9}' | sort | uniq -c | sort -rn | head -12 | cut -c1-170
bash $P/waitidle.sh 420 || log "WARN chips not idle before mitigation"
runrow mit 600 8088 mounts150rel.txt ""
log "chain55 done -> restoring release"
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain55 closed $(date -u) ==="
