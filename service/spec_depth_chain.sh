#!/bin/bash
# CHAIN53 = re-open the speculative-depth question on the FIXED geometry.
#
# The campaign had refuted spec n>=2 because "acceptance length 2.25/2.33 but long
# context prefill -42%".  That measurement was taken while the GDN state row index
# was OUT OF BOUNDS (chain50 proved rows=32 vs ids up to 161), i.e. inside an
# engine that was silently corrupting memory on every long request.  A 42 % prefill
# penalty for adding ONE MTP layer (~2.5 % of FLOPs) was never physically
# plausible, so the refutation has to be re-measured before it stays in the book.
#
# Release geometry from promote3: MAXLEN 262144, BLOCKS 1000, Q4_MAMBA_ROWS=off.
# Ports 8083/8084 -- checked free; 8080/8081/8082 are taken on q4-node by existing
# docker-proxy listeners, which silently skipped chain52 row 2.)
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
BASE_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=off Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain53.log; }
exec >>$P/chain53.out 2>&1

runrow(){
  local N=$1 PORT=$2
  local NAME="q4sp53$N"
  echo "=== chain53 row spec n=$N $(date -u) ==="
  if ss -ltn 2>/dev/null | grep -q ":$PORT "; then log "ABORT row n=$N: port $PORT busy"; return 1; fi
  SEQ="44000:0 44000:0 120000:0 200000:0" \
  MOUNTS_FILE=$P/mounts150rel.txt \
  CHECK_FILES="$(cat $P/mounts150rel.txt.checks)" \
  MODEL=$W8 QUANT=ascend NAME=$NAME PORT=$PORT \
  LOG=$P/sp53$N.log MAXLEN=262144 BLOCKS=1000 GMEM=0.90 \
  GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
  SPEC="{\"method\":\"mtp\",\"num_speculative_tokens\":$N}" \
  EXTRA_ENV="$BASE_ENV" \
  SWEEP_ARGS="--lens 4096,16384" BENCH_ARGS="--n 1,2,4 --maxtok 96 --longtok 512" \
  SCORE_ARGS="--skip-needle --max-tokens 224" \
  PROBE_CMD="bash $P/q4verifyandvar.sh" PROBE_ARGS="--go" WAIT=60 \
    bash $P/win48k_bs.sh
  echo "--- row n=$N verdict $(date -u) ---"
  grep -E "NEEDLE|canary=|health_after|DEAD|SCORE|decode_agg_tok_s|prefill_tok_s|probe_exit|out of memory" \
    $P/sp53$N.log 2>/dev/null | sed "s/(Worker_TP[0-9]* pid=[0-9]*) //" | tail -14 | cut -c1-190
  S docker rm -f $NAME >/dev/null 2>&1
  log "chain53 row n=$N finished"
}

log "chain53 armed: waits for verify5, then spec n=2 and n=3 on the fixed geometry"
for i in $(seq 1 60); do
  [ "$(grep -c 'verify5 done' $P/verify5_8019.txt 2>/dev/null)" != "0" ] && break
  sleep 45
done
echo "--- verify5 verdict seen by chain53 ---"
grep -E "MM_PROBE|SCORE|needle|NEEDLE|health_after|alive=|N=8" $P/verify5_8019.txt 2>/dev/null | tail -16 | cut -c1-190

S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p
bash $P/waitidle.sh 420 || log "WARN chips not idle before n=2"
runrow 2 8083
bash $P/waitidle.sh 420 || log "WARN chips not idle before n=3"
runrow 3 8084
log "chain53 done -> restoring release"
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain53 closed $(date -u) ==="
