#!/bin/bash
# CHAIN52 = pay back the memory the fix cost us.
#
# chain50 fixed correctness with rows=off (state rows = num_blocks = the global
# block-id ceiling) and had to cut BLOCKS 1800 -> 1000, so the KV pool fell from
# 691,200 to 384,000 tokens.  The state cost scales with the NUMBER OF BLOCKS, not
# with tokens -- so making the storage block bigger makes the same token pool
# cheap again:  --block-size 1536  (patch_mamba_config_310 keeps an explicitly
# larger block size: it only overwrites when block_size < attn_block_size).
#
#   BS=1536 BLOCKS=260  -> pool 399,360 tok;  attention 260x1.57MBx10 = 4.1 GB;
#                          state 260 rows x 139,264 B x 30 = 1.04 GB  => 5.1 GB
#   BS=1536 BLOCKS=450  -> pool 691,200 tok (back to the release pool); 4.9 GB +
#                          1.8 GB = 6.7 GB  (within the 8.1 GB chain50 proved)
# Watch the "Mamba backing ... (N rows" line: if the padded page (not the real
# 139,264 B) is used, row memory explodes and row2 will OOM -- that is the
# discriminator for whether Q4_STATE_POOL=real still applies at BS=1536.
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
BASE_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain52.log; }
exec >>$P/chain52.out 2>&1

runrow(){
  local TAG=$1 BS=$2 BLOCKS=$3 PORT=$4
  local NAME="q4c52$TAG"
  echo "=== chain52 row $TAG $(date -u) BS=$BS BLOCKS=$BLOCKS ==="
  if ss -ltn 2>/dev/null | grep -q ":$PORT "; then log "ABORT row $TAG: port $PORT busy"; return 1; fi
  SEQ="44000:0 44000:0 120000:0 200000:0" \
  MOUNTS_FILE=$P/mounts150rel.txt \
  CHECK_FILES="$(cat $P/mounts150rel.txt.checks)" \
  MODEL=$W8 QUANT=ascend NAME=$NAME PORT=$PORT \
  LOG=$P/c52$TAG.log MAXLEN=262144 BLOCKS=$BLOCKS GMEM=0.90 \
  BS=$BS GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
  SPEC='{"method":"mtp","num_speculative_tokens":1}' \
  EXTRA_ENV="$BASE_ENV Q4_MAMBA_ROWS=off" \
  SWEEP_ARGS="--lens 4096" BENCH_ARGS="--n 1 --maxtok 32 --longtok 64" \
  SCORE_ARGS="--skip-needle --max-tokens 224" \
  PROBE_CMD="bash $P/q4verifyandvar.sh" PROBE_ARGS="--go" WAIT=60 \
    bash $P/win48k_bs.sh
  echo "--- row $TAG verdict $(date -u) ---"
  grep -E "Mamba backing|extra Mamba block pools|Setting attention block size|NEEDLE|canary=|health_after|DEAD|SCORE|probe_exit|out of memory|ErrCode" \
    $P/c52$TAG.log 2>/dev/null | sed "s/(Worker_TP[0-9]* pid=[0-9]*) //" | tail -14 | cut -c1-190
  S docker rm -f $NAME >/dev/null 2>&1
  log "chain52 row $TAG (BS=$BS BLOCKS=$BLOCKS) finished"
}

log "chain52 armed: waits for verify5, then bs1536/blocks260 and bs1536/blocks450"
for i in $(seq 1 80); do
  grep -q "verify5 done" $P/verify5_8019.txt 2>/dev/null && break
  sleep 45
done
echo "--- verify5 tail seen by chain52 ---"
tail -22 $P/verify5_8019.txt 2>/dev/null | cut -c1-190

S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p
bash $P/waitidle.sh 420 || log "WARN chips not idle before row 1536a"
runrow 1536a 1536 260 8079
bash $P/waitidle.sh 420 || log "WARN chips not idle before row 1536b"
runrow 1536b 1536 450 8080
log "chain52 done -> restoring release"
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain52 closed $(date -u) ==="
