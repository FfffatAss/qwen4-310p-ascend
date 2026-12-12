#!/bin/bash
# CHAIN50 = the win49 finding, tested.
#
# win49 STEP lines (live GDN wrapper, layer 0, one line per prefill step):
#   short requests : own=[1] [3] [6] [7] [8] [9]      (in range)
#   44,714 tokens  : own=[119]  (21 continuation chunks all the same row)
#   60,950 tokens  : own=[161]
#   state tensor   : rows=32  conv_shape=(32,4,1024) ssm_shape=(32,4,128,128)
# 119 = cdiv(44714,384)+2 and 161 = cdiv(60950,384)+2, i.e. the mamba block id is
# allocated from the SAME global BlockPool as the attention blocks, right after
# the request's attention blocks.  Q4_MAMBA_ROWS=auto (my own mkmblockcount.py)
# sizes the per-layer state tensors to 32 rows, so any request needing ~30+
# attention blocks indexes its recurrent state OUT OF BOUNDS: the request itself
# still answers (it reads back the same wrong address) while trampling whatever
# allocation follows -> every later request is garbage; farther out = unmapped ->
# "MTE accesses an invalid GM address" / aicore 507015.  That accounts for the
# contamination, the ~48,768 cliff, and why the cliff moves with max_model_len.
#
# Fix candidate: stop narrowing the state pool -- Q4_MAMBA_ROWS=off leaves rows =
# kv_cache_config.num_blocks, which is the global id bound by construction.
# Memory: real page 139,264 B/row x ~30 GDN layers = 4.18 GB at BLOCKS=1000
# (vs 7.08 GB attention at BLOCKS=1000), so BLOCKS must come down from 1800.
# Row 2 is the control at the SAME BLOCKS: it must still poison, or the win is
# attributable to the block count rather than the row count.
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
BASE_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain50.log; }
exec >>$P/chain50.out 2>&1

runrow(){
  local TAG=$1 ROWS=$2 PORT=$3
  local NAME="q4mr$TAG"
  echo "=== chain50 row $TAG $(date -u) Q4_MAMBA_ROWS=$ROWS BLOCKS=1000 ==="
  if ss -ltn 2>/dev/null | grep -q ":$PORT "; then log "ABORT row $TAG: port $PORT busy"; return 1; fi
  SEQ="44000:0 44000:0 120000:0 200000:0" \
  MOUNTS_FILE=$P/mounts150rel.txt \
  CHECK_FILES="$(cat $P/mounts150rel.txt.checks)" \
  MODEL=$W8 QUANT=ascend NAME=$NAME PORT=$PORT \
  LOG=$P/mr$TAG.log MAXLEN=262144 BLOCKS=1000 GMEM=0.90 \
  GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
  SPEC='{"method":"mtp","num_speculative_tokens":1}' \
  EXTRA_ENV="$BASE_ENV Q4_MAMBA_ROWS=$ROWS" \
  SWEEP_ARGS="--lens 4096" BENCH_ARGS="--n 1 --maxtok 32 --longtok 64" \
  SCORE_ARGS="--skip-needle --max-tokens 224" \
  PROBE_CMD="bash $P/q4verifyandvar.sh" PROBE_ARGS="--go" WAIT=60 \
    bash $P/win48k_bs.sh
  S docker rm -f $NAME >/dev/null 2>&1
  log "row $TAG (Q4_MAMBA_ROWS=$ROWS) finished"
}

log "chain50 armed: rows=off then rows=auto(control), BLOCKS=1000, seq 44K 44K 120K 200K"
S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p

bash $P/waitidle.sh 420 || log "WARN chips not idle before row off"
runrow off off 8077
echo "--- row off verdict $(date -u) ---"
grep -E "Mamba backing|NEEDLE|canary=|health_after|DEAD|SCORE|Setting attention block size|probe_exit" $P/mroff.log 2>/dev/null | tail -16 | cut -c1-190

bash $P/waitidle.sh 420 || log "WARN chips not idle before row auto"
runrow auto auto 8078
echo "--- row auto(control) verdict $(date -u) ---"
grep -E "Mamba backing|NEEDLE|canary=|health_after|DEAD|SCORE|Setting attention block size|probe_exit" $P/mrauto.log 2>/dev/null | tail -16 | cut -c1-190

log "chain50 done -> restoring release"
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain50 closed $(date -u) ==="
