#!/bin/bash
# CHAIN57 = harvest the HBM we are leaving on the table.
#
# Why: the promoted release (--num-gpu-blocks-override 1000) reports, per chip,
#   weights 10.88 GiB + activation 1.14 + non-torch 0.61 + graph 0.20 = 12.83 GiB
#   Current KV cache memory: 9.16 GiB
#   "or --kv-cache-memory=30752742912 (28.64 GiB) to fully utilize NPU free memory"
# i.e. KV could be ~3.1x bigger than the 1000 blocks we shipped.  The 1000 figure
# came from an *inference* ("rows=off costs 4.18 GB, so 1800 must not fit"), never
# from a measurement, and npu-smi now shows only ~22/44 GiB used per chip.
#
# row p2600 : MAXLEN=262144 BLOCKS=2600 (KV pool ~998,400 tokens = 3.8x 262144)
#             -> must load, score 16/16, needle 203,114 still PASS, speed unchanged.
# row x524  : MAXLEN=524288 BLOCKS=2600 + needle 400,000
#             -> does the old "262,144 ceiling" come from our pool guard or from
#                something structural (block-table width / QSA indexer slot space)?
#             Both rows are pure capacity probes: no concurrency probe (we already
#             know two long prefills sharing a step is broken at any pool size).
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
BASE_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=off Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain57.log; }

# Anti-double-arm: argv matching (pgrep -f, or grep -x over `ps -eo args=`) is
# unreliable here — the arm wrapper's argv contains the same literal path, and
# `ps` also shows the `setsid` parent, so a single legitimate arm can count 2+
# and the guard refuses itself.  Use an flock instead.
exec 9>/tmp/q4chain57.lock
if ! flock -n 9; then
  echo "another chain57 holds /tmp/q4chain57.lock; refusing to double-arm" >&2
  exit 1
fi
: > $P/chain57.out
exec >>$P/chain57.out 2>&1

runrow(){
  local TAG=$1 PORT=$2 ML=$3 BL=$4 NEEDLE=$5
  local NAME="q4c57$TAG"
  echo "=== chain57 row $TAG $(date -u) MAXLEN=$ML BLOCKS=$BL needle=$NEEDLE ==="
  if ss -ltn 2>/dev/null | grep -q ":$PORT "; then log "ABORT row $TAG: port $PORT busy"; return 1; fi
  MOUNTS_FILE=$P/mounts150rel.txt \
  CHECK_FILES="$(cat $P/mounts150rel.txt.checks 2>/dev/null)" \
  MODEL=$W8 QUANT=ascend NAME=$NAME PORT=$PORT \
  LOG=$P/c57$TAG.log MAXLEN=$ML BLOCKS=$BL GMEM=0.90 \
  GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
  SPEC='{"method":"mtp","num_speculative_tokens":1}' \
  EXTRA_ENV="$BASE_ENV" \
  SWEEP_ARGS="--lens 4096" BENCH_ARGS="--n 1 --maxtok 32 --longtok 64" \
  SCORE_ARGS="--needle-tokens $NEEDLE --max-tokens 224" \
  WAIT=60 bash $P/win48k_bs.sh
  echo "--- row $TAG facts $(date -u) ---"
  grep -hE "NPU KV cache size|Maximum concurrency|Actual usage|to fully utilize" $P/c57$TAG.log 2>/dev/null | tail -3 | cut -c1-230
  grep -E "NEEDLE|^SCORE|prefill|decode|out of memory|No available memory|507015|Traceback" $P/c57$TAG.log 2>/dev/null | tail -12 | cut -c1-185
  S docker rm -f $NAME >/dev/null 2>&1
  log "chain57 row $TAG finished"
}

log "chain57 armed: pool ceiling p2600 then context ceiling x524"
S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p
bash $P/waitidle.sh 420 || log "WARN chips not idle before p2600"
runrow p2600 8091 262144 2600 203114
bash $P/waitidle.sh 420 || log "WARN chips not idle before x524"
runrow x524 8092 524288 2600 400000
log "chain57 done -> restoring release"
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain57 closed $(date -u) ==="
