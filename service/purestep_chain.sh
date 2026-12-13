#!/bin/bash
# CHAIN61 = v3 "pure step" cap: the design the two threshold experiments point at.
#
# chain56: cap-only (every partial prefill serialized) -> safe, N=4 62.2
# chain59: v2 threshold=1024 (remaining-based)          -> N=4 106.6 but 200K FAILS
#          (a long request's <1024-token tail escaped metering and shared a step)
# chain60: v2 threshold=128                             -> N=4 107.9, all long shapes
#          PASS, mixing at <=127 tokens harmless; only a degenerate 142-token needle
#          failed, which is measured standalone here (T0) to separate test artifact
#          from concurrency.
# v3 (mkpartialsched3.py): classify by TOTAL prompt (static, no tail escape) and let a
# step carry EITHER one long chunk OR any number of short chunks, never a mix.
# CPU suite: 76 checks, incl. re-producing v2's killer step and showing v3 defers it.
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
BASE_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=off Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain61.log; }

exec 9>/tmp/q4chain61.lock
if ! flock -n 9; then
  echo "another chain61 holds /tmp/q4chain61.lock" >&2
  exit 1
fi
: > $P/chain61.out
exec >>$P/chain61.out 2>&1

if [ ! -f $P/mounts202sched3.txt ]; then log "ABORT: mounts202sched3.txt missing"; exit 1; fi
if ss -ltn 2>/dev/null | grep -q ":8095 "; then log "ABORT: port 8095 busy"; exit 1; fi

log "chain61 armed: v3 pure-step cap=1 longthr=1024 at BLOCKS=2600"
S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p
bash $P/waitidle.sh 420 || log "WARN chips not idle"
rm -f $P/q4_partial_prefill3.txt
NAME=q4c61v3 PORT=8095 \
MOUNTS_FILE=$P/mounts202sched3.txt \
CHECK_FILES="$(cat $P/mounts202sched3.txt.checks 2>/dev/null)" \
MODEL=$W8 QUANT=ascend LOG=$P/c61v3.log MAXLEN=262144 BLOCKS=2600 GMEM=0.90 \
GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
SPEC='{"method":"mtp","num_speculative_tokens":1}' \
EXTRA_ENV="$BASE_ENV Q4_MAX_PARTIAL_PREFILLS=1 Q4_PP_LONG_TOKENS=1024" \
SWEEP_ARGS="--lens 4096" BENCH_ARGS="--n 1,2,4 --maxtok 96 --longtok 512" \
SCORE_ARGS="--skip-needle --max-tokens 224" \
PROBE_CMD="bash $P/q4conc5probe.sh" PROBE_ARGS="--go" WAIT=60 \
  bash $P/win48k_bs.sh
echo "--- chain61 verdict $(date -u) ---"
grep -hE "NPU KV cache size|Q4PP GATE" $P/log_c61v3.txt 2>/dev/null | tail -2 | cut -c1-210
grep -E "\[short-alone|\[s[0-7]\]|\[t5s[0-7]\]|\[200K|\[44K|\[120K|\[x[0-9]|^SCORE|PROBE_DONE|canary|DEAD|507015|out of memory" \
  $P/c61v3.log 2>/dev/null | tail -32 | cut -c1-178
echo "--- N=1/2/4 band ---"
grep -E "^N=[124] " $P/c61v3.log 2>/dev/null | cut -c1-160
echo "--- Q4PP regimes (nshort / longthr) ---"
grep -hoE "cap=[0-9]+ npre=[0-9]+ ndec=[0-9]+ nshort=[0-9]+ deferred=[0-9]+ deferred_short=[0-9]+ longthr=[0-9]+" \
  $P/log_c61v3.txt $P/q4_partial_prefill3.txt 2>/dev/null | sort | uniq -c | sort -rn | head -8
echo "--- purity check: steps that had BOTH a long and a short chunk (must be 0) ---"
grep -hoE "npre=[1-9][0-9]* .*nshort=[1-9][0-9]*" $P/log_c61v3.txt $P/q4_partial_prefill3.txt 2>/dev/null | wc -l
S docker rm -f $NAME >/dev/null 2>&1
log "chain61 done -> restoring release"
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain61 closed $(date -u) ==="
