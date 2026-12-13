#!/bin/bash
# CHAIN60 = shrink the threshold until the mixing is provably harmless.
#
# chain59 (longthr=1024): N=4 106.6 tok/s (vs 62.2 with cap-only) BUT the 200K needle
# failed in S1 (200K||1K) and S3 (200K||44K) and the battery fell to 15/16 ⇒ a
# 1024-token unmetered window is enough to re-trigger the corruption.
# chain56 (cap-only, threshold=0): every shape PASS, N=4 62-63.
# So the question is where the boundary is.  This row tries longthr=128: the
# 11-token class (canary, N=4 bench) stays free, while every real prefill (>=128
# remaining) is serialized against other longs.  Any allowed overlap is then a
# chunk of <=127 tokens -- the measured-harmless class was 70||70 tokens.
# Probe = q4conc4probe.sh, which adds S0 (200K||120tok, the allowed-mixing regime)
# and S5 (200K||10 short QA, mixing stress on both sides).
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
BASE_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=off Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain60.log; }

exec 9>/tmp/q4chain60.lock
if ! flock -n 9; then
  echo "another chain60 holds /tmp/q4chain60.lock" >&2
  exit 1
fi
: > $P/chain60.out
exec >>$P/chain60.out 2>&1

if [ ! -f $P/mounts201sched2.txt ]; then
  log "ABORT: $P/mounts201sched2.txt missing"
  exit 1
fi
if ss -ltn 2>/dev/null | grep -q ":8094 "; then log "ABORT: port 8094 busy"; exit 1; fi

log "chain60 armed: cap=1 longthr=128 at BLOCKS=2600"
S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p
bash $P/waitidle.sh 420 || log "WARN chips not idle"
rm -f $P/q4_partial_prefill2.txt
NAME=q4c60t128 PORT=8094 \
MOUNTS_FILE=$P/mounts201sched2.txt \
CHECK_FILES="$(cat $P/mounts201sched2.txt.checks 2>/dev/null)" \
MODEL=$W8 QUANT=ascend LOG=$P/c60t128.log MAXLEN=262144 BLOCKS=2600 GMEM=0.90 \
GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
SPEC='{"method":"mtp","num_speculative_tokens":1}' \
EXTRA_ENV="$BASE_ENV Q4_MAX_PARTIAL_PREFILLS=1 Q4_PP_LONG_TOKENS=128" \
SWEEP_ARGS="--lens 4096" BENCH_ARGS="--n 1,2,4 --maxtok 96 --longtok 512" \
SCORE_ARGS="--skip-needle --max-tokens 224" \
PROBE_CMD="bash $P/q4conc4probe.sh" PROBE_ARGS="--go" WAIT=60 \
  bash $P/win48k_bs.sh
echo "--- chain60 verdict $(date -u) ---"
grep -hE "NPU KV cache size|Q4PP GATE" $P/log_c60t128.txt 2>/dev/null | tail -2 | cut -c1-200
grep -E "\[200K|\[1K|\[120|\[120K|\[44K|\[x[0-9]|qa[0-9]|^SCORE|PROBE_DONE|canary|DEAD|507015|out of memory" \
  $P/c60t128.log 2>/dev/null | tail -28 | cut -c1-180
echo "--- N=1/2/4 band ---"
grep -E "^N=[124] " $P/c60t128.log 2>/dev/null | cut -c1-160
echo "--- Q4PP regimes ---"
grep -hoE "cap=[0-9]+ npre=[0-9]+ ndec=[0-9]+ deferred=[0-9]+ deferred_long=[0-9]+ longthr=[0-9]+" \
  $P/log_c60t128.txt $P/q4_partial_prefill2.txt 2>/dev/null | sort | uniq -c | sort -rn | head -6
S docker rm -f $NAME >/dev/null 2>&1
log "chain60 done -> restoring release"
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain60 closed $(date -u) ==="
