#!/bin/bash
# CHAIN59 = threshold variant of the partial-prefill cap, on the shipping geometry.
#
# Why.  cap=1 without a threshold is safe (chain56 A/B) but it also serializes
# SHORT prefills: a canary waits behind one 200K prefill (~250 s), and the release
# measured N=4 aggregate 63.2 tok/s where the pre-cap release did 82-91, with
# TTFT up to 2.9 s.  mkpartialsched2.py adds Q4_PP_LONG_TOKENS: only requests with
# `prompt - computed >= threshold` consume a slot or get deferred; threshold=0 is
# provably identical to the validated v1 patch (algebraic + 11-scenario decision
# traces).  We ship 1024 -- small enough that the unmetered mixing window is a
# request's last <1024 tokens, big enough to free the 11-token/1K cases.
#
# One row only (40 min, and the 310P3 forces serial windows):
#   mounts201sched2.txt (release + v2 scheduler), BLOCKS=2600, cap=1, longthr=1024
#   probe = q4conc3probe.sh, whose new shape S1 (200K || 1K) deliberately
#   co-schedules a short prefill with a long one -- the regime only the threshold
#   allows.  If the corruption were really "any two partial prefills per step",
#   S1 is where it shows up.
# Evidence wanted: every NEEDLE PASS, SCORE 16/16, N=4 back in the 80-91 band,
# Q4PP lines with longthr=1024 and npre<=1 for long requests.
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
BASE_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=off Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain59.log; }

exec 9>/tmp/q4chain59.lock
if ! flock -n 9; then
  echo "another chain59 holds /tmp/q4chain59.lock" >&2
  exit 1
fi
: > $P/chain59.out
exec >>$P/chain59.out 2>&1

# the release re-verification (q4recheck.sh) owns the chips first; 310P3 allows one
# process per chip, so wait rather than collide.
for i in $(seq 1 40); do
  grep -q RECHECK_DONE $P/recheck.out 2>/dev/null && break
  sleep 60
done
if ! grep -q RECHECK_DONE $P/recheck.out 2>/dev/null; then
  log "ABORT: recheck did not finish within 40 min; not colliding with it"
  exit 1
fi
if [ ! -f $P/mounts201sched2.txt ]; then
  log "ABORT: $P/mounts201sched2.txt missing (run mk201sched2.sh first)"
  exit 1
fi

log "chain59 armed: threshold variant, BLOCKS=2600, cap=1 longthr=1024"
S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p
bash $P/waitidle.sh 420 || log "WARN chips not idle"
rm -f $P/q4_partial_prefill2.txt
NAME=q4c59thr PORT=8093 \
MOUNTS_FILE=$P/mounts201sched2.txt \
CHECK_FILES="$(cat $P/mounts201sched2.txt.checks 2>/dev/null)" \
MODEL=$W8 QUANT=ascend LOG=$P/c59thr.log MAXLEN=262144 BLOCKS=2600 GMEM=0.90 \
GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
SPEC='{"method":"mtp","num_speculative_tokens":1}' \
EXTRA_ENV="$BASE_ENV Q4_MAX_PARTIAL_PREFILLS=1 Q4_PP_LONG_TOKENS=1024" \
SWEEP_ARGS="--lens 4096" BENCH_ARGS="--n 1,2,4 --maxtok 96 --longtok 512" \
SCORE_ARGS="--skip-needle --max-tokens 224" \
PROBE_CMD="bash $P/q4conc3probe.sh" PROBE_ARGS="--go" WAIT=60 \
  bash $P/win48k_bs.sh
echo "--- chain59 verdict $(date -u) ---"
grep -hE "NPU KV cache size|Q4PP GATE" $P/log_c59thr.txt 2>/dev/null | tail -3 | cut -c1-200
grep -E "\[200K|\[1K|\[120K|\[44K|\[x[0-9]|^SCORE|PROBE_DONE|canary|DEAD|507015|out of memory" \
  $P/c59thr.log 2>/dev/null | tail -24 | cut -c1-180
echo "--- N=1/2/4 band ---"
grep -E "^N=[124] " $P/c59thr.log 2>/dev/null | cut -c1-160
echo "--- Q4PP (longthr / npre / deferred_long) ---"
grep -hoE "cap=[0-9]+ npre=[0-9]+ ndec=[0-9]+ deferred=[0-9]+ deferred_long=[0-9]+ longthr=[0-9]+" \
  $P/log_c59thr.txt $P/q4_partial_prefill2.txt 2>/dev/null | sort | uniq -c | sort -rn | head -8
S docker rm -f $NAME >/dev/null 2>&1
log "chain59 done -> restoring release"
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain59 closed $(date -u) ==="
