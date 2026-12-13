#!/bin/bash
# CHAIN56 = real fix attempt for the concurrency bug: cap *partial prefills per
# scheduler step* (this vLLM build has no max_num_partial_prefills).
#
# Evidence being attacked: two long prefills sharing one step corrupt each other
# (120K||120K -> one garbage; 200K||44K -> engine dies), while npre=2 with SHORT
# prefills is harmless and npre=1 long prefills are perfect.  Shrinking the KV
# pool (BLOCKS=600) hides the shape but is a soft edge (two ~105K requests can
# still share a step).
#
# row1 = patch ON  : mounts200sched.txt (release + patched scheduler.py) plus the
#                    win49 GDN probe (gdn_310 STEP/DIFF) so the STEP lines show the
#                    per-step npre distribution -> must never show a step with two
#                    unfinished-prefill requests.  Q4_MAX_PARTIAL_PREFILLS=1.
# row2 = patch OFF : same mounts, env unset  -> the concurrency probe MUST fail
#                    again.  Without this control the mount itself could be the
#                    thing that changed behaviour.
# Both rows run at BLOCKS=2600 — the pool chain57 validated on 12-12 (KV cache
# 992,102 tokens = 3.78x of 262,144, HBM 36.3/44.2 GiB per chip, score 16/16,
# needle 206,282 PASS in 250.8s, agg_decode 32.3 tok/s).  A bigger pool makes the
# failing shape *more* available, so this is the geometry that has to be proven
# safe, not the 1000-block one we currently ship.
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
BASE_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=off Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain56.log; }

# anti-double-arm guard (chain55 burned two windows on a double arm).
# Use flock, not argv matching: the arm wrapper's argv and the `setsid` parent
# both contain "bash <abs path>", so counting argv matches refuses a legitimate
# single arm (chain57 hit exactly that three times on 12-12).
exec 9>/tmp/q4chain56.lock
if ! flock -n 9; then
  echo "another chain56 holds /tmp/q4chain56.lock; refusing to double-arm" >&2
  exit 1
fi
: > $P/chain56.out
exec >>$P/chain56.out 2>&1

runrow(){
  local TAG=$1 PORT=$2 EXE=$3
  local NAME="q4c56$TAG"
  echo "=== chain56 row $TAG $(date -u) BLOCKS=$BL extra='$EXE' ==="
  if ss -ltn 2>/dev/null | grep -q ":$PORT "; then log "ABORT row $TAG: port $PORT busy"; return 1; fi
  if [ ! -f $P/mounts200sched.txt ]; then log "ABORT: $P/mounts200sched.txt missing"; return 1; fi
  MOUNTS_FILE=$P/mounts200sched.txt \
  CHECK_FILES="$(cat $P/mounts200sched.txt.checks 2>/dev/null)" \
  MODEL=$W8 QUANT=ascend NAME=$NAME PORT=$PORT \
  LOG=$P/c56$TAG.log MAXLEN=262144 BLOCKS=$BL GMEM=0.90 \
  GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
  SPEC='{"method":"mtp","num_speculative_tokens":1}' \
  EXTRA_ENV="$BASE_ENV $EXE" \
  SWEEP_ARGS="--lens 4096" BENCH_ARGS="--n 1 --maxtok 32 --longtok 64" \
  SCORE_ARGS="--skip-needle --max-tokens 224" \
  PROBE_CMD="bash $P/q4conc2probe.sh" PROBE_ARGS="--go" WAIT=60 \
    bash $P/win48k_bs.sh
  echo "--- row $TAG verdict $(date -u) ---"
  grep -E "\[120K|\[200K|\[44K|\[x|canary=|^SCORE|PROBE_DONE|probe_exit|DEAD|507015|out of memory" \
    $P/c56$TAG.log 2>/dev/null | tail -18 | cut -c1-185
  # The cap's own heartbeat (patched scheduler, site F) is the proof the mount was
  # live and how often it deferred.  `Q4PP GATE` is printed once at the first
  # schedule() call: its presence proves the patched schedule() is the live one
  # (no subclass shadows it); its absence means the mount did not take effect.
  echo "--- Q4PP gate announcement (liveness) ---"
  grep -h "Q4PP GATE" $P/log_c56$TAG.txt $P/q4_partial_prefill.txt 2>/dev/null | head -2 | cut -c1-200
  echo "--- Q4PP cap heartbeat (cap/npre/ndec/deferred histogram) ---"
  grep -hoE "cap=[0-9]+ npre=[0-9]+ ndec=[0-9]+ deferred=[0-9]+" $P/log_c56$TAG.txt $P/q4_partial_prefill.txt 2>/dev/null \
    | sort | uniq -c | sort -rn | head -8
  echo "--- worst npre seen (must be <= cap on the ON row) ---"
  grep -hoE " npre=[0-9]+" $P/log_c56$TAG.txt $P/q4_partial_prefill.txt 2>/dev/null | sort -t= -k2 -n | tail -1
  S docker rm -f $NAME >/dev/null 2>&1
  log "chain56 row $TAG finished"
}

BL=${BL:-2600}
log "chain56 armed: cap ON then cap OFF, both at BLOCKS=$BL"
S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p
bash $P/waitidle.sh 420 || log "WARN chips not idle before cap-on"
rm -f $P/q4_partial_prefill.txt
runrow on 8089 "Q4_MAX_PARTIAL_PREFILLS=1"
bash $P/waitidle.sh 420 || log "WARN chips not idle before cap-off"
rm -f $P/q4_partial_prefill.txt
# control row: same mount table, cap env unset => the patched file must behave
# bit-identically and the concurrency probe must fail again
runrow off 8090 "Q4_MAX_PARTIAL_PREFILLS=0"
log "chain56 done -> restoring release"
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain56 closed $(date -u) ==="
