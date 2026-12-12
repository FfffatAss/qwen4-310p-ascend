#!/bin/bash
# chain35 = long-context regression bisect, three serve lines back to back.
#
#  a) 12-09 table verbatim   -> must bring 203,114 PASS back (reproduction)
#  b) release, half the diff reverted
#  c) release, other half reverted
# Mount tables and the per-line CHECKS lists come from mkbisect.py; each line
# md5-verifies its own mounts before the ladder, because win48k_bs.sh silently
# skips a mount whose host file is missing and an unmounted "variant" proves
# nothing.  Exports are per line on purpose -- SWEEP_ARGS / BENCH_ARGS / LENS
# leaking between lines has burned me before.
P=/home/user/qwen4-port
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain35.log; }
for need in $P/q4win35.sh $P/q4bisectprobe.sh $P/mounts184a.txt $P/mounts184b.txt \
            $P/mounts184c.txt $P/bisect_checks_a.txt $P/bisect_checks_b.txt $P/bisect_checks_c.txt; do
  if [ ! -f "$need" ]; then log "FATAL: $need missing, refusing to run"; exit 1; fi
done
REL_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=auto Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
OLD_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=auto Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_MTP_STEP=blkattn"

log "armed: bisect a/b/c"
S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p
bash $P/waitidle.sh 420 || log "WARN chips not idle before line a"

TAG=a PORT=8056 VARIANT_MOUNTS=$P/mounts184a.txt VARIANT_ENV="$OLD_ENV" \
  VARIANT_CHECKS="$(cat $P/bisect_checks_a.txt)" bash $P/q4win35.sh
log "line a done"
TAG=b PORT=8057 VARIANT_MOUNTS=$P/mounts184b.txt VARIANT_ENV="$REL_ENV" \
  VARIANT_CHECKS="$(cat $P/bisect_checks_b.txt)" bash $P/q4win35.sh
log "line b done"
TAG=c PORT=8058 VARIANT_MOUNTS=$P/mounts184c.txt VARIANT_ENV="$REL_ENV" \
  VARIANT_CHECKS="$(cat $P/bisect_checks_c.txt)" bash $P/q4win35.sh
log "line c done -> restoring release service"

S docker rm -f q4bisa q4bisb q4bisc >/dev/null 2>&1
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain35 done $(date -u) ===" >> $P/q4chain35.log
