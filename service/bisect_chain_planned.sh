#!/bin/bash
# chain36 = refined bisect driven by $P/bisect_plan.txt, one line per row:
#
#   <TAG> <comma-separated change indices to revert> [env: rel|old]
#
# Change indices are the lines of $P/bisect_index.txt (0-based), i.e.
#   0 hyperconnection  1 attention_dispatch  2 hc            3 chunk_gated_delta_rule
#   4 gdn_attn_builder 5 block_table         6 attn_utils    7 ops/linear (mmar)
#   8 q4_mmar          9 mm/rope            10 buffer_utils
# Each line builds its own mount table with mkbisect.py --revert, md5-verifies it,
# then runs the 86K/130K/203K ladder AND the n=1,2,4 speed band in the same serve.
P=/home/user/qwen4-port
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain36.log; }
PLAN=${PLAN:-$P/bisect_plan.txt}
REL_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=auto Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
OLD_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=auto Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_MTP_STEP=blkattn"
if [ ! -f "$PLAN" ]; then log "FATAL: plan file $PLAN missing"; exit 1; fi
log "armed: plan=$PLAN lines=$(grep -cE '^[A-Za-z0-9]' $PLAN)"
S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p
bash $P/waitidle.sh 420 || log "WARN chips not idle"
PORTN=8060
# Plan row: <TAG> <change-indices-to-revert | "none"> <rel|old> <lens,comma,separated> <spec-json-or-empty>
while read -r TAG IDXS ENVSEL VLENS VSPEC VPROBE; do
  [ -z "$TAG" ] && continue
  case "$TAG" in \#*) continue ;; esac
  if [ "${IDXS:0:1}" = / ]; then         # a literal mount table path (probe tables)
    MTABLE=$P$IDXS
    if [ ! -f "$MTABLE" ]; then log "FATAL: table $MTABLE missing for line $TAG"; continue; fi
    CHECKS="$(cat $P/${MTABLE##*/}.checks 2>/dev/null)"
  elif [ "$IDXS" = none ]; then
    MTABLE=$P/mounts150rel.txt          # the shipping table, untouched
    CHECKS="$(head -4 $P/bisect_index.txt | tr '\n' ' ')"
  else
    if ! python3 $P/mkbisect.py --revert "$IDXS" --out "mounts186$TAG.txt" > $P/mkbisect_$TAG.out 2>&1; then
      log "FATAL: building mounts186$TAG failed: $(tail -2 $P/mkbisect_$TAG.out)"
      continue
    fi
    MTABLE=$P/mounts186$TAG.txt
    CHECKS=$(cat $P/mounts186$TAG.txt.checks 2>/dev/null)
  fi
  ENVUSE="$REL_ENV"; [ "$ENVSEL" = old ] && ENVUSE="$OLD_ENV"
  LENSUSE=${VLENS//,/ }
  [ "$VSPEC" = off ] && VSPEC=""      # explicit marker: run WITHOUT MTP
  log "line $TAG revert=[$IDXS] env=$ENVSEL lens=[$LENSUSE] checks=$(echo $CHECKS | wc -w)"
  TAG=$TAG PORT=$PORTN VARIANT_MOUNTS=$MTABLE VARIANT_ENV="$ENVUSE" \
    VARIANT_CHECKS="$CHECKS" VARIANT_LENS="$LENSUSE" VARIANT_SPEC="$VSPEC" \
    VARIANT_PROBE="${VPROBE:+$P/$VPROBE}" bash $P/q4win36.sh
  PORTN=$((PORTN + 1))
  # a line that never started a serve means the CALL ITSELF failed (a shell bug in
  # these scripts once silently "completed" three plan rows in four seconds)
  if ! grep -q "WIN48 start" $P/win36$TAG.out 2>/dev/null; then
    log "ERROR: line $TAG never launched a serve -- window script is broken"
  fi
  log "line $TAG done"
  bash $P/waitidle.sh 300 || true
done < "$PLAN"
log "plan exhausted -> restoring release service"
S docker rm -f q4bisa q4bisb q4bisc q4bisd q4cumr q4cumh1 q4cumh2 q4cumh3 >/dev/null 2>&1
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain36 done $(date -u) ===" >> $P/q4chain36.log
