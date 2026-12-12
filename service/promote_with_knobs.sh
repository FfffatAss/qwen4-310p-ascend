#!/bin/bash
# promote3 = promote with mkunit3.py (now also a --block-size knob) and read the
# chosen geometry from $CFG AT RUN TIME, so a chain that is still running can flip
# the decision.  Never edits the frozen unit by hand.
P=/home/user/qwen4-port
CFG=${CFG:-$P/promote_cfg.env}
WAIT_FILE=${WAIT_FILE:-$P/chain52.out}
WAIT_MARKER=${WAIT_MARKER:-"chain52 closed"}
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
{
  echo "=== promote3 wait $(date -u) for '$WAIT_MARKER' in $WAIT_FILE ==="
  for i in $(seq 1 100); do
    grep -q "$WAIT_MARKER" "$WAIT_FILE" 2>/dev/null && break
    sleep 45
  done
  echo "--- waiting chain tail ---"
  tail -16 "$WAIT_FILE" 2>/dev/null | cut -c1-190
  sleep 60   # give the campaign a chance to rewrite $CFG before we read it
  echo "--- cfg ($CFG) ---"
  cat "$CFG" 2>/dev/null
  set -a; . "$CFG"; set +a
  MOUNTS=${MOUNTS:-mounts150rel.txt}
  MAXLEN=${MAXLEN:-262144}
  BLOCKS=${BLOCKS:-1000}
  BLOCK_SIZE=${BLOCK_SIZE:-}
  EXTRA_ENV=${EXTRA_ENV:-Q4_MAMBA_ROWS=off}
  echo "=== promote3 start $(date -u) mounts=$MOUNTS maxlen=$MAXLEN blocks=$BLOCKS bs='$BLOCK_SIZE' extra='$EXTRA_ENV' ==="
  [ -f $P/$MOUNTS ] || { echo "ABORT: $P/$MOUNTS missing"; exit 1; }
  [ -f $P/mkunit3.py ] || { echo "ABORT: $P/mkunit3.py missing"; exit 1; }
  S systemctl stop qwen4-healthdog.timer
  S systemctl stop qwen4-310p
  S docker rm -f qwen4-310p >/dev/null 2>&1
  bash $P/waitidle.sh 600 || echo "WARN promoting while chips hold memory"
  S env Q4_REL_MAXLEN=$MAXLEN Q4_REL_BLOCKS=$BLOCKS Q4_REL_BLOCK_SIZE="$BLOCK_SIZE" \
      Q4_REL_EXTRA_ENV="$EXTRA_ENV" python3 -I $P/mkunit3.py $P/$MOUNTS
  S systemctl daemon-reload
  echo "--- new unit / serve knobs ---"
  S grep -nE "max-model-len|num-gpu-blocks-override|block-size|Q4_MAMBA_ROWS" \
    /etc/systemd/system/qwen4-310p.service $P/q4service/q4serve.sh 2>/dev/null | head -8
  S systemctl start qwen4-310p
  S systemctl start qwen4-healthdog.timer
  ( sleep 90; echo "--- container env as seen (proves the -e override won) ---"; \
    S docker exec qwen4-310p printenv Q4_MAMBA_ROWS Q4_STATE_POOL Q4_KV_GROUP_SIZE 2>/dev/null ) &
  setsid bash -c "bash $P/q4verify5.sh 8019" </dev/null >/dev/null 2>&1 &
  echo "verify5 armed (waits for /health==200, up to 1200s)"
  echo "=== promote3 done $(date -u) ==="
} >> $P/promote.out 2>&1
