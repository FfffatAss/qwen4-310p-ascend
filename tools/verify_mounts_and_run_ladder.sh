#!/bin/bash
# md5-verify the mounts, then run the payload-variant needle sequence.
# (q4bisectprobe.sh verifies + runs the plain ladder; win42/win43 needed variants,
#  win47 needs verification AND variants, so this is the composition.)
P=/home/user/qwen4-port
BASE=${1:-http://127.0.0.1:8074/v1}
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
MOUNTS=${MOUNTS_FILE:-$P/mounts150rel.txt}
echo "--- mount md5 verification $(date -u) container=${NAME:-?} file=$MOUNTS ---"
BAD=0
for c in $CHECK_FILES; do
  host=$(awk -F'\t' -v d="$c" '$1==d{print $2}' $MOUNTS)
  if [ -z "$host" ]; then echo "  NOT-IN-TABLE  $c"; BAD=$((BAD+1)); continue; fi
  if [ ! -f "$host" ]; then echo "  HOST-MISSING  $c  <- $host"; BAD=$((BAD+1)); continue; fi
  hin=$(md5sum "$host" | cut -c1-12)
  cin=$(S docker exec $NAME md5sum "$c" 2>/dev/null | cut -c1-12)
  if [ "$hin" = "$cin" ]; then echo "  MOUNTED-OK  $hin  $c"; else echo "  MISMATCH host=$hin container=$cin  $c"; BAD=$((BAD+1)); fi
done
echo "mount_problems=$BAD"
echo "--- variant needle sequence $(date -u) seq=\"${SEQ}\" ---"
SEQ="$SEQ" bash $P/q4varprobe.sh "$BASE"
