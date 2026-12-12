#!/bin/bash
# Bisect probe: prove the variant mount is REALLY the file we think it is, then
# run the context ladder.
#
# Why: win48k_bs.sh silently SKIPs a mount whose host file is missing
# ("SKIP not-pushed-yet"), so a "variant" can quietly be the unpatched image and
# still produce a clean-looking PASS.  A variant that is not mounted proves
# nothing, so this compares md5 inside the container against the host file for
# every checked path BEFORE the ladder runs.
P=/home/user/qwen4-port
BASE=${1:-http://127.0.0.1:8056/v1}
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
echo "--- context ladder $(date -u) lens=\"${LENS}\" ---"
LENS="$LENS" bash $P/q4ctxscan.sh "$BASE"
