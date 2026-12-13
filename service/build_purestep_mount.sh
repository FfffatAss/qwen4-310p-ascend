#!/bin/bash
# Build mounts202sched3.txt = release mount table + the v3 ("pure step") scheduler.
P=/home/user/qwen4-port
IMGPATH=/vllm-workspace/vllm/vllm/v1/core/sched/scheduler.py
SRC=/home/user/q4fetch/sched_img.py
EXPECT=caf556b64bf0a5477e353d75549566b2
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }

[ -f "$SRC" ] || S docker cp qwen4-310p:$IMGPATH "$SRC" || { echo "no image copy"; exit 1; }
GOT=$(md5sum "$SRC" | cut -d' ' -f1)
echo "image scheduler.py md5=$GOT"
[ "$GOT" = "$EXPECT" ] || { echo "FATAL: image scheduler differs from the anchored copy"; exit 1; }

python3 -I $P/mkpartialsched3.py --check --src "$SRC" || exit 1
python3 -I $P/mkpartialsched3.py --src "$SRC" --out $P/partialsched3/scheduler.q4pp3.py || exit 1
OUT=$P/partialsched3/scheduler.q4pp3.py
[ -f "$OUT" ] || { echo "FATAL: $OUT missing"; exit 1; }
echo "patched v3: $(wc -l < $OUT) lines (image $(wc -l < $SRC))"
grep -q "_q4_pp_is_short" "$OUT" && echo "static classification present"
grep -q "_q4_pp_shorts" "$OUT" && echo "short counter present"

cp $P/mounts150rel.txt $P/mounts202sched3.txt
printf '%s\t%s\n' "$IMGPATH" "$OUT" >> $P/mounts202sched3.txt
cat $P/mounts150rel.txt.checks > $P/mounts202sched3.txt.checks
echo "$IMGPATH" >> $P/mounts202sched3.txt.checks
echo "mounts202sched3 rows=$(grep -vc '^#\|^$' $P/mounts202sched3.txt) checks=$(wc -l < $P/mounts202sched3.txt.checks)"
tail -1 $P/mounts202sched3.txt
echo MK301_OK
