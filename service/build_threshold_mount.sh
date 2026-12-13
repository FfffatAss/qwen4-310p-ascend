#!/bin/bash
# Build mounts201sched2.txt = release mount table + the THRESHOLD-variant scheduler
# mount.  No NPU, no service contact: safe while a chain/serve is running.
P=/home/user/qwen4-port
IMGPATH=/vllm-workspace/vllm/vllm/v1/core/sched/scheduler.py
# image copy pulled from the release container on 12-13 (md5 verified against the
# offline copy the anchors were proved against)
SRC=/home/user/q4fetch/sched_img.py
EXPECT=caf556b64bf0a5477e353d75549566b2
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }

[ -f "$SRC" ] || S docker cp qwen4-310p:$IMGPATH "$SRC" || { echo "no image copy"; exit 1; }
GOT=$(md5sum "$SRC" | cut -d' ' -f1)
echo "image scheduler.py md5=$GOT"
[ "$GOT" = "$EXPECT" ] || { echo "FATAL: image scheduler differs from the anchored copy"; exit 1; }

python3 -I $P/mkpartialsched2.py --check --src "$SRC" || exit 1
python3 -I $P/mkpartialsched2.py --src "$SRC" --out $P/partialsched2/scheduler.q4pp2.py || exit 1
OUT=$P/partialsched2/scheduler.q4pp2.py
[ -f "$OUT" ] || { echo "FATAL: $OUT missing"; exit 1; }
echo "patched v2: $(wc -l < $OUT) lines (image $(wc -l < $SRC))"
grep -q "_q4_partial_prefill_long_threshold" "$OUT" && echo "threshold helper present"

cp $P/mounts150rel.txt $P/mounts201sched2.txt
printf '%s\t%s\n' "$IMGPATH" "$OUT" >> $P/mounts201sched2.txt
cat $P/mounts150rel.txt.checks > $P/mounts201sched2.txt.checks
echo "$IMGPATH" >> $P/mounts201sched2.txt.checks
echo "mounts201sched2 rows=$(grep -vc '^#\|^$' $P/mounts201sched2.txt) checks=$(wc -l < $P/mounts201sched2.txt.checks)"
tail -1 $P/mounts201sched2.txt
echo MK201_OK
