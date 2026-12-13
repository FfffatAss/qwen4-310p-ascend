#!/bin/bash
# Build mounts200sched.txt = release mount table + the partial-prefill cap mount.
# Touches no NPU and no service: `docker cp` from an existing (even stopped)
# container + a host-side generator run, so it is safe while a chain is running.
P=/home/user/qwen4-port
IMGPATH=/vllm-workspace/vllm/vllm/v1/core/sched/scheduler.py
# sha256 of /vllm-workspace/vllm/vllm/v1/core/sched/scheduler.py as it sits in
# the release container (3436 lines).  This is byte-for-byte the copy the patch
# was anchored against offline, so the anchor proof transfers.
# (The value the offline analysis reported was wrong -- d9a39870 is what both the
# container and the local suspects/sched12 copy hash to; re-checked 12-13.)
EXPECT=d9a39870286c424cef2fc0730e24092ee3df67e848608e2278944846bab804ae
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }

S docker cp qwen4-310p:$IMGPATH /home/user/q4fetch/sched_img.py || { echo "docker cp failed"; exit 1; }
GOT=$(sha256sum /home/user/q4fetch/sched_img.py | cut -d' ' -f1)
echo "image scheduler.py sha256=$GOT"
[ "$GOT" = "$EXPECT" ] || { echo "FATAL: sha mismatch, image changed under us"; exit 1; }

# The generator compiles the source with the running interpreter; q4-node's host
# python3 may be older than the image's 3.12, so try host first and fall back to
# the image's own interpreter (docker run with no devices needs no chips).
if ! python3 -I $P/mkpartialsched.py --check --src /home/user/q4fetch/sched_img.py; then
  echo "-- host python cannot compile it; retrying inside the image --"
  S docker run --rm --entrypoint bash \
    -v $P/mkpartialsched.py:/m.py:ro -v /home/user/q4fetch:/w \
    quay.io/ascend/vllm-ascend:v0.32.0rc1-310p \
    -c "python3 -I /m.py --check --src /w/sched_img.py" || exit 1
  mkdir -p $P/partialsched
  S docker run --rm --entrypoint bash \
    -v $P/mkpartialsched.py:/m.py:ro -v /home/user/q4fetch:/w -v $P/partialsched:/o \
    quay.io/ascend/vllm-ascend:v0.32.0rc1-310p \
    -c "python3 -I /m.py --src /w/sched_img.py --out /o/scheduler.q4pp.py --log $P/q4_partial_prefill.txt" || exit 1
else
  python3 -I $P/mkpartialsched.py --src /home/user/q4fetch/sched_img.py \
    --out $P/partialsched/scheduler.q4pp.py || exit 1
fi

OUT=$P/partialsched/scheduler.q4pp.py
[ -f "$OUT" ] || { echo "FATAL: no patched file at $OUT"; exit 1; }
echo "patched file: $(wc -l < $OUT) lines vs $(wc -l < /home/user/q4fetch/sched_img.py) original"
grep -c "_q4_pp" "$OUT" | sed 's/^/q4 symbol count: /'

cp $P/mounts150rel.txt $P/mounts200sched.txt
printf '%s\t%s\n' "$IMGPATH" "$OUT" >> $P/mounts200sched.txt
cat $P/mounts150rel.txt.checks > $P/mounts200sched.txt.checks
echo "$IMGPATH" >> $P/mounts200sched.txt.checks
echo "mounts200sched rows=$(grep -vc '^#\|^$' $P/mounts200sched.txt) checks=$(wc -l < $P/mounts200sched.txt.checks)"
tail -2 $P/mounts200sched.txt
echo MK200_OK
