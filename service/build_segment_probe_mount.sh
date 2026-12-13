#!/bin/bash
# Build mounts203seg.txt = release mount table + the two GDN/QSA segment-probe mounts.
# No NPU, no service contact.
#
# IMPORTANT: if the release table already mounts one of the two target files, the
# probe MUST be generated from THAT host file (the live base), not from the pristine
# image copy -- otherwise the window silently changes two variables at once.
P=/home/user/qwen4-port
C=qwen4-310p
IMG_GDN=/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/fla/gdn_310.py
IMG_QSA=/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/qsa.py
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
H=/home/user/q4fetch/imgpull
mkdir -p $H

rel_base(){ awk -F'\t' -v t="$1" '$1==t{print $2}' $P/mounts150rel.txt | head -1; }

SRC_GDN=$(rel_base "$IMG_GDN"); SRC_QSA=$(rel_base "$IMG_QSA")
if [ -z "$SRC_GDN" ]; then S docker cp $C:$IMG_GDN $H/gdn_310.img.py && SRC_GDN=$H/gdn_310.img.py; fi
if [ -z "$SRC_QSA" ]; then S docker cp $C:$IMG_QSA $H/qsa.img.py && SRC_QSA=$H/qsa.img.py; fi
echo "gdn base: $SRC_GDN"
echo "qsa base: $SRC_QSA"
md5sum "$SRC_GDN" "$SRC_QSA"

python3 -I $P/mkgdnsegprobe.py --check --src-gdn "$SRC_GDN" --src-qsa "$SRC_QSA" || exit 1
python3 -I $P/mkgdnsegprobe.py --src-gdn "$SRC_GDN" --src-qsa "$SRC_QSA" --outdir $P/gdnseg || exit 1
[ -f $P/gdnseg/gdn_310.q4seg.py ] && [ -f $P/gdnseg/qsa.q4qsa.py ] || { echo "FATAL missing copies"; exit 1; }
wc -l $P/gdnseg/gdn_310.q4seg.py $P/gdnseg/qsa.q4qsa.py

awk -F'\t' -v g="$IMG_GDN" -v q="$IMG_QSA" '$1!=g && $1!=q' $P/mounts150rel.txt > $P/mounts203seg.txt
printf '%s\t%s\n' "$IMG_GDN" "$P/gdnseg/gdn_310.q4seg.py" >> $P/mounts203seg.txt
printf '%s\t%s\n' "$IMG_QSA" "$P/gdnseg/qsa.q4qsa.py" >> $P/mounts203seg.txt
grep -vc '^#\|^$' $P/mounts150rel.txt | sed 's/^/release rows: /'
grep -vc '^#\|^$' $P/mounts203seg.txt | sed 's/^/seg rows:   /'
# checks: keep release checks (dedup the two targets, then re-add)
awk '$1!="'$IMG_GDN'" && $1!="'$IMG_QSA'"' $P/mounts150rel.txt.checks > $P/mounts203seg.txt.checks
echo "$IMG_GDN" >> $P/mounts203seg.txt.checks
echo "$IMG_QSA" >> $P/mounts203seg.txt.checks
echo "checks=$(wc -l < $P/mounts203seg.txt.checks)"
sort $P/mounts203seg.txt | awk -F'\t' '$1==p{print "DUPLICATE DESTINATION: " $1} {p=$1}'
echo MK400_OK
