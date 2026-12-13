#!/bin/bash
# CHAIN62 = root-cause window for the concurrent-prefill corruption.
#
# The offline kernel audit (csrc/moe/chunk_gated_delta_rule_fwd_h_vllm + chunk_fwd_o_vllm,
# fetched from the image) narrowed it to ONE mechanism: fwd_h has no num_seqs==1 fast path,
# its core partition (SPLIT_N over chunk-aligned blocks, with a clamp that stops a block
# before the next segment start, and SPLIT_M over head tiles) is a pure function of
# (num_tokens, cu_seqlens, chunk_idx) -- and the per-segment recurrent state handoff
# (state_in/out + conv subviews) lives in Python, not in the kernels.  Both kernels only
# INGEST the segment tables; neither scatters per-segment state rows.
# So this window captures, at the Python call site, exactly the inputs the tiling depends
# on, for a KNOWN-GOOD sequential run and for the FAILING concurrent run, same sizes:
# SEG (npre/ntok/cu_numel/nstates/seglens/own/chunkidx_head), CGDR (what the kernel gets),
# POOL1D (which state rows actually moved) and the QSA stream string (to settle the FIA
# mask-workspace candidate).
#
# cap is deliberately OFF here (mounts203seg has no scheduler patch): without two long
# prefills in one step there is nothing to observe.  Experiment container only; the
# release (v3 cap) is restored at the end.
P=/home/user/qwen4-port
W8=/data/models/Qwen4-35B-A3B-w8a8-310p
BASE_ENV="Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=off Q4_MAMBA_SEQS=8 Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse"
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
log(){ echo "$(date -u '+%F %T') $*" >> $P/q4chain62.log; }

exec 9>/tmp/q4chain62.lock
if ! flock -n 9; then echo "another chain62 holds /tmp/q4chain62.lock" >&2; exit 1; fi
: > $P/chain62.out
exec >>$P/chain62.out 2>&1

if [ ! -f $P/mounts203seg.txt ]; then log "ABORT: mounts203seg.txt missing (run mk400seg.sh)"; exit 1; fi
if ss -ltn 2>/dev/null | grep -q ":8096 "; then log "ABORT: port 8096 busy"; exit 1; fi

log "chain62 armed: segment probe, cap OFF, BLOCKS=2600"
S systemctl stop qwen4-healthdog.timer
S systemctl stop qwen4-310p
bash $P/waitidle.sh 420 || log "WARN chips not idle"
rm -f $P/q4_gdnseg.txt $P/q4_qsa_stream.txt
NAME=q4c62seg PORT=8096 \
MOUNTS_FILE=$P/mounts203seg.txt \
CHECK_FILES="$(cat $P/mounts203seg.txt.checks 2>/dev/null)" \
MODEL=$W8 QUANT=ascend LOG=$P/c62seg.log MAXLEN=262144 BLOCKS=2600 GMEM=0.90 \
GRAPH=1 CAPS='[1,8]' MAXSEQS=8 MBT=2048 \
SPEC='{"method":"mtp","num_speculative_tokens":1}' \
EXTRA_ENV="$BASE_ENV Q4_SEG_PROBE=1 Q4_QSA_PROBE=1" \
SWEEP_ARGS="--lens 4096" BENCH_ARGS="--n 1 --maxtok 32 --longtok 64" \
SCORE_ARGS="--skip-needle --max-tokens 224" \
PROBE_CMD="bash $P/q4segprobe_run.sh" PROBE_ARGS="--go" WAIT=60 \
  bash $P/win48k_bs.sh
echo "--- chain62 verdict $(date -u) ---"
grep -E "\[seq-|\[c[12]-|\[s1-|^SCORE|PROBE_DONE|canary|SEG=|INSTALL=|507015|EngineDead" \
  $P/c62seg.log 2>/dev/null | tail -22 | cut -c1-170
echo "--- SEG lines (the geometry the kernels receive) ---"
grep -hE "SEG " $P/q4_gdnseg.txt $P/log_c62seg.txt 2>/dev/null | tail -14 | cut -c1-230
echo "--- CGDR lines ---"
grep -hE "CGDR " $P/q4_gdnseg.txt $P/log_c62seg.txt 2>/dev/null | tail -6 | cut -c1-200
echo "--- POOL1D (foreign state rows moving?) ---"
grep -hE "POOL1D" $P/q4_gdnseg.txt $P/log_c62seg.txt 2>/dev/null | tail -8 | cut -c1-200
echo "--- QSA stream (settles the FIA workspace candidate) ---"
grep -hE "QSA " $P/q4_qsa_stream.txt $P/log_c62seg.txt 2>/dev/null | tail -6 | cut -c1-200
S docker rm -f $NAME >/dev/null 2>&1
log "chain62 done -> restoring release"
bash $P/waitidle.sh 300 || true
S systemctl start qwen4-310p
S systemctl start qwen4-healthdog.timer
echo "=== chain62 closed $(date -u) ==="
