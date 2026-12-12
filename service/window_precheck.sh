#!/bin/bash
# Prove the probe mounts are live inside the running container, then run the
# context ladder. Why: win26/28/29 collected no probe output and I have two
# candidate reasons -- (a) a quoting bug in the generator that made the probe
# write to a path with an embedded quote (fixed in mkq4units.py, and verified on
# CPU by test_q4units.py), and (b) the probes sit inside the torch.compile
# region, where `if not torch.compiler.is_compiling():` folds the body away at
# trace time, so an instrumented op in a captured/compiled run can never report
# anything. This window therefore runs --enforce-eager, and this precheck turns
# "was my file even mounted?" from an assumption into a printed number.
P=/home/user/qwen4-port
BASE=${1:-http://127.0.0.1:8051/v1}
S(){ printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }
echo "--- mount self-check $(date -u) container=${NAME:-?} ---"
DEFAULT_CHECKS="/vllm-workspace/vllm-ascend/vllm_ascend/ops/lightning_indexer_v2.py /vllm-workspace/vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/gbsa.py /vllm-workspace/vllm-ascend/vllm_ascend/ops/gbsa.py /vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/qsa.py"
for c in ${CHECK_FILES:-$DEFAULT_CHECKS}; do
  hits=$(S docker exec $NAME grep -c -e _q4_units -e _q4_note -e _q4_probe -e _q4_dense -e _q4_geom "$c" 2>/dev/null)
  echo "  probe_markers=$hits  $c"
done
echo "  compiled_region_check:"
S docker exec $NAME python3 -c "import torch;print('   torch',torch.__version__,'is_compiling()=',torch.compiler.is_compiling())" 2>/dev/null
echo "  units_lines_before_ladder=$(wc -l < $P/q4_units.txt 2>/dev/null || echo 0)"
LENS="$LENS" bash $P/q4ctxscan.sh "$BASE"
