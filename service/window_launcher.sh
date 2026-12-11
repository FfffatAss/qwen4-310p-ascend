#!/bin/bash
# WIN48H = win48g + PCFG_SUFFIX (extra keys inside --compilation-config).
#   See mkwin48h.py for why fuse_allreduce_rms is the knob worth trying.
# WIN48G = win48f + EXTRA_ENV (serve-container env, e.g. Q4_PROF_CPU_ONLY=1)
#   and a wider trace-file listing. See mkwin48g.py for why the msprof route is
#   a dead end on this CANN and what CPU-only activity buys instead.
# WIN48F = win48e + PROF/PROFLOW (vLLM /start_profile + /stop_profile with the
#   torch profiler). Prefill sits at ~670 tok/s and decode at 17.7 tok/s for an
#   active-3B MoE, which is orders of magnitude off what 8x310P3 should do, so
#   the next step has to be an op-level profile instead of more blind sweeps.
# WIN48E = win48d + capacity guard knobs (WM/QTOKENS/QREQS) + dead-engine
#   evidence in the run log. Copied rather than edited because win65 is running
#   win48d.sh right now; overwriting a script mid-execution corrupts the run.
#   Copied rather than edited because win63 is running win48c.sh right now --
#   overwriting a bash script mid-execution corrupts it.
# WIN48 = win47 with two hard-won operational fixes:
#  1. UNIQUE container name/port per script (q4w48 / 8031). The third MTP attempt
#     died at 20:39:52 because the still-running win45(win44) poll loop shared
#     NAME=q4m1+PORT=8030 and its `docker rm -f q4m1` reaped win47's container
#     mid-initialisation. Two of my own scripts racing on one name = lost window.
#  2. The serve process writes its OWN log file under $P (mounted), so the
#     traceback survives no matter who removes the container. `docker logs` was
#     empty/lost three times in a row (logs_mtp_fail.txt = 0 lines).
# Purpose: get the MTP init failure root cause on Qwen4/310P3 (engine core init
# failed ~3 min in, twice), and if it loads, measure decode against the
# graph-only baseline (N=1 14.7 / N=4 36 tok/s at TP8; TP4 same decode).
P=/home/user/qwen4-port
IMG=quay.io/ascend/vllm-ascend:v0.32.0rc1-310p
FP16=$P/q4exp16d
W8A8=/data/models/Qwen4-35B-A3B-w8a8-310p
NAME=${NAME:-q4w48}
PORT=${PORT:-8031}
DEVS=${DEVS:-0,1,2,3,4,5,6,7}
TP=${TP:-8}
MAXLEN=${MAXLEN:-65536}
MBT=${MBT:-2048}
BS=${BS:-}   # --block-size; empty = platform decides (384 tokens on 310P via patch_mamba_config_310)
ESF_ARG=${ESF_ARG:-}
MAXSEQS=${MAXSEQS:-8}
BLOCKS=${BLOCKS-900}   # note single dash: empty string means "auto-size the pool"
# GMEM exists because TP4 costs ~7 GB more weights per chip than TP8, and the KV
# pool is whatever the remaining HBM buys. 0.95 is the top I dare try on these
# 43.7 GB parts before expandable_segments starts thrashing.
GMEM=${GMEM:-0.90}
GRAPH=${GRAPH:-1}          # 0 = --enforce-eager
MODEL=${MODEL:-$FP16}
exec >${LOG:-$P/win48.log} 2>&1
# one serve-log per run, so chaining several win48 runs in one window never
# overwrites the previous run's traceback
LOGF=$P/log_$(basename "${LOG:-$P/win48.log}" .log).txt
echo "=== WIN48 start $(date -u) model=$MODEL maxlen=$MAXLEN blocks=$BLOCKS tp=$TP devs=$DEVS graph=$GRAPH spec=${SPEC:-none} gmem=$GMEM name=$NAME ==="
S() { printf '%s\n' "$SUDO_PW" | sudo -S "$@"; }

ARGS=()
MISSING=0
while IFS=$'\t' read -r c h; do
  [ -z "$c" ] && continue
  case "$c" in \#*) continue ;; esac
  if [ -f "$h" ]; then
    ARGS+=(-v "$h:$c:ro")
  else
    echo "SKIP not-pushed-yet: $h"
    MISSING=$((MISSING+1))
  fi
done <${MOUNTS_FILE:-$P/mounts.txt}
echo "mounts=${#ARGS[@]} skipped=$MISSING file=${MOUNTS_FILE:-$P/mounts.txt}"

S docker rm -f $NAME >/dev/null 2>&1
# win48c = win48 + the prefix-caching knobs the 310P audit says are the real gate.
# vllm/config/cache.py:189 mamba_cache_mode default "none"; "align" is what prefix
# caching needs, and _310p/worker/v2/model_state.py reads _align_mode from it.
if [ "${PFX:-0}" = 1 ]; then PFX_ARG=--enable-prefix-caching; else PFX_ARG=--no-enable-prefix-caching; fi
MAMBA_ARG=""; [ -n "${MAMBA_MODE:-}" ] && MAMBA_ARG="--mamba-cache-mode $MAMBA_MODE"
PC_ARG="";    [ -n "${PC_UNIT:-}" ]    && PC_ARG="--prefix-match-unit $PC_UNIT"
# win63/67 showed the failure mode these exist for: one prompt that cannot be
# admitted head-of-line-blocks every later request while /health stays 200.
# watermark keeps a fraction of blocks free for already-admitted work; the two
# queued limits reject at the API server instead of queueing into the engine.
WM_ARG="";     [ -n "${WM:-}" ]      && WM_ARG="--watermark $WM"
QT_ARG="";    [ -n "${QTOKENS:-}" ] && QT_ARG="--max-num-queued-tokens $QTOKENS"
QR_ARG="";    [ -n "${QREQS:-}" ]   && QR_ARG="--max-num-queued-reqs $QREQS"
# Empty BLOCKS = let vLLM size the KV pool from free HBM. Used for TP4, where my
# TP8 tokens-per-block constant does not transfer (2 KV heads cannot split 4 ways,
# so KV per token per chip changes) and the honest answer is whatever auto-sizing
# reports.
BLOCKS_ARG=""; [ -n "${BLOCKS:-}" ] && BLOCKS_ARG="--num-gpu-blocks-override $BLOCKS"
BS_ARG="";   [ -n "${BS:-}" ]   && BS_ARG="--block-size $BS"

cat >$P/serve_48h.sh <<EOS
#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=$DEVS VLLM_LOGGING_LEVEL=INFO
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True HCCL_BUFFSIZE=512
SERVE_ARGS=(serve $MODEL --served-model-name Qwen4 --tensor-parallel-size $TP
  --max-model-len $MAXLEN --language-model-only --trust-remote-code
  --dtype float16 --gpu-memory-utilization $GMEM
  $PFX_ARG --max-num-batched-tokens $MBT $MAMBA_ARG $PC_ARG $WM_ARG $QT_ARG $QR_ARG
  $BLOCKS_ARG --max-num-seqs $MAXSEQS $ESF_ARG $BS_ARG --port $PORT)
EOS
[ "$GRAPH" = 0 ] && printf 'SERVE_ARGS+=(--enforce-eager)\n' >>$P/serve_48h.sh
[ "$GRAPH" = 1 ] && {
  printf 'SERVE_ARGS+=(%q)\n' --compilation-config >>$P/serve_48h.sh
  # CAPS controls cudagraph_capture_sizes. The hard limit is CANN *hardware
  # event IDs*: 1024 per device (Ascend310P3.ini max_hardware_eventid_num) and
  # each captured FULL-decode graph costs ~250-340, so 4 sizes die during
  # capture and 3 starve HCCL at runtime. [1,8] is not "eager above N=1": with
  # MTP each request contributes query_len tokens, so N=1..4 batches are padded
  # into the 8-token graph (cudagraph_utils.py:375-389).
  printf 'SERVE_ARGS+=(%q)\n' "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":${CAPS:-[1,8]}${PCFG_SUFFIX:-}}" >>$P/serve_48h.sh
  printf 'SERVE_ARGS+=(%q)\n' --additional-config >>$P/serve_48h.sh
  printf 'SERVE_ARGS+=(%q)\n' '{"ascend_compilation_config":{"enable_npugraph_ex":false}}' >>$P/serve_48h.sh
}
if [ -n "${QUANT:-}" ]; then
  printf 'SERVE_ARGS+=(%q)\n' --quantization >>$P/serve_48h.sh
  printf 'SERVE_ARGS+=(%q)\n' "$QUANT" >>$P/serve_48h.sh
fi
if [ -n "${PROF:-}" ]; then
  printf 'SERVE_ARGS+=(%q)\n' --profiler-config >>$P/serve_48h.sh
  printf 'SERVE_ARGS+=(%q)\n' "$PROF" >>$P/serve_48h.sh
fi
if [ -n "${SPEC:-}" ]; then
  printf 'SERVE_ARGS+=(%q)\n' --speculative-config >>$P/serve_48h.sh
  printf 'SERVE_ARGS+=(%q)\n' "$SPEC" >>$P/serve_48h.sh
fi
# in-container log: survives container removal
printf 'exec vllm "${SERVE_ARGS[@]}" >%s 2>&1\n' "${LOGF}" >>$P/serve_48h.sh
echo "--- serve script ---"; cat $P/serve_48h.sh
rm -f ${LOGF}
# waitidle: docker rm -f returns before the Ascend driver releases the dead
# process's HBM, and a stage launched into that window dies in graph capture
# (capture_end 507903 / no event resource). See waitidle.sh for the evidence.
bash $P/waitidle.sh 480 || echo "WARN: launching while chips still hold memory"
EXTRAENV=()
for kv in ${EXTRA_ENV:-}; do EXTRAENV+=(-e "$kv"); done
echo "extra_env=${EXTRA_ENV:-none}"
S docker run -d --name $NAME --privileged --shm-size=32g --network=host \
  -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v $P:$P -v /data/models:/data/models "${ARGS[@]}" "${EXTRAENV[@]}" \
  --entrypoint bash $IMG -c "bash $P/serve_48h.sh"
echo "--- launched $(date -u) ---"

DEAD='Engine core initialization failed|The process exits for this inner error|EngineDeadError|Engine process failed|APIServer failed|Worker failed with error|Exception: WorkerProc initialization failed|WorkerProc failed to start'
BROAD='Traceback|Error|error code|NotImplemented|Unsupported|assert|raise '
for i in $(seq 1 ${WAIT:-60}); do
  if S curl -s -m 3 http://127.0.0.1:$PORT/health >/dev/null 2>&1; then
    echo "--- health OK after ${i} polls $(date -u) ---"; break
  fi
  if [ -s ${LOGF} ]; then
    if grep -qE "$DEAD" ${LOGF}; then
      echo "--- [$i] FAILURE MARKER $(date -u) ---"; break
    fi
    echo "[$i] $(tail -1 ${LOGF} | cut -c1-160)"
  else
    echo "[$i] no serve log yet $(date -u)"
  fi
  sleep 20
done

if S curl -s -m 3 http://127.0.0.1:$PORT/health >/dev/null 2>&1; then
  echo "=== KVPOOL/GRAPH $(date -u) ==="
  grep -iE "NPU KV cache size|Maximum concurrency|Capturing|captured|graph_size|OutOfMemory" ${LOGF} | tail -6 | cut -c1-190
  echo "=== PREFILL $(date -u) ==="
  python3 $P/prefillsweep.py $PORT ${SWEEP_ARGS:-} 2>&1 | tail -6
  echo "=== DECODE $(date -u) ==="
  python3 $P/bench_q4.py $PORT ${BENCH_ARGS:---n 1,4 --maxtok 96 --longtok 512} 2>&1 | tail -8
  echo "=== SCORE $(date -u) ==="
  python3 $P/score_q4c.py http://127.0.0.1:$PORT/v1 ${SCORE_ARGS:---skip-needle --max-tokens 224} 2>&1 | tail -4
  # A second score pass in the SAME serve: one W8A8 weight load costs ~11 min,
  # so measuring two context lengths per container is the cheapest way to buy
  # window time. Set SCORE2_ARGS from the chain script.
  if [ -n "${SCORE2_ARGS:-}" ]; then
    echo "=== SCORE2 $(date -u) ==="
    python3 $P/score_q4c.py http://127.0.0.1:$PORT/v1 ${SCORE2_ARGS} 2>&1 | tail -4
  fi
  grep -iE "Accept|speculat|draft" ${LOGF} | tail -8 | cut -c1-190
  if [ -n "${PROBE_ARGS:-}" ]; then
    echo "=== PC PROBE $(date -u) ==="
    # No `| tail` on purpose: pc_probe2 flushes per request, and a wedged engine
    # has to show up in the running log instead of only after the probe exits.
    # PROBE_CMD instead of PROBE_BIN so a chain can run a shell probe
    # (ladder_probe.sh) as well as a python one.
    ${PROBE_CMD:-python3 $P/pc_probe.py} http://127.0.0.1:$PORT/v1 ${PROBE_ARGS} 2>&1
    PROBE_EXIT=$?
    echo "probe_exit=$PROBE_EXIT"
    if [ "$PROBE_EXIT" != 0 ]; then
      # A stalled probe is the wedge signature: /health stays 200 while the
      # engine stops admitting work (waiting-admission loop breaks on the request
      # that cannot get blocks -- see port2/WEDGE.md). Grab the engine's own view
      # and the gauges that distinguish "spinning, blocked on capacity" from
      # "loop dead" before the container is torn down.
      echo "=== POST-PROBE ENGINE STATE $(date -u) ==="
      S curl -s -m 3 -o /dev/null -w "health_http=%{http_code}\n" http://127.0.0.1:$PORT/health
      grep -icE "watchdog|stack dump|iteration timeout|Dumped stack" ${LOGF} | sed "s/^/watchdog_hits=/"
      tail -30 ${LOGF} | cut -c1-190
    fi
  fi
  echo "=== PREFIX METRICS $(date -u) ==="
  if [ -n "${PROFLOW:-}" ]; then
    echo "=== PROFILE $(date -u) ==="
    S curl -s -m 5 -X POST http://127.0.0.1:$PORT/start_profile | head -2
    sleep 3
    eval "$PROFLOW" 2>&1 | tail -6
    S curl -s -m 5 -X POST http://127.0.0.1:$PORT/stop_profile | head -2
    # traces are written on stop; give the workers time, then show what landed
    sleep 60
    echo "--- trace files ---"
    find $P -maxdepth 5 \( -name "*pt.trace.json*" -o -name "*json.gz" \) -newermt "-25 minutes" -printf "%s %p\n" 2>/dev/null | sort -n | tail -14
  fi
  echo "=== CAPACITY METRICS $(date -u) ==="
  S curl -s -m 5 http://127.0.0.1:$PORT/metrics 2>/dev/null | grep -E "^vllm:(num_requests_waiting|num_requests_running|kv_cache_usage_perc|iteration_tokens_total_sum|generation_tokens_sum|prefix_cache)" | head -14
  S curl -s -m 5 http://127.0.0.1:$PORT/metrics 2>/dev/null | grep -E "prefix_cache|num_requests_waiting_by_reason" | head -14
else
  echo "=== NOT HEALTHY: markers $(date -u) ==="
  grep -nE "$DEAD" ${LOGF} | tail -8 | cut -c1-220
  echo "=== deepest worker traceback ==="
  ln=$(grep -n 'Traceback (most recent call last)' ${LOGF} | tail -1 | cut -d: -f1)
  [ -n "$ln" ] && sed -n "${ln},\$p" ${LOGF} | head -70 | cut -c1-220
  echo "=== error-ish lines ==="
  grep -nE "$BROAD" ${LOGF} | tail -30 | cut -c1-220
fi
S docker rm -f $NAME >/dev/null 2>&1
echo "--- serve log lines: $(wc -l <${LOGF}) ---"
echo "=== WIN48 done $(date -u) ==="
