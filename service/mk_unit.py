#!/usr/bin/env python3
"""Install the FROZEN Qwen4-35B-A3B/310P3 serve as a systemd-managed service.

Frozen config (measured best reproducible same-round band, 2026-12-11):
  mounts  $P/mounts108mmar.txt (anchor: 41 lines, incl. the inert mmar linear.py)
  ENV     Q4_PROF_CPU_ONLY=1 Q4_KV_GROUP_SIZE=max Q4_MAMBA_ROWS=auto Q4_MAMBA_SEQS=8
          Q4_STATE_POOL=real Q4_GDN_WY=vec16 Q4_GDN_WY_LOOP=batched
          Q4_GDN_WY_HOSTMETA=1 Q4_QSA_FP16=fuse
  serve   W8A8 ckpt, TP8 devs 0-7, MAXLEN 262144, BLOCKS 1800, MBT 2048,
          GMEM 0.90, MAXSEQS 8, CAPS [1,8], cudagraph FULL_DECODE_ONLY,
          enable_npugraph_ex false, --quantization ascend, --dtype float16,
          MTP n=1, --no-enable-prefix-caching, --language-model-only (TEXT ONLY)
  expected prefill ~950-1,020 tok/s | N=1 33-35 | N=2 ~46 | N=4 78-95 tok/s
Writes:
  $P/q4service/q4serve.sh        (runs INSIDE the container, foreground)
  /etc/systemd/system/qwen4-310p.service   (docker in foreground, Restart=always)
Run as root:  sudo python3 -I /home/user/q4fetch/mkunit.py
"""
import io
import os
import stat
import subprocess
import sys

P = "/home/user/qwen4-port"
IMG = "quay.io/ascend/vllm-ascend:v0.32.0rc1-310p"
# Release mounts/model (12-11, after the multimodal + long-context wins):
#  - mounts150rel = frozen anchors + the two triton-stub fallbacks
#    (v1/worker/gpu/mm/rope.py, v1/worker/gpu/buffer_utils.py) + the QSA
#    routing fix (QSA_FIA_MAX_LOGICAL_KV_LENGTH 1e9 => prefill stays on FIA;
#    my old -1 sent every prefill to GBSA, which faulted above ~48.8K).
#  - the -mm checkpoint is the W8A8 shards plus 333 BF16 vision tensors and a
#    chat_template.json, so one service answers text AND images.
# Every release knob is overridable by env so the same generator can emit
# either the multimodal service or a text-only fallback without editing code.
MOUNTS = os.environ.get("Q4_REL_MOUNTS", P + "/mounts150rel.txt")
MODEL = os.environ.get("Q4_REL_MODEL",
                      "/data/models/Qwen4-35B-A3B-w8a8-310p-mm")
MAXLEN = os.environ.get("Q4_REL_MAXLEN", "73728")
BLOCKS = os.environ.get("Q4_REL_BLOCKS", "1800")
# Q4_REL_BLOCK_SIZE: vllm --block-size; empty = platform decides (384 tokens on
# 310P via patch_mamba_config_310).  Bigger blocks need fewer state rows under the
# rows=num_blocks fix, i.e. they buy back the memory chain50 spent.
_REL_BS = os.environ.get("Q4_REL_BLOCK_SIZE", "").strip()
BS_ARG = ("--block-size %s " % _REL_BS) if _REL_BS else ""
LANG_ONLY = ("--language-model-only " if os.environ.get("Q4_REL_LANG_ONLY") == "1"
             else "")
PORT = 8019
NAME = "qwen4-310p"
UNIT = "/etc/systemd/system/qwen4-310p.service"
DIR = P + "/q4service"
ENV = ["Q4_PROF_CPU_ONLY=1", "Q4_KV_GROUP_SIZE=max", "Q4_MAMBA_ROWS=auto",
       "Q4_MAMBA_SEQS=8", "Q4_STATE_POOL=real", "Q4_GDN_WY=vec16",
       "Q4_GDN_WY_LOOP=batched", "Q4_GDN_WY_HOSTMETA=1", "Q4_QSA_FP16=fuse"]
# Q4_REL_EXTRA_ENV: space-separated VAR=value pairs appended AFTER the frozen
# list.  docker honours the last -e for a name, so this is how a release knob
# (notably Q4_MAMBA_ROWS) gets overridden without editing the frozen list.
ENV += [e for e in os.environ.get("Q4_REL_EXTRA_ENV", "").split() if "=" in e]

SERVE = r'''#!/bin/bash
# FROZEN 2026-12-11. Runs inside the container, in the foreground, so systemd and
# `docker logs` both see it; also tee'd into serve.log because container removal
# has repeatedly eaten `docker logs` output in this campaign.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_LOGGING_LEVEL=INFO
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True HCCL_BUFFSIZE=512
# A/B switches that must not require regenerating this unit: put them in
# $P/q4extra.env (one VAR=value per line, sourced only if present). It lives in
# $P, not $P/q4service: that directory is root-owned, and my `S tee` idiom feeds
# the SUDO PASSWORD to tee instead of the intended content (verified 12-11: the
# file ended up containing "REDACTED", which silently voided an A/B run).
# Braces so `set +a` still runs if the sourced file's last command fails.
[ -f %s/q4extra.env ] && { set -a; . %s/q4extra.env; set +a; }
SERVE_ARGS=(serve %s --served-model-name Qwen4 --tensor-parallel-size 8
  # MAXLEN 262144 is admitted because the long-context cliff and the cross-request
  # contamination were the SAME bug: the GDN recurrent-state row index is a block id
  # from the global pool (block_table column 0), while a memory-saving patch had
  # shrunk the per-layer state tensors to 32 rows => out-of-bounds state addressing.
  # With state rows = num_blocks (Q4_MAMBA_ROWS=off) no id can leave the tensor, and
  # the certified ladder passes end to end: 8,150 / 60,950 / 121,890 / 203,114 tokens.
  # BLOCKS drops 1800 -> 1000 because those state rows are paid out of the KV budget
  # (30 GDN layers x 139,264 real bytes/row). Requests over MAXLEN still get a clean
  # 400 instead of killing the engine.
  # `--language-model-only` is deliberately ABSENT: this is the -mm checkpoint.
  --max-model-len %s %s--trust-remote-code
  --dtype float16 --gpu-memory-utilization 0.90 --no-enable-prefix-caching
  --max-num-batched-tokens 2048 --num-gpu-blocks-override %s %s--max-num-seqs 8 --port %d)
SERVE_ARGS+=(--compilation-config)
SERVE_ARGS+=("{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[1,2,8]}")
SERVE_ARGS+=(--additional-config)
SERVE_ARGS+=("{\"ascend_compilation_config\":{\"enable_npugraph_ex\":false}}")
SERVE_ARGS+=(--quantization ascend)
SERVE_ARGS+=(--speculative-config)
SERVE_ARGS+=("{\"method\":\"mtp\",\"num_speculative_tokens\":1}")
exec vllm "${SERVE_ARGS[@]}" 2>&1 | tee -a %s/serve.log
''' % (P, P, MODEL, MAXLEN, LANG_ONLY, BLOCKS, BS_ARG, PORT, DIR)

WAITIDLE = r'''#!/bin/bash
# Block until every 310P3 chip reports near-idle HBM (root-safe: no sudo needed).
# Same logic as $P/waitidle.sh, which exists because the Ascend driver keeps a
# killed container's HBM + ACL event ids for minutes after `docker stop` returns.
MAX=${1:-900}
t0=$(date +%s)
while :; do
  used=$(npu-smi info 2>/dev/null | grep -oE "[0-9]+ ?/ ?4[0-9]{4}" | awk -F'[ /]+' '{print $1}' | sort -n | tail -1)
  [ -z "$used" ] && used=0
  now=$(date +%s)
  if [ "$used" -lt 2500 ]; then echo "waitidle_root: idle (max=${used}MB) after $((now-t0))s"; exit 0; fi
  if [ $((now-t0)) -gt "$MAX" ]; then echo "waitidle_root: TIMEOUT (max=${used}MB) after $((now-t0))s"; exit 1; fi
  echo "waitidle_root: max=${used}MB t=$((now-t0))s"
  sleep 20
done
'''

DRIVER_MOUNTS = ["/usr/local/dcmi:/usr/local/dcmi",                 "/usr/local/bin/npu-smi:/usr/local/bin/npu-smi",
                 "/usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/",
                 "/usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info",
                 "/etc/ascend_install.info:/etc/ascend_install.info",
                 "/etc/hccn.conf:/etc/hccn.conf:ro",
                 "%s:%s" % (P, P), "/data/models:/data/models"]


def main():
    if os.geteuid() != 0:
        sys.exit("run as root (sudo)")
    # Optional positional: a variant mount list (e.g. mounts130li.txt, which
    # swaps in the instrumented QSA indexer) so experiments never edit the
    # frozen mounts108mmar.txt that the campaign rows read.
    global MOUNTS
    if len(sys.argv) > 1:
        MOUNTS = sys.argv[1]
    os.makedirs(DIR, exist_ok=True)
    with io.open(DIR + "/q4serve.sh", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(SERVE)
    os.chmod(DIR + "/q4serve.sh", os.stat(DIR + "/q4serve.sh").st_mode | stat.S_IXUSR)
    with io.open(DIR + "/waitidle_root.sh", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(WAITIDLE)
    os.chmod(DIR + "/waitidle_root.sh", os.stat(DIR + "/waitidle_root.sh").st_mode | stat.S_IXUSR)

    vols = list(DRIVER_MOUNTS)
    n = 0
    for line in io.open(MOUNTS, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            sys.exit("bad mounts line: %r" % line[:80])
        cont, host = parts
        if not os.path.exists(host):
            sys.exit("mounted host file missing: %s" % host)
        vols.append("%s:%s:ro" % (host, cont))
        n += 1
    print("frozen mounts: %d file mounts + %d infra mounts" % (n, len(DRIVER_MOUNTS)))

    lines = ["[Unit]",
             "Description=Qwen4-35B-A3B W8A8-mm on 8x310P3 (release 2026-12-11, TP8, MTP n=1, 72K ctx, vision on)",
             "After=docker.service", "Requires=docker.service", "", "[Service]",
             "Restart=always", "RestartSec=90", "TimeoutStartSec=2400", "TimeoutStopSec=240",
             # The campaign's own hard-won guard: `docker stop` returns long before
             # the Ascend driver releases the dead process's HBM / ACL event ids
             # (measured: up to 8 minutes). Starting into that window is how a
             # serve ends up degraded or dead at capture.
             "ExecStartPre=-/bin/bash %s/waitidle_root.sh 900" % DIR,
             "ExecStartPre=-/usr/bin/docker rm -f %s" % NAME,
             # NOTE the ordering bug that cost a start attempt: EVERY docker option
             # must come BEFORE the image name. `... IMG -c "bash script" -v x:y`
             # passes the -v/-e lines to bash as arguments, so the container gets
             # NO mounts and dies with "q4serve.sh: No such file or directory".
             "ExecStart=/usr/bin/docker run --name %s --privileged --shm-size=32g "
             "--network=host \\" % NAME]
    for v in vols:
        lines.append("  -v %s \\" % v)
    for e in ENV:
        lines.append("  -e %s \\" % e)
    lines += ['  -e Q4_SERVICE=1 \\',
              '  --label disable \\',
              '  --entrypoint bash %s -c "bash %s/q4serve.sh"' % (IMG, DIR),
              "ExecStop=/usr/bin/docker stop -t 180 %s" % NAME, "",
              "[Install]", "WantedBy=multi-user.target", ""]
    with io.open(UNIT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    print("wrote %s (%d lines)" % (UNIT, len(lines)))
    subprocess.run(["bash", "-n", DIR + "/q4serve.sh"], check=True)
    print("q4serve.sh syntax OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
