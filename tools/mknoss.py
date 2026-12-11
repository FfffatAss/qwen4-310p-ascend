#!/usr/bin/env python3
"""Remove every device-side ``torch.searchsorted`` from our Qwen4 hot path.

Why: the long-context engine death names the operator explicitly --

    RuntimeError: ... the current working operator name is aclnnSearchSorted.
    errorStr: MTE accesses an invalid GM address ... error code = 0x800000
    Exception raised from operator() at ../third_party/op-plugin/opapi/
        StructKernelNpuOpApi_23.cpp:114

(caught in log_ctxfia2.txt at the 85,000-token needle, frame
``_310p/ops/fla/gdn_310.py::_forward_core``). On 310P ``searchsorted`` is not a
native kernel: it is served by a generated "StructKernel", and our calls hand it
7-9 element boundary tensors plus 2048-element query axes, so whether the read
runs off the end of a small GM allocation depends on where the allocator placed
it. That is exactly the observed shape of the fault: length-correlated but NOT
monotonic (crash at 85K, alive-but-garbage at 121K, crash at 200K).

For a non-decreasing sequence, ``searchsorted(side='right')`` is *identically*
the number of elements <= value, i.e. one broadcast LE plus a row SUM. Both are
native 310P ops, both are graph-capturable, and neither can read out of bounds.

The generator is insert-only: it appends one helper at the end of each file and
rewrites the single call expression. Every change is checked with ast, and the
equivalence is checked numerically in ``noss/test_noss.py``.
"""
import ast
import hashlib
import os
import re
import sys

P = "/home/user/qwen4-port"
OUT = P + "/noss"

# (source on the host, output name, mount target inside the image)
TARGETS = [
    (P + "/port4/core/qwen4_exp/common/qsa_cache.py", "qsa_cache.q4noss.py",
     "/vllm-workspace/vllm/vllm/models/qwen4_exp/common/qsa_cache.py"),
    (P + "/port4/core/qwen4_exp/common/ops/ple.py", "ple.q4noss.py",
     "/vllm-workspace/vllm/vllm/models/qwen4_exp/common/ops/ple.py"),
    (P + "/port4/va/ops/triton_ple.py", "triton_ple.q4noss.py",
     "/vllm-workspace/vllm-ascend/vllm_ascend/ops/triton_ple.py"),
    (P + "/noss_src/gdn.py", "gdn.q4noss.py",
     "/vllm-workspace/vllm-ascend/vllm_ascend/ops/gdn.py"),
    (P + "/noss_src/sample_utils.py", "sample_utils.q4noss.py",
     "/vllm-workspace/vllm-ascend/vllm_ascend/_310p/worker/v2/sample_utils.py"),
]

HELPER = '''

# --- q4: searchsorted-free row ownership (310P has no reliable kernel) -----
# ``aclnnSearchSorted`` on 310P is a generated StructKernel; our call sites hand
# it a handful of cumulative boundaries and a per-token query axis, and the
# 85,000-token needle died inside it with "MTE accesses an invalid GM address".
# For a non-decreasing sequence the side='right' insertion index is exactly the
# number of elements <= value, so a broadcast LE plus a SUM is identical,
# element for element, using only native capturable ops.
def _q4_ss_right(sorted_seq, values):
    """Row-wise right-side insertion indices, computed without that operator."""
    return (sorted_seq.unsqueeze(0) <= values.unsqueeze(1)).sum(dim=1, dtype=torch.int64)
'''

# torch.searchsorted(A, B, right=True) with A/B free of commas and parens.
CALL = re.compile(r"torch\.searchsorted\(([^,()]+), ([^,()]+), right=True\)")


def patch(src_text, name):
    hits = [m.group(0) for m in CALL.finditer(src_text)]
    if not hits:
        raise SystemExit("FATAL %s: no searchsorted(right=True) call matched" % name)
    text = CALL.sub(lambda m: "_q4_ss_right(%s, %s)" % (m.group(1).strip(), m.group(2).strip()), src_text)
    lines = text.split("\n")
    # append at end: module-level name resolution happens at call time, so an
    # end-of-file helper is equivalent and keeps the patch insert-only.
    text = text.rstrip("\n") + "\n" + HELPER
    return text, hits, len(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    mount_lines = []
    for src, name, tgt in TARGETS:
        if not os.path.exists(src):
            raise SystemExit("FATAL missing source %s" % src)
        before = open(src, encoding="utf-8").read()
        after, hits, nlines = patch(before, name)
        ast.parse(after)
        left = [m.group(0) for m in CALL.finditer(after)]
        ss = [l for l in after.split("\n") if "searchsorted" in l and not l.lstrip().startswith("#")]
        if left:
            raise SystemExit("FATAL %s still calls %s" % (name, left))
        real_ss = [l for l in ss if "_q4_ss_right" not in l and "def " not in l]
        if real_ss:
            raise SystemExit("FATAL %s leftover searchsorted: %s" % (name, real_ss))
        open(os.path.join(OUT, name), "w", encoding="utf-8").write(after)
        md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
        print("%-26s %s -> %s  %d -> %d lines  rewrote %d call(s)"
              % (name, md5(before), md5(after), nlines, len(after.split("\n")), len(hits)))
        for h in hits:
            print("      - %s" % h)
        mount_lines.append("%s:%s:ro" % (os.path.join(OUT, name), tgt))
    open(OUT + "/mounts.txt", "w", encoding="utf-8").write("\n".join(mount_lines) + "\n")
    print("wrote %s/mounts.txt (%d mounts)" % (OUT, len(mount_lines)))


if __name__ == "__main__":
    main()
