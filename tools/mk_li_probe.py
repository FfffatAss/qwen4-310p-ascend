#!/usr/bin/env python3
"""Instrument MY OWN lightning-indexer (QSA) so the long-context fault reports
numbers instead of an aicore exception.

Established (q4-node, 12-11): on the frozen TP8/MTP/262144/BLOCKS=1800 config the
needle ladder passes at 40,666 tokens and dies at ~48,800 with

    [DFX_INFO]AI Core kernel execution failed ... fault kernel_name=
        RmsNorm_1_high_performance_0, hash=7189120008749193350
    error code = 0x800000 ... axi clamp state: 0x1717        (AXI clamp = OOB)

48,768 = 127 * 384 and 49,152 = 128 * 384, and attention page size is 384 tokens
(`patch_mamba_config_310.py:80 Setting attention block size to 384 tokens`), so
the cliff smells like a block-table-width x page-size product -- i.e. the indexer
addressing KV pages past the end of the pool. To fix it I need the real operands,
and a device fault does not print them. So: raise a Python AssertionError with
the arithmetic, which vLLM logs verbatim, before the bad launch can happen.

Gated on Q4_LI_DEBUG=1 and on `not torch.compiler.is_compiling()` -- the pattern
this campaign had to learn because vLLM compiles the forward with fullgraph=True
and any Python-only statement inside the compile region aborts the compile
instead of graph-breaking.
"""
import argparse
import ast
import hashlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "lightning_indexer_v2.py")
DST = os.path.join(HERE, "lightning_indexer_v2.q4li.py")

FLAG = '''_LI_DEBUG = _q4li_os.environ.get("Q4_LI_DEBUG", "") == "1"
_LI_PRINTS = [0]        # per-process cap: the indexer runs 10x per step
'''''

RAISE = '''
    if _LI_DEBUG and _LI_PRINTS[0] < 400 and not torch.compiler.is_compiling():
        # Log, do not raise: an assert here also fires during profile_run's dummy
        # batches and would stop the engine from ever starting.
        _LI_PRINTS[0] += 1
        print("LI_DEBUG rows=%d table_width=%d page_size=%d capacity_groups=%d "
              "groups_max=%d max_block_id=%d num_pages=%d num_requests=%d "
              "cmp_ratio=%d topk=%d" % (
                  rows, table_width, page_size, capacity_groups, int(groups.max()),
                  int(block_table[:max(1, num_requests)].max()) if num_requests else -1,
                  num_pages, num_requests, cmp_ratio, int(topk)), flush=True)
'''
ANCHOR_RAISE = "    groups = groups.clamp(min=0, max=capacity_groups)\n"
ANCHOR_FLAG = "LI_ROW_CHUNK = 256\n"


def _prove(src, dst):
    a, b = src.splitlines(keepends=True), dst.splitlines(keepends=True)
    i = 0
    for line in a:
        while i < len(b) and b[i] != line:
            i += 1
        if i >= len(b):
            raise SystemExit("not insert-only: lost %r" % line[:60])
        i += 1
    compile(dst, "patched", "exec")
    tree = ast.parse(dst)
    fn = next((n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and "indexer" in n.name.lower()), None)
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "print"]
    if not calls:
        raise SystemExit("ast: no print() call -> instrumentation missing")
    return "insert-only OK, compile OK, ast print OK (%d -> %d lines, fn=%s)" % (
        len(a), len(b), getattr(fn, "name", "?"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", default=DST)
    a = ap.parse_args()
    src = io.open(a.src, encoding="utf-8").read()
    if "Q4_LI_DEBUG" in src:
        raise SystemExit("refusing: already instrumented")
    for anc in (ANCHOR_RAISE, ANCHOR_FLAG):
        if src.count(anc) != 1:
            raise SystemExit("anchor not unique: %r -> %d" % (anc[:40], src.count(anc)))
    if "_q4li_os" in src:
        raise SystemExit("refusing: helper name already present")
    dst = src.replace(ANCHOR_FLAG, ANCHOR_FLAG + "\nimport os as _q4li_os\n" + FLAG, 1)
    dst = dst.replace(ANCHOR_RAISE, ANCHOR_RAISE + RAISE, 1)
    print(os.path.basename(a.dst), _prove(src, dst))
    print("md5", hashlib.md5(src.encode()).hexdigest(), "->",
          hashlib.md5(dst.encode()).hexdigest())
    io.open(a.dst, "w", encoding="utf-8", newline="\n").write(dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
