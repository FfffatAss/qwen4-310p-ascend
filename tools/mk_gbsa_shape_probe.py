#!/usr/bin/env python3
"""Instrument MY QSA GBSA adapter with shape-only diagnostics.

Why: the GBSA-everywhere configuration (my attention_dispatch mount with
QSA_FIA_MAX_LOGICAL_KV_LENGTH = -1) faults on all 8 chips above ~48,768 tokens
with an aicore OOB, and the platform-default split also misbehaves beyond ~71K.
The adapter encodes two hard assumptions that decide the addressable length:

    GBSA_PAGE_SIZE = 128                       # and it REJECTS key_cache.shape[1] != 128
    logical_max_seqlen_kv = block_table.shape[1] * GBSA_PAGE_SIZE

48,768 = 381 x 128 = 127 x 384, so the cliff is a (table width x page size)
product -- but which table and which page size is only visible at runtime.
Shape-only prints are safe under torch.compile (they run during trace with
concrete shapes; no tensor data is read, which is what previously aborted the
compile). This tells us block_table.shape, key_cache.shape[1], the topk column
count and the max_seqlen_kv we hand the operator.
"""
import argparse
import ast
import hashlib
import io
import sys

SRC = "/home/user/qwen4-port/port4/va/models/qwen4_exp/gbsa.py"
DST = "/home/user/qwen4-port/gbsa_diag/gbsa.q4diag.py"

FLAG = '''_Q4_GBSA_LOG = [0]        # trace-time print budget (shapes only)
'''

DIAG = '''    if _Q4_GBSA_LOG[0] < 12:
        # Shapes only -- reading tensor VALUES here would abort the compile.
        _Q4_GBSA_LOG[0] += 1
        print(
            "GBSA_DIAG table_rows=%d table_width=%d page=%d q_shape=%s "
            "kv_shape=%s kv_page_dim=%s idx_cols=%d max_seqlen_kv=%d"
            % (block_table.shape[0], block_table.shape[1], GBSA_PAGE_SIZE,
               tuple(query.shape), tuple(key_cache.shape), key_cache.shape[1],
               compact_indices.shape[1],
               int(block_table.shape[1]) * GBSA_PAGE_SIZE), flush=True)
'''

ANCHOR_FLAG = "GBSA_PAGE_SIZE = 128\n"
ANCHOR_DIAG = "    # The table width counts logical kernel pages; pool rows also include\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", default=DST)
    a = ap.parse_args()
    src = io.open(a.src, encoding="utf-8").read()
    if "GBSA_DIAG" in src:
        raise SystemExit("refusing: already instrumented")
    for anc in (ANCHOR_FLAG, ANCHOR_DIAG):
        if src.count(anc) != 1:
            raise SystemExit("anchor not unique: %r -> %d" % (anc[:40], src.count(anc)))
    dst = src.replace(ANCHOR_FLAG, ANCHOR_FLAG + "\n" + FLAG, 1)
    # insert right before the comment that precedes `logical_max_seqlen_kv = ...`
    dst = dst.replace(ANCHOR_DIAG, DIAG + "\n" + ANCHOR_DIAG, 1)
    a_src, b_src = src.splitlines(keepends=True), dst.splitlines(keepends=True)
    i = 0
    for line in a_src:
        while i < len(b_src) and b_src[i] != line:
            i += 1
        if i >= len(b_src):
            raise SystemExit("not insert-only: lost %r" % line[:60])
        i += 1
    compile(dst, "patched", "exec")
    tree = ast.parse(dst)
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "print"
             and getattr(n.func, "value", None) is None]
    if not any("GBSA_DIAG" in ast.dump(c) for c in ast.walk(tree) if isinstance(c, ast.Call)):
        raise SystemExit("ast: GBSA_DIAG print missing")
    print("instrumented OK (insert-only, compile, ast) %d -> %d lines" % (len(a_src), len(b_src)))
    print("md5", hashlib.md5(src.encode()).hexdigest(), "->", hashlib.md5(dst.encode()).hexdigest())
    io.open(a.dst, "w", encoding="utf-8", newline="\n").write(dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
