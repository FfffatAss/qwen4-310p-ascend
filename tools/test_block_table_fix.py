#!/usr/bin/env python3
"""CPU self-test of the block-table fix helper extracted from the generated copy.

The fix mutates host numpy rows, so the only thing that matters is: columns the
request does not own must become its LAST OWNED page, width unchanged, and the
degenerate cases (no blocks owned, everything owned, more blocks than columns)
must leave the row untouched. Executed against the real generated file so the
test can never pass against a stale local copy.

  sudo docker exec q4census python3 -I /home/user/qwen4-port/test_btfix.py
"""
import ast
import sys

GEN = "/home/user/qwen4-port/denseprobe/block_table.q4probe.py"
WANT = "_q4_bt_repeat_last_page"

import numpy as np  # noqa: E402


def main():
    src = open(GEN, encoding="utf-8").read()
    tree = ast.parse(src)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == WANT]
    if len(fn) != 1:
        print("FATAL: helper %s found %d times in %s" % (WANT, len(fn), GEN))
        return 1
    namespace = {}
    exec(compile(ast.Module(body=fn, type_ignores=[]), GEN, "exec"), namespace)
    fix = namespace[WANT]

    cases = [
        ([10, 20, 30, 0, 0, 0], 3, [10, 20, 30, 30, 30, 30]),
        ([10, 20, 30], 3, [10, 20, 30]),
        ([0, 0, 0], 0, [0, 0, 0]),
        ([10, 20, 30, 40, 0], 5, [10, 20, 30, 40, 0]),
        ([10, 0, 0], 0, [10, 0, 0]),
        ([10, 20, 0, 0, 0, 0], 2, [10, 20, 20, 20, 20, 20]),
    ]
    bad = 0
    for values, num_blocks, expected in cases:
        row = np.array(values, dtype=np.int32)
        fix(row, num_blocks)
        got = row.tolist()
        ok = got == expected
        if not ok:
            bad += 1
        print("  in=%s num_blocks=%d -> %s expected=%s %s"
              % (values, num_blocks, got, expected, "ok" if ok else "FAIL"))
    # the fix must never change a row's width (kernel shapes depend on it)
    row = np.zeros(2049, dtype=np.int32)
    row[:683] = np.arange(1, 684, dtype=np.int32)
    fix(row, 683)
    if row.shape[0] != 2049 or int(row[683:].max()) != 683 or int(row[683:].min()) != 683:
        bad += 1
        print("  production-width case FAIL: width=%d tail_min=%d tail_max=%d"
              % (row.shape[0], int(row[683:].min()), int(row[683:].max())))
    else:
        print("  production-width case ok (2049 cols, 683 owned -> tail all 683)")
    print("cases=%d failures=%d" % (len(cases) + 1, bad))
    print("BTFIX TEST %s" % ("PASS" if bad == 0 else "FAIL"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
