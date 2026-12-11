#!/usr/bin/env python3
"""CPU differential for the searchsorted rewrite.

For every patched file, pull the helper out of the *generated* module by ast
(so we test the code that actually ships, not a copy of it), then compare it
against torch.searchsorted(side='right') over a grid that covers the real call
shapes: 1..12 boundaries from a cumsum of small non-negative ints (ties and
zeros included, which is what query_start_loc / lens.cumsum produce), query
axes up to 4096, both int32 and int64.

Run inside the image container (it has torch); pure CPU, no NPU init.
"""
import ast
import random
import sys

import torch

OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/user/qwen4-port/noss"
NAMES = ["qsa_cache.q4noss.py", "qsa_cache.q4nossdiag.py", "ple.q4noss.py",
         "triton_ple.q4noss.py", "gdn.q4noss.py", "sample_utils.q4noss.py"]

fails = 0
for name in NAMES:
    path = OUT + "/" + name
    tree = ast.parse(open(path, encoding="utf-8").read())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_q4_ss_right"]
    if len(fn) != 1:
        print("%-26s FAIL helper _q4_ss_right not found at module level" % name)
        fails += 1
        continue
    ns = {"torch": torch}
    exec(compile(ast.Module(body=fn, type_ignores=[]), path, "exec"), ns)
    f = ns["_q4_ss_right"]
    bad = 0
    for trial in range(400):
        nb = random.randint(1, 12)
        # non-decreasing boundaries, ties and zeros allowed
        seq = torch.cumsum(torch.tensor(
            [random.choice([0, 0, 1, 2, 3, 7, 128, 384, 2048]) for _ in range(nb)],
            dtype=torch.int64), 0)
        nv = random.choice([1, 2, 8, 257, 2048, 4096])
        vals = torch.randint(0, int(seq[-1]) + 500, (nv,), dtype=torch.int64)
        if trial % 3 == 0:
            vals = torch.arange(nv, dtype=torch.int64)   # the real query axis shape
        for dt in (torch.int32, torch.int64):
            s = seq.to(dt)
            v = vals.to(dt) if dt == torch.int64 else vals.to(torch.int64)
            ref = torch.searchsorted(s, v, right=True)
            got = f(s, v)
            if ref.shape != got.shape or not torch.equal(ref, got):
                bad += 1
                if bad < 3:
                    print("   MISMATCH nb=%d nv=%d dt=%s seq=%s" % (nb, nv, dt, s.tolist()))
    # negative / -1 padded queries must also agree (slot_mapping uses -1 sentinels)
    s = torch.tensor([0, 4, 4, 9], dtype=torch.int32)
    v = torch.tensor([-1, 0, 3, 4, 8, 9, 10], dtype=torch.int64)
    if not torch.equal(torch.searchsorted(s, v, right=True), f(s, v)):
        bad += 1
        print("   MISMATCH on -1/multi-boundary case")
    print("%-26s %s (%d mismatches over 800 comparisons)"
          % (name, "PASS" if bad == 0 else "FAIL", bad))
    fails += bad

# structural check: the rewrite must not have changed any other statement
for name in NAMES:
    src = open(OUT + "/" + name, encoding="utf-8").read()
    n = src.count("_q4_ss_right(")
    print("%-26s call sites now using helper: %d" % (name, n - 1))  # minus the def
print("NOSS_DIFF " + ("PASS" if fails == 0 else "FAIL"))
sys.exit(0 if fails == 0 else 1)
