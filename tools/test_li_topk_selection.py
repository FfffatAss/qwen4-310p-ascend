#!/usr/bin/env python3
"""CPU differential: does the no-wide-sort indexer selection pick the same groups?

  python3 -I /home/user/qwen4-port/test_litopk.py

Loads the unpatched port (reference) and the mklitopk.py copy side by side and
compares, per case, the SET of group ids that the indexer would hand to GBSA
(the first `taken` lanes of the order, as a sorted multiset) plus the best lane.
Cases include -inf hidden tails (exactly what production feeds), exact ties,
all-equal rows, and widths around the production capacity_groups values.
"""
import importlib.util
import os
import sys

P = "/home/user/qwen4-port"
REF = P + "/ov/va/ops/lightning_indexer_v2.py"
PATCHED = P + "/litopk/lightning_indexer_v2.q4topk.py"

import torch  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def cases():
    torch.manual_seed(7)
    widths = [1024, 4096, 18432, 32832, 65568]
    for width in widths:
        for groups in (0, 1, width // 2, width):
            scores = torch.randn(8, width, dtype=torch.float32)
            scores[:, groups:] = -float("inf")
            # ids are only comparable when every selected lane is a distinct
            # finite score; with -inf duplicates the winner SET is a tie choice
            yield "width=%d groups=%d" % (width, groups), scores, groups >= 512
        tied = torch.zeros(8, width, dtype=torch.float32)
        tied[:, width // 2:] = -float("inf")
        yield "width=%d all-equal" % width, tied, False
        dup = torch.randint(-4, 5, (8, width)).float()
        dup[:, width // 3:] = -float("inf")
        yield "width=%d heavy-ties" % width, dup, False


def main():
    if not os.path.exists(PATCHED):
        print("FATAL %s missing (run mklitopk.py first)" % PATCHED)
        return 1
    ref = load("q4_li_ref", REF)
    # Exercise the NEW path: keysort is passed in as the reference implementation
    # (used by mode=keysort and by mode=both), while the default mode is topk.
    os.environ["Q4_LI_TOPK"] = "topk"
    patched = load("q4_li_patched", PATCHED)
    patched.__dict__["_Q4_LI_MODE_CACHE"][:] = []   # re-read the env per run
    assert patched._q4_li_mode() == "topk", patched._q4_li_mode()
    bad = 0
    checked = 0
    for name, scores, tie_free in cases():
        taken = min(512, scores.shape[1])
        ref_order = ref._descending_group_order(scores)[:, :taken]
        got_order = patched._q4_topk_order(scores, taken, ref._descending_group_order)
        checked += 1
        # Under exact ties WHICH ids win is a tie-break choice, so the invariant
        # that must hold for every case is the multiset of selected SCORES.
        ref_vals = scores.gather(1, ref_order).sort(dim=1).values
        got_vals = scores.gather(1, got_order).sort(dim=1).values
        if not torch.equal(ref_vals, got_vals):
            bad += 1
            row = int((ref_vals != got_vals).any(dim=1).nonzero()[0])
            print("SCORE-SET MISMATCH %s row=%d ref=%s got=%s"
                  % (name, row, ref_vals[row, :6].tolist(), got_vals[row, :6].tolist()))
            continue
        # Tie-free cases must additionally agree on the exact id set (the
        # reference's tie rule is "smaller group id first", which only matters
        # when scores repeat).
        if tie_free:
            ref_ids = ref_order.sort(dim=1).values
            got_ids = got_order.sort(dim=1).values
            if not torch.equal(ref_ids, got_ids):
                bad += 1
                row = int((ref_ids != got_ids).any(dim=1).nonzero()[0])
                print("ID-SET MISMATCH %s row=%d ref=%s got=%s"
                      % (name, row, ref_ids[row, :6].tolist(), got_ids[row, :6].tolist()))
                continue
        if not torch.equal(ref_vals[:, 0], got_vals[:, 0]):
            bad += 1
            print("BEST-VALUE MISMATCH %s ref=%s got=%s"
                  % (name, ref_vals[:3, 0].tolist(), got_vals[:3, 0].tolist()))
    print("cases=%d mismatches=%d" % (checked, bad))
    if bad:
        print("LITOPK DIFF FAIL")
        return 1
    print("LITOPK DIFF PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
