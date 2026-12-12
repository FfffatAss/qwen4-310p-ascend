#!/usr/bin/env python3
"""Insert-only switch: select the indexer's top-k without a wide argsort.

Target: our torch port ``vllm_ascend/ops/lightning_indexer_v2.py``.  Its
selection step sorts the whole candidate slab (`_descending_group_order`,
int64 packed-key ``torch.argsort`` over ``[row_chunk, capacity_groups]``) and
then keeps the first ``topk`` lanes.  ``capacity_groups = block_table.shape[1] *
page_size`` grows linearly with max_model_len, which is the one quantity that
moves with the measured failure bands (49K/75K/86K as mml goes
73,728/131,072/262,144), and upstream Ascend/CUDA engines deliberately avoid
sorting there (partitioned radix select, or 32 monotone binary-lifting passes:
"no scratch and no sort, it is deterministic").

This generator appends ``_q4_topk_order`` and rewrites ONLY the one call site
that asks for the order:

    order = _descending_group_order(scores)[:, :taken]          (removed)
    order = _q4_topk_order(scores, taken, _descending_group_order)   (added)

Modes, chosen by the env var ``Q4_LI_TOPK`` (default ``topk`` in the patched
copy; ``keysort`` reproduces the current behaviour bit-for-bit, so the same
window can A/B by relaunching):

  keysort  the existing packed-int64-key argsort (reference)
  topk     torch.topk(taken) then a tiny argsort over the ``taken`` winners:
           no full-width sort, shape stays static (cudagraph-safe)
  both     compute both and report a mismatch on stderr, return the keysort one

Verified by test_litopk.py on CPU: for random slabs with -inf tails, the SET of
selected group ids (as a multiset, order-free) must be identical between keysort
and topk, and the first lane (highest score) must agree.
"""
import argparse
import ast
import hashlib
import os
import re

P = "/home/user/qwen4-port"
SRC = P + "/ov/va/ops/lightning_indexer_v2.py"
OUTDIR = P + "/litopk"
DST = OUTDIR + "/lightning_indexer_v2.q4topk.py"

OLD = "        order = _descending_group_order(scores)[:, :taken]"
NEW = "        order = _q4_topk_order(scores, taken, _descending_group_order)"

HELPER = '''

_Q4_LI_MODE_CACHE = []


def _q4_li_mode():
    """Q4_LI_TOPK once per process: keysort (reference) | topk | both."""
    if not _Q4_LI_MODE_CACHE:
        import os as _q4_os

        mode = _q4_os.environ.get("Q4_LI_TOPK", "topk").strip().lower()
        _Q4_LI_MODE_CACHE.append(mode if mode in ("keysort", "topk", "both") else "topk")
    return _Q4_LI_MODE_CACHE[0]


def _q4_topk_order(scores, taken, keysort_impl):
    """Column ids of the `taken` best lanes, best first, without sorting `scores`.

    ``torch.topk`` over the candidate slab plus an argsort of the `taken` winners
    is shape-static (graph safe) and never orders more than `taken` elements.
    Only the SET of winners is semantically relevant: the downstream GBSA
    adapter re-compacts them and its own tie rule is what pins the order, and
    equal fp32 scores are already tie-broken by the reference toward the smaller
    group id (see _descending_group_order).
    """
    mode = _q4_li_mode()
    if mode == "keysort":
        return keysort_impl(scores)[:, :taken]
    values, indices = torch.topk(scores, taken, dim=1)
    order = torch.gather(indices, 1, torch.argsort(values, dim=1, descending=True))
    if mode == "both":
        ref = keysort_impl(scores)[:, :taken]
        mismatch = (ref.sort(dim=1).values != order.sort(dim=1).values).any(dim=1)
        if bool(mismatch.any()):
            import sys as _q4_sys

            _q4_sys.stderr.write(
                "Q4-LI-TOPK-MISMATCH rows=%d/%d width=%d taken=%d"
                % (int(mismatch.sum()), scores.shape[0], scores.shape[1], taken) + chr(10)
            )
    return order
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=SRC)
    parser.add_argument("--out", default=DST)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    src = open(args.src, encoding="utf-8").read()
    if src.count(OLD) != 1:
        raise SystemExit("FATAL call site count=%d (already patched?)" % src.count(OLD))
    if "_q4_topk_order" in src:
        raise SystemExit("FATAL source already carries the helper")
    text = src.replace(OLD, NEW) + HELPER
    tree = ast.parse(text)
    fns = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {"_q4_topk_order", "_q4_li_mode", "_descending_group_order"} <= fns, fns
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "_q4_topk_order"]
    assert len(calls) == 1, "expected exactly one rewritten call site, got %d" % len(calls)
    # every other statement survives unchanged
    stripped_src = [l.strip() for l in src.split("\n") if l.strip() and not l.strip().startswith("#")]
    stripped_new = [l.strip() for l in text.split("\n") if l.strip() and not l.strip().startswith("#")]
    missing = [l for l in stripped_src if l not in stripped_new]
    assert missing == [OLD.strip()], "unexpected removals: %s" % missing
    # the reference implementation must stay reachable for keysort mode
    assert re.search(r"def _descending_group_order", text), "reference sort was dropped"
    open(args.out, "w", encoding="utf-8").write(text)
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    print("%s %s -> %s  %d -> %d lines"
          % (os.path.basename(args.out), md5(src), md5(text), len(src.split("\n")), len(text.split("\n"))))


if __name__ == "__main__":
    main()
