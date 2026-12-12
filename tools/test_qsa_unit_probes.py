#!/usr/bin/env python3
"""Fire every q4 unit probe on CPU and print what it reported.

Run inside the (already loaded) serve image, CPU tensors only, so no chip is
touched:

  printf '%s\n' "$SUDO_PW" | sudo -S docker exec qwen4-310p python3 -I /home/user/qwen4-port/test_q4units.py

Each probe module is loaded by path (spec_from_file_location) so we exercise
exactly the files a window will bind-mount; the three ports involved are pure
torch (no torch_npu import), which is what makes this checkable for free.

Two cases per site: a normal one (probe line, interesting=0) and a deliberately
out-of-range one (the probe must report interesting=1). That proves the three
smoking-gun conditions are actually detected: the indexer capacity clamp
(`groups` clamped to table_width * page_size), a returned group id that needs a
table column wider than the table, and a token dropped in _collect_tokens
because its logical page is not in the table.
"""
import importlib.util
import os
import sys

P = "/home/user/qwen4-port"
UNITS = P + "/q4_units.txt"
QDIR = P + "/q4units"

import torch  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def call_li(li, rows=4, heads=8, pages=32, page_size=32, width=8, groups_per_request=100, topk=512):
    """One LI call: two requests, rows split evenly, table of `width` pages."""
    requests = 2
    q = torch.randn(rows, heads, 128, dtype=torch.float16)
    k = torch.randn(pages, page_size, 1, 128, dtype=torch.float16)
    table = torch.arange(width, dtype=torch.int32).repeat(requests, 1)
    seqused = torch.full((requests,), groups_per_request, dtype=torch.int32)
    residual = torch.full((requests,), 1, dtype=torch.int32)
    cu_q = torch.tensor([0, rows // requests, rows], dtype=torch.int32)
    return li.lightning_indexer_v2(
        q,
        k,
        torch.full((rows, heads), 0.088, dtype=torch.float32),
        topk,
        cu_seqlens_q=cu_q,
        seqused_k=seqused,
        cmp_residual_k=residual,
        block_table=table,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=4,
        return_value=0,
    )


def call_prep(prep, rows=4, width=8, max_group=4):
    """One prepare call: one request, `rows` query rows, `width` table columns."""
    ratio = 4
    compact = torch.full((rows, 512 + ratio - 1), -1, dtype=torch.int32)
    compact[:, 0] = max_group
    compact[:, 1] = 0
    # visible length must cover max_group groups, otherwise the selection is
    # dropped as invalid instead of being flagged as table-short.
    length = max(width * 128, (max_group + 1) * ratio)
    positions = torch.full((rows,), length - 1, dtype=torch.int32)
    seq_lens = torch.full((1,), length, dtype=torch.int32)
    token_to_req = torch.zeros(rows, dtype=torch.int32)
    table = torch.arange(width, dtype=torch.int32).reshape(1, width)
    return prep.prepare_qsa_gbsa_inputs(compact, positions, seq_lens, token_to_req, table, 1)


def call_gbsa(gbsa, rows=4, heads=2, pages=32, page_size=128, width=8, max_block=4):
    """One attention call with a per-row table of `width` columns."""
    q = torch.randn(rows, heads, 128, dtype=torch.float16)
    k = torch.randn(pages, page_size, 1, 128, dtype=torch.float16)
    v = torch.randn(pages, page_size, 1, 128, dtype=torch.float16)
    sparse_idx = torch.full((1, rows, 8), -1, dtype=torch.int32)
    sparse_idx[0, :, 0] = max_block
    sparse_idx[0, :, 1] = 0
    count = torch.full((1, rows), 2, dtype=torch.int32)
    visible = torch.full((rows,), width * 128, dtype=torch.int32)
    cu_q = torch.arange(rows + 1, dtype=torch.int64)
    table = torch.arange(width, dtype=torch.int32).reshape(1, width).repeat(rows, 1)
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=visible,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=0,
        is_consistent_topk=False,
    )
    meta = gbsa.generic_block_sparse_attention_metadata(
        sparse_idx, count, heads, 1, 128, [1, 4], max_seqlen_q=1, max_seqlen_kv=width * 128, **common
    )
    return gbsa.generic_block_sparse_attention(
        q, k, v, sparse_idx, count, [1, 4], metadata=meta, block_table=table,
        softmax_scale=128 ** -0.5, **common,
    )


def main():
    if os.path.exists(UNITS):
        os.remove(UNITS)
    li = load("q4_li", QDIR + "/lightning_indexer_v2.q4probe.py")
    prep = load("q4_prep", QDIR + "/gbsa_prepare.q4probe.py")
    gbsa = load("q4_gbsa", QDIR + "/gbsa.q4probe.py")
    print("loaded:\n  %s\n  %s\n  %s" % (li.__file__, prep.__file__, gbsa.__file__))

    # capacity_groups = table_width * page_size = 8 * 32 = 256 groups.
    call_li(li, groups_per_request=100)          # in range
    call_li(li, groups_per_request=300)          # clamped -> interesting
    call_prep(prep, max_group=4)                 # column 4 // 32 = 0 < width
    call_prep(prep, max_group=300)               # column 9 >= width -> interesting
    call_gbsa(gbsa, max_block=4)                 # token 16 -> page 0, in range
    call_gbsa(gbsa, max_block=900)               # token 3600 -> page 28 >= width

    if not os.path.exists(UNITS):
        print("FAIL no probe file at %s" % UNITS)
        return 1
    lines = open(UNITS).read().splitlines()
    for line in lines:
        print("  " + line[:220])
    want = ("LI", "PREP", "GBSA", "COLLECT")
    got = {l.split()[0] for l in lines}
    interesting = {l.split()[0] for l in lines if "interesting=1" in l}
    print("tags=%s interesting=%s lines=%d" % (sorted(got), sorted(interesting), len(lines)))
    missing = [t for t in want if t not in got]
    no_flag = [t for t in want if t not in interesting]
    if missing or no_flag:
        print("FAIL missing=%s no_interesting=%s" % (missing, no_flag))
        return 1
    os.remove(UNITS)
    print("Q4UNITS PROBE TEST PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
