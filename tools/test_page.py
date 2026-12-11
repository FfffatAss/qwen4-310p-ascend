#!/usr/bin/env python3
"""Differential for the QSA page-unit fix: does the page table name the right
tokens?

Run inside the image container (torch, CPU only, no NPU init):
    sudo docker exec <ctr> python3 -I /home/user/qwen4-port/page/test_page.py

Ground truth: a request's token t lives at block t//block_tokens, in-block
offset t%block_tokens, i.e. at global page (t//block_tokens)*block_stride +
(t%block_tokens)//page_size. The attention op walks the page table by
page index p = t//page_size, so table[p] must equal exactly that. We compare
the old expression (column index * block_stride) against the helper extracted
from the generated file, in both layouts:

  A. 384-token blocks, 128-token pages  -> block_stride 3, old is wrong
  B. 128-token blocks, 128-token pages  -> block_stride 1, identity (no regression)
"""
import ast
import sys

import torch

OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/user/qwen4-port/page"
PATH = OUT + "/gbsa.q4page.py"

tree = ast.parse(open(PATH, encoding="utf-8").read())
fn = [n for n in tree.body if isinstance(n, ast.FunctionDef)
      and n.name == "_q4_expand_page_table"]
assert len(fn) == 1, "helper not found exactly once in %s" % PATH
ns = {"torch": torch}
exec(compile(ast.Module(body=fn, type_ignores=[]), PATH, "exec"), ns)
expand = ns["_q4_expand_page_table"]


def check(block_tokens, page_size, kv_length, label):
    heads, dim = 2, 8
    block_stride = block_tokens // page_size
    num_blocks = (kv_length + block_tokens - 1) // block_tokens
    assert num_blocks * block_tokens >= kv_length
    table = torch.arange(num_blocks, dtype=torch.int64).unsqueeze(0)  # sequential blocks
    page_count = (kv_length + page_size - 1) // page_size
    columns_needed = (page_count + block_stride - 1) // block_stride
    new = expand(table, block_stride, page_count)
    old = (table[:, :page_count].clamp_min(0) * block_stride) if block_stride != 1 \
        else table[:, :page_count].clamp_min(0)
    # what the op will read for page p, versus where the token really is
    want = torch.tensor([ ((p * page_size) // block_tokens) * block_stride
                          + ((p * page_size) % block_tokens) // page_size
                          for p in range(page_count) ], dtype=torch.int64)
    ok_new = torch.equal(new[0].to(torch.int64), want)
    ok_old = torch.equal(old[0].to(torch.int64), want)
    width_ok = table.shape[1] >= columns_needed
    span = new.shape[1] * page_size
    print("%-34s block=%4d page=%3d stride=%d pages=%5d cols_needed=%5d  new=%s old=%s "
          "addressable=%7d covers_kv=%s"
          % (label, block_tokens, page_size, block_stride, page_count, columns_needed,
             "OK" if ok_new else "BAD", "OK" if ok_old else "BAD", span,
             span >= kv_length))
    assert width_ok, "%s: columns_needed exceeds the table" % label
    assert ok_new, "%s: expanded page table names the wrong pages" % label
    assert span >= kv_length, "%s: mask/addressable length still short" % label
    if block_stride == 1:
        assert ok_old, "%s: identity case must not change behaviour" % label
    else:
        assert not ok_old, "%s: expected the OLD expression to be wrong here" % label
    return ok_new


fails = 0
for kv in (1000, 4096, 60_000, 85_000, 200_000, 262_144):
    try:
        check(384, 128, kv, "A 384-blk/128-page kv=%d" % kv)
    except AssertionError as e:
        print("  FAIL %s" % e); fails += 1
    try:
        check(128, 128, kv, "B 128-blk/128-page kv=%d" % kv)
    except AssertionError as e:
        print("  FAIL %s" % e); fails += 1
    try:
        check(512, 128, kv, "C 512-blk/128-page kv=%d" % kv)
    except AssertionError as e:
        print("  FAIL %s" % e); fails += 1

# negative / unallocated columns must stay bounded (padding is clamped to 0)
t = torch.tensor([[0, 1, -1, -1]], dtype=torch.int64)
p = expand(t, 3, 12)
assert int(p.min()) >= 0 and p.shape == (1, 12), (int(p.min()), tuple(p.shape))
print("padding columns stay in bounds: %s" % p.tolist())
print("PAGE_FIX " + ("PASS" if fails == 0 else "FAIL"))
sys.exit(0 if fails == 0 else 1)
