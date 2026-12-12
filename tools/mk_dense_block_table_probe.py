#!/usr/bin/env python3
"""Insert-only unit probes for the DENSE attention path (the path this checkpoint
actually runs — see the win30/census finding that QSA is dead code here).

Generated copies (each = the image file plus appended helpers, existing lines
never rewritten):

  block_table.py   (vllm_ascend/_310p/worker/v2/block_table.py)
     The v2 worker hands the KERNEL-WIDTH-PADDED table to every kernel and fills
     the columns a request does not own with **0** (line 151-154), i.e. the null
     page. compute_slot_mappings then maps a token position to
     `block_table[req, pos // 128] * 128 + pos % 128` (193-195) with NO check
     that pos // 128 is inside the columns the request owns. So an out-of-prefix
     position silently reads/writes PAGE 0 -- shared by every request -- and an
     out-of-width index is an numpy IndexError on the host. Both are candidates
     for the observed garbage (band C) and for the mml-relative boundary, because
     the width is what changes when max_model_len changes.
     The probes report exactly: table width, per-row owned block counts, pages
     equal to 0 inside the owned prefix, positions/index maxima, and the count of
     slot writes landing on page 0.

  attention_v1.py, _310p/attention/attention_v1.py, worker/v2/attn_utils.py
     Anchors come from the dense-path audit; each probe prints the length-derived
     scalars the backend computes (max_seq_len / max_query_len /
     block_table.shape[1] / num_actual_tokens / workspace sizes), so one ladder
     window at max_model_len 262,144 with 60K/90K/130K needles gives the numbers
     for both a passing and a fatal request.

Everything is gated by the env var Q4_DENSE_PROBE=1 (checked at call time), so
these copies can sit in a mount table of a performance run and cost nothing.
Probe bodies never raise: they write one line to $P/q4_dense.txt and echo it to
stderr (the serve script redirects stderr into the serve log), and report their
own failure the same way -- the silent-probe lesson from win26/28/29.
"""
import argparse
import ast
import hashlib
import os
import re

P = "/home/user/qwen4-port"
DENSE_FILE = P + "/q4_dense.txt"
SRCDIR = P + "/srcimg"
BT_SRC = P + "/srcdump/_310p_worker_v2_block_table.py"
OUTDIR = P + "/denseprobe"

FIX_HELPER = '''

_Q4_BT_FIX = None


def _q4_bt_fix_on():
    # The `global` must name the SAME identifier the module defines. win31b
    # (chain32, 12-12 01:21) lost a whole window because this line read
    # `global _q4_BT_FIX` against a module-level `_Q4_BT_FIX`: NameError inside
    # gather_block_tables killed every worker on the first request.
    global _Q4_BT_FIX
    if _Q4_BT_FIX is None:
        import os as _q4_os

        _Q4_BT_FIX = _q4_os.environ.get("Q4_BT_FIX", "0") == "1"
    return _Q4_BT_FIX


def _q4_bt_repeat_last_page(row, num_blocks):
    """Fill the columns a request does not own with its LAST OWNED page.

    Upstream fills them with 0, i.e. the null page: every out-of-prefix read then
    duplicates page 0 and -- worse -- every out-of-prefix slot_mapping entry
    points at page 0, which is a page that other requests may also be given.
    Repeating the request's own tail page keeps every such access inside this
    request's own data (garbage at worst for an out-of-range read, never
    cross-request contamination, and never the page the block allocator hands
    out as a fresh block). Row width is never changed, so kernel shapes are
    untouched.
    """
    if 0 < num_blocks < row.shape[0]:
        row[num_blocks:] = row[num_blocks - 1]
'''

SITE3_ANCHOR = "            device_output[:num_reqs_padded].copy_(host_tensor[:num_reqs_padded], non_blocking=True)"
SITE3_BLOCK = '''            try:
                if _q4_bt_fix_on():
                    for _q4_batch in range(num_reqs_padded):
                        _q4_req = int(idx_mapping_np[_q4_batch]) if _q4_batch < idx_mapping_np.shape[0] else -1
                        _q4_bt_repeat_last_page(
                            host_output[_q4_batch],
                            int(self.num_blocks_np[group_id, _q4_req]) if _q4_req >= 0 else 0,
                        )
                    _q4_dense("BT_FIX-APPLIED", group=group_id, rows=int(num_reqs_padded),
                              width=int(host_output.shape[1]))
            except Exception as _q4_exc:
                try:
                    _q4_dense("BT_FIX-ERROR", interesting=True,
                              error="%s: %s" % (type(_q4_exc).__name__, _q4_exc))
                except Exception:
                    pass
''' + SITE3_ANCHOR

HELPER = FIX_HELPER + '''
# --- q4 dense-path probes (insert-only; instrumentation must never break the serve) ---
_Q4_DENSE_PATH = @@PATH@@
_Q4_DENSE_ON = None
_Q4_DENSE_BUDGETS = {}


def _q4_dense_on():
    global _Q4_DENSE_ON
    if _Q4_DENSE_ON is None:
        import os as _q4_os

        _Q4_DENSE_ON = _q4_os.environ.get("Q4_DENSE_PROBE", "0") == "1"
    return _Q4_DENSE_ON


def _q4_dense(tag, interesting=False, budget=200, **fields):
    """One line of host-visible facts. Budgets are per (tag, interesting)."""
    if not _q4_dense_on():
        return
    key = (tag, bool(interesting))
    left = _Q4_DENSE_BUDGETS.get(key)
    if left is None:
        left = budget * 4 if interesting else budget
    if left <= 0:
        return
    _Q4_DENSE_BUDGETS[key] = left - 1
    try:
        parts = [tag, "interesting=%d" % int(interesting)]
        for name, value in fields.items():
            parts.append(name + "=" + str(value))
        line = " ".join(parts) + chr(10)
        with open(_Q4_DENSE_PATH, "a") as _q4_fh:
            _q4_fh.write(line)
        import sys as _q4_sys

        _q4_sys.stderr.write("Q4DENSE " + line)
        _q4_sys.stderr.flush()
    except Exception as _q4_exc:
        try:
            import sys as _q4_sys

            _q4_sys.stderr.write(
                "Q4DENSE-ERROR tag=%s path=%r %s: %s"
                % (tag, _Q4_DENSE_PATH, type(_q4_exc).__name__, _q4_exc) + chr(10)
            )
        except Exception:
            pass


def _q4_import_note(tag="DENSE_IMPORT"):
    _q4_dense(tag, module=__name__, file=__file__, probe_env=_q4_dense_on())


_q4_import_note()
'''

# ---------------------------------------------------------------- block_table
BT_GATHER_ANCHOR = "                host_output[batch_idx, :num_blocks] = source[req_idx, :num_blocks]"
BT_GATHER_BLOCK = BT_GATHER_ANCHOR + '''
                try:
                    _q4_dense(
                        "BT_GATHER",
                        group=group_id,
                        batch_idx=batch_idx,
                        req_idx=int(req_idx),
                        num_blocks=num_blocks,
                        table_width=int(host_output.shape[1]),
                        num_reqs=int(num_reqs),
                        num_reqs_padded=int(num_reqs_padded),
                        max_owned_blocks=int(self.num_blocks_np[group_id, :num_reqs].max()) if num_reqs else -1,
                        null_pages_inside_prefix=int((source[req_idx, :num_blocks] == 0).sum()) if num_blocks else 0,
                        last_owned_page=int(source[req_idx, num_blocks - 1]) if num_blocks else -1,
                    )
                except Exception as _q4_exc:
                    _q4_dense("BT_GATHER-ERROR", interesting=True,
                              error="%s: %s" % (type(_q4_exc).__name__, _q4_exc))'''

BT_SLOT_ANCHOR = "                self.slot_mappings_cpu[group_id, start:end] = block_numbers * block_size + block_offsets"
BT_SLOT_BLOCK = BT_SLOT_ANCHOR + '''
                try:
                    _q4_dense(
                        "BT_SLOT",
                        interesting=bool(
                            token_positions.shape[0]
                            and (int(logical_block_indices.max()) >= int(block_table.shape[1])
                                 or int((block_numbers == 0).sum()) > 0)
                        ),
                        group=group_id,
                        req_idx=int(req_idx),
                        tokens=int(token_positions.shape[0]),
                        max_position=int(token_positions.max()) if token_positions.shape[0] else -1,
                        block_size=int(block_size),
                        max_logical_block=int(logical_block_indices.max()) if token_positions.shape[0] else -1,
                        table_width=int(block_table.shape[1]),
                        zero_page_reads=int((block_numbers == 0).sum()),
                        max_slot=int((block_numbers * block_size + block_offsets).max()) if token_positions.shape[0] else -1,
                    )
                except Exception as _q4_exc:
                    _q4_dense("BT_SLOT-ERROR", interesting=True, error="%s: %s" % (type(_q4_exc).__name__, _q4_exc))'''

# ------------------------------------------------------------------ attention
# Filled in by the dense-path audit (anchors must be quoted exactly).
TARGETS = [
    (BT_SRC, "block_table.q4probe.py",
     [(BT_GATHER_ANCHOR, BT_GATHER_BLOCK, "BT_GATHER"),
      (BT_SLOT_ANCHOR, BT_SLOT_BLOCK, "BT_SLOT"),
      (SITE3_ANCHOR, SITE3_BLOCK, "BT_FIXSITE")]),
]


def patch(src_path, out_path, sites):
    if not os.path.exists(src_path):
        print("SKIP missing source %s" % src_path)
        return None
    src = open(src_path, encoding="utf-8").read()
    text = src
    for anchor, block, name in sites:
        n = text.count(anchor)
        if n != 1:
            raise SystemExit("FATAL anchor %s count=%d in %s" % (name, n, src_path))
        text = text.replace(anchor, block)
    text = text.rstrip("\n") + "\n" + HELPER.replace("@@PATH@@", repr(DENSE_FILE))
    tree = ast.parse(text)
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {"_q4_dense", "_q4_dense_on", "_q4_import_note"} <= names, out_path
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_q4_dense"]
    # one call per site, plus the error-path calls at the sites and the one
    # inside _q4_import_note() in the helper.
    assert len(calls) >= len(sites) + 1, "%s: probes=%d expected>=%d" % (out_path, len(calls), len(sites) + 1)
    for line in src.split("\n"):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            assert stripped in text, "%s: line vanished: %s" % (out_path, stripped[:90])
    # Every `global X` our helpers declare must name something the module binds
    # at top level. A `_Q4_`/`_q4_` case slip here is a NameError in the hot
    # path at the first inference request (that is how win31b/chain32 died).
    for name in re.findall(r"^[ \t]*global[ \t]+(\w+)", HELPER, flags=re.M):
        if not re.search(r"^%s[ \t]*=" % re.escape(name), text, flags=re.M):
            raise SystemExit("FATAL %s: `global %s` has no module-level binding" % (out_path, name))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "w", encoding="utf-8").write(text)
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    print("%s %s -> %s  %d -> %d lines  probes=%d"
          % (os.path.basename(out_path), md5(src), md5(text), len(src.split("\n")), len(text.split("\n")), len(calls)))
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=OUTDIR)
    args = parser.parse_args()
    made = 0
    for src_path, out_name, sites in TARGETS:
        if patch(src_path, os.path.join(args.out, out_name), sites):
            made += 1
    print("probe output file: %s" % DENSE_FILE)
    print("generated %d of %d copies" % (made, len(TARGETS)))


if __name__ == "__main__":
    main()
