#!/usr/bin/env python3
"""Put unit probes on the three files that actually compute QSA attention.

Why these three, and not the files I probed before.  Read-through of the live
chain (all three are OUR torch ports, bind-mounted over the image, so no triton
and no 310P binary is involved anywhere in them):

  vllm_ascend/models/qwen4_exp/lightning_indexer.py:287
      -> vllm_ascend/ops/lightning_indexer_v2.py        (torch port)   [site LI]
  vllm_ascend/models/qwen4_exp/gbsa.py:57
      -> vllm_ascend/ops/triton/qwen4_exp/gbsa.py        (torch port)   [site PREP]
      -> vllm_ascend/ops/gbsa.py                         (torch port)   [site GBSA
                                                                        + site COLLECT]

What each probe answers, in one machine window:

  LI      capacity_groups = table_width * page_size versus the request's real
          compressed-group count.  If request_groups > capacity_groups the port
          clamps `groups` (line 206) and the indexer is simply blind past that
          token count: garbage, no fault, threshold proportional to the block
          table width, i.e. to max_model_len.  That is the exact shape of the
          measured bands (crash/garbage onset 49K / 75K / 86K as max_model_len
          goes 73,728 / 131,072 / 262,144).
  PREP    the group ids the indexer returned, and how they compare with the MAIN
          cache table width (a group covers 4 tokens, a main page 128 tokens, so
          group g needs table column g // 32).
  GBSA    the main-cache geometry the attention actually sees: cache shape and
          strides, table shape, page_size, num_pages, per-row kv_length.
  COLLECT drops a token when `logical_page >= row_table.shape[1]` or the table
          entry is not a real page.  Counting those drops per call is the direct
          test of "the attention silently stopped seeing the tail of the
          sequence".

Safety, learned the hard way:
  * the previous probe never produced a line because of a quoting bug in ITS
    generator: the helper template was `_Q4_PROBE_PATH = "@@PATH@@"` and the
    substitution used repr(), producing ``_Q4_PROBE_PATH = "'/path'"``.  open()
    then failed on the embedded slashes and the try/except swallowed it.  Here
    the placeholder is substituted WITHOUT surrounding quotes, and the helper
    reports its own failure to stderr (the serve log captures stderr).
  * every runtime probe is wrapped in ``if not torch.compiler.is_compiling():``
    (vLLM compiles with fullgraph=True: any Python-only statement inside the
    compiled region aborts the compile instead of graph-breaking);
  * every probe body is try/except and bounded, so instrumentation cannot be
    what kills the engine;
  * insert-only: helpers are appended at end of file, existing lines are never
    rewritten, and the generator asserts the original statements survive.
"""
import argparse
import ast
import hashlib
import os

P = "/home/user/qwen4-port"
UNITS_FILE = P + "/q4_units.txt"

HELPER = '''

# --- q4 unit probes (insert-only; instrumentation must never break the serve) ---
# Substituted WITHOUT quotes: repr() of the path already carries them.
_Q4_UNITS_PATH = @@PATH@@
_Q4_UNITS_BUDGETS = {}


def _q4_num(value):
    """Scalar stats of an integer tensor as a string (one device sync)."""
    if value is None:
        return "none"
    try:
        flat = value.reshape(-1)
        return "n=%d min=%d max=%d" % (flat.numel(), int(flat.min()), int(flat.max()))
    except Exception as exc:
        return "err:" + type(exc).__name__


def _q4_units(tag, interesting=False, budget=48, event_budget=600, **fields):
    """Append one line of host-visible facts, plus the same line on stderr.

    Budgets are per (tag, interesting) so a long prefill cannot exhaust the
    quota with uninteresting early chunks: a line that reports a real clamp or
    drop gets `event_budget` of its own. Shapes, strides and python ints only,
    besides the explicit _q4_num / int(tensor.max()) reads.
    """
    key = (tag, bool(interesting))
    left = _Q4_UNITS_BUDGETS.get(key)
    if left is None:
        left = event_budget if interesting else budget
    if left <= 0:
        return
    _Q4_UNITS_BUDGETS[key] = left - 1
    try:
        parts = [tag, "interesting=%d" % int(interesting)]
        for name, value in fields.items():
            parts.append(name + "=" + str(value))
        line = " ".join(parts) + chr(10)
        with open(_Q4_UNITS_PATH, "a") as handle:
            handle.write(line)
        import sys as _q4_sys

        _q4_sys.stderr.write("Q4UNITS " + line)
        _q4_sys.stderr.flush()
    except Exception as exc:
        try:
            import sys as _q4_sys

            _q4_sys.stderr.write(
                "Q4UNITS-ERROR tag=%s path=%r %s: %s" % (tag, _Q4_UNITS_PATH, type(exc).__name__, exc) + chr(10)
            )
        except Exception:
            pass
'''

# ---------------------------------------------------------------- site LI ----
LI_SRC = P + "/ov/va/ops/lightning_indexer_v2.py"
LI_ANCHOR = "    groups = groups.clamp(min=0, max=capacity_groups)"
LI_BLOCK = LI_ANCHOR + '''
    if not torch.compiler.is_compiling():
        try:
            _q4_rg_max = int(request_groups.max()) if request_groups.numel() else 0
            _q4_clamped = _q4_rg_max > int(capacity_groups)
            _q4_units(
                "LI",
                interesting=bool(_q4_clamped),
                rows=rows,
                q_shape=tuple(q.shape),
                k_shape=tuple(k.shape),
                k_stride=tuple(k.stride()),
                table_shape=tuple(block_table.shape),
                page_size=page_size,
                num_pages=num_pages,
                capacity_groups=capacity_groups,
                topk=topk,
                cmp_ratio=cmp_ratio,
                mask_mode=int(mask_mode),
                request_groups_max=_q4_rg_max,
                groups_after_clamp=_q4_num(groups),
                seqused_k=_q4_num(seqused_k),
                residual_k=_q4_num(cmp_residual_k),
            )
        except Exception:
            pass'''

# -------------------------------------------------------------- site PREP ----
PREP_SRC = P + "/ov/va/ops/triton/qwen4_exp/gbsa.py"
PREP_ANCHOR = "    row_table = block_table.index_select(0, row_requests).contiguous()"
PREP_BLOCK = '''    if not torch.compiler.is_compiling():
        try:
            _q4_sel_max = int(selections.max()) if selections.numel() else -1
            _q4_need_col = _q4_sel_max // 32 + 1 if _q4_sel_max >= 0 else 0
            _q4_short = _q4_need_col > int(columns)
            _q4_units(
                "PREP",
                interesting=bool(_q4_short),
                rows=rows,
                group_columns=groups,
                output_groups=output_groups,
                table_shape=tuple(block_table.shape),
                columns=columns,
                selection_max=_q4_sel_max,
                selection_min=int(selections.min()) if selections.numel() else -1,
                full_blocks_max=int(full_blocks.max()) if full_blocks.numel() else -1,
                count_max=int(count.max()) if count.numel() else -1,
                visible=_q4_num(row_visible_lens),
                columns_needed_for_max_group=_q4_need_col,
                seq_lens=_q4_num(seq_lens),
            )
        except Exception:
            pass
''' + PREP_ANCHOR

# -------------------------------------------------------------- site GBSA ----
GBSA_SRC = P + "/ov/va/ops/gbsa.py"
GBSA_ANCHOR = "    row_table = block_table if table_is_per_row else block_table.index_select(0, safe_requests)"
GBSA_BLOCK = GBSA_ANCHOR + '''
    if not torch.compiler.is_compiling():
        try:
            _q4_sel_max = int(selection.max()) if selection.numel() else -1
            _q4_need_col = _q4_sel_max // 32 + 1 if _q4_sel_max >= 0 else 0
            _q4_short = _q4_need_col > int(block_table.shape[1])
            _q4_units(
                "GBSA",
                interesting=bool(_q4_short),
                rows=rows,
                q_shape=tuple(q.shape),
                k_shape=tuple(k.shape),
                k_stride=tuple(k.stride()),
                k_contiguous=int(k.is_contiguous()),
                table_shape=tuple(block_table.shape),
                table_stride0=int(block_table.stride(0)),
                page_size=page_size,
                num_pages=num_pages,
                kv_block=kv_block,
                width=width,
                per_row_table=int(table_is_per_row),
                kv_length=_q4_num(kv_length),
                selection_max=_q4_sel_max,
                columns_needed_for_max_group=_q4_need_col,
                counts=_q4_num(counts),
            )
        except Exception:
            pass'''

# ----------------------------------------------------------- site COLLECT ----
COLLECT_ANCHOR = "    valid &= logical_page < row_table.shape[1]"
COLLECT_BLOCK = COLLECT_ANCHOR + '''
    if not torch.compiler.is_compiling():
        try:
            # `active` is per block slot, logical_page/valid are per token:
            # expand before combining or the broadcast raises.
            _q4_act = active.repeat_interleave(kv_block, dim=1)
            _q4_dropped = int((_q4_act & (logical_page >= row_table.shape[1])).sum())
            _q4_units(
                "COLLECT",
                interesting=bool(_q4_dropped),
                budget=3,
                dropped_past_table=_q4_dropped,
                table_columns=int(row_table.shape[1]),
                logical_page=_q4_num(logical_page),
                block_ids=_q4_num(block_ids),
                row_counts=_q4_num(row_counts),
                visible=_q4_num(visible),
                page_size=int(page_size),
                num_pages=int(num_pages),
            )
        except Exception:
            pass'''


def patch(src_path, out_path, sites):
    """Insert `sites` (anchor -> block) into a copy of src_path."""
    src = open(src_path, encoding="utf-8").read()
    text = src
    for anchor, block, name in sites:
        n = text.count(anchor)
        if n != 1:
            raise SystemExit("FATAL anchor %s count=%d in %s" % (name, n, src_path))
        text = text.replace(anchor, block)
    text = text.rstrip("\n") + "\n" + HELPER.replace("@@PATH@@", repr(UNITS_FILE))
    tree = ast.parse(text)
    names = {
        n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert {"_q4_units", "_q4_num"} <= names, "helpers not module level in %s" % out_path
    calls = [
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_q4_units"
    ]
    assert len(calls) == len(sites), "%s: expected %d probes, got %d" % (out_path, len(sites), len(calls))
    guards = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "is_compiling" in ast.dump(n.test)]
    assert len(guards) == len(sites), "%s: probes must be compile-guarded, got %d" % (out_path, len(guards))
    # insert-only proof: no source line was removed or altered
    for line in src.split("\n"):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            assert stripped in text, "%s: line vanished: %s" % (out_path, stripped[:90])
    open(out_path, "w", encoding="utf-8").write(text)
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    print(
        "%s %s -> %s  %d -> %d lines  probes=%d"
        % (os.path.basename(out_path), md5(src), md5(text), len(src.split("\n")), len(text.split("\n")), len(calls))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=P + "/q4units")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    patch(LI_SRC, os.path.join(args.out, "lightning_indexer_v2.q4probe.py"), [(LI_ANCHOR, LI_BLOCK, "LI")])
    patch(
        PREP_SRC,
        os.path.join(args.out, "gbsa_prepare.q4probe.py"),
        [(PREP_ANCHOR, PREP_BLOCK, "PREP")],
    )
    # _collect_tokens (COLLECT) and generic_block_sparse_attention (GBSA) both
    # live in vllm_ascend/ops/gbsa.py.
    patch(
        GBSA_SRC,
        os.path.join(args.out, "gbsa.q4probe.py"),
        [(GBSA_ANCHOR, GBSA_BLOCK, "GBSA"), (COLLECT_ANCHOR, COLLECT_BLOCK, "COLLECT")],
    )
    print("probe output file: %s" % UNITS_FILE)


if __name__ == "__main__":
    main()
