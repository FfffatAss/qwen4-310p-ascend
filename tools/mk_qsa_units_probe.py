#!/usr/bin/env python3
"""Chain a shape diagnostic onto the no-searchsorted qsa_cache copy.

Purpose: pin the QSA KV unit system, which is the one thing still unresolved
about the long-context ceiling. The attention KV page dimension that FIA and
GBSA both compare against ``GBSA_PAGE_SIZE = 128`` is the number of *states*
per page, and with ``tokens_per_state = compress_ratio = 4`` that says how many
original tokens one block-table column really covers:

    tokens per table column = key_cache.shape[1] * compress_ratio

If that product is 384 the page constant must be 96, if 512 then 128 is right,
and every ``table_width * 128`` "max seqlen" scalar in fia.py / gbsa.py is off
by that factor. ``_build_qsa_metadata_torch`` runs eagerly on the worker (the
same place the Q4_KV_GROUP_SIZE log lines come from), so a print here is
reliable -- unlike prints inside the compiled attention region, which get
constant-folded or dead-code-eliminated (proven twice, with the LI probe).

Host-side values only: shapes plus ``max_seq_len`` (a python int on
CommonAttentionMetadata). No tensor ``.tolist()``, no extra device sync.

The insert position is found through ast, not by string matching: this file has
two ``if k_work_metadata_buffer is not None:`` sites (the Triton builder has one
too) and only the one inside ``_build_qsa_metadata_torch`` has the locals the
print reads.
"""
import ast
import hashlib

P = "/home/user/qwen4-port"
SRC = P + "/noss/qsa_cache.q4noss.py"
DST = P + "/noss/qsa_cache.q4nossdiag.py"

BLOCK = '''    if _Q4_QA_LOG[0] < 16:
        # Shapes and host scalars only: this runs per scheduler step, so no
        # device->host reads. It answers the one open question -- how many
        # states a QSA page holds, hence what one block-table column covers.
        #
        # It goes through the vllm logger, NOT print(): win23c proved that a
        # worker's stdout never reaches the serve log (QSA_META printed with
        # print() appeared zero times while the mounted copy was verifiably the
        # one imported). The platform's own Q4_STATE_POOL lines use a logger.
        _Q4_QA_LOG[0] += 1
        from vllm.logger import init_logger
        init_logger("q4.qsa").info(
            "QSA_META table=%s qsl=%s seqlens=%s ntok=%d max_seqlen=%d "
            "ratio=%d states_per_page=%d tokens_per_column=%d kwork=%s circ=%s",
            tuple(common_attn_metadata.block_table_tensor.shape),
            tuple(common_attn_metadata.query_start_loc.shape),
            tuple(common_attn_metadata.seq_lens.shape),
            common_attn_metadata.num_actual_tokens,
            int(common_attn_metadata.max_seq_len),
            compress_ratio, storage_block_size,
            storage_block_size * compress_ratio,
            None if k_work_metadata_buffer is None
            else tuple(k_work_metadata_buffer.shape),
            circular_buffer_size)
'''
COUNTER = "_Q4_QA_LOG = [0]  # q4: bounded diagnostic counter (see _build_qsa_metadata_torch)"


def main():
    src = open(SRC, encoding="utf-8").read()
    lines = src.split("\n")
    tree = ast.parse(src)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef)
          and n.name == "_build_qsa_metadata_torch"]
    assert len(fn) == 1, "builder not found exactly once"
    # the If statement inside the builder that guards the k-work metadata
    def _guard(node):
        t = node.test
        if isinstance(t, ast.Name):
            return t.id == "k_work_metadata_buffer"
        if isinstance(t, ast.Compare):
            return isinstance(t.left, ast.Name) and t.left.id == "k_work_metadata_buffer"
        return False
    ifs = [n for n in ast.walk(fn[0]) if isinstance(n, ast.If) and _guard(n)]
    assert len(ifs) == 1, "expected one guard in the builder, got %d" % len(ifs)
    at = ifs[0].lineno - 1
    assert lines[at].strip().startswith("if k_work_metadata_buffer"), lines[at]
    out = lines[:at] + BLOCK.rstrip("\n").split("\n") + lines[at:]
    # Module-level counter appended at end of file: functions resolve globals at
    # call time, so it is defined well before the builder ever runs, and an
    # append cannot land inside a multi-line import (which is what inserting
    # after "the last import line" did -- that opener broke the parse).
    out = out + ["", COUNTER, ""]
    text = "\n".join(out)
    tree2 = ast.parse(text)
    names = [t.id for n in tree2.body if isinstance(n, ast.Assign)
             for t in n.targets if isinstance(t, ast.Name)]
    assert "_Q4_QA_LOG" in names, "counter not module-level"
    fn2 = [n for n in tree2.body if isinstance(n, ast.FunctionDef)
           and n.name == "_build_qsa_metadata_torch"][0]
    logs = [n for n in ast.walk(fn2) if isinstance(n, ast.Call)
            and getattr(n.func, "attr", None) == "info"]
    prints = [n for n in ast.walk(fn2) if isinstance(n, ast.Call)
              and getattr(n.func, "id", "") == "print"]
    assert len(logs) == 1 and not prints, (
        "expected exactly one logger diagnostic, got logs=%d prints=%d"
        % (len(logs), len(prints)))
    imports = [n for n in ast.walk(fn2) if isinstance(n, ast.ImportFrom)
               and n.module == "vllm.logger"]
    assert len(imports) == 1, "the diagnostic must lazily import the vllm logger"
    assert "_q4_ss_right" in text and "torch.searchsorted" not in text
    open(DST, "w", encoding="utf-8").write(text)
    print("qsa_cache.q4nossdiag.py %s -> %s  %d -> %d lines  diag_logs=%d  searchsorted=0"
          % (hashlib.md5(src.encode()).hexdigest()[:8],
             hashlib.md5(text.encode()).hexdigest()[:8],
             len(src.split("\n")), len(text.split("\n")), len(logs)))


if __name__ == "__main__":
    main()
