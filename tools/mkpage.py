#!/usr/bin/env python3
"""Derive the QSA page unit from the runtime KV cache instead of 128.

Both QSA attention routes carry the same hardcoded assumption:

    fia.py:122   mask_kv_length   = block_table.shape[1] * GBSA_PAGE_SIZE
    gbsa.py:34   max_seqlen_kv    = block_table.shape[1] * GBSA_PAGE_SIZE
    fia.py:87    page_count       = cdiv(kv_length, GBSA_PAGE_SIZE)
    fia.py:88    raise if block_table.shape[1] < page_count

but a block-table column names an *allocation block*, and the number of pages
inside one block is ``stride(0) / (page_size * heads * dim)`` -- exactly the
``block_stride`` that ``prepare_qsa_fia_paged_kv`` already uses to build its
zero-copy page view, and exactly what it then forgets when it slices
``block_table[:, :page_count]``: it takes **one page per column**, so with
block_stride 3 (384-token blocks, 128-token pages) only a third of the KV is
reachable and any ``kv_length`` above ``columns * page_size`` is refused. The
ceilings we measured sit right on that product: with max_model_len 262144 the
width is 683 columns and the engine faulted between 71,114 and 85,000 tokens
(683 * 128 = 87,424); with max_model_len 73,728 it faulted between 32,526 and
60,000.

The fix is one helper used by both files: expand each column into the
``block_stride`` pages it covers. With ``block_stride == 1`` the expansion is
the identity, so a 128-token block size keeps byte-identical behaviour -- that
case is in the differential too.

Insert-only generator: appends the helper at end of file and rewrites the
expressions listed above. Every replacement asserts its anchor count, and both
outputs must still parse.
"""
import ast
import hashlib
import re

P = "/home/user/qwen4-port"
OUT = P + "/page"

HELPER = '''

def _q4_expand_page_table(block_table, block_stride, page_count):
    """Name every page a block-table column covers, not just its first one.

    A column names an allocation block; the attention page unit is
    ``key_cache.shape[1]`` tokens, and ``block_stride`` pages fit inside one
    block. The original code sliced ``[:, :page_count]`` and multiplied by
    block_stride, i.e. one page per column, which both hides (3-1)/3 of the KV
    and makes any kv_length above columns*page_size unaddressable. With
    block_stride == 1 this is exactly the identity.
    """
    rows, columns = block_table.shape
    table = block_table[:, :columns].clamp_min(0).to(torch.int32)
    if block_stride == 1:
        return table[:, :page_count].contiguous()
    base = (table * block_stride).unsqueeze(-1)
    offsets = torch.arange(block_stride, dtype=torch.int32,
                           device=table.device).view(1, 1, block_stride)
    pages = (base + offsets).reshape(rows, columns * block_stride)
    return pages[:, :page_count].contiguous()
'''

# (file, [(old, new), ...]) -- exact text from the mounted port4 copies.
FIA = P + "/port4/va/models/qwen4_exp/fia.py"
GBSA = P + "/port4/va/models/qwen4_exp/gbsa.py"

FIA_EDITS = [
    ("""    blocks, page_size, heads, dim = key_cache.shape
    if min(key_cache.shape) == 0 or page_size != GBSA_PAGE_SIZE:
        raise ValueError("QSA FIA requires nonempty 128-token paged KV cache")""",
     """    blocks, page_size, heads, dim = key_cache.shape
    # The page count is a property of the cache we were handed, not a constant:
    # derive it, and stop rejecting any cache whose page size is not 128.
    if min(key_cache.shape) == 0 or page_size <= 0:
        raise ValueError("QSA FIA requires a nonempty paged KV cache with a positive page size")"""),
    ("""    page_count = (kv_length + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE
    if kv_length <= 0 or block_table.ndim != 2 or block_table.shape[1] < page_count:
        raise ValueError("QSA FIA block table must cover the positive KV length")
    table = block_table[:, :page_count].clamp_min(0).to(torch.int32)
    if block_stride != 1:
        table = table * block_stride
    return keys, values, table.contiguous(), page_count * GBSA_PAGE_SIZE""",
     """    page_count = (kv_length + page_size - 1) // page_size
    # A column covers block_stride pages, so the columns needed is page_count
    # divided by that -- the old comparison mixed a page count with a column
    # count and raised (or truncated) once kv_length passed columns * page_size.
    columns_needed = (page_count + block_stride - 1) // block_stride
    if kv_length <= 0 or block_table.ndim != 2 or block_table.shape[1] < columns_needed:
        raise ValueError("QSA FIA block table must cover the positive KV length")
    table = _q4_expand_page_table(block_table, block_stride, page_count)
    return keys, values, table, table.shape[1] * page_size"""),
    ("""        num_kv_heads = key.shape[-1] // head_dim
        mask_kv_length = block_table.shape[1] * GBSA_PAGE_SIZE""",
     """        num_kv_heads = key.shape[-1] // head_dim
        # The table reaching here is already in page units, so the addressable
        # KV length is its width times the *runtime* page size.
        mask_kv_length = block_table.shape[1] * key.shape[1]"""),
    ("""            block_size=GBSA_PAGE_SIZE if block_table is not None else 0,""",
     """            block_size=key.shape[1] if block_table is not None else 0,"""),
]

GBSA_EDITS = [
    ("""    # The table width counts logical kernel pages; pool rows also include
    # packed gaps and therefore do not describe the sequence-length bound.
    logical_max_seqlen_kv = block_table.shape[1] * GBSA_PAGE_SIZE""",
     """    # One block-table column names an allocation block, which holds
    # block_stride pages of key_cache.shape[1] tokens each; the old product
    # with the 128 constant understated the addressable length by block_stride.
    q4_page_size = key_cache.shape[1]
    q4_page_elements = q4_page_size * key_cache.shape[2] * key_cache.shape[3]
    q4_block_stride = max(1, int(key_cache.stride(0)) // q4_page_elements)
    logical_max_seqlen_kv = block_table.shape[1] * q4_block_stride * q4_page_size"""),
    ("""    if key_cache.shape[1] != GBSA_PAGE_SIZE:
        raise ValueError("QSA GBSA requires 128-token paged KV cache")""",
     """    if key_cache.shape[1] <= 0:
        raise ValueError("QSA GBSA requires a paged KV cache with a positive page size")"""),
    ("""    sparse_idx, sparse_count, row_visible_lens, cu_q, row_block_table = prepare_qsa_gbsa_inputs(
        compact_indices, logical_positions, seq_lens, token_to_req, block_table, num_kv_heads
    )""",
     """    block_table = _q4_expand_page_table(
        block_table, q4_block_stride, block_table.shape[1] * q4_block_stride
    )
    sparse_idx, sparse_count, row_visible_lens, cu_q, row_block_table = prepare_qsa_gbsa_inputs(
        compact_indices, logical_positions, seq_lens, token_to_req, block_table, num_kv_heads
    )"""),
    ("""        [1, GBSA_COMPRESS_RATIO],
        max_seqlen_q=1,""",
     """        [1, GBSA_COMPRESS_RATIO],
        max_seqlen_q=1,"""),
]


def apply(path, edits, name):
    src = open(path, encoding="utf-8").read()
    text = src
    for old, new in edits:
        if old == new:
            continue
        n = text.count(old)
        if n != 1:
            raise SystemExit("FATAL %s: anchor count %d for %r" % (name, n, old[:70]))
        text = text.replace(old, new)
    if re.search(r"\bGBSA_PAGE_SIZE\b", text):
        left = [l for l in text.split("\n")
                if re.search(r"\bGBSA_PAGE_SIZE\b", l) and not l.lstrip().startswith("#")]
        # A leftover import or the constant's own definition line is fine; what
        # has to be gone is any use of the hardcoded page size.
        uses = [l for l in left
                if "import" not in l and not re.match(r"\s*GBSA_PAGE_SIZE\s*=", l)]
        if uses:
            raise SystemExit("FATAL %s still uses GBSA_PAGE_SIZE: %s" % (name, uses))
    out = text.rstrip("\n") + "\n" + HELPER
    ast.parse(out)
    tree = ast.parse(out)
    fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert "_q4_expand_page_table" in fns, "helper not at module level"
    open(OUT + "/" + name, "w", encoding="utf-8").write(out)
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    print("%-22s %s -> %s  %d -> %d lines" % (name, md5(src), md5(out),
                                              len(src.split("\n")), len(out.split("\n"))))


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    apply(FIA, FIA_EDITS, "fia.q4page.py")
    apply(GBSA, GBSA_EDITS, "gbsa.q4page.py")
    # The GBSA preparation module also multiplies a table width by a page
    # count; check it explicitly rather than silently leaving it alone.
    prep_path = P + "/ov/va/ops/triton/qwen4_exp/gbsa.py"
    if not os.path.exists(prep_path):
        print("prepare-module not present at %s (skip that census)" % prep_path)
        return
    prep = open(prep_path, encoding="utf-8").read()
    hits = [l for l in prep.split("\n") if "PAGE_SIZE" in l or "page_size" in l]
    print("prepare-module page lines (%d): %s" % (len(hits), hits[:4]))


if __name__ == "__main__":
    main()
