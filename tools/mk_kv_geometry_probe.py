#!/usr/bin/env python3
"""Insert-only GEOMETRY probes for the dense path (win34).

Why: win31b (12-12 01:42) refuted the page-0 padding hypothesis -- with
BT_FIX-APPLIED on every step the ladder still gave 60,950 PASS / 90,000 DEAD --
but it did hand back real geometry: block_table.py reports block_size=64 and
table_width=4098 = 6 * cdiv(262144, 384), i.e. the kernel page is **64**, not
the 128 I had assumed from the release log's key_cache shape (5400, 128, 1,
256).  Those two numbers cannot both describe one process: the cache would be
laid out in 384//128 = 3 sub-pages per manager block (1,800 * 3 = 5,400 pages)
while the block table expands to 384//64 = 6 page ids (max id 10,800).  That is
the first thing this window has to settle, in ONE run, from the same process.

Sites (all insert-only; existing lines never rewritten):

  _310p/worker/v2/model_runner.py   (mounted copy = the live release copy)
     MR_RAW    the candidate list the backend advertises + the byte budget
     MR_PICK   what _adjust_kernel_block_sizes finally chose per group
     MR_ADJUST kernel_block_sizes / block_sizes / max_num_blocks_per_group
     MR_BTTABLES  blocks_per_kv_block and the host table shapes
     MR_CACHE  the ACTUAL kv cache tensor shape + the kernel_block_size used to
               build it (the storage_block_size override at :1004-1009)

  _310p/attention/metadata_builder.py
     META_BUILD per-step max_seq_len / num_reqs / block_tables shape / seq_lens
     META_SLICE the device seq_lens slice handed to paged attention (:132)

  _310p/attention/attention_v1.py
     AV_PAGED   decode: key_cache shape+strides vs block_tables + seq_lens
     AV_PRE     prefill: real vs aligned tokens, delta, mask identity
     AV_CHUNK   chunked prefill: support_compressed_mask, table width, qlens
     AV_SPLIT   the mask tensor actually passed to splitfuse_v2

Recording is length-gated (Q4_GEOM_MINPOS): the 4K warm-up and score traffic
must not eat the budget before the 60K/90K needle steps arrive.  That was
win31b's other miss -- every probe line came from the 4K sweep.
"""
import argparse
import ast
import hashlib
import os
import re

P = "/home/user/qwen4-port"
GEOM_FILE = P + "/q4_geom.txt"
OUTDIR = P + "/geomprobe"

MR_SRC = P + "/sp/va/_310p/worker/v2/model_runner.py"
MB_SRC = P + "/srcimg/_310p_attention_metadata_builder.py"
AV_SRC = P + "/srcimg/_310p_attention_attention_v1.py"
BT_SRC = P + "/srcdump/_310p_worker_v2_block_table.py"

HELPER = '''
# --- q4 geometry probes (insert-only; instrumentation must never break the serve) ---
_Q4_GEOM_PATH = @@PATH@@
_Q4_GEOM_ON = None
_Q4_GEOM_MINPOS = None
_Q4_GEOM_BUDGETS = {}


def _q4_geom_on():
    global _Q4_GEOM_ON
    if _Q4_GEOM_ON is None:
        import os as _q4_os

        _Q4_GEOM_ON = _q4_os.environ.get("Q4_GEOM", "0") == "1"
    return _Q4_GEOM_ON


def _q4_geom_minpos():
    global _Q4_GEOM_MINPOS
    if _Q4_GEOM_MINPOS is None:
        import os as _q4_os

        try:
            _Q4_GEOM_MINPOS = int(_q4_os.environ.get("Q4_GEOM_MINPOS", "0"))
        except Exception:
            _Q4_GEOM_MINPOS = 0
    return _Q4_GEOM_MINPOS


def _q4_geom_long(*values):
    """True when some length reaches the gate -- the warm-up must stay silent."""
    floor = _q4_geom_minpos()
    if floor <= 0:
        return True
    for value in values:
        try:
            if int(value) >= floor:
                return True
        except Exception:
            continue
    return False


def _q4_geom(tag, interesting=False, budget=4000, event_budget=8000, **fields):
    if not _q4_geom_on():
        return
    key = (tag, bool(interesting))
    left = _Q4_GEOM_BUDGETS.get(key)
    if left is None:
        left = event_budget if interesting else budget
    if left <= 0:
        return
    _Q4_GEOM_BUDGETS[key] = left - 1
    try:
        parts = [tag, "interesting=%d" % int(interesting)]
        for name, value in fields.items():
            parts.append("%s=%s" % (name, _q4_geom_fmt(value)))
        line = " ".join(parts) + chr(10)
        with open(_Q4_GEOM_PATH, "a") as _q4_fh:
            _q4_fh.write(line)
        import sys as _q4_sys

        _q4_sys.stderr.write("Q4GEOM " + line)
        _q4_sys.stderr.flush()
    except Exception as _q4_exc:
        try:
            import sys as _q4_sys

            _q4_sys.stderr.write(
                "Q4GEOM-ERROR tag=%s path=%s %s: %s"
                % (tag, _Q4_GEOM_PATH, type(_q4_exc).__name__, _q4_exc) + chr(10)
            )
        except Exception:
            pass


def _q4_geom_fmt(value):
    try:
        if hasattr(value, "shape"):
            head = "x".join(str(d) for d in value.shape)
            if len(value.shape) == 1 and value.numel() <= 16:
                head += ":" + ",".join(str(int(v)) for v in value.tolist())
            return head
    except Exception:
        pass
    try:
        if isinstance(value, (list, tuple)) and len(value) <= 12:
            return ",".join(str(v) for v in value)
    except Exception:
        pass
    text = str(value)
    return text[:120]


def _q4_geom_capturing():
    try:
        import torch as _q4_torch

        return bool(_q4_torch.npu.is_current_stream_capturing())
    except Exception:
        return False
'''


def note(tag, indent=12, **fields):
    """Emit a guarded probe call: instrumentation must never be what kills a serve.

    win31b lost a whole window to exactly this class of mistake (an unguarded
    helper raising in the hot path), so every call below sits in its own
    try/except whose handler can itself only raise inside another try.
    """
    pad = " " * indent
    inner = ", ".join("%s=%s" % (k, v) for k, v in fields.items())
    call = '_q4_geom("%s", %s)' % (tag, inner) if inner else '_q4_geom("%s")' % tag
    handler = '_q4_geom("%s-ERROR", interesting=True, err="%%s: %%s" %% (type(_q4_exc).__name__, _q4_exc))' % tag
    return (
        "%stry:\n"
        "%s    %s\n"
        "%sexcept Exception as _q4_exc:\n"
        "%s    try:\n"
        "%s        %s\n"
        "%s    except Exception:\n"
        "%s        pass" % (pad, pad, call, pad, pad, pad, handler, pad, pad)
    )


# ------------------------------------------------------------------ sites
MR_RAW_ANCHOR = "            raw_sizes = backend.get_supported_kernel_block_sizes()"
MR_RAW_BLOCK = MR_RAW_ANCHOR + "\n" + note(
    "MR_RAW", indent=12,
    group="group_id",
    raw_sizes="raw_sizes",
    max_head_size="max_head_size",
    spec_blocks="[s.block_size for s in attention_specs]",
    limit="_ATTENTION_BLOCK_SIZE_LIMIT",
    backend="type(backend).__name__",
)

MR_PICK_ANCHOR = "            self.kernel_block_sizes[group_id] = supported_sizes[0]"
MR_PICK_BLOCK = MR_PICK_ANCHOR + "\n" + note(
    "MR_PICK", indent=12, group="group_id", supported_sizes="supported_sizes",
    chosen="supported_sizes[0]", spec_blocks="[s.block_size for s in attention_specs]",
)

MR_ADJ_ANCHOR = "        self._adjust_kernel_block_sizes(kv_cache_config)"
MR_ADJ_BLOCK = MR_ADJ_ANCHOR + "\n" + note(
    "MR_ADJUST", indent=8,
    kernel_block_sizes="self.kernel_block_sizes",
    block_sizes="block_sizes",
    max_blocks_per_group="max_num_blocks_per_group",
    pool_blocks="kv_cache_config.num_blocks",
)

MR_BT_ANCHOR = "        initialize_mamba_ssu_backend(self.vllm_config.mamba_config, self.kv_cache_config)"
MR_BT_BLOCK = note(
    "MR_BTTABLES", indent=8,
    blocks_per_kv_block="self.block_tables.blocks_per_kv_block",
    cpu_shapes="[tuple(t.shape) for t in self.block_tables.block_tables_cpu]",
) + "\n" + MR_BT_ANCHOR

MR_CACHE_ANCHOR = "                    kv_view_shape = kv_cache_shape[1:]"
MR_CACHE_BLOCK = MR_CACHE_ANCHOR + "\n" + note(
    "MR_CACHE", indent=20,
    interesting="True",
    layer="layer_name",
    spec_block_size="kv_cache_spec.block_size",
    storage_block_size="get_storage_block_size(kv_cache_spec)",
    kernel_block_size="kernel_block_size",
    blocks_per_kv_block="blocks_per_kv_block",
    pool_blocks="num_blocks",
    kv_cache_shape="kv_cache_shape",
    kv_view_shape="kv_view_shape",
    head_size="kv_cache_spec.head_size",
    num_kv_heads="kv_cache_spec.num_kv_heads",
)

MB_BUILD_ANCHOR = "        attn_metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)"
MB_BUILD_BLOCK = MB_BUILD_ANCHOR + '''
        try:
            if _q4_geom_long(getattr(common_attn_metadata, "max_seq_len", 0),
                             getattr(common_attn_metadata, "num_actual_tokens", 0)):
                _q4_geom(
                    "META_BUILD",
                    state=str(getattr(attn_metadata, "attn_state", "?")),
                    max_seq_len=getattr(common_attn_metadata, "max_seq_len", -1),
                    num_reqs=num_reqs,
                    num_actual_tokens=getattr(common_attn_metadata, "num_actual_tokens", -1),
                    max_query_len=getattr(common_attn_metadata, "max_query_len", -1),
                    block_tables=getattr(attn_metadata, "block_tables", None),
                    seq_lens=getattr(attn_metadata, "seq_lens", None),
                    query_start_loc=getattr(attn_metadata, "query_start_loc", None),
                )
        except Exception as _q4_exc:
            _q4_geom("META_BUILD-ERROR", interesting=True,
                     error="%s: %s" % (type(_q4_exc).__name__, _q4_exc))'''

MB_SLICE_ANCHOR = "            attn_metadata.seq_lens = common_attn_metadata.seq_lens[:num_reqs]"
MB_SLICE_BLOCK = MB_SLICE_ANCHOR + '''
            try:
                if _q4_geom_long(int(attn_metadata.seq_lens.max())):
                    _q4_geom(
                        "META_SLICE",
                        interesting=True,
                        device_seq_lens=attn_metadata.seq_lens,
                        cpu_seq_lens=getattr(common_attn_metadata, "seq_lens_cpu", None),
                        block_table_rows=int(attn_metadata.block_tables.shape[0]),
                        block_table_width=int(attn_metadata.block_tables.shape[1]),
                        rows=num_reqs,
                    )
            except Exception as _q4_exc:
                _q4_geom("META_SLICE-ERROR", interesting=True,
                         error="%s: %s" % (type(_q4_exc).__name__, _q4_exc))'''

AV_PAGED_ANCHOR = "        torch_npu._npu_paged_attention("
AV_PAGED_BLOCK = note(
    "AV_PAGED", indent=8,
    interesting="True",
    key_cache="self.key_cache",
    key_stride="tuple(self.key_cache.stride())",
    block_tables="attn_metadata.block_tables",
    seq_lens="attn_metadata.seq_lens",
    max_context="int(attn_metadata.seq_lens.max())",
    num_heads="self.num_heads",
    num_kv_heads="self.num_kv_heads",
) + "\n" + AV_PAGED_ANCHOR

AV_PRE_ANCHOR = "        delta = aligned_tokens - real_tokens"
AV_PRE_BLOCK = AV_PRE_ANCHOR + "\n" + note(
    "AV_PRE", indent=8,
    interesting="delta != 0",
    real_tokens="real_tokens",
    aligned_tokens="aligned_tokens",
    delta="delta",
    seq_lens="attn_metadata.seq_lens",
    key_cache="self.key_cache",
    attn_mask="type(attn_metadata.attn_mask).__name__",
)

AV_CHUNK_ANCHOR = "        block_table = attn_metadata.block_tables"
AV_CHUNK_BLOCK = AV_CHUNK_ANCHOR + "\n" + note(
    "AV_CHUNK", indent=8,
    support_compressed_mask="self.support_compressed_mask",
    block_table="block_table",
    qlens="qlens",
    seq_lens="attn_metadata.seq_lens",
    max_context="int(attn_metadata.seq_lens.max())",
    query="query",
    key_cache="self.key_cache",
    state="str(getattr(attn_metadata, 'attn_state', '?'))",
)

AV_SPLIT_ANCHOR = "            mask = AttentionMaskBuilder310.get_compressed_splitfuse_mask(query.device)"
AV_SPLIT_BLOCK = AV_SPLIT_ANCHOR + "\n" + note(
    "AV_SPLIT", indent=12, interesting="True", mask="mask", mask_dtype="mask.dtype",
    table_width="int(block_table.shape[1])",
)

TARGETS = [
    (MR_SRC, "model_runner.q4geom.py", [
        (MR_RAW_ANCHOR, MR_RAW_BLOCK, "MR_RAW"),
        (MR_PICK_ANCHOR, MR_PICK_BLOCK, "MR_PICK"),
        (MR_ADJ_ANCHOR, MR_ADJ_BLOCK, "MR_ADJUST"),
        (MR_BT_ANCHOR, MR_BT_BLOCK, "MR_BTTABLES"),
        (MR_CACHE_ANCHOR, MR_CACHE_BLOCK, "MR_CACHE"),
    ]),
    (MB_SRC, "metadata_builder.q4geom.py", [
        (MB_BUILD_ANCHOR, MB_BUILD_BLOCK, "META_BUILD"),
        (MB_SLICE_ANCHOR, MB_SLICE_BLOCK, "META_SLICE"),
    ]),
    (AV_SRC, "attention_v1.q4geom.py", [
        (AV_PAGED_ANCHOR, AV_PAGED_BLOCK, "AV_PAGED"),
        (AV_PRE_ANCHOR, AV_PRE_BLOCK, "AV_PRE"),
        (AV_CHUNK_ANCHOR, AV_CHUNK_BLOCK, "AV_CHUNK"),
        (AV_SPLIT_ANCHOR, AV_SPLIT_BLOCK, "AV_SPLIT"),
    ]),
]

def patch(src_path, out_name, sites):
    if not os.path.exists(src_path):
        raise SystemExit("FATAL missing source %s" % src_path)
    src = open(src_path, encoding="utf-8").read()
    text = src
    for anchor, block, name in sites:
        n = text.count(anchor)
        if n != 1:
            raise SystemExit("FATAL anchor %s count=%d in %s" % (name, n, src_path))
        text = text.replace(anchor, block)
    text = text.rstrip("\n") + "\n" + HELPER.replace("@@PATH@@", repr(GEOM_FILE))
    out_path = os.path.join(OUTDIR, out_name)
    os.makedirs(OUTDIR, exist_ok=True)
    open(out_path, "w", encoding="utf-8").write(text)
    compile(text, out_path, "exec")
    # insert-only proof: no original non-comment line may disappear
    for line in src.split("\n"):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            assert stripped in text, "%s: line vanished: %s" % (out_path, stripped[:90])
    for name in re.findall(r"^[ \t]*global[ \t]+(\w+)", HELPER, flags=re.M):
        if not re.search(r"^%s[ \t]*=" % re.escape(name), text, flags=re.M):
            raise SystemExit("FATAL %s: `global %s` has no module-level binding" % (out_path, name))
    # Every helper-scoped name must be bound in the helper.  win31b lost a window
    # to a case slip of exactly this kind; a NameError in the worker's hot path is
    # invisible until the first inference request, so catch it in the generator.
    helper_tree = ast.parse(HELPER.replace("@@PATH@@", repr(GEOM_FILE)))
    bound = set()
    for node in ast.walk(helper_tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
    for node in ast.walk(helper_tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id[:3] == "_q4" and node.id not in bound:
                raise SystemExit("FATAL %s: helper reads unbound name %s" % (out_path, node.id))
    calls = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") in ("_q4_geom",)]
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    print("%s %s -> %s  %d -> %d lines  geom_calls=%d"
          % (out_name, md5(src), md5(text), len(src.split("\n")), len(text.split("\n")), len(calls)))
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    made = 0
    for src_path, out_name, sites in TARGETS:
        if patch(src_path, out_name, sites):
            made += 1
    print("probe output file: %s" % GEOM_FILE)
    print("generated %d copies" % made)


if __name__ == "__main__":
    main()
