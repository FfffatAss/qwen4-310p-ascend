#!/usr/bin/env python3
"""Put file-writing unit probes on the LIVE QSA path.

Why here: three attempts to instrument ``qsa_cache._build_qsa_metadata_torch``
produced no output, and the reason is structural -- that builder is never
constructed in this configuration (the QSA side caches do not appear as
scheduler KV-cache groups in our logs: `kv cache group sizes (384, 262144,
262144)` has no circular-buffer group, and `buckets (11, 30, 1)` accounts for 42
kv layers with no room for the 22 side-cache owners).

``vllm_ascend/models/qwen4_exp/qsa.py`` is provably live -- the fp16 hunks in
that same mounted file are required for the serve to start at all -- so the
probes go there:

  import-time  HAS_TRITON, which ``build_qsa_metadata`` symbol is bound, and the
               kernel block sizes the QSA backend advertises. If
               ``get_supported_kernel_block_sizes()`` says [128] while the engine
               settled on 384, one block-table column is a 384-token manager
               block and ``columns * 128`` understates addressable KV by 3x --
               which lands right in the observed 72,258..86,338 garbage band.
  forward_qsa  key_cache.shape/stride, block_table.shape, num_actual_tokens,
               metadata class, max_seq_len: the authoritative main-cache units.
  _metadata    the side-cache metadata classes and shapes (silent if those caches
               really are not groups -- which is itself the answer).

Safety, learned the hard way:
  * every runtime probe is wrapped in ``if not torch.compiler.is_compiling():``
    because a Python-only statement inside a fullgraph compile region aborts the
    compile instead of graph-breaking;
  * every probe body is try/except, so instrumentation can never be what kills
    the engine;
  * bounded counters (12 writes) keep the file small.

Insert-only generator: appends helpers at the end of the file, rewrites nothing.
"""
import ast
import hashlib
import os

P = "/home/user/qwen4-port"
SRC = P + "/port4/va/models/qwen4_exp/qsa.py"
OUTDIR = P + "/qsaprobe"
DST = OUTDIR + "/qsa.q4probe.py"
PROBE_FILE = P + "/qsa_units.txt"

# Built without any % formatting so the generator cannot mangle it: the path is
# injected by a placeholder replace instead.
HELPER = '''

# --- q4 unit probes (insert-only; never let instrumentation break the serve) ---
# NOTE: substituted with repr(), so the placeholder must NOT be quoted here --
# `"@@PATH@@"` used to produce `"' /path '"` and open() then failed silently
# inside the try/except, which is why win26/28/29 produced no probe file at all.
_Q4_PROBE_PATH = @@PATH@@


def _q4_probe(tag, limit=[12], **fields):
    """Append one line of host-visible facts about the live QSA tensors.

    Shapes, strides, dtypes and python ints only -- no tensor value reads and no
    device-to-host sync. Callers guard with torch.compiler.is_compiling().
    """
    if limit[0] <= 0:
        return
    limit[0] -= 1
    try:
        parts = [str(tag)]
        for key, val in fields.items():
            if isinstance(val, (tuple, list)):
                val = tuple(int(x) for x in val)
            parts.append(str(key) + "=" + str(val))
        with open(_Q4_PROBE_PATH, "a") as fh:
            fh.write(" ".join(parts) + chr(10))
        import sys as _q4_sys
        _q4_sys.stderr.write("Q4PROBE " + " ".join(parts) + chr(10))
    except Exception as exc:
        # A silent probe is worse than no probe: say so on stderr (the serve
        # script redirects stderr into the serve log).
        try:
            import sys as _q4_sys
            _q4_sys.stderr.write(
                "Q4PROBE-ERROR tag=%s path=%r %s: %s"
                % (tag, _Q4_PROBE_PATH, type(exc).__name__, exc) + chr(10)
            )
        except Exception:
            pass
'''

IMPORT_BLOCK = '''def _q4_probe_import():
    try:
        from vllm.triton_utils import HAS_TRITON as _q4_ht
    except Exception:
        _q4_ht = "unimportable"
    try:
        _q4_bmk = AscendQSABackend.get_supported_kernel_block_sizes()
    except Exception as exc:
        _q4_bmk = "err:" + str(exc)
    try:
        _q4_bld = getattr(qsa_cache, "build_qsa_metadata", None)
        _q4_bld = getattr(_q4_bld, "__name__", repr(_q4_bld))
    except Exception as exc:
        _q4_bld = "err:" + str(exc)
    _q4_probe("QSA_IMPORT", has_triton=str(_q4_ht), builder=str(_q4_bld),
              kernel_block_sizes=str(_q4_bmk))


_q4_probe_import()
'''

FWD_ANCHOR = """        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)"""
FWD_BLOCK = FWD_ANCHOR + '''
        if not torch.compiler.is_compiling():
            _q4_probe(
                "QSA_MAIN",
                kv_shape=tuple(key_cache.shape),
                kv_stride0=int(key_cache.stride(0)),
                kv_stride1=int(key_cache.stride(1)),
                kv_dtype=str(key_cache.dtype),
                table_shape=tuple(attn_metadata.block_table.shape),
                ntok=int(num_tokens),
                meta_cls=type(attn_metadata).__name__,
                max_seqlen=int(getattr(attn_metadata, "max_seq_len", -1)),
            )'''

IDX_ANCHOR = "        if raw.num_actual_tokens != compressed.num_actual_tokens:"
IDX_BLOCK = '''        if not torch.compiler.is_compiling():
            _q4_probe(
                "QSA_SIDE",
                raw_cls=type(raw).__name__,
                comp_cls=type(compressed).__name__,
                raw_table=tuple(raw.block_table.shape),
                comp_table=tuple(compressed.block_table.shape),
                raw_slot=tuple(raw.slot_mapping.shape),
                comp_slot=tuple(compressed.slot_mapping.shape),
                comp_ratio=int(getattr(compressed, "compress_ratio", -1)),
                storage_block=int(getattr(compressed, "storage_block_size", -1)),
            )
''' + IDX_ANCHOR


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    src = open(SRC, encoding="utf-8").read()
    text = src
    for anchor, block, name in ((FWD_ANCHOR, FWD_BLOCK, "forward_qsa"),
                                (IDX_ANCHOR, IDX_BLOCK, "_metadata")):
        n = text.count(anchor)
        if n != 1:
            raise SystemExit("FATAL anchor %s count=%d" % (name, n))
        text = text.replace(anchor, block)
    # helpers + the import-time probe go at end of file: module-level defs are
    # resolved at call time, so ordering cannot break them, and an append cannot
    # land inside a class body or a multi-line import.
    text = text.rstrip("\n") + "\n" + HELPER.replace("@@PATH@@", repr(PROBE_FILE)) + "\n" + IMPORT_BLOCK
    tree = ast.parse(text)
    fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert "_q4_probe" in fns and "_q4_probe_import" in fns, "helpers not module level"
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "_q4_probe"]
    assert len(calls) == 3, "expected 3 probes, got %d" % len(calls)
    guards = [n for n in ast.walk(tree) if isinstance(n, ast.If)
              and "is_compiling" in ast.dump(n.test)]
    assert len(guards) == 2, "runtime probes must be compile-guarded, got %d" % len(guards)
    # no behaviour change: every original statement we rely on must still be there
    for stmt in ("key_cache = canonicalize_singleton_dim_strides(key_cache)",
                 "if raw.num_actual_tokens != compressed.num_actual_tokens:",
                 "output.zero_()",
                 "request_plan = getattr(attn_metadata, \"qsa_request_plan\", None)"):
        assert text.count(stmt) == src.count(stmt), "probe changed: %s" % stmt
    open(DST, "w", encoding="utf-8").write(text)
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    print("%s %s -> %s  %d -> %d lines  probes=%d guarded=%d"
          % (os.path.basename(DST), md5(src), md5(text),
             len(src.split("\n")), len(text.split("\n")), len(calls), len(guards)))
    print("probe output file: %s" % PROBE_FILE)


if __name__ == "__main__":
    main()
