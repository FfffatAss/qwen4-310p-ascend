#!/usr/bin/env python3
"""Census generator: which QSA code is actually imported, and which of it runs.

Why this exists.  win30 ran fully eager ("Enforce eager set, disabling
torch.compile, CUDAGraphs" confirmed in the log) with in-body probes on
`models/qwen4_exp/qsa.py::forward_qsa` and on the three ops ports.  The
import-time probe in that file fired 11 times, but NO body probe fired -- not
there, not in `ops/gbsa.py`, not in `ops/lightning_indexer_v2.py`.  Those files
are verifiably mounted (`docker exec grep -c` hits) and the model answers
correctly, so the only consistent reading is that the QSA tensors are computed
somewhere else -- most likely upstream's AMD path under
`vllm/models/qwen4_exp/amd/` (also bind-mounted) rather than the Ascend QSA
impl + GBSA/LI ports I have been patching.

Rather than guess again, this generator installs a census:

  * an IMPORT marker in each candidate file (fires once per process, cannot be
    folded away -- proven by win30's QSA_IMPORT lines);
  * a call wrapper installed at import time around the names each module uses
    at its call sites (module-global rebinding, so it works even for names that
    were imported into this module's namespace).

The wrapper writes the first `limit` calls with the tensor shapes/dtypes it saw,
then only counts.  It is pure Python at import time and inside eager execution,
so nothing about torch.compile/cudagraph capture is involved -- and it never
rewrites an existing line (insert-only, appended at end of file).

Outputs: $P/q4_census.txt, plus a stderr line (the serve log captures stderr).
"""
import argparse
import ast
import hashlib
import os

P = "/home/user/qwen4-port"
CENSUS = P + "/q4_census.txt"

HELPER = '''

# --- q4 census (insert-only): prove which module is imported and what runs ---
_Q4_CENSUS_PATH = @@PATH@@
_Q4_CALLS = {}


def _q4_note(kind, detail):
    try:
        import time as _q4_time

        line = "%s %s t=%d" % (kind, detail, int(_q4_time.time()))
        with open(_Q4_CENSUS_PATH, "a") as _q4_fh:
            _q4_fh.write(line + chr(10))
        import sys as _q4_sys

        _q4_sys.stderr.write("Q4CENSUS " + line + chr(10))
    except Exception as _q4_exc:
        try:
            import sys as _q4_sys

            _q4_sys.stderr.write(
                "Q4CENSUS-ERROR path=%r %s: %s"
                % (_Q4_CENSUS_PATH, type(_q4_exc).__name__, _q4_exc) + chr(10)
            )
        except Exception:
            pass


def _q4_describe(args, kwargs):
    bits = []
    for value in list(args)[:8]:
        if hasattr(value, "shape"):
            bits.append("%s/%s" % (tuple(value.shape), str(value.dtype).replace("torch.", "")))
        elif isinstance(value, (int, float, bool, str)):
            bits.append(repr(value))
    for key in sorted(kwargs):
        value = kwargs[key]
        if hasattr(value, "shape"):
            bits.append("%s=%s/%s" % (key, tuple(value.shape), str(value.dtype).replace("torch.", "")))
        elif isinstance(value, (int, float, bool, str)) or value is None:
            bits.append("%s=%r" % (key, value))
    return " ".join(bits)


def _q4_wrap(target_name, limit=8):
    """Rebind a module global (or class attribute) with a counting wrapper."""
    target = globals().get(target_name)
    if target is None:
        return False
    if getattr(target, "_q4_wrapped", False):
        return True

    def wrapper(*args, **kwargs):
        state = _Q4_CALLS.setdefault(target_name, [0])
        state[0] += 1
        if state[0] <= limit:
            _q4_note("CALL", "fn=%s n=%d args=%s" % (target_name, state[0], _q4_describe(args, kwargs)))
        result = target(*args, **kwargs)
        if state[0] == limit:
            _q4_note("CALL-DONE", "fn=%s after=%d" % (target_name, state[0]))
        return result

    wrapper._q4_wrapped = True
    globals()[target_name] = wrapper
    return True


def _q4_wrap_method(class_name, method, limit=8):
    cls = globals().get(class_name)
    if cls is None or not hasattr(cls, method):
        return False
    fn = getattr(cls, method)
    if getattr(fn, "_q4_wrapped", False):
        return True

    def wrapper(self, *args, **kwargs):
        key = class_name + "." + method
        state = _Q4_CALLS.setdefault(key, [0])
        state[0] += 1
        if state[0] <= limit:
            _q4_note("CALL", "fn=%s n=%d args=%s" % (key, state[0], _q4_describe(args, kwargs)))
        result = fn(self, *args, **kwargs)
        if state[0] == limit:
            _q4_note("CALL-DONE", "fn=%s after=%d" % (key, state[0]))
        return result

    wrapper._q4_wrapped = True
    setattr(cls, method, wrapper)
    return True


def _q4_census_install():
    # The IMPORT marker is always written (it is free and it is the fact that
    # matters most). Wrapping call sites is opt-in through the serve env, so the
    # same copies can sit in a mount table without changing any performance run.
    import os as _q4_os

    _active = _q4_os.environ.get("Q4_CENSUS", "0") == "1"
    _wrapped, _methods = [], []
    if _active:
        for _name in @@FUNCS@@:
            if _q4_wrap(_name):
                _wrapped.append(_name)
        for _cls, _meth in @@METHODS@@:
            if _q4_wrap_method(_cls, _meth):
                _methods.append(_cls + "." + _meth)
@@EXTRA@@
    _q4_note("IMPORT", "module=%s file=%s census=%d wrapped=%s methods=%s"
             % (__name__, __file__, int(_active), repr(_wrapped), repr(_methods)))


_q4_census_install()
'''

# Extra module-specific note, inserted inside _q4_census_install(): report which
# classes the upstream owners will actually resolve to AFTER this module's own
# patches are applied. That is the question win30 left open -- the files are
# mounted and imported (import markers fired) but no body probe fired.
EXTRA = {
    "va_qsa.py": '''    try:
        _q4_note("RESOLVED", "impl=%s.%s owner=%s.%s meta_builder=%s.%s backend_impl=%s" % (
            upstream_qsa.Qwen4ExpQSAFlashAttentionImpl.__module__,
            upstream_qsa.Qwen4ExpQSAFlashAttentionImpl.__name__,
            upstream_qsa.Qwen4ExpQSAAttention.__module__,
            upstream_qsa.Qwen4ExpQSAAttention.__name__,
            upstream_qsa.Qwen4ExpQSAMetadataBuilder.__module__,
            upstream_qsa.Qwen4ExpQSAMetadataBuilder.__name__,
            repr(AscendQSABackend.get_impl_cls())))
    except Exception as _q4_exc:
        _q4_note("RESOLVED-ERR", "%s: %s" % (type(_q4_exc).__name__, _q4_exc))
''',
    "amd_qsa.py": '''    try:
        _q4_note("RESOLVED", "module=%s impl=%s owner=%s" % (__name__,
            Qwen4ExpQSAFlashAttentionImpl.__name__, Qwen4ExpQSAAttention.__name__))
    except Exception as _q4_exc:
        _q4_note("RESOLVED-ERR", "%s: %s" % (type(_q4_exc).__name__, _q4_exc))
''',
    "amd_ops_qsa.py": '''    try:
        _q4_note("RESOLVED", "module=%s has_triton_kernel=%s" % (__name__,
            "triton" in dir() or "triton" in str(globals().get("__loader__"))))
    except Exception as _q4_exc:
        _q4_note("RESOLVED-ERR", "%s: %s" % (type(_q4_exc).__name__, _q4_exc))
''',
}

# (host source, output name, functions to wrap by module-global name, methods)
TARGETS = [
    (P + "/port4/va/models/qwen4_exp/qsa.py", "va_qsa.py",
     ["dispatch_qsa_attention", "qsa_gbsa_attention", "build_qsa_request_plan"],
     [("AscendQSAImpl", "forward_qsa"), ("AscendQSAImpl", "do_kv_cache_update"),
      ("AscendQSAMetadataBuilder", "build"),
      ("AscendQwen4ExpQSAAttention", "_run_qsa"), ("AscendQSAIndexer", "_select")]),
    (P + "/port4/va/models/qwen4_exp/gbsa.py", "va_gbsa.py",
     ["qsa_gbsa_attention", "prepare_qsa_gbsa_inputs", "generic_block_sparse_attention"],
     []),
    (P + "/port4/va/models/qwen4_exp/lightning_indexer.py", "va_lightning_indexer.py",
     ["lightning_indexer_v2", "pack_qsa_group_indices_npu",
      "qsa_select_paged_tokens_lightning_v2", "qsa_select_paged_tokens_lightning"],
     []),
    (P + "/port4/core/qwen4_exp/amd/qsa.py", "amd_qsa.py",
     [], [("Qwen4ExpQSAFlashAttentionImpl", "forward_qsa"),
          ("Qwen4ExpQSAAttention", "_run_qsa"), ("Qwen4ExpQSAAttention", "forward"),
          ("Qwen4ExpQSAAttention", "get_attn_backend"),
          ("Qwen4ExpQSAAttention", "get_kv_cache_spec")]),
    (P + "/port4/core/qwen4_exp/amd/indexer_qsa.py", "amd_indexer_qsa.py",
     [], [("QSAIndexer", "_select"), ("QSAIndexer", "forward")]),
    (P + "/noss/qsa_cache.q4nossdiag.py", "qsa_cache_diag.py",
     ["_build_qsa_metadata_torch", "build_qsa_metadata"], [("QSAMetadataBuilder", "build")]),
    # the AMD branch's kernels: not in the release mount table today, so these
    # two entries only take effect if a window adds the mounts (they cost nothing
    # and they are the one remaining place the QSA tensors could be computed).
    (P + "/srcimg/amd_ops_qsa.py", "amd_ops_qsa.py",
     ["qsa_sparse_paged_attention", "qsa_select_paged_tokens"], []),
    (P + "/srcimg/amd_ops_qsa_prepare.py", "amd_ops_qsa_prepare.py", [], []),
]


# --- GDN (linear-attention) census, added 12-12 ---
# win41 instrumented `_310p/ops/fla/gdn_310.py` at its prefill line and got ZERO
# probe lines while the mount was md5-verified; win44 instrumented
# `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` (which the
# release table already mounts) and also got ZERO lines, while reproducing the
# corruption.  So the live GDN layer class is one of these three and the only way
# to stop losing windows to dead code is an import marker + call wrapper on all of
# them plus both metadata builders and both chunk kernels.
TARGETS += [
    (P + "/srcimg/_310p_ops_fla_gdn_310.py", "g310_gdn_310.py",
     [], [("AscendGatedDeltaNetAttention310", "_forward_core"),
          ("AscendGatedDeltaNetAttention310", "get_attn_backend")]),
    (P + "/srcimg/va_ops_gdn.py", "va_ops_gdn.py",
     [], [("AscendGatedDeltaNetAttention", "_forward_core"),
          ("AscendGatedDeltaNetAttention", "get_attn_backend")]),
    (P + "/port4/core/mamba/gdn/qwen_gdn_linear_attn.py", "core_qwen_gdn_linear_attn.py",
     [], [("QwenGatedDeltaNetAttention", "_forward_core"),
          ("ChunkGatedDeltaRule", "forward")]),
    (P + "/wyloop/chunk_gated_delta_rule.q4wyloop.py", "wy_chunk_kernel.py",
     ["chunk_gated_delta_rule"], []),
    (P + "/srcimg/va310_gdn_attn_builder.py", "va310_gdn_attn_builder.py",
     [], [("GDNAttentionMetadataBuilder310", "build")]),
    (P + "/srcimg/va_gdn_attn_builder.py", "va_gdn_attn_builder.py",
     [], [("AscendGDNAttentionMetadataBuilder", "build")]),
    (P + "/srcimg/va_triton_fla_chunk.py", "va_triton_fla_chunk.py",
     ["chunk_gated_delta_rule", "chunk_gated_delta_rule_fwd"], []),
]

# container destination for each census copy (existing mounts are REPLACED)
GDN_DESTS = {
    "g310_gdn_310.py": "/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/fla/gdn_310.py",
    "va_ops_gdn.py": "/vllm-workspace/vllm-ascend/vllm_ascend/ops/gdn.py",
    "core_qwen_gdn_linear_attn.py":
        "/vllm-workspace/vllm/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
    "wy_chunk_kernel.py":
        "/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/fla/chunk_gated_delta_rule.py",
    "va310_gdn_attn_builder.py":
        "/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/gdn_attn_builder_310.py",
    "va_gdn_attn_builder.py": "/vllm-workspace/vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py",
    "va_triton_fla_chunk.py": "/vllm-workspace/vllm-ascend/vllm_ascend/ops/triton/fla/chunk.py",
}


def write_census_mounts(out_dir, table_out="mounts193gdncensus.txt"):
    NL = chr(10)
    rows, order, seen = [], [], set()
    for line in open(P + "/mounts150rel.txt", encoding="utf-8").read().split(NL):
        line = line.rstrip()
        if not line.strip() or line.startswith("#"):
            continue
        a, b = line.split(chr(9))
        rows.append([a, b]); order.append(a); seen.add(a)
    replaced = 0
    for out_name, dest in GDN_DESTS.items():
        host = os.path.join(out_dir, out_name)
        if not os.path.exists(host):
            continue
        if dest in seen:
            for r in rows:
                if r[0] == dest:
                    r[1] = host
                    replaced += 1
        else:
            rows.append([dest, host]); order.append(dest); seen.add(dest)
    missing = [b for a, b in rows if not os.path.exists(b)]
    open(P + "/" + table_out, "w", encoding="utf-8").write(
        NL.join(a + chr(9) + b for a, b in rows) + NL)
    present = [d for n, d in GDN_DESTS.items() if os.path.exists(os.path.join(out_dir, n))]
    open(P + ("/%s.checks" % table_out), "w", encoding="utf-8").write(" ".join(present) + NL)
    print("%s: %d mounts, replaced=%d added=%d missing_hosts=%d"
          % (table_out, len(rows), replaced, len(GDN_DESTS) - replaced, len(missing)))
    for m in missing:
        print("   MISSING HOST", m)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=P + "/census")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    made = []
    for src_path, out_name, funcs, methods in TARGETS:
        if not os.path.exists(src_path):
            print("SKIP missing source: %s" % src_path)
            continue
        src = open(src_path, encoding="utf-8").read()
        text = src.rstrip("\n") + "\n" + (
            HELPER.replace("@@PATH@@", repr(CENSUS))
            .replace("@@FUNCS@@", repr(tuple(funcs)))
            .replace("@@METHODS@@", repr(tuple(methods)))
            .replace("@@EXTRA@@", EXTRA.get(out_name, "    pass"))
        )
        tree = ast.parse(text)
        names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        assert {"_q4_note", "_q4_wrap", "_q4_wrap_method", "_q4_census_install"} <= names, out_name
        for line in src.split("\n"):
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                assert stripped in text, "%s: line vanished: %s" % (out_name, stripped[:80])
        dst = os.path.join(args.out, out_name)
        open(dst, "w", encoding="utf-8").write(text)
        md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
        print("%s %s -> %s  %d -> %d lines  wrap=%d methods=%d"
              % (out_name, md5(src), md5(text), len(src.split("\n")), len(text.split("\n")),
                 len(funcs), len(methods)))
        made.append(dst)
    print("census output file: %s" % CENSUS)
    print("generated %d copies" % len(made))
    write_census_mounts(args.out)


if __name__ == "__main__":
    main()
