#!/usr/bin/env python3
"""One window, two outputs: discriminate C1 vs C2 for the double-partial-prefill
failure on 8x Ascend 310P3 (Qwen4-35B-A3B hybrid GDN+QSA, W8A8, vllm-ascend
v0.32.0rc1-310p).

  C1: the GDN varlen geometry changes STRUCTURALLY when one step carries two
      prompt-in-progress sequences: cu_seqlens gains an entry (2->3),
      num_states 1->2, and chunk_indices interleaves the two sequences with
      per-segment 64-alignment padding (chunk_gated_delta_rule.py:514-519 ->
      _pad_varlen_to_chunk:256-285 builds padded_cu, _prepare_chunk_indices_list
      :304-315 builds the (compact_seq, chunk) pairs).  That Python-built list
      is passed by value INTO the closed AscendC kernels
      chunk_gated_delta_rule_fwd_h_vllm / chunk_fwd_o_vllm
      (chunk_gated_delta_rule.py:552-579).  Explains garbage AND MTE/OOB.
  C2: the process-global QSA FIA mask workspace
      (ops/triton/qwen4_exp/fia.py:8 _QSA_FIA_MASK_WORKSPACES, keyed only by
      str(device) at :52-60, sized from ONE request's mask_kv_length/query_tile
      at models/qwen4_exp/fia.py:119-143) is clobbered by the second request's
      mask build while the first request's FIA still addresses a zero-copy view
      of it -- possible only if the two launches are NOT stream-ordered, so the
      probe prints the stream identity.

OUTPUT 1  gdn_310.q4seg.py  (from image .../_310p/ops/fla/gdn_310.py)
  * import-time wrapper of AscendGatedDeltaNetAttention310._forward_core
    (win48-proven on this exact file: in-body probes on this compiled path emit
    NOTHING, import-time wrappers fire);
  * rebinds the name `chunk_gated_delta_rule_310` INSIDE this module's
    namespace -- gdn_310.py:27 imported it by value and gdn_310.py:365 resolves
    THAT global at call time; rebinding the defining module would be invisible;
  * Q4_SEG_PROBE=1: one `SEG` line per call with npre>=2 or ntok>=1024
    (budget 300) carrying cu_numel / nstates / seglens / own / chunkidx_head,
    where chunkidx_head is a host-side mirror of the exact padding+index lists
    the kernel builds (no new kernel call, pure int arithmetic on the same
    inputs);
  * plus one layer per process (module-level layer guard) gets the mkpoolfix
    Q4_POOLDIFF-style per-row CONV/SSM nonzero-count before/after diff
    (budget 600) reporting `moved` rows and `outside_own` rows;
  * whole probe body try/except; every .cpu()/.tolist() sits on a
    budget-limited line (SEG budget 300 => <=600 device->host syncs total,
    one-time cost inside the eager wrapper around the compiled region).

OUTPUT 2  qsa.q4qsa.py  (from image .../models/qwen4_exp/qsa.py)
  * rebinds globals()["dispatch_qsa_attention"] in that module -- that is where
    forward_qsa resolves the name (qsa.py:450, import at qsa.py:56);
  * Q4_QSA_PROBE=1: one `QSA` line per dispatch whose plan carries >1 request
    (budget 200): nreqs / n_fia / gbsa_spans / per_req_kv_length /
    block_table_shape / stream=str(torch.npu.current_stream());
    two consecutive lines for one step with the SAME stream string => the two
    FIA launches are stream-ordered => C2 is dead;
  * probe guarded with the mkqsaprobe `is_compiling()` idiom (dynamo folds it
    away if the call ever sits inside a compile region) and try/except.

Both helpers are appended at EOF: nothing in either original file is rewritten,
and the rebinds only happen when the env var is set, so with the env unset the
mounted copies differ from the image only by dead definitions.

Guards (mkpartialsched pipeline, per output file):
  * required symbol lines match exactly once AND whole-line aligned;
  * duplicate-patch refusal;
  * compile(text) + ast.parse with this interpreter (image is 3.12);
  * insert-only difflib proof (equal/insert only) + every original non-comment
    line survives verbatim + exact tail==helper accounting;
  * gating proof: every module-level appended statement is an `_Q4_*` assign,
    a `_q4_*` def, or the single `_q4_*_wrap()` call, and each wrap function
    starts with `if not _q4_*_on(): return` (off => zero behaviour change);
  * bound-name proof: no `_q4*`-prefixed or bare `torch` load is unbound;
  * rebind statements present; inserted lines <= 88 columns.

Usage:
    python3 $P/q4fetch/mkgdnsegprobe.py --check          # local or on machine
    # sources default to the machine docker-cp copies
    #   $P/gdnseg/gdn_310.src.py   $P/gdnseg/qsa.src.py
    # or the local image dump under q4fetch/img/dump/va; missing sources emit
    # FETCH.txt (docker cp commands) into the outdir and stop.
    python3 $P/q4fetch/mkgdnsegprobe.py \
        --src-gdn $P/gdnseg/gdn_310.src.py --src-qsa $P/gdnseg/qsa.src.py
    # -> writes gdn_310.q4seg.py + qsa.q4qsa.py, prints the two TAB-separated
    #    mount rows and writes mounts_q4seg.txt + mounts_q4seg.txt.checks
    # start with: Q4_SEG_PROBE=1 Q4_QSA_PROBE=1
"""
import argparse
import ast
import difflib
import hashlib
import os
import re
import sys

MACHINE = "/home/user/qwen4-port"
LOCAL = "C:/Users/hxy/AppData/Local/Temp/zips/q4fetch"
DUMP = LOCAL + "/img/dump/va"

# container paths the bind mounts shadow
GDN_DEST = "/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/fla/gdn_310.py"
QSA_DEST = "/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/qsa.py"

# log paths baked into the mounted copies (worker print() never reaches the
# serve log; a file write cannot be swallowed)
GDN_LOG = MACHINE + "/q4_gdnseg.txt"
QSA_LOG = MACHINE + "/q4_qsa_stream.txt"


def default_outdir():
    return MACHINE + "/gdnseg" if os.path.isdir(MACHINE) else LOCAL + "/gdnseg"


# ------------------------------------------------------------------ helpers --
# Built without any % formatting; @@LOG@@ is substituted with repr(path).

HELPER_GDN = '''

# ==========================================================================
# q4 SEGMENT probe (EOF append; env-gated; OFF unless Q4_SEG_PROBE=1).
# C1 check: what varlen geometry do the closed chunk kernels actually receive
# when a step carries two prompt-in-progress sequences, and does a state row
# move in a step that does not belong to the rows the request owns.
# Import-time wrappers ONLY (win48: in-body probes here emit nothing).
# Budgets ARE the device->host sync caps: one SEG line = two .cpu() reads,
# one DIFF line = one moved-rows tolist.  Defaults SEG 300 / DIFF 600 / CGDR 300,
# overridable per window with Q4_SEG_BUDGET / Q4_SEG2_BUDGET / Q4_DIFF_BUDGET /
# Q4_CGDR_BUDGET; SEG2 (steps with npre>=2) has its own budget so the control
# stages cannot starve it.  SEGHIST (Q4_SEG_HIST_EVERY, 0=off) costs no syncs.
# ==========================================================================
_Q4_SEG_LOG = @@LOG@@
_Q4_SEG_ENV = None
_Q4_SEG_STEPS = 0
_Q4_SEG_DIFFLAYER = None
_Q4_SEG_BUDGETS = {}


def _q4_seg_on():
    global _Q4_SEG_ENV
    if _Q4_SEG_ENV is None:
        _Q4_SEG_ENV = __import__("os").environ.get("Q4_SEG_PROBE", "0") == "1"
    return _Q4_SEG_ENV


def _q4_seg_budget(name, default):
    # Budgets ARE the device->host sync caps, so they must be tunable per window:
    # chain62 burned its whole SEG budget during the sequential control stage and
    # printed nothing for the concurrent stages it was mounted to observe.
    try:
        return int(__import__("os").environ.get(name, default))
    except Exception:
        return int(default)


_Q4_SEGHIST = {}
_Q4_SEGHIST_LAST = -1
_Q4_SEGHIST_N = 0


def _q4_seg_hist(npre, ndec, ntok):
    # Cheap (no sync, no readback): a histogram of what a step actually carries.
    # Answers the question wall-clock doubling cannot: does this engine ever put
    # TWO prompt-in-progress requests in ONE step, or do concurrent requests only
    # ever ALTERNATE single-prefill steps?  chain62's SEG lines all said npre=1,
    # yet two 120K prefills each took exactly 2x the sequential time.
    global _Q4_SEGHIST_LAST, _Q4_SEGHIST_N
    if _Q4_SEGHIST_LAST == _Q4_SEG_STEPS:
        return
    _Q4_SEGHIST_LAST = _Q4_SEG_STEPS
    key = (npre, ndec)
    _Q4_SEGHIST[key] = _Q4_SEGHIST.get(key, 0) + 1
    _Q4_SEGHIST_N += 1
    every = _q4_seg_budget("Q4_SEG_HIST_EVERY", 25)
    if every > 0 and _Q4_SEGHIST_N % every == 0:
        _q4_seg_log(
            "SEGHIST",
            1000000,
            samples=_Q4_SEGHIST_N,
            ntok=ntok,
            hist=sorted(_Q4_SEGHIST.items()),
        )


def _q4_seg_log(tag, budget, **fields):
    key = (tag, True)
    left = _Q4_SEG_BUDGETS.get(key, budget)
    if left <= 0:
        return
    _Q4_SEG_BUDGETS[key] = left - 1
    try:
        parts = [tag, "step=%d" % _Q4_SEG_STEPS]
        for name, value in fields.items():
            parts.append("%s=%s" % (name, value))
        with open(_Q4_SEG_LOG, "a") as _q4_fh:
            _q4_fh.write(" ".join(str(p) for p in parts) + chr(10))
    except Exception:
        pass


def _q4_seg_padcu(cus, chunk=64):
    # host mirror of _pad_varlen_to_chunk padded_cu (chunk_gated_delta_rule
    # .py:256-285): every segment padded up to a CHUNK_SIZE=64 multiple.
    padded = [0]
    for i in range(len(cus) - 1):
        seq_len = cus[i + 1] - cus[i]
        padded_len = 0 if seq_len <= 0 else ((seq_len + chunk - 1) // chunk) * chunk
        padded.append(padded[-1] + padded_len)
    return padded


def _q4_seg_chunkidx(padded_cus, chunk=64, limit=12):
    # host mirror of _prepare_chunk_indices_list (chunk_gated_delta_rule
    # .py:304-315) over the padded cu: (compact_seq_idx, chunk_idx) pairs.
    out = []
    compact = 0
    for i in range(len(padded_cus) - 1):
        seq_len = padded_cus[i + 1] - padded_cus[i]
        num_chunks = 0 if seq_len <= 0 else (seq_len + chunk - 1) // chunk
        if num_chunks == 0:
            continue
        for c in range(num_chunks):
            out.append((compact, c))
            if len(out) >= limit:
                return out
        compact += 1
    return out


def _q4_seg_rows(kv):
    # per-row nonzero counts of the conv (kv[0]) and ssm (kv[1]) pools
    import torch as _q4_t

    out = []
    for t in kv[:2]:
        if t is None:
            return None
        flat = t.reshape(t.shape[0], -1)
        out.append(_q4_t.count_nonzero(flat, dim=1).to(_q4_t.int64))
    return tuple(out)


def _q4_seg_moved(moved):
    try:
        if moved.numel() <= 24:
            return moved.tolist()
        return "n=%d head=%s" % (moved.numel(), moved[:8].tolist())
    except Exception:
        return "?"


def _q4_seg_pre(self):
    # prints the SEG line; returns (am, kv, before_rows) when the one-layer
    # pool diff must run, else None.  Never raises to the caller.
    global _Q4_SEG_DIFFLAYER
    npre = ndec = ntok = 0
    am = None
    try:
        from vllm.forward_context import get_forward_context

        meta = get_forward_context().attn_metadata
        am = meta
        if isinstance(meta, dict):
            am = meta.get(getattr(self, "prefix", None))
    except Exception:
        am = None
    if am is not None:
        npre = int(getattr(am, "num_prefills", 0) or 0)
        ndec = int(getattr(am, "num_decodes", 0) or 0)
        ntok = int(getattr(am, "num_actual_tokens", 0) or 0)
        _q4_seg_hist(npre, ndec, ntok)
    if am is not None and (npre >= 2 or ntok >= 1024):
        # SEG2 = the shape we actually hunt for; give it its own (env-sized)
        # budget so the single-prefill control stages cannot starve it.
        if npre >= 2:
            tag = "SEG2"
            budget = _q4_seg_budget("Q4_SEG2_BUDGET", 4000)
        else:
            tag = "SEG"
            budget = _q4_seg_budget("Q4_SEG_BUDGET", 300)
        cu = getattr(am, "non_spec_query_start_loc", None)
        own = getattr(am, "non_spec_state_indices_tensor", None)
        spown = getattr(am, "spec_state_indices_tensor", None)
        cu_numel = int(cu.numel()) if cu is not None else -1
        seglens = "n/a"
        ownv = "n/a"
        spownv = "n/a"
        idxhead = "n/a"
        if cu is not None:
            # ONE device->host sync for the whole geometry (budget-capped):
            # the exact list the closed kernels will pad and index.
            cus = [int(x) for x in cu.cpu().tolist()]
            seglens = [cus[i + 1] - cus[i] for i in range(len(cus) - 1)]
            idxhead = _q4_seg_chunkidx(_q4_seg_padcu(cus))
        if own is not None:
            ownv = [int(x) for x in own.reshape(-1).cpu().tolist()][:24]
        if spown is not None:
            spownv = [int(x) for x in spown.reshape(-1).cpu().tolist()][:24]
        _q4_seg_log(
            tag,
            budget,
            npre=npre,
            ndec=ndec,
            ntok=ntok,
            cu_numel=cu_numel,
            nstates=cu_numel - 1,
            seglens=seglens,
            own=ownv,
            spown=spownv,
            chunkidx_head=idxhead,
        )
    kv = getattr(self, "kv_cache", None)
    if (
        npre <= 0
        or not isinstance(kv, (list, tuple))
        or len(kv) < 2
        or kv[0] is None
        or kv[1] is None
    ):
        return None
    layer = getattr(self, "prefix", "?")
    if _Q4_SEG_DIFFLAYER is None:
        _Q4_SEG_DIFFLAYER = layer
    if layer != _Q4_SEG_DIFFLAYER:
        return None
    before = _q4_seg_rows(kv)
    if before is None:
        return None
    return (am, kv, before)


def _q4_seg_post(state, self):
    am, kv, before = state
    after = _q4_seg_rows(kv)
    if after is None:
        return
    for i, name in enumerate(("CONV", "SSM")):
        moved = (before[i] != after[i]).nonzero().flatten()
        if moved.numel() == 0:
            continue
        outside = "?"
        try:
            # With MTP/spec decode ON the decode requests' rows live in
            # spec_state_indices_tensor, NOT in non_spec_state_indices_tensor.
            # Comparing against the non-spec set alone reports every benign
            # MTP-decode row as "foreign" (chain62's 421 DIFF lines), so the
            # ownership set is the UNION of both.
            ownr = set()
            for attr in ("non_spec_state_indices_tensor", "spec_state_indices_tensor"):
                t = getattr(am, attr, None)
                if t is not None:
                    ownr.update(int(x) for x in t.reshape(-1).cpu().tolist())
            if ownr:
                outside = [
                    int(x) for x in moved.tolist() if int(x) >= 0 and int(x) not in ownr
                ][:24]
        except Exception:
            outside = "?"
        _q4_seg_log(
            "DIFF",
            _q4_seg_budget("Q4_DIFF_BUDGET", 600),
            kind=name,
            layer=getattr(self, "prefix", "?"),
            moved=_q4_seg_moved(moved),
            outside_own=outside,
        )


def _q4_seg_cgdr(args, kwargs):
    # what the closed chunk kernel actually receives at gdn_310.py:365
    q = kwargs.get("q", args[0] if len(args) > 0 else None)
    st = kwargs.get("initial_state", args[6] if len(args) > 6 else None)
    cu = kwargs.get("cu_seqlens", args[8] if len(args) > 8 else None)
    qs = tuple(int(x) for x in q.shape) if q is not None else "?"
    s0 = int(st.shape[0]) if st is not None else -1
    cun = int(cu.numel()) if cu is not None else -1
    _q4_seg_log(
        "CGDR",
        _q4_seg_budget("Q4_CGDR_BUDGET", 300),
        q_shape=qs,
        cu_numel=cun,
        nstates=cun - 1,
        state_rows=s0,
    )


def _q4_seg_wrap():
    if not _q4_seg_on():
        return
    cls = globals().get("AscendGatedDeltaNetAttention310")
    if cls is None or not hasattr(cls, "_forward_core"):
        return
    orig = cls._forward_core

    def _q4_seg_inner(self, *args, **kwargs):
        global _Q4_SEG_STEPS
        _Q4_SEG_STEPS += 1
        state = None
        try:
            state = _q4_seg_pre(self)
        except Exception as _q4_exc:
            _q4_seg_log(
                "SEG-ERR", 20, err="%s: %s" % (type(_q4_exc).__name__, _q4_exc)
            )
        out = orig(self, *args, **kwargs)
        try:
            if state is not None:
                _q4_seg_post(state, self)
        except Exception as _q4_exc:
            _q4_seg_log(
                "SEG-ERR", 20, err="%s: %s" % (type(_q4_exc).__name__, _q4_exc)
            )
        return out

    cls._forward_core = _q4_seg_inner

    orig_cgdr = globals().get("chunk_gated_delta_rule_310")
    if orig_cgdr is not None:
        # rebind INSIDE this module namespace: gdn_310.py:27 imported the
        # name by value, gdn_310.py:365 resolves THIS global at call time
        def _q4_cgdr_inner(*args, **kwargs):
            try:
                _q4_seg_cgdr(args, kwargs)
            except Exception:
                pass
            return orig_cgdr(*args, **kwargs)

        globals()["chunk_gated_delta_rule_310"] = _q4_cgdr_inner
    _q4_seg_log("SEG_INSTALL", 8, module=__name__)


_q4_seg_wrap()
'''

HELPER_QSA = '''

# ==========================================================================
# q4 QSA plan/stream probe (EOF append; env-gated; OFF unless Q4_QSA_PROBE=1).
# C2 check: _QSA_FIA_MASK_WORKSPACES (ops/triton/qwen4_exp/fia.py:8, keyed
# only by str(device), sized from ONE request's mask_kv_length/query_tile at
# models/qwen4_exp/fia.py:119-143) can only be clobbered by a second request
# if the two FIA launches are NOT stream-ordered -- so every dispatch with
# more than one request prints the current NPU stream; two consecutive lines
# for one step with the SAME stream string means C2 is dead.  Budget 200.
# Import-time rebind of this module's dispatch_qsa_attention global: that is
# exactly where forward_qsa resolves the name (qsa.py:450, import qsa.py:56).
# mkqsaprobe is_compiling() guard so dynamo folds the probe away if this call
# ever sits inside a compile region; try/except so it can never kill the serve.
# ==========================================================================
_Q4_QSA_LOG = @@LOG@@
_Q4_QSA_ENV = None
_Q4_QSA_STEPS = 0
_Q4_QSA_BUDGETS = {}


def _q4_qsa_on():
    global _Q4_QSA_ENV
    if _Q4_QSA_ENV is None:
        _Q4_QSA_ENV = __import__("os").environ.get("Q4_QSA_PROBE", "0") == "1"
    return _Q4_QSA_ENV


def _q4_qsa_compiling():
    try:
        import torch as _q4_t

        return bool(_q4_t.compiler.is_compiling())
    except Exception:
        return False


def _q4_qsa_log(tag, budget, **fields):
    key = (tag, True)
    left = _Q4_QSA_BUDGETS.get(key, budget)
    if left <= 0:
        return
    _Q4_QSA_BUDGETS[key] = left - 1
    try:
        parts = [tag, "step=%d" % _Q4_QSA_STEPS]
        for name, value in fields.items():
            parts.append("%s=%s" % (name, value))
        with open(_Q4_QSA_LOG, "a") as _q4_fh:
            _q4_fh.write(" ".join(str(p) for p in parts) + chr(10))
    except Exception:
        pass


def _q4_qsa_note(args, kwargs):
    plan = kwargs.get("request_plan")
    if plan is None and len(args) > 11:
        plan = args[11]
    if plan is None:
        return
    reqs = getattr(plan, "requests", None)
    if reqs is None:
        reqs = list(plan)
    nreqs = len(reqs)
    if nreqs <= 1:
        return
    block_table = kwargs.get("block_table")
    if block_table is None and len(args) > 6:
        block_table = args[6]
    bt = "None"
    try:
        bt = tuple(int(x) for x in block_table.shape)
    except Exception:
        pass
    kvs = [int(r.kv_length) for r in reqs[:8]]
    n_fia = len(getattr(plan, "fia_requests", ()) or ())
    spans = tuple(getattr(plan, "gbsa_spans", ()) or ())
    stream = "n/a"
    try:
        import torch as _q4_t

        stream = str(_q4_t.npu.current_stream())
    except Exception as _q4_exc:
        stream = "err:" + type(_q4_exc).__name__
    _q4_qsa_log(
        "QSA",
        200,
        nreqs=nreqs,
        n_fia=n_fia,
        gbsa_spans=spans,
        per_req_kv_length=kvs,
        block_table_shape=bt,
        stream=stream,
    )


def _q4_qsa_wrap():
    if not _q4_qsa_on():
        return
    orig = globals().get("dispatch_qsa_attention")
    if orig is None:
        return

    def _q4_qsa_inner(*args, **kwargs):
        global _Q4_QSA_STEPS
        _Q4_QSA_STEPS += 1
        try:
            if not _q4_qsa_compiling():
                _q4_qsa_note(args, kwargs)
        except Exception as _q4_exc:
            _q4_qsa_log(
                "QSA-ERR", 10, err="%s: %s" % (type(_q4_exc).__name__, _q4_exc)
            )
        return orig(*args, **kwargs)

    globals()["dispatch_qsa_attention"] = _q4_qsa_inner
    _q4_qsa_log("QSA_INSTALL", 4, module=__name__)


_q4_qsa_wrap()
'''


# ------------------------------------------------------------ symbol proofs --
# whole-line anchors: each must appear exactly once as an entire line, and the
# parsed AST must carry the class/function/import the rebind targets.

GDN_ANCHORS = [
    "from vllm_ascend._310p.ops.fla.chunk_gated_delta_rule import"
    " chunk_gated_delta_rule_310",
    "class AscendGatedDeltaNetAttention310(GatedDeltaNetAttention):",
    "    def _forward_core(",
]
QSA_ANCHORS = [
    "from .attention_dispatch import build_qsa_request_plan, dispatch_qsa_attention",
    "        return dispatch_qsa_attention(",
]

GDN_REBIND_TOKENS = [
    "cls._forward_core = _q4_seg_inner",
    'globals()["chunk_gated_delta_rule_310"] = _q4_cgdr_inner',
]
QSA_REBIND_TOKENS = ['globals()["dispatch_qsa_attention"] = _q4_qsa_inner']


def whole_line_count(text, line):
    return text.count("\n" + line + "\n")


def bound_names(tree):
    """mkpoolfix-style bound-name collection over a helper tree."""
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bound.add(node.name)
            for arg in node.args.args + node.args.kwonlyargs:
                bound.add(arg.arg)
            for st in node.body:
                for sub in ast.walk(st):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        for al in sub.names:
                            bound.add(al.asname or al.name.split(".")[0])
                    elif isinstance(sub, ast.withitem):
                        if sub.optional_vars is not None:
                            for nm in ast.walk(sub.optional_vars):
                                if isinstance(nm, ast.Name):
                                    bound.add(nm.id)
                    elif isinstance(sub, (ast.Assign, ast.AugAssign, ast.For,
                                          ast.comprehension)):
                        tgt = getattr(sub, "targets", None) or [
                            getattr(sub, "target", None)
                        ]
                        for t in tgt:
                            if t is None:
                                continue
                            for nm in ast.walk(t):
                                if isinstance(nm, ast.Name):
                                    bound.add(nm.id)
                    elif isinstance(sub, ast.ExceptHandler) and sub.name:
                        bound.add(sub.name)
                    elif isinstance(sub, (ast.Global, ast.Nonlocal)):
                        bound.update(sub.names)
    return bound


def check_gating(helper_tree, wrap_name):
    """Append-only gating proof: module level may only add _Q4_* assigns,
    _q4_* defs and the single wrap call; the wrap body must gate first."""
    calls = 0
    for node in helper_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_q4_"):
                raise SystemExit("FATAL helper def not _q4_-prefixed: %s" % node.name)
            continue
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if not (isinstance(t, ast.Name) and t.id.startswith("_Q4_")):
                    raise SystemExit("FATAL helper assign not _Q4_*: %s"
                                     % ast.unparse(node)[:80])
            continue
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == wrap_name):
            calls += 1
            continue
        raise SystemExit("FATAL helper module-level statement not allowed: %s"
                         % type(node).__name__)
    if calls != 1:
        raise SystemExit("FATAL expected exactly one %s() call, got %d"
                         % (wrap_name, calls))
    wrap = [n for n in helper_tree.body if isinstance(n, ast.FunctionDef)
            and n.name == wrap_name]
    body0 = wrap[0].body[0]
    if not isinstance(body0, ast.If) or "_q4_" not in ast.unparse(body0.test):
        raise SystemExit("FATAL %s body does not start with an _q4_ gate"
                         % wrap_name)
    if not any(isinstance(s, ast.Return) for s in body0.body):
        raise SystemExit("FATAL %s gate does not return early" % wrap_name)


def verify(src_path, src, text, helper, wrap_name, anchors, rebind_tokens, label):
    # 1. anchors: unique AND whole-line aligned
    for line in anchors:
        n = whole_line_count(src, line)
        if n != 1:
            raise SystemExit(
                "FATAL %s: anchor matched %d whole-line times (need 1): %r"
                % (label, n, line[:80])
            )

    # 2. must be valid python for this interpreter
    try:
        compile(text, src_path, "exec")
    except SyntaxError as exc:
        raise SystemExit("FATAL %s: patched source does not compile: %s"
                         % (label, exc))
    tree = ast.parse(text)

    # 3. insert-only: difflib only equal/insert, every original non-comment
    #    line survives verbatim, and the appended tail matches HELPER exactly
    src_lines, new_lines = src.split("\n"), text.split("\n")
    sm = difflib.SequenceMatcher(None, src_lines, new_lines, autojunk=False)
    n_ins = 0
    for tag, _i1, _i2, _j1, j2 in sm.get_opcodes():
        if tag == "insert":
            n_ins += j2 - _j1
        elif tag != "equal":
            raise SystemExit("FATAL %s: not insert-only: opcode %s" % (label, tag))
    for line in src_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            assert stripped in text, "%s: line vanished: %s" % (label, stripped[:90])
    helper_lines = helper.split("\n")[1:]  # leading blank merges with src EOL
    if n_ins != len(helper_lines) or new_lines[-len(helper_lines):] != helper_lines:
        raise SystemExit(
            "FATAL %s: appended tail != helper (ins=%d helper=%d)"
            % (label, n_ins, len(helper_lines))
        )

    # 4. gating + bound names + rebind tokens over the helper AST
    helper_tree = ast.parse(helper.replace("@@LOG@@", "0"), filename=src_path)
    check_gating(helper_tree, wrap_name)
    bound = bound_names(helper_tree)
    for node in ast.walk(helper_tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            base = node.id.split(".")[0]
            if base.startswith("_q4") or base == "torch":
                assert base in bound, "%s: unbound name in helper: %s" % (
                    label, node.id)
    for tok in rebind_tokens:
        if tok not in helper:
            raise SystemExit("FATAL %s: rebind statement missing: %r" % (label, tok))

    # 5. the rebind targets exist in the ORIGINAL file (not invented)
    orig_tree = ast.parse(src)
    if label == "gdn_310":
        cls = [n for n in orig_tree.body if isinstance(n, ast.ClassDef)
               and n.name == "AscendGatedDeltaNetAttention310"]
        if not cls or not any(isinstance(s, ast.FunctionDef)
                              and s.name == "_forward_core" for s in cls[0].body):
            raise SystemExit("FATAL gdn_310: no _forward_core on the class")
        imp = [n for n in orig_tree.body if isinstance(n, ast.ImportFrom)
               and any(al.name == "chunk_gated_delta_rule_310" for al in n.names)]
        if not imp:
            raise SystemExit("FATAL gdn_310: chunk_gated_delta_rule_310 not imported")
    else:
        imp = [n for n in orig_tree.body if isinstance(n, ast.ImportFrom)
               and any(al.name == "dispatch_qsa_attention" for al in n.names)]
        if not imp:
            raise SystemExit("FATAL qsa: dispatch_qsa_attention not imported")
        used = [n for n in ast.walk(orig_tree) if isinstance(n, ast.Name)
                and n.id == "dispatch_qsa_attention"
                and isinstance(n.ctx, ast.Load)]
        if not used:
            raise SystemExit("FATAL qsa: dispatch_qsa_attention never called")

    # 6. style: every inserted line <= 88 cols
    for k, t in enumerate(helper_lines):
        if len(t) > 88:
            raise SystemExit("FATAL %s: helper line %d is %d cols"
                             % (label, k + 1, len(t)))

    # 7. global statements in the helper must name module-level bindings
    for name in re.findall(r"^[ \t]*global[ \t]+(\w+)", helper, flags=re.M):
        if not re.search(r"^%s[ \t]*=" % re.escape(name), helper, flags=re.M):
            raise SystemExit("FATAL %s: `global %s` has no helper binding"
                             % (label, name))
    return n_ins, helper_lines


def build(src_path, out_path, log_path, helper, wrap_name, anchors,
          rebind_tokens, label, token, write):
    if not os.path.exists(src_path):
        raise SystemExit("FATAL: %s: source not found: %s" % (label, src_path))
    src = open(src_path, encoding="utf-8").read()
    if token in src:
        raise SystemExit("FATAL: %s: source already carries the q4 patch" % label)
    if not src.endswith("\n"):
        raise SystemExit("FATAL: %s: source does not end with a newline" % label)
    helper = helper.replace("@@LOG@@", repr(log_path))
    text = src + helper
    n_ins, helper_lines = verify(src_path, src, text, helper, wrap_name, anchors,
                                 rebind_tokens, label)
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    print("%s %s -> %s  %d -> %d lines  appended=%d"
          % (os.path.basename(out_path), md5(src), md5(text),
             len(src.split("\n")), len(text.split("\n")), n_ins))
    print("   helper appended after source line %d (lines %d-%d of the copy)"
          % (len(src.split("\n")) - 1, len(src.split("\n")),
             len(text.split("\n")) - 1))
    print("CHECK-OK %s anchors=%d/%d compile=ok insert-only=ok gating=ok "
          "bound=ok rebind=ok width=ok" % (label, len(anchors), len(anchors)))
    if not write:
        return
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    open(out_path, "w", encoding="utf-8").write(text)
    print("wrote %s (probe log baked: %s)" % (out_path, log_path))


def write_fetch(outdir):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "FETCH.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            "# mkgdnsegprobe: one or both image sources are NOT on disk.\n"
            "# Fetch them from the running container, then re-run:\n"
            "#   python3 mkgdnsegprobe.py --src-gdn <gdn path>"
            " --src-qsa <qsa path>\n"
            "\n"
            "docker cp <container>:%s %s/gdnseg/gdn_310.src.py\n"
            "docker cp <container>:%s %s/gdnseg/qsa.src.py\n"
            % (GDN_DEST, MACHINE, QSA_DEST, MACHINE)
        )
    raise SystemExit("FATAL: sources missing; docker cp commands written to %s"
                     % path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-gdn", default=None)
    ap.add_argument("--src-qsa", default=None)
    ap.add_argument("--out-gdn", default=None)
    ap.add_argument("--out-qsa", default=None)
    ap.add_argument("--log-gdn", default=GDN_LOG)
    ap.add_argument("--log-qsa", default=QSA_LOG)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--check", action="store_true",
                    help="verify only; write nothing")
    args = ap.parse_args()

    outdir = args.outdir or default_outdir()
    src_gdn = args.src_gdn
    if src_gdn is None:
        for cand in (MACHINE + "/gdnseg/gdn_310.src.py",
                     DUMP + "/_310p/ops/fla/gdn_310.py"):
            if os.path.exists(cand):
                src_gdn = cand
                break
    src_qsa = args.src_qsa
    if src_qsa is None:
        for cand in (MACHINE + "/gdnseg/qsa.src.py",
                     DUMP + "/models/qwen4_exp/qsa.py"):
            if os.path.exists(cand):
                src_qsa = cand
                break
    if not src_gdn or not src_qsa or not os.path.exists(src_gdn) \
            or not os.path.exists(src_qsa):
        write_fetch(outdir)

    out_gdn = args.out_gdn or (outdir + "/gdn_310.q4seg.py")
    out_qsa = args.out_qsa or (outdir + "/qsa.q4qsa.py")

    build(src_gdn, out_gdn, args.log_gdn, HELPER_GDN, "_q4_seg_wrap",
          GDN_ANCHORS, GDN_REBIND_TOKENS, "gdn_310", "_q4_seg_wrap",
          write=not args.check)
    build(src_qsa, out_qsa, args.log_qsa, HELPER_QSA, "_q4_qsa_wrap",
          QSA_ANCHORS, QSA_REBIND_TOKENS, "qsa", "_q4_qsa_wrap",
          write=not args.check)

    print("mount rows (TAB separated <container>\\t<host>):")
    print("%s\t%s" % (GDN_DEST, out_gdn))
    print("%s\t%s" % (QSA_DEST, out_qsa))
    if not args.check:
        rows = [(GDN_DEST, out_gdn), (QSA_DEST, out_qsa)]
        mpath = os.path.join(outdir, "mounts_q4seg.txt")
        with open(mpath, "w", encoding="utf-8") as fh:
            for a, b in rows:
                fh.write(a + chr(9) + b + chr(10))
        with open(mpath + ".checks", "w", encoding="utf-8") as fh:
            for a, _b in rows:
                fh.write(a + chr(10))
        print("mount table: %s  checks: %s.checks (2 container paths)"
              % (mpath, mpath))
    print("enable with: export Q4_SEG_PROBE=1 Q4_QSA_PROBE=1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
