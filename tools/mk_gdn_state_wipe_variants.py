#!/usr/bin/env python3
"""WIN49: fix AND attribute, on the LIVE GDN path.

win48 established (with import-time wrappers, which are proven to fire):
  * a 44K prefill really runs AscendGatedDeltaNetAttention310._forward_core with
    num_prefills=1, has_initial_state=[False] on the first chunk and [True] on the
    ~21 continuation chunks;
  * the state I/O there is aclnn ops, not Python kernels:
      conv: torch.ops._C_ascend.npu_causal_conv1d_310(conv_states=conv_state,
            cache_indices=non_spec_state_indices_tensor,
            initial_state_mode=has_initial_state, run_mode=0)
      ssm:  initial_state = ssm_state[non_spec_state_indices].contiguous()
            initial_state.masked_fill_(~has_initial_state, 0)
So every mechanism left is a *state-pool* mechanism: either a fresh request reads
residual state that the kernel ignored initial_state_mode about, or a long /
multi-chunk prefill writes outside the rows it owns (which would also explain the
aicore 507015 out-of-range error at ~48,768 tokens).

This window answers both at once, with two independently gated behaviours in the
same wrapper (no in-body edits -- win41/win44 proved in-body probes on this
compiled path produce zero lines):

  Q4_WIPE_POOL=1   before the FIRST chunk of a fresh prefill (has_initial_state
                   all False), zero the whole conv+ssm pool of this layer.  If the
                   second 44K request then answers correctly, the poison is
                   residual GDN state, whatever wrote it.
  Q4_POOLDIFF=1    for one layer per process, snapshot per-row nonzero counts
                   before and after each prefill step and print the row indices
                   that changed next to the rows the request actually owns
                   (non_spec_state_indices_tensor).  Writes outside `own` = the
                   overflow bug, visible directly.

Sequence: 44000:0 44000:0 130000:0  (PASS, then the reproducing garbage, then the
length that used to die outright).
"""
import argparse
import hashlib
import os

P = "/home/user/qwen4-port"
SRC = P + "/srcimg/_310p_ops_fla_gdn_310.py"
OUT = P + "/wipevar/gdn_310.q4wv.py"
LOG = P + "/q4_wv.txt"
DEST = "/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/fla/gdn_310.py"

HELPER = '''
# --- q4 pool fix + attribution (insert-only; import-time wrappers) ---
_Q4_WV_PATH = @@PATH@@
_Q4_PF_BUDGETS = {}
_Q4_PF_SNAP = {}
_Q4_PF_STEPS = 0
_Q4_PF_DIFFLAYER = None


def _q4_pf_flag(name):
    try:
        import os as _q4_os

        return _q4_os.environ.get(name, "0") == "1"
    except Exception:
        return False


def _q4_pf_fmt(value):
    if value is None:
        return "None"
    try:
        import torch as _q4_t

        if isinstance(value, _q4_t.Tensor):
            if value.numel() == 0:
                return "empty"
            if value.numel() <= 16:
                return str(value.tolist())
            return "n=%d" % value.numel()
    except Exception:
        pass
    return str(value)[:110]


def _q4_pf_log(tag, budget=300, **fields):
    key = (tag, True)
    left = _Q4_PF_BUDGETS.get(key, budget)
    if left <= 0:
        return
    _Q4_PF_BUDGETS[key] = left - 1
    try:
        parts = [tag, "step=%d" % _Q4_PF_STEPS]
        for name, value in fields.items():
            parts.append("%s=%s" % (name, _q4_pf_fmt(value)))
        line = " ".join(parts) + chr(10)
        with open(_Q4_WV_PATH, "a") as _q4_fh:
            _q4_fh.write(line)
    except Exception:
        pass


def _q4_pf_rows(kv):
    # per-row nonzero counts for the conv (kv[0]) and ssm (kv[1]) pools
    import torch as _q4_t

    out = []
    for t in kv[:2]:
        if t is None:
            return None
        flat = t.reshape(t.shape[0], -1)
        out.append(_q4_t.count_nonzero(flat, dim=1).to(_q4_t.int64))
    return tuple(out)


def _q4_pf_own(am):
    try:
        return am.non_spec_state_indices_tensor
    except Exception:
        return None


def _q4_pf_moved(moved):
    try:
        if moved.numel() <= 24:
            return moved.tolist()
        return "n=%d head=%s" % (moved.numel(), moved[:8].tolist())
    except Exception:
        return "?"


def _q4_pf_outside(moved, own):
    """pool rows that changed but are NOT owned by the request in flight."""
    try:
        import torch as _q4_t

        if own is None or moved.numel() == 0:
            return "n/a"
        own = own.reshape(-1)
        own = own[own >= 0]
        if own.numel() == 0:
            return _q4_pf_moved(moved)
        keep = _q4_t.ones_like(moved, dtype=_q4_t.bool)
        for row in own.tolist():
            keep &= (moved != row)
        return _q4_pf_moved(moved[keep])
    except Exception:
        return "?"


def _q4_pf_wrap():
    cls = globals().get("AscendGatedDeltaNetAttention310")
    if cls is None:
        return
    orig = cls._forward_core

    def inner(self, *args, **kwargs):
        global _Q4_PF_STEPS, _Q4_PF_DIFFLAYER
        _Q4_PF_STEPS += 1
        wipe = _q4_pf_flag("Q4_WIPE_POOL")
        wipe_own = _q4_pf_flag("Q4_WIPE_OWN")
        diff = _q4_pf_flag("Q4_POOLDIFF")
        if not wipe and not wipe_own and not diff:
            return orig(self, *args, **kwargs)
        am = None
        try:
            from vllm.forward_context import get_forward_context

            meta = get_forward_context().attn_metadata
            if isinstance(meta, dict):
                am = meta.get(getattr(self, "prefix", None))
            elif meta is not None:
                am = meta
        except Exception:
            am = None
        prefill = am is not None and getattr(am, "num_prefills", 0) > 0
        kv = getattr(self, "kv_cache", None)
        usable = (
            prefill
            and isinstance(kv, (list, tuple))
            and len(kv) >= 2
            and kv[0] is not None
            and kv[1] is not None
        )
        if usable and (wipe or wipe_own):
            hs = getattr(am, "has_initial_state", None)
            fresh = True
            try:
                if hs is not None and hs.numel() > 0:
                    fresh = not bool(hs.any())
            except Exception:
                fresh = False
            if fresh:
                try:
                    if wipe_own:
                        # narrowed variant: clear ONLY the rows this step's
                        # sequences own -> safe with concurrent requests, i.e.
                        # the shape a shipping fix would take.
                        own = _q4_pf_own(am)
                        sel = None
                        if own is not None:
                            own = own.reshape(-1)
                            sel = own[own >= 0]
                        if sel is not None and sel.numel() > 0:
                            kv[0][sel] = 0
                            kv[1][sel] = 0
                        _q4_pf_log("WIPEOWN", budget=200,
                                   layer=getattr(self, "prefix", "?"),
                                   rows=int(kv[0].shape[0]), cleared=sel,
                                   ntok=getattr(am, "num_actual_tokens", None))
                    else:
                        kv[0].zero_()
                        kv[1].zero_()
                        _q4_pf_log(
                            "WIPE",
                            budget=200,
                            layer=getattr(self, "prefix", "?"),
                            rows=int(kv[0].shape[0]),
                            conv_shape=tuple(kv[0].shape),
                            ssm_shape=tuple(kv[1].shape),
                            ntok=getattr(am, "num_actual_tokens", None),
                            own=_q4_pf_own(am),
                        )
                except Exception as _q4_exc:
                    _q4_pf_log("WIPE-ERR", budget=20,
                               err="%s: %s" % (type(_q4_exc).__name__, _q4_exc))
        do_diff = False
        if usable and diff:
            layer = getattr(self, "prefix", "?")
            if _Q4_PF_DIFFLAYER is None:
                _Q4_PF_DIFFLAYER = layer
            if layer == _Q4_PF_DIFFLAYER:
                # one layer per process pays for the snapshots; the STEP line is
                # the win48 branch map with a budget that cannot run out before
                # the second needle (win48 printed every layer, 8x800 lines).
                _q4_pf_log(
                    "STEP",
                    budget=3000,
                    layer=layer,
                    npre=getattr(am, "num_prefills", None),
                    ndec=getattr(am, "num_decodes", None),
                    ntok=getattr(am, "num_actual_tokens", None),
                    has_init=getattr(am, "has_initial_state", None),
                    own=_q4_pf_own(am),
                )
                try:
                    before = _q4_pf_rows(kv)
                    do_diff = before is not None
                except Exception as _q4_exc:
                    _q4_pf_log("DIFF-ERR", budget=20,
                               err="%s: %s" % (type(_q4_exc).__name__, _q4_exc))
        out = orig(self, *args, **kwargs)
        if do_diff:
            try:
                after = _q4_pf_rows(kv)
                for i, name in enumerate(("CONV", "SSM")):
                    b, a = before[i], after[i]
                    moved = (b != a).nonzero().flatten()
                    if moved.numel() == 0:
                        continue
                    _q4_pf_log(
                        "DIFF",
                        budget=600,
                        kind=name,
                        layer=getattr(self, "prefix", "?"),
                        moved=_q4_pf_moved(moved),
                        own=_q4_pf_own(am),
                        outside=_q4_pf_outside(moved, _q4_pf_own(am)),
                        ntok=getattr(am, "num_actual_tokens", None),
                        has_init=getattr(am, "has_initial_state", None),
                    )
            except Exception as _q4_exc:
                _q4_pf_log("DIFF-ERR", budget=20,
                           err="%s: %s" % (type(_q4_exc).__name__, _q4_exc))
        return out

    cls._forward_core = inner
    _q4_pf_log("PF_INSTALL", budget=8, module=__name__,
               wipe=_q4_pf_flag("Q4_WIPE_POOL"), wipe_own=_q4_pf_flag("Q4_WIPE_OWN"),
               diff=_q4_pf_flag("Q4_POOLDIFF"))


_q4_pf_wrap()
'''


def main():
    argparse.ArgumentParser().parse_args()
    if not os.path.exists(SRC):
        raise SystemExit("FATAL missing %s" % SRC)
    src = open(SRC, encoding="utf-8").read()
    text = src.rstrip("\n") + "\n" + HELPER.replace("@@PATH@@", repr(LOG))
    compile(text, OUT, "exec")

    # every original non-comment line must survive verbatim (insert-only)
    for line in src.split("\n"):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            assert stripped in text, "line vanished: %s" % stripped[:90]

    # helper must not read an unbound _q4*/torch name
    import ast

    tree = ast.parse(HELPER.replace("@@PATH@@", "0"), filename=OUT)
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
                        tgt = getattr(sub, "targets", None) or [getattr(sub, "target", None)]
                        for t in tgt:
                            if t is None:
                                continue
                            for nm in ast.walk(t) if isinstance(t, ast.AST) else []:
                                if isinstance(nm, ast.Name):
                                    bound.add(nm.id)
                    elif isinstance(sub, ast.ExceptHandler) and sub.name:
                        bound.add(sub.name)
                    elif isinstance(sub, (ast.Global, ast.Nonlocal)):
                        bound.update(sub.names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            base = node.id.split(".")[0]
            if base.startswith("_q4") or base == "torch":
                assert base in bound, "unbound name in helper: %s" % node.id

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write(text)
    NL = chr(10)
    rows, hits = [], 0
    for line in open(P + "/mounts150rel.txt", encoding="utf-8").read().split(NL):
        line = line.rstrip()
        if not line.strip() or line.startswith("#"):
            continue
        a, b = line.split(chr(9))
        if a == DEST:
            b = OUT
            hits += 1
        rows.append((a, b))
    if hits == 0:
        rows.append((DEST, OUT))
    open(P + "/mounts196wipevar.txt", "w", encoding="utf-8").write(
        NL.join(a + chr(9) + b for a, b in rows) + NL)
    open(P + "/mounts196wipevar.txt.checks", "w", encoding="utf-8").write(DEST + NL)
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    print("gdn_310.q4wv.py %s -> %s  %d -> %d lines"
          % (md5(src), md5(text), len(src.split("\n")), len(text.split("\n"))))
    print("mounts196wipevar.txt: %d mounts (gdn_310 replaced=%d added=%d)"
          % (len(rows), hits, 0 if hits else 1))
    print("helper checks: bound=%d names, ast-ok" % len(bound))


if __name__ == "__main__":
    main()
