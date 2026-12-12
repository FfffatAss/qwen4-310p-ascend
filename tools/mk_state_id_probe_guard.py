#!/usr/bin/env python3
"""win51 prep: turn the win49 finding into a MEASUREMENT and a SAFETY NET.

win49 proved the GDN state row index reaches 119/161 while the state tensors only
have 32 rows (my Q4_MAMBA_ROWS=auto reservation), i.e. out-of-bounds recurrent
state addressing.  Two things are needed before picking the shipped geometry:

  Q4_STATE_ID_CHECK=1  per step: the largest state id in play vs the tensor's row
                       count.  This tells us the id ceiling a given MAXLEN/BLOCKS
                       actually produces, so rows can be sized minimally instead of
                       "= all num_blocks" (which costs 30 layers x 139 KB/row).
  Q4_STATE_ID_GUARD=1  clamp any out-of-range id to a scratch row *before* the
                       compiled body reads it, so a mis-sized pool can never write
                       outside the tensor (never poison other requests, never MTE
                       crash).  The affected request is wrong; everything else is
                       safe.  Useful as a stopgap while the sizing is decided.

Both live in an import-time wrapper around _forward_core (in-body probes on this
compiled path produce no output -- proven in win41/win44/win49's DIFF).
"""
import argparse
import hashlib
import os

P = "/home/user/qwen4-port"
SRC = P + "/srcimg/_310p_ops_fla_gdn_310.py"
OUT = P + "/statecheck/gdn_310.q4sc.py"
LOG = P + "/q4_sc.txt"
DEST = "/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/fla/gdn_310.py"

HELPER = '''
# --- q4 state-id ceiling probe + out-of-range guard (insert-only wrapper) ---
_Q4_SC_PATH = @@PATH@@
_Q4_SC_BUDGETS = {}
_Q4_SC_STEPS = 0
_Q4_SC_WORST = 0


def _q4_sc_flag(name):
    try:
        import os as _q4_os

        return _q4_os.environ.get(name, "0") == "1"
    except Exception:
        return False


def _q4_sc_log(tag, budget=400, **fields):
    left = _Q4_SC_BUDGETS.get(tag, budget)
    if left <= 0:
        return
    _Q4_SC_BUDGETS[tag] = left - 1
    try:
        parts = [tag, "step=%d" % _Q4_SC_STEPS]
        for name, value in fields.items():
            parts.append("%s=%s" % (name, value))
        with open(_Q4_SC_PATH, "a") as _q4_fh:
            _q4_fh.write(" ".join(str(x) for x in parts) + chr(10))
    except Exception:
        pass


def _q4_sc_wrap():
    cls = globals().get("AscendGatedDeltaNetAttention310")
    if cls is None:
        return
    orig = cls._forward_core

    def inner(self, *args, **kwargs):
        global _Q4_SC_STEPS, _Q4_SC_WORST
        _Q4_SC_STEPS += 1
        check = _q4_sc_flag("Q4_STATE_ID_CHECK")
        guard = _q4_sc_flag("Q4_STATE_ID_GUARD")
        if not check and not guard:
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
        kv = getattr(self, "kv_cache", None)
        if am is not None and isinstance(kv, (list, tuple)) and len(kv) >= 2 and kv[0] is not None:
            rows = int(kv[0].shape[0])
            import torch as _q4_t

            for attr in ("non_spec_state_indices_tensor", "spec_state_indices_tensor"):
                idx = getattr(am, attr, None)
                if idx is None or not isinstance(idx, _q4_t.Tensor) or idx.numel() == 0:
                    continue
                valid = idx[idx >= 0]
                if valid.numel() == 0:
                    continue
                hi = int(valid.max().item())
                over = hi >= rows
                if over and guard:
                    scratch = rows - 1
                    bad = idx >= rows
                    idx.masked_fill_(bad, scratch)
                    _q4_sc_log("GUARD", budget=200, attr=attr, hi=hi, rows=rows,
                               nbad=int(bad.sum().item()), scratch=scratch,
                               layer=getattr(self, "prefix", "?"),
                               ntok=getattr(am, "num_actual_tokens", None))
                elif over and check:
                    _q4_sc_log("OOB", budget=200, attr=attr, hi=hi, rows=rows,
                               nover=int((idx >= rows).sum().item()),
                               layer=getattr(self, "prefix", "?"),
                               npre=getattr(am, "num_prefills", None),
                               ntok=getattr(am, "num_actual_tokens", None))
                if check and hi > _Q4_SC_WORST:
                    _Q4_SC_WORST = hi
                    _q4_sc_log("Worst", budget=400, attr=attr, hi=hi, rows=rows,
                               npre=getattr(am, "num_prefills", None),
                               ntok=getattr(am, "num_actual_tokens", None))
        return orig(self, *args, **kwargs)

    cls._forward_core = inner
    _q4_sc_log("SC_INSTALL", budget=8, module=__name__,
               check=_q4_sc_flag("Q4_STATE_ID_CHECK"),
               guard=_q4_sc_flag("Q4_STATE_ID_GUARD"))


_q4_sc_wrap()
'''


def main():
    argparse.ArgumentParser().parse_args()
    if not os.path.exists(SRC):
        raise SystemExit("FATAL missing %s" % SRC)
    src = open(SRC, encoding="utf-8").read()
    text = src.rstrip("\n") + "\n" + HELPER.replace("@@PATH@@", repr(LOG))
    compile(text, OUT, "exec")
    for line in src.split("\n"):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            assert stripped in text, "line vanished: %s" % stripped[:90]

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
                            for nm in ast.walk(t):
                                if isinstance(nm, ast.Name):
                                    bound.add(nm.id)
                    elif isinstance(sub, ast.ExceptHandler) and sub.name:
                        bound.add(sub.name)
                    elif isinstance(sub, (ast.Global, ast.Nonlocal)):
                        bound.update(sub.names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            base = node.id.split(".")[0]
            if base.startswith("_q4"):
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
    open(P + "/mounts198statecheck.txt", "w", encoding="utf-8").write(
        NL.join(a + chr(9) + b for a, b in rows) + NL)
    open(P + "/mounts198statecheck.txt.checks", "w", encoding="utf-8").write(DEST + NL)
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    print("gdn_310.q4sc.py %s -> %s  %d -> %d lines"
          % (md5(src), md5(text), len(src.split("\n")), len(text.split("\n"))))
    print("mounts198statecheck.txt: %d mounts (gdn_310 added=%d)" % (len(rows), 1 - hits))
    print("helper ast-ok, bound=%d" % len(bound))


if __name__ == "__main__":
    main()
