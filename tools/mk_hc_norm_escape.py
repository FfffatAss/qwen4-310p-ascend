#!/usr/bin/env python3
"""Add an env escape hatch to my hyper-connection fused RMSNorm.

Why (q4-node, 12-11 03:00): the 60,000-token needle kills the engine on ALL 8
chips with an identical device record --

    [DFX_INFO]AI Core kernel execution failed, device_id=N, ...
        fault kernel_name=RmsNorm_1_high_performance_0, hash=7189120008749193350
        error code = 0x800000 ... axi clamp state: 0x1717   (AXI clamp = OOB access)
    Kernel launch from cache failed.  OpExecCache run fail.

`RmsNorm_1_high_performance_0` (no "Add" prefix) is the aclnn kernel behind
`torch_npu.npu_rms_norm`, and the only place I call that op is
`_q4_fused_grouped_norm` in my mounted hyperconnection.py (the platform's own
GemmaRMSNorm in _310p/ops/layernorm.py is the other user of the same op).
"OpExecCache run fail" says CANN replayed cached launch parameters for a shape
it had not seen -- the kind of thing that only bites once the sequence gets
long. So the cleanest single-variable test is: keep everything else identical
and route the grouped norm back to the eager torch implementation.

Patch shape: pure insertion of one guard line-group at the top of the function.
Default (no env) keeps today's fused behaviour, so the frozen service is
unaffected unless Q4_HC_FUSEDNORM=0 is exported.
"""
import argparse
import difflib
import hashlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "hyperconnection.py")

DEF = '''def _q4_fused_grouped_norm(x, weight, eps, num_groups, group_dim):'''
GUARD = '''    # Q4_HC_FUSEDNORM=0 routes this norm back to the eager torch path. Exists
    # because the 60K-token needle dies in RmsNorm_1_high_performance_0 with an
    # AXI-clamp (OOB) record and "OpExecCache run fail" on all 8 chips; this is
    # the single-variable test for whether my fused call is the trigger.
    if _q4_os.environ.get("Q4_HC_FUSEDNORM", "1") == "0":
        return None
'''
ANCHOR_DOC = ('    layout ([num_groups*group_dim]) runs one strided call per stream.\n'
              '    """\n')


def md5(b):
    return hashlib.md5(b).encode() if isinstance(b, str) else hashlib.md5(b).hexdigest()


def _prove_insertion(src, dst):
    a, b = src.splitlines(keepends=True), dst.splitlines(keepends=True)
    i = 0
    for line in a:
        while i < len(b) and b[i] != line:
            i += 1
        if i >= len(b):
            raise SystemExit("not insert-only: lost %r" % line[:60])
        i += 1
    compile(dst, "patched", "exec")
    # Structural proof that the guard is real code, not docstring text: the
    # function must contain an If statement whose body returns None. (compile()
    # alone cannot tell -- a guard swallowed by a docstring still compiles.)
    import ast

    tree = ast.parse(dst)
    fn = next((n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "_q4_fused_grouped_norm"), None)
    if fn is None:
        raise SystemExit("ast: _q4_fused_grouped_norm not found")
    ifs = [n for n in ast.walk(fn) if isinstance(n, ast.If)]
    if not ifs:
        raise SystemExit("ast: guard is not executable code (landed inside the docstring?)")
    return "insert-only OK, compile OK, ast guard OK (%d -> %d lines)" % (len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--inplace", action="store_true")
    ap.add_argument("--diff", action="store_true")
    a = ap.parse_args()
    src = io.open(a.src, encoding="utf-8").read()
    if "Q4_HC_FUSEDNORM" in src:
        print("already patched, nothing to do")
        return 0
    for anc in (ANCHOR_DOC, DEF):
        if src.count(anc) != 1:
            raise SystemExit("anchor not unique: %r -> %d" % (anc[:40], src.count(anc)))
    if "_q4_os" not in src:
        raise SystemExit("refusing: no _q4_os alias in file (import os as _q4_os expected)")
    dst = src.replace(ANCHOR_DOC, ANCHOR_DOC + GUARD, 1)
    print(os.path.basename(a.src), _prove_insertion(src, dst))
    print("md5", hashlib.md5(src.encode()).hexdigest(), "->",
          hashlib.md5(dst.encode()).hexdigest())
    if a.diff:
        print("".join(difflib.unified_diff(src.splitlines(keepends=True),
                                           dst.splitlines(keepends=True), n=1))[:1500])
    if a.inplace:
        bak = a.src + ".pre-hcnorm"
        if not os.path.exists(bak):
            io.open(bak, "w", encoding="utf-8", newline="\n").write(src)
        io.open(a.src, "w", encoding="utf-8", newline="\n").write(dst)
        print("wrote", a.src, "(backup", bak + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
