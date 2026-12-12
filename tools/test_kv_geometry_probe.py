#!/usr/bin/env python3
"""Chip-free gate for the geometry probe copies: syntax + helper behaviour.

Runs inside the serving image but with no chips and no vllm import, so it costs
a second, not a window.  Two jobs:
  1. py_compile every generated copy (py3.12, the version that will load it);
  2. exec the appended helper block standalone and call the guards/formatters,
     which is the only way to catch the win31b class of bug (a helper that
     raises on first use inside the worker's hot path).
"""
import ast
import glob
import os
import py_compile
import sys

P = "/home/user/qwen4-port"
MARK = "# --- q4 geometry probes"
failures = []

for path in sorted(glob.glob(P + "/geomprobe/*.q4geom.py")):
    try:
        py_compile.compile(path, doraise=True)
        print("compile-ok %s" % os.path.basename(path))
    except Exception as exc:
        failures.append("py_compile %s: %s" % (path, exc))
        continue
    text = open(path, encoding="utf-8").read()
    cut = text.index(MARK)
    helper = text[cut:]
    ns = {}
    os.environ["Q4_GEOM"] = "1"
    os.environ["Q4_GEOM_MINPOS"] = "20000"
    try:
        exec(compile(helper, path + ":helper", "exec"), ns)
    except Exception as exc:
        failures.append("helper exec %s: %s: %s" % (path, type(exc).__name__, exc))
        continue
    try:
        if ns["_q4_geom_on"]() is not True:
            failures.append("%s: _q4_geom_on() False with Q4_GEOM=1" % path)
        if ns["_q4_geom_minpos"]() != 20000:
            failures.append("%s: minpos=%r" % (path, ns["_q4_geom_minpos"]()))
        if ns["_q4_geom_long"](1000, 5000) is not False:
            failures.append("%s: warm-up not silenced" % path)
        if ns["_q4_geom_long"](1000, 60000) is not True:
            failures.append("%s: long request silenced" % path)
        ns["_q4_geom_fmt"]([1, 2, 3])
        ns["_q4_geom_capturing"]()
        ns["_q4_geom"]("CHECK", value=1)
        ns["_q4_geom"]("CHECK", interesting=True, value=2)
    except Exception as exc:
        failures.append("helper calls %s: %s: %s" % (path, type(exc).__name__, exc))
    # every helper `global X` must name a module-level binding of the helper
    tree = ast.parse(helper)
    bound = {t.id for n in tree.body if isinstance(n, ast.Assign)
             for t in n.targets if isinstance(t, ast.Name)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            for name in node.names:
                if name not in bound:
                    failures.append("%s: global %s unbound in helper" % (path, name))

out = P + "/q4_geom.txt"
body = open(out).read() if os.path.exists(out) else ""
if "CHECK" not in body:
    failures.append("no CHECK line reached %s (probe path broken?)" % out)
print("check lines in probe file: %d" % sum(1 for l in body.split("\n") if "CHECK" in l))
for f in failures:
    print("FAIL " + f)
print("GEOM CHECK %s" % ("PASS" if not failures else "FAIL"))
sys.exit(0 if not failures else 1)
