#!/usr/bin/env python3
"""CPU self-test for mkgdnsegprobe.py (no torch, no NPU, no files outside a
temp dir).  Covers:
  1. `--check` against the local image-dump sources returns 0 and prints
     CHECK-OK for BOTH outputs, plus two TAB-separated mount rows;
  2. geometry mirror _q4_seg_padcu/_q4_seg_chunkidx vs hand-computed
     64-alignment padding and chunk interleave (the C1 question);
  3. env OFF: the appended helpers change nothing (no rebind, no writes);
  4. env ON with fake tensors/vllm modules: SEG + CGDR + DIFF + QSA lines
     land in the baked log path with the required fields, budget caps hold,
     the wrapped originals are still called exactly once and their return
     value passes through.
Run:  python -I mkgdnsegprobe_test.py
"""
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mkgdnsegprobe as gen  # noqa: E402

GEN = os.path.join(HERE, "mkgdnsegprobe.py")
OK = 0


def check(name, cond, detail=""):
    global OK
    if not cond:
        raise SystemExit("TEST-FAIL %s %s" % (name, detail))
    OK += 1
    print("ok   %s" % name)


# ---------------------------------------------------------------- 1. --check
r = subprocess.run([sys.executable, "-I", GEN, "--check"],
                   capture_output=True, text=True)
check("subprocess --check rc=0", r.returncode == 0, r.stderr[-300:])
check("CHECK-OK gdn", "CHECK-OK gdn_310" in r.stdout)
check("CHECK-OK qsa", "CHECK-OK qsa" in r.stdout)
rows = [l for l in r.stdout.splitlines() if "\t" in l]
check("mount rows == 2", len(rows) == 2, str(rows))
check("row1 container", rows[0].split(chr(9))[0] == gen.GDN_DEST, rows[0])
check("row2 container", rows[1].split(chr(9))[0] == gen.QSA_DEST, rows[1])

# --------------------------------------------------- fake tensor/machinery --


class FT:
    def __init__(self, vals, ndim=None):
        self.vals = list(vals)
        self.shape = (len(self.vals),) if ndim is None else tuple(ndim)

    def numel(self):
        return len(self.vals)

    def cpu(self):
        return self

    def tolist(self):
        return list(self.vals)

    def reshape(self, *a):
        return self

    def contiguous(self):
        return self

    def to(self, _d):
        return self

    def __ne__(self, other):
        return FT([1 if a != b else 0 for a, b in zip(self.vals, other.vals)])

    def __eq__(self, other):
        return FT([1 if a == b else 0 for a, b in zip(self.vals, other.vals)])

    def nonzero(self):
        return _NZ([i for i, v in enumerate(self.vals) if v])

    def __getitem__(self, sl):
        return FT(self.vals[sl], self.shape)

    def __hash__(self):
        return id(self)


class _NZ:
    def __init__(self, idx):
        self.idx = idx

    def flatten(self):
        return FT(self.idx)


class Pool:
    def __init__(self, rows):
        self.rows = [list(r) for r in rows]

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]))

    def reshape(self, r, c):
        return self

    def to(self, _d):
        return self


def fake_torch_module():
    m = types.ModuleType("torch")
    m.int64 = "int64"

    def count_nonzero(flat, dim=1):
        return FT([sum(1 for x in row if x) for row in flat.rows])

    m.count_nonzero = count_nonzero
    m.compiler = types.SimpleNamespace(is_compiling=lambda: False)
    m.npu = types.SimpleNamespace(
        current_stream=lambda: "npuStream(7)"
    )
    return m


class FakeSelf:
    def __init__(self):
        self.prefix = "gdn.0"
        self.kv_cache = [
            Pool([[0, 0]] * 6),
            Pool([[0, 0, 0]] * 6),
        ]


class FakeAM:
    num_prefills = 2
    num_decodes = 0
    num_actual_tokens = 1234
    non_spec_query_start_loc = FT([0, 100, 230])
    non_spec_state_indices_tensor = FT([7, 3])
    # With MTP/spec decode on, decode rows live HERE, not in the non-spec tensor.
    # Row 4 moves below and is owned by this set => it must NOT be reported as
    # foreign (chain62 reported 421 benign rows exactly this way).
    spec_state_indices_tensor = FT([9, 4])


def fake_vllm():
    fc = types.ModuleType("vllm.forward_context")
    ctx = types.SimpleNamespace(attn_metadata={"gdn.0": FakeAM()})
    fc.get_forward_context = lambda: ctx
    v = types.ModuleType("vllm")
    v.forward_context = fc
    return v


def exec_helper(helper, log_path, ns):
    src = helper.replace("@@LOG@@", repr(log_path))
    exec(compile(src, "<helper>", "exec"), ns)
    return ns


def make_gdn_ns(cls):
    ns = {
        "__name__": "gdn_310_test",
        "AscendGatedDeltaNetAttention310": cls,
        "chunk_gated_delta_rule_310": "ORIGINAL",
        "globals": lambda: ns,
    }
    return ns


# ---------------------------------------------------------- 2. geometry mirror
BASE = {}
os.environ.pop("Q4_SEG_PROBE", None)
BASE = make_gdn_ns(type("C", (), {"_forward_core": lambda self, *a, **k: "core-return"}))
exec_helper(gen.HELPER_GDN, "/dev/null", BASE)
p = BASE["_q4_seg_padcu"]([0, 100, 230])
check("padcu [0,100,230]->[0,128,320]", p == [0, 128, 320], str(p))
ci = BASE["_q4_seg_chunkidx"](p)
check("chunkidx interleave", ci == [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)],
      str(ci))
check("padcu 64-aligned seg unchanged", BASE["_q4_seg_padcu"]([0, 128]) == [0, 128])
check("padcu empty seg", BASE["_q4_seg_padcu"]([0, 0, 64]) == [0, 0, 64])
check("chunkidx limit", len(BASE["_q4_seg_chunkidx"]([0, 4096], limit=12)) == 12)

# ------------------------------------------------------------- 3. env OFF --
cls_off = type("C", (), {})
core_off = lambda self, *a, **k: "core-return"  # noqa: E731
cls_off._forward_core = core_off
ns_off = make_gdn_ns(cls_off)
tmp_off = tempfile.mkdtemp()
exec_helper(gen.HELPER_GDN, os.path.join(tmp_off, "off.log"), ns_off)
check("OFF: no rebind", cls_off._forward_core is core_off)
check("OFF: chunk name intact", ns_off.get("chunk_gated_delta_rule_310") == "ORIGINAL")
check("OFF: no log written", not os.path.exists(
    os.path.join(tmp_off, "off.log")), tmp_off)

# ------------------------------------------------------------ 4. env ON ----
tmp = tempfile.mkdtemp()
sys.modules["torch"] = fake_torch_module()
v = fake_vllm()
sys.modules["vllm"], sys.modules["vllm.forward_context"] = v, v.forward_context

os.environ["Q4_SEG_PROBE"] = "1"
calls = {"n": 0}


def orig_core(self, *a, **k):
    calls["n"] += 1
    self.kv_cache[1].rows[2] = [1, 1, 0]  # a FOREIGN row moves
    self.kv_cache[1].rows[4] = [0, 1, 0]  # owned by spec_state_indices_tensor
    return "core-return"


def orig_cgdr(*a, **k):
    return "cgdr-return"


cls = type("C", (), {})
cls._forward_core = orig_core
ns = make_gdn_ns(cls)
ns["chunk_gated_delta_rule_310"] = orig_cgdr
seg_log = os.path.join(tmp, "seg.txt")
exec_helper(gen.HELPER_GDN, seg_log, ns)
check("ON: core rebound", cls._forward_core is not orig_core)
check("ON: cgdr rebound", ns["chunk_gated_delta_rule_310"] is not orig_cgdr)
got = cls._forward_core(FakeSelf(), 1, 2, 3, 4)
check("core passthrough", got == "core-return" and calls["n"] == 1, "%r %d" % (got, calls["n"]))
got2 = ns["chunk_gated_delta_rule_310"](
    q=FT([0], (1, 330, 8, 64)),
    initial_state=FT([0], (2, 8, 64, 128)),
    cu_seqlens=FT([0, 100, 230]),
)
check("cgdr passthrough", got2 == "cgdr-return")
text = open(seg_log, encoding="utf-8").read()
# npre=2 in FakeAM => the step is tagged SEG2 with its own (env-sized) budget,
# so the single-prefill control stages cannot starve the shape we hunt for.
seg_lines = [l for l in text.splitlines() if l.startswith("SEG ")]
seg2_lines = [l for l in text.splitlines() if l.startswith("SEG2 ")]
cgdr_lines = [l for l in text.splitlines() if l.startswith("CGDR ")]
diff_lines = [l for l in text.splitlines() if l.startswith("DIFF ")]
check("no plain SEG when npre=2", len(seg_lines) == 0, text)
check("SEG2 line count 1", len(seg2_lines) == 1, text)
s = seg2_lines[0]
check("SEG2 cu_numel=3 nstates=2", "cu_numel=3" in s and "nstates=2" in s, s)
check("SEG2 seglens", "seglens=[100, 130]" in s, s)
check("SEG2 own", "own=[7, 3]" in s, s)
check("SEG2 spown", "spown=[9, 4]" in s, s)
check("SEG2 chunkidx_head", "chunkidx_head=[(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]" in s, s)
check("CGDR nstates/state_rows", cgdr_lines and "cu_numel=3" in cgdr_lines[0]
      and "state_rows=2" in cgdr_lines[0], str(cgdr_lines))
# only the SSM pool moved (CONV rows untouched) -> one DIFF line, correctly typed
check("DIFF one line kind=SSM", len(diff_lines) == 1 and "kind=SSM" in diff_lines[0],
      str(diff_lines))
check("DIFF outside_own=2 only", diff_lines and "outside_own=[2]" in diff_lines[0],
      str(diff_lines))
check("DIFF saw both moved rows", diff_lines and "moved=[2, 4]" in diff_lines[0],
      str(diff_lines))

# budgets are env-tunable and SEG/SEG2 have SEPARATE buckets
for _ in range(310):
    ns["_q4_seg_log"]("SEG", 300, npre=1)
n_seg = sum(1 for l in open(seg_log, encoding="utf-8") if l.startswith("SEG "))
check("SEG budget hard-caps at 300 lines", n_seg == 300, str(n_seg))
for _ in range(20):
    ns["_q4_seg_log"]("SEG2", ns["_q4_seg_budget"]("Q4_SEG2_BUDGET", 4000), npre=2)
n_seg2 = sum(1 for l in open(seg_log, encoding="utf-8") if l.startswith("SEG2 "))
check("SEG2 bucket independent of SEG", n_seg2 == 21, str(n_seg2))
os.environ["Q4_SEG_BUDGET"] = "7"
check("Q4_SEG_BUDGET read", ns["_q4_seg_budget"]("Q4_SEG_BUDGET", 300) == 7)
check("bad env falls back", ns["_q4_seg_budget"]("Q4_NOPE", 300) == 300)
del os.environ["Q4_SEG_BUDGET"]

# SEGHIST: one sample per step, emitted every N, no tensor readback at all
os.environ["Q4_SEG_HIST_EVERY"] = "3"
for i in range(9):
    ns["_Q4_SEG_STEPS"] = 1000 + i
    ns["_q4_seg_hist"](2, 1, 2048)
    ns["_q4_seg_hist"](2, 1, 2048)  # same step -> must be deduped
hist_lines = [l for l in open(seg_log, encoding="utf-8").read().splitlines()
              if l.startswith("SEGHIST ")]
check("SEGHIST emitted every 3 steps", len(hist_lines) == 3, str(hist_lines))
check("SEGHIST counts deduped steps", hist_lines
      and "samples=9" in hist_lines[-1] and "(2, 1)" in hist_lines[-1],
      str(hist_lines[-1:]))

os.environ["Q4_QSA_PROBE"] = "1"


class Req:
    def __init__(self, k):
        self.kv_length = k


plan = types.SimpleNamespace(requests=[Req(5000), Req(900)],
                             fia_requests=[Req(5000)], gbsa_spans=((100, 1234),))


class BT:
    shape = (4, 4096)


qsa_log = os.path.join(tmp, "qsa.txt")
qns = {"globals": lambda: qns, "__name__": "qsa_test",
       "dispatch_qsa_attention": lambda *a, **k: "qsa-return"}
exec_helper(gen.HELPER_QSA, qsa_log, qns)
check("QSA rebound", qns["dispatch_qsa_attention"] is not None
      and qns["dispatch_qsa_attention"].__name__ == "_q4_qsa_inner")
args = [FT([0]) for _ in range(11)] + [plan]
args[6] = BT()
out = qns["dispatch_qsa_attention"](*args)
check("QSA passthrough", out == "qsa-return")
# 1-request plan must not print
plan1 = types.SimpleNamespace(requests=[Req(1)], fia_requests=[Req(1)],
                              gbsa_spans=())
qns["dispatch_qsa_attention"](*([FT([0]) for _ in range(11)] + [plan1]))
qtext = open(qsa_log, encoding="utf-8").read()
q = [l for l in qtext.splitlines() if l.startswith("QSA ")]
check("QSA lines == 1 (nreqs=2 only)", len(q) == 1, qtext)
check("QSA fields", "nreqs=2" in q[0] and "n_fia=1" in q[0]
      and "gbsa_spans=((100, 1234),)" in q[0]
      and "per_req_kv_length=[5000, 900]" in q[0]
      and "block_table_shape=(4, 4096)" in q[0]
      and "stream=npuStream(7)" in q[0], q[0])

print("TEST-OK %d checks" % OK)
