#!/usr/bin/env python3
"""WIN51 prep: instrument / neutralise the two scheduler->worker channels that
treat a *block id* as a *row index into every block-indexed tensor*.

Our own comment in vllm_ascend/_310p/kv_cache_sharing.py spells out the hazard:
`new_block_ids_to_zero` and `kv_cache_block_copies` are only sound while a block
id is globally unique, i.e. while every KV cache group shares one id space.  A
long prefill is exactly what produces the most of this traffic, and our
_copy_kv_cache_blocks_310p applies the same (src,dst) id pairs to EVERY mamba
tensor with that tensor's own row count -- if the pairs come from the attention
group, they are row indices into the wrong pool.

Knobs (all import-time wrappers, no body edits, insert-only):
  Q4_COPYLOG=1     per step: how many copies / which ids / whether new_block_ids_to_zero
                   is non-empty.  Zero lines over the whole 44K sequence means this
                   channel is innocent for our config (prefix caching is off).
  Q4_NO_MAMBA_COPY=1  run the attention part only (self.kv_caches hidden during the call)
  Q4_NO_ATTN_COPY=1   run the mamba part only (self._attn_kv_copy_params emptied)
"""
import argparse
import hashlib
import os

P = "/home/user/qwen4-port"
SRC = P + "/ep310/gen/_310p/worker/v2/model_runner.py"
OUT = P + "/copyfix/model_runner.q4copy.py"
LOG = P + "/q4_copy.txt"
DEST = "/vllm-workspace/vllm-ascend/vllm_ascend/_310p/worker/v2/model_runner.py"

HELPER = '''
# --- q4 block-id channel probe / neutraliser (insert-only, import-time wrappers) ---
_Q4_COPY_PATH = @@PATH@@
_Q4_COPY_BUDGETS = {}
_Q4_COPY_CALLS = 0


def _q4_cflag(name):
    try:
        import os as _q4_os

        return _q4_os.environ.get(name, "0") == "1"
    except Exception:
        return False


def _q4_clog(tag, budget=400, **fields):
    left = _Q4_COPY_BUDGETS.get(tag, budget)
    if left <= 0:
        return
    _Q4_COPY_BUDGETS[tag] = left - 1
    try:
        parts = [tag, "call=%d" % _Q4_COPY_CALLS]
        for name, value in fields.items():
            parts.append("%s=%s" % (name, value))
        with open(_Q4_COPY_PATH, "a") as _q4_fh:
            _q4_fh.write(" ".join(str(x) for x in parts) + chr(10))
    except Exception:
        pass


def _q4_copy_install():
    cls = globals().get("NPUModelRunner310V2")
    if cls is None:
        return
    orig_upd = cls.update_requests
    orig_cp = cls._copy_kv_cache_blocks_310p

    def update_requests(self, scheduler_output):
        global _Q4_COPY_CALLS
        _Q4_COPY_CALLS += 1
        if _q4_cflag("Q4_COPYLOG"):
            try:
                copies = scheduler_output.kv_cache_block_copies or []
                zero = scheduler_output.new_block_ids_to_zero or []
                if len(copies) or len(zero):
                    pairs = [(c.src_block_id, c.dst_block_id) for c in copies][:10]
                    _q4_clog("COPIES", ncopies=len(copies), pairs=pairs,
                             nzero=len(zero),
                             zero=list(zero)[:10] if len(zero) else [])
            except Exception as _q4_exc:
                _q4_clog("COPY-ERR", budget=20,
                         err="%s: %s" % (type(_q4_exc).__name__, _q4_exc))
        return orig_upd(self, scheduler_output)

    def copy_blocks(self, kv_cache_block_copies):
        no_mamba = _q4_cflag("Q4_NO_MAMBA_COPY")
        no_attn = _q4_cflag("Q4_NO_ATTN_COPY")
        if not no_mamba and not no_attn:
            return orig_cp(self, kv_cache_block_copies)
        saved_caches = getattr(self, "kv_caches", None)
        saved_params = getattr(self, "_attn_kv_copy_params", None)
        try:
            if no_mamba:
                self.kv_caches = []
            if no_attn:
                self._attn_kv_copy_params = []
            _q4_clog("COPY-SKIP", budget=60,
                     no_mamba=int(no_mamba), no_attn=int(no_attn),
                     n=len(kv_cache_block_copies) if kv_cache_block_copies else 0)
            return orig_cp(self, kv_cache_block_copies)
        finally:
            if no_mamba:
                self.kv_caches = saved_caches
            if no_attn:
                self._attn_kv_copy_params = saved_params

    update_requests._q4_wrapped = True
    copy_blocks._q4_wrapped = True
    cls.update_requests = update_requests
    cls._copy_kv_cache_blocks_310p = copy_blocks
    _q4_clog("COPY_INSTALL", budget=8, module=__name__,
             copylog=_q4_cflag("Q4_COPYLOG"),
             no_mamba=_q4_cflag("Q4_NO_MAMBA_COPY"),
             no_attn=_q4_cflag("Q4_NO_ATTN_COPY"))


_q4_copy_install()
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
    open(P + "/mounts197copyfix.txt", "w", encoding="utf-8").write(
        NL.join(a + chr(9) + b for a, b in rows) + NL)
    open(P + "/mounts197copyfix.txt.checks", "w", encoding="utf-8").write(DEST + NL)
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    print("model_runner.q4copy.py %s -> %s  %d -> %d lines"
          % (md5(src), md5(text), len(src.split("\n")), len(text.split("\n"))))
    print("mounts197copyfix.txt: %d mounts (model_runner replaced=%d)" % (len(rows), hits))
    print("helper ast-ok, bound=%d" % len(bound))


if __name__ == "__main__":
    main()
