#!/usr/bin/env python3
"""Flip the QSA operator-routing constant in MY attention_dispatch mount.

Discovered (q4-node, 12-11 06:2x) while hunting the ~48.8K cliff:

  vllm-ascend model default:  QSA_FIA_MAX_LOGICAL_KV_LENGTH = 24 * 1024
  my mount (port4/va/...):    QSA_FIA_MAX_LOGICAL_KV_LENGTH = -1

`-1` makes both `fits_fia_limit` and `crosses_fia_limit` False for every request,
so `use_fia()` is never true: **every prefill row is routed to GBSA**, and FIA is
dead code. The cliff at ~48,768 actual tokens is 2 x 24,576, i.e. exactly the
image default in *logical* (compressed) units when compress_ratio = 2 -- so the
FIA/GBSA boundary is the strongest remaining suspect for the aicore fault.

Modes: --mode always  -> 10**9   (everything on FIA, GBSA never used)
       --mode default -> 24576   (restore the platform behaviour)
"""
import argparse
import ast
import hashlib
import io
import re
import sys

SRC = "/home/user/qwen4-port/port4/va/models/qwen4_exp/attention_dispatch.py"
PAT = re.compile(r"^(QSA_FIA_MAX_LOGICAL_KV_LENGTH = )(-?\d+)", re.M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--mode", choices=["always", "default"], required=True)
    a = ap.parse_args()
    src = io.open(a.src, encoding="utf-8").read()
    m = PAT.search(src)
    if not m:
        raise SystemExit("constant not found -- is this the right file?")
    value = "1000000000" if a.mode == "always" else "24 * 1024"
    dst = PAT.sub(lambda mm: mm.group(1) + value, src, count=1)
    compile(dst, "patched", "exec")
    tree = ast.parse(dst)
    hit = [n.value for n in tree.body
           if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "")
           == "QSA_FIA_MAX_LOGICAL_KV_LENGTH"]
    print("mode=%s  old=%s  new-source=%s  ast=%s" % (a.mode, m.group(2), value, hit))
    print("md5", hashlib.md5(src.encode()).hexdigest(), "->",
          hashlib.md5(dst.encode()).hexdigest())
    io.open(a.dst, "w", encoding="utf-8", newline="\n").write(dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
