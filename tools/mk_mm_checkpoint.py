#!/usr/bin/env python3
"""Build a multimodal-capable checkpoint from the existing pieces, stdlib-only.

Why: the W8A8 checkpoint we serve has **zero** vision tensors (95,909 tensors =
93,561 model.language_model.* + 2,348 mtp.* + lm_head), while the source FP
checkpoint has 333 `model.visual.*` tensors totalling 0.89 GB BF16. So
`--language-model-only` on q4-node is not "a feature we turned off" -- the weights
simply are not there. This script produces a merged checkpoint:

    out/ = hardlinks of the 8 W8A8 shards + all small/config files
         + vision-model.safetensors  (the 333 BF16 vision tensors, byte-copied)

No torch, no NPU, no re-quantisation: safetensors tensors are raw contiguous
bytes described by the JSON header, so a header + byte-range copy is exact.
Run with sudo (the model dirs are root-readable only).

usage: sudo python3 -I mkmmckpt.py [--out DIR] [--dry-run]
"""
import argparse
import glob
import io
import json
import os
import struct
import sys

FP = "/data/models/Qwen4-35B-A3B"
W8 = "/data/models/Qwen4-35B-A3B-w8a8-310p"
VIS_PREFIX = "model.visual"


def read_header(path):
    with io.open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def collect_vision(fp_dir):
    out = {}
    for p in sorted(glob.glob(fp_dir + "/*.safetensors")):
        hdr, hlen = read_header(p)
        for k, v in hdr.items():
            if k == "__metadata__" or not k.startswith(VIS_PREFIX):
                continue
            out[k] = (p, v, hlen)
    return out


def write_shard(path, tensors):
    """tensors: list of (name, meta(dict with dtype/shape/data_offsets), src_file,
    src_header_len). Writes a spec-correct safetensors file."""
    header = {}
    chunks = []
    off = 0
    for name, meta, src, hlen in tensors:
        s, e = meta["data_offsets"]
        with io.open(src, "rb") as f:
            f.seek(hlen + s)
            buf = f.read(e - s)
        header[name] = {"dtype": meta["dtype"], "shape": meta["shape"],
                        "data_offsets": [off, off + len(buf)]}
        chunks.append(buf)
        off += len(buf)
    hb = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(hb)) % 8
    hb += b" " * pad
    with io.open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)
    return off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp", default=FP)
    ap.add_argument("--w8", default=W8)
    ap.add_argument("--out", default=W8 + "-mm")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    vis = collect_vision(a.fp)
    if not vis:
        sys.exit("no %s tensors found under %s" % (VIS_PREFIX, a.fp))
    print("vision tensors collected: %d" % len(vis))
    if a.dry_run:
        for k in list(vis)[:5]:
            print("  ", k, vis[k][1]["dtype"], vis[k][1]["shape"])
        return 0

    os.makedirs(a.out, exist_ok=True)
    n_link = n_copy = 0
    for src in sorted(glob.glob(a.w8 + "/*")):
        base = os.path.basename(src)
        dst = os.path.join(a.out, base)
        if os.path.exists(dst):
            continue
        try:
            os.link(src, dst)
            n_link += 1
        except OSError:
            with io.open(src, "rb") as f, io.open(dst, "wb") as g:
                while True:
                    b = f.read(1 << 22)
                    if not b:
                        break
                    g.write(b)
            n_copy += 1
    print("w8 files: hardlinked=%d copied=%d" % (n_link, n_copy))

    order = sorted(vis.items(), key=lambda kv: kv[0])
    tensors = [(k, v[1], v[0], v[2]) for k, v in order]
    nbytes = write_shard(os.path.join(a.out, "vision-model.safetensors"), tensors)
    print("wrote %s/vision-model.safetensors  (%d tensors, %.3f GB of tensor bytes)"
          % (a.out, len(tensors), nbytes / 1e9))

    cfg = json.load(io.open(os.path.join(a.out, "config.json"), encoding="utf-8"))
    print("out config.json: model_type=%s language_model_only=%s has vision_config=%s"
          % (cfg.get("model_type"), cfg.get("language_model_only"),
             "vision_config" in cfg))
    print("shards in out: %d" % len(glob.glob(a.out + "/*.safetensors")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
