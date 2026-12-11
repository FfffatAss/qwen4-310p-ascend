#!/usr/bin/env python3
"""Teach the Ascend W8A8 loader that the merged checkpoint's vision tower is
UNQUANTIZED, so `--quantization ascend` stops aborting with

    KeyError: 'visual.blocks.0.attn.qkv.weight'
    (vllm_ascend/quantization/configs/modelslim_config.py: get_quant_type_for_layer
     -> raise KeyError(missing_normal_shards[0] + ".weight"))

Facts this relies on (read from the image's own loader):
  * quant_model_description.json is a flat dict {name: "W8A8_DYNAMIC"|"FLOAT"};
    the W8A8 ckpt already carries 854 "FLOAT" entries (PLE n-gram shards), so
    "FLOAT" == "this weight stays in its own dtype".
  * _find_quant_description_key(prefix) tries prefix+".weight", then prefix.
  * For packed modules (attn.qkv <- q_proj/k_proj/v_proj) EVERY shard prefix must
    have an entry, or the loader raises KeyError; and a description may not mix
    partial-normal with fused aliases.
So: add "FLOAT" for each vision Linear in the vLLM module-tree naming
(`model.visual.*` -> `visual.*`, which is what the class's hf_to_vllm_mapper does)
plus the logical shard aliases.

IMPORTANT: the merged dir was built with hardlinks, so the description file must
be unlinked before writing, otherwise we would corrupt the ORIGINAL ckpt too.

usage: sudo python3 -I addmmfloat.py [--out DIR] [--dry-run]
"""
import argparse
import glob
import io
import json
import os
import struct

OUT = "/data/models/Qwen4-35B-A3B-w8a8-310p-mm"
ALIASES = {
    "attn.qkv": ["attn.q_proj", "attn.k_proj", "attn.v_proj"],
    "mlp.linear_fc1": ["mlp.gate_proj", "mlp.up_proj"],
    "linear_fc1": ["gate_proj", "up_proj"],
}


def header_of(path):
    with io.open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    desc_path = os.path.join(a.out, "quant_model_description.json")
    src = json.load(io.open(desc_path, encoding="utf-8"))
    if not isinstance(src, dict):
        sys.exit("unexpected description format")

    vis_names = []
    for p in sorted(glob.glob(a.out + "/*.safetensors")):
        for k in header_of(p):
            if k == "__metadata__":
                continue
            if k.startswith("model.visual.") or k.startswith("visual."):
                vis_names.append(k)
    print("vision tensors in merged ckpt: %d" % len(vis_names))

    add = {}
    for name in vis_names:
        if not (name.endswith(".weight") or name.endswith(".bias")):
            continue
        vname = name[len("model."):] if name.startswith("model.") else name
        stem = vname[: -len(".weight")] if vname.endswith(".weight") else vname[:-len(".bias")]
        add[vname] = "FLOAT"
        add[stem] = "FLOAT"
        for tail, al in ALIASES.items():
            if stem.endswith(tail):
                base = stem[: -len(tail)]
                for one in al:
                    add[base + one + ".weight"] = "FLOAT"
                    add[base + one] = "FLOAT"
    new = dict(src)
    added = [k for k in sorted(add) if k not in new]
    for k in added:
        new[k] = add[k]
    print("description entries: %d -> %d (added %d vision)" % (len(src), len(new), len(added)))
    for k in added[:8]:
        print("   +", k)
    if a.dry_run:
        return 0

    tmp = desc_path + ".new"
    with io.open(tmp, "w", encoding="utf-8") as fh:
        json.dump(new, fh, ensure_ascii=False)
    os.remove(desc_path)          # break the hardlink BEFORE replacing
    os.replace(tmp, desc_path)
    print("wrote %s (inode now private to the merged ckpt)" % desc_path)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
