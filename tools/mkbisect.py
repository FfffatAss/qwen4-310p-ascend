#!/usr/bin/env python3
"""Build the mount tables for the long-context REGRESSION bisect (chain35).

Log archaeology on 12-12: on 12-09 (win82_decA / grpwy8 / grpmaxmc3: plain W8A8
ckpt, MAXLEN 262,144, BLOCKS 1800, graph CAPS [1,8]) the **203,114-token needle
PASSED six times**.  On 12-11 (bundle.log) the same request returns garbage
('(((+++'), and today's release table kills the engine at 90,000.  Same image,
same checkpoint, same hardware -- the thing that changed is my mount table.  So
the long-context wall is a regression I introduced, and the cheapest way to find
it is to bisect the table instead of auditing kernels.

Geometry was ruled out first (win34, 12-12 02:02, all printed by ONE process):
  MR_RAW    group0 raw_sizes=[128,64] head 256 limit 16384
  MR_PICK   supported_sizes=[64] chosen=64
  MR_BTTABLES blocks_per_kv_block=6,1,1   host tables (8,4098)
  MR_CACHE  storage_block_size=384 (no override) kernel_block_size=64
            kv_view_shape=10800,16,64,16  -> cache pages and table page ids agree
(the old "(5400,128,1,256)" note came from the Qwen3.8 service, not Qwen4.)

Variants produced:
  184a  the 12-09 table verbatim          -> must restore PASS (reproduction line)
  184b  release, first half of the diff reverted
  184c  release, second half of the diff reverted
The diff is ordered swapped -> dropped -> added and split in half, so whichever
half restores PASS bounds the culprit to at most half the changes.
"""
import os

P = "/home/user/qwen4-port"
REL = "mounts150rel.txt"
OLD = "mounts8edec.txt"
NL = chr(10)


def load(name):
    table = {}
    order = []
    for line in open(os.path.join(P, name), encoding="utf-8").read().split(NL):
        line = line.rstrip()
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split(chr(9))
        assert len(parts) == 2, "bad mount line in %s: %r" % (name, line)
        assert parts[0] not in table, "duplicate destination in %s: %s" % (name, parts[0])
        table[parts[0]] = parts[1]
        order.append(parts[0])
    return table, order


def write(name, table, order):
    lines = [d + chr(9) + table[d] for d in order if d in table]
    open(P + "/" + name, "w", encoding="utf-8").write(NL.join(lines) + NL)
    missing = [table[d] for d in order if d in table and not os.path.exists(table[d])]
    print("%s: %d mounts, missing_hosts=%d" % (name, len(lines), len(missing)))
    for m in missing:
        print("   MISSING HOST", m)
    return lines


def main():
    old, old_order = load(OLD)
    rel, rel_order = load(REL)
    swapped = [d for d in rel_order if d in old and old[d] != rel[d]]
    dropped = [d for d in old_order if d not in rel]      # in 12-09, gone in release
    added = [d for d in rel_order if d not in old]        # new in release
    print("diff: swapped=%d dropped=%d added=%d total=%d"
          % (len(swapped), len(dropped), len(added), len(swapped) + len(dropped) + len(added)))
    for d in swapped:
        print("   swap", d, ":", old[d], "->", rel[d])
    for d in dropped:
        print("   drop", d, ":", old[d])
    for d in added:
        print("   add ", d, ":", rel[d])

    # the reproduction line first, verbatim
    write("mounts184a.txt", old, old_order)
    open(P + "/bisect_checks_a.txt", "w", encoding="utf-8").write(" ".join(swapped) + NL)

    changes = swapped + dropped + added
    half = (len(changes) + 1) // 2
    for tag, subset in (("184b", changes[:half]), ("184c", changes[half:])):
        table, order = revert_subset(rel, rel_order, old, subset)
        write("mounts%s.txt" % tag, table, order)
        print("   %s reverts: %s" % (tag, [os.path.basename(d) for d in subset]))
        # destinations the window probe must md5-verify (a removed mount cannot be
        # verified inside the container, so only re-added / re-pointed ones count)
        checks = [d for d in subset if d in old]
        open(P + "/bisect_checks_%s.txt" % tag[-1], "w", encoding="utf-8").write(
            " ".join(checks) + NL)
        print("   %s checks=%d" % (tag, len(checks)))

    # Machine-readable manifest: line N of bisect_index.txt == change #N, so a
    # follow-up chain can revert an arbitrary subset without recomputing anything.
    open(P + "/bisect_index.txt", "w", encoding="utf-8").write(NL.join(changes) + NL)
    print("wrote %s (%d changes)" % (P + "/bisect_index.txt", len(changes)))

    # --revert 0,4,7 --out mounts185x.txt : build any subset on demand (chain36)
    if "--revert" in __import__("sys").argv:
        pos = __import__("sys").argv.index("--revert")
        idx = [int(x) for x in __import__("sys").argv[pos + 1].split(",") if x.strip() != ""]
        out = "mounts185x.txt"
        if "--out" in __import__("sys").argv:
            out = __import__("sys").argv[__import__("sys").argv.index("--out") + 1]
        subset = []
        for i in idx:
            if not 0 <= i < len(changes):
                raise SystemExit("FATAL change index %d out of range 0..%d" % (i, len(changes) - 1))
            subset.append(changes[i])
        table, order = revert_subset(rel, rel_order, old, subset)
        write(out, table, order)
        open(P + ("/%s.checks" % out), "w", encoding="utf-8").write(
            " ".join(d for d in subset if d in old) + NL)
        for d in subset:
            print("   revert", d)

    for tag in ("184a", "184b", "184c"):
        table, order = load("mounts%s.txt" % tag)
        bad = [table[d] for d in order if not os.path.exists(table[d])]
        if bad:
            raise SystemExit("FATAL %s has %d missing hosts: %s" % (tag, len(bad), bad[:3]))
    print("all variant host paths exist")


def revert_subset(rel, rel_order, old, subset):
    """Release table with the given destinations put back the way 12-09 had them."""
    table = dict(rel)
    order = list(rel_order)
    for d in subset:
        if d in old:
            table[d] = old[d]
            if d not in order:
                order.append(d)
        else:
            table.pop(d, None)
    return table, order


if __name__ == "__main__":
    main()
