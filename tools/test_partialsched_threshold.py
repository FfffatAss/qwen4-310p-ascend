#!/usr/bin/env python3
"""CPU-only logic test for the LONG-ONLY variant of the Q4 partial-prefill cap.

Adapts the harness of test_partialsched_logic.py.  It exec()s the *actual*
helper text appended by BOTH generators -- mkpartialsched.py (validated v1) and
mkpartialsched2.py (this variant) -- and drives the same model of the two
scheduling loops (RUNNING chunk loop, scheduler.py:658-887; WAITING admission
loop, scheduler.py:912-1389) plus `_update_after_schedule` (scheduler.py:1627-
1636) and the sampled-token append (scheduler.py:2493).  It asserts:

  1. threshold=0 (Q4_PP_LONG_TOKENS unset/0/junk/negative) is provably
     DEGENERATE: `_q4_prefill_capped` == `_q4_prefill_pending`, and every v1
     scenario produces the identical decision trace under v2 -- and the
     predicate battery, scenario-for-scenario;
  2. threshold=8192: two 11-token prefills share one step (no slot consumed,
     deferred=0);
  3. threshold=8192: a 200K + a 44K prefill never share a step while both are
     long (max capped per step == 1, deferred >= 1, both complete);
  4. threshold=8192: one long prefill + 24 decodes -> all decodes scheduled,
     and a short prefill is admitted alongside the long one;
  5. a mid-prefill request whose REMAINING drops below the threshold stops
     consuming a slot -- explicitly demonstrating (and documenting) that its
     last short chunk then shares a step with another long prefill's chunk;
  6. env gates: Q4_MAX_PARTIAL_PREFILLS unset/junk/0/negative keep today's off
     semantics even with Q4_PP_LONG_TOKENS set, and Q4_PP_LONG_TOKENS
     unset/junk/0/negative all read as 0;
  7. the Q4PP STEP line carries longthr= and deferred_long=, is rate-limited,
     and survives the missing kv_holding_waiting/_inflight_prefills attributes
     (getattr form).

Run:  python -I test_partialsched_logic2.py
"""
import io
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mkpartialsched  # noqa: E402  validated v1, for the regression oracle
import mkpartialsched2  # noqa: E402  this variant

DEVNULL = "NUL" if os.name == "nt" else "/dev/null"
NL = chr(10)
CHECKS = [0]


def load1(env_value=None):
    """Fresh namespace with the v1 helpers; cap frozen at env_value."""
    src = mkpartialsched.HELPER.replace("@@PATH@@", repr(DEVNULL))
    ns = {}
    exec(compile(src, "q4_helpers_v1", "exec"), ns)
    if env_value is not None:
        ns["_Q4_PP_LIMIT"] = int(env_value)
    return ns


def load2(env_value=None, thr_value=None):
    """Fresh namespace with the v2 helpers; cap/threshold frozen."""
    src = mkpartialsched2.HELPER.replace("@@PATH@@", repr(DEVNULL))
    ns = {}
    exec(compile(src, "q4_helpers_v2", "exec"), ns)
    if env_value is not None:
        ns["_Q4_PP_LIMIT"] = int(env_value)
    if thr_value is not None:
        ns["_Q4_PP_LONG_THRESHOLD"] = int(thr_value)
    return ns


class Req:
    """The subset of vllm.v1.request.Request the cap reads (request.py:143,184,201)."""

    def __init__(self, rid, prompt, computed=0, outputs=0, spec=0, placeholders=0):
        self.request_id = rid
        self.num_prompt_tokens = prompt
        self.num_computed_tokens = computed
        self.num_tokens = prompt + outputs
        self.spec_token_ids = [-1] * spec
        self.num_output_placeholders = placeholders
        self.is_prefill_chunk = computed < prompt
        self.status = "RUNNING" if computed else "WAITING"

    @property
    def num_tokens_with_spec(self):
        return self.num_tokens + len(self.spec_token_ids)

    def __repr__(self):
        return "<%s prompt=%d computed=%d>" % (
            self.request_id,
            self.num_prompt_tokens,
            self.num_computed_tokens,
        )


def step(ns, running, waiting, budget, threshold, cap, n_eligible, style="v2"):
    """One scheduling step, mirroring loop order and the six patched sites.

    style="v1" classifies sites C/E with `_q4_prefill_pending` (v1 patch);
    style="v2" classifies with `_q4_prefill_capped`, and a pending-but-short
    request lands in the decode-side count exactly as the v2 patch does.
    `threshold` is vLLM's long_prefill_token_threshold (starvation guard), a
    different thing from Q4_PP_LONG_TOKENS, which lives in ns.
    """
    gate, pending = ns["_q4_partial_prefill_gate"], ns["_q4_prefill_pending"]
    capped = ns.get("_q4_prefill_capped")
    prefills = decodes = deferred = deferred_long = 0
    scheduled, admitted, decode_ids = {}, [], set()
    threshold = threshold if n_eligible > 1 else 0

    def is_capped(request, nct):
        if style == "v1":
            return pending(request, nct)
        return capped(request, nct)

    # ---- RUNNING requests first (scheduler.py:658-887)
    for request in list(running):
        num_new = (
            request.num_tokens_with_spec
            + request.num_output_placeholders
            - request.num_computed_tokens
        )
        if 0 < threshold < num_new:
            num_new = threshold
        num_new = min(num_new, budget)
        if num_new <= 0:
            continue
        if gate(cap, prefills, request, request.num_computed_tokens):  # site B
            deferred += 1
            if style == "v2":
                deferred_long += 1
            continue
        scheduled[request.request_id] = num_new
        budget -= num_new
        if is_capped(request, request.num_computed_tokens):  # site C
            prefills += 1
        else:
            decodes += 1
            # only a truly NON-pending request is fed a sampled token by the
            # engine; a short (unmetered) prefill chunk is counted decode-side
            # by the patch but does not decode
            if not pending(request, request.num_computed_tokens):
                decode_ids.add(request.request_id)

    # ---- WAITING requests next (scheduler.py:912-1389)
    queue, parked = list(waiting), []
    del waiting[:]
    for idx, request in enumerate(queue):
        if budget <= 0:
            waiting.extend(queue[idx:])
            break
        if gate(cap, prefills, request, request.num_computed_tokens):  # site D
            deferred += 1
            if style == "v2":
                deferred_long += 1
            parked.append(request)
            continue
        num_computed = request.num_computed_tokens
        num_new = request.num_tokens - num_computed
        if 0 < threshold < num_new:
            num_new = threshold
        num_new = min(num_new, budget)
        if num_new <= 0:
            waiting.extend(queue[idx:])
            break
        request.status = "RUNNING"
        scheduled[request.request_id] = num_new
        budget -= num_new
        admitted.append(request)
        if is_capped(request, num_computed):  # site E
            prefills += 1
        else:
            decodes += 1
            if not pending(request, num_computed):  # short prefill: no sample
                decode_ids.add(request.request_id)
    for request in reversed(parked):
        waiting.insert(0, request)

    # _update_after_schedule (scheduler.py:1627-1636) + sampled token appended
    for request in list(running) + admitted:
        n = scheduled.get(request.request_id, 0)
        request.num_computed_tokens += n
        request.is_prefill_chunk = request.num_computed_tokens < (
            request.num_tokens + request.num_output_placeholders
        )
        if request.request_id in decode_ids:
            request.num_tokens += 1
        if n and request not in running:
            running.append(request)
    return {
        "scheduled": scheduled,
        "ntok": sum(scheduled.values()),
        "prefills": prefills,
        "decodes": decodes,
        "deferred": deferred,
        "deferred_long": deferred_long if style == "v2" else None,
        "budget_left": budget,
    }


def traceable(r):
    """The part of a step result that must be identical v1 vs v2(thr=0)."""
    return (
        tuple(sorted(r["scheduled"].items())),
        r["ntok"],
        r["prefills"],
        r["decodes"],
        r["deferred"],
    )


def run_until(ns, cap, budget, threshold, running, waiting, style, limit=400):
    """Drive steps until every prompt is fully computed; return per-step trace."""
    trace, steps = [], 0
    while steps < limit:
        n_elig = len(running) + len(waiting)
        if not n_elig:
            break
        r = step(ns, running, waiting, budget, threshold, cap, max(1, n_elig), style)
        steps += 1
        trace.append(traceable(r))
        if all(q.num_computed_tokens >= q.num_prompt_tokens for q in running) and not waiting:
            break
    trace.append(sorted((q.request_id, q.num_computed_tokens) for q in running))
    return trace


def check(cond, label):
    CHECKS[0] += 1
    print("   %s  %s" % ("ok  " if cond else "FAIL", label))
    if not cond:
        raise AssertionError(label)


def regression(name, fn, cap="1"):
    """Run fn(ns, style, cap) under v1 and under v2 with thr=0; traces must match."""
    t1 = fn(load1(cap), "v1", int(cap or 0))
    t2 = fn(load2(cap, 0), "v2", int(cap or 0))
    check(t1 == t2, "regression thr=0 == v1: %s" % name)
    return t1


def main():
    print("== 1. predicate battery: thr=0 degenerates to _q4_prefill_pending ==")
    v1, v2 = load1("1"), load2("1", 0)
    pending, capped = v1["_q4_prefill_pending"], v2["_q4_prefill_capped"]
    battery = []
    for prompt in (11, 70, 8191, 8192, 120_000, 200_000):
        for computed in (0, 1, 50_000, 119_999, 120_000, 120_001, 200_000, -1):
            battery.append((prompt, computed))
    same = 0
    for prompt, computed in battery:
        r = Req("b", prompt, computed=max(0, computed))
        if computed < 0:  # the nct >= 0 leg of pending
            r.num_computed_tokens = computed
        if pending(r, r.num_computed_tokens) == capped(r, r.num_computed_tokens):
            same += 1
    check(same == len(battery), "thr=0: capped==pending on all %d (prompt,computed) pairs" % len(battery))
    # thr=8192 boundary behaviour
    v8 = load2("1", 8192)
    cap8 = v8["_q4_prefill_capped"]
    check(cap8(Req("a", 8192), 0), "remaining==8192 exactly -> capped")
    check(not cap8(Req("a", 8191), 0), "remaining==8191 -> not capped")
    check(not cap8(Req("a", 8192, computed=1), 1), "remaining==8191 after 1 computed -> not capped")
    check(not cap8(Req("a", 8192, computed=8192), 8192), "prompt done -> not capped (pending false)")
    check(not cap8(Req("d", 120_000, computed=120_000, outputs=1), 120_000), "decode -> not capped")
    check(v2["_q4_partial_prefill_long_threshold"]() == 0, "threshold read helper is cached and 0 here")

    print("== 2. regression: every v1 scenario, thr=0 -> identical trace ==")
    def two_120k(ns, style, cap):
        running, waiting = [], [Req("A", 120_000), Req("B", 120_000)]
        return run_until(ns, cap, 16_384, 8_192, running, waiting, style)

    for cap in ("1", "0", "2"):
        regression("two 120K to completion (cap=%s)" % cap, two_120k, cap)

    def long_plus_short(ns, style, cap):
        running, waiting = [Req("A", 120_000, computed=8_192)], [Req("short", 70)]
        r = step(ns, running, waiting, 16_384, 8_192, cap, 2, style)
        return [traceable(r)]

    for cap in ("1", "0", "2"):
        regression("120K-mid + 70-token short (cap=%s)" % cap, long_plus_short, cap)

    def long_plus_decodes(ns, style, cap):
        pre = Req("A", 200_000, computed=65_536)
        decs = [Req("d%d" % i, 5_000, computed=5_099 + i, outputs=100 + i) for i in range(24)]
        running, waiting = [pre] + decs, [Req("B", 120_000), Req("C", 44_000)]
        r = step(ns, running, waiting, 16_384, 8_192, cap, 4, style)
        return [traceable(r), sorted(decode.request_id for decode in decs if decode.request_id in r["scheduled"])]

    regression("200K-mid + 24 decodes + 2 waiting prefills", long_plus_decodes)

    def thr_interplay(ns, style, cap):
        out = []
        for thr, n_elig, in ((4096, 2), (4096, 1), (0, 2)):
            running, waiting = [Req("A", 120_000, computed=0)], []
            r = step(ns, running, waiting, 16_384, thr, cap, n_elig, style)
            out.append(traceable(r))
        running, waiting = [Req("A", 120_000, computed=0)], [Req("B", 120_000, computed=0)]
        r = step(ns, running, waiting, 16_384, 4096, cap, 2, style)
        out.append(traceable(r))
        return out

    regression("long_prefill_token_threshold interplay", thr_interplay)

    def starvation(ns, style, cap):
        out = []
        running, waiting = [Req("A", 120_000, computed=120_000, outputs=0)], [Req("B", 120_000)]
        out.append(traceable(step(ns, running, waiting, 8_192, 8_192, cap, 2, style)))
        running, waiting = [Req("A", 120_000, computed=8_192)], [Req("B", 120_000)]
        out.append(traceable(step(ns, running, waiting, 16_384, 8_192, cap, 2, style)))
        out.append(traceable(step(ns, running, waiting, 16_384, 8_192, cap, 2, style)))
        out.append(("queued", [q.request_id for q in waiting]))
        running, waiting = [Req("A", 120_000, computed=8_192)], [Req("B", 120_000)]
        for _ in range(12):
            out.append(traceable(step(ns, running, waiting, 16_384, 8_192, cap, 2, style)))
        return out

    regression("no-starvation suite (a/b/c, 14 steps)", starvation)

    def cap2_three(ns, style, cap):
        running, waiting = [Req("A", 120_000, computed=8_192)], [Req("B", 60_000), Req("C", 44_000)]
        return [traceable(step(ns, running, waiting, 24_576, 8_192, cap, 4, style))]

    regression("cap=2 three prefills", cap2_three, "2")

    def mtp_decodes(ns, style, cap):
        naive = lambda r: r.num_tokens > r.num_computed_tokens
        running, waiting = [Req("d", 5_000, computed=5_000, outputs=1)], []
        out, counted, flips = [], 0, 0
        for i in range(20):
            r = step(ns, running, waiting, 64, 64, cap, 1, style)
            out.append(traceable(r))
            counted += r["prefills"]
            d = running[0]
            if i % 2:
                d.num_computed_tokens -= 1
            flips += 1 if naive(d) else 0
        out.append((counted, flips, d.num_computed_tokens, d.num_tokens))
        return out

    regression("20 MTP decode steps with rejections", mtp_decodes)

    print("== 3. thr=8192: two 11-token prefills share one step ==")
    ns = load2("1", 8192)
    running, waiting = [], [Req("A", 11), Req("B", 11)]
    r = step(ns, running, waiting, 16_384, 0, 1, 2, "v2")
    check(r["scheduled"] == {"A": 11, "B": 11}, "both 11-token prefills scheduled in ONE step: %s" % r["scheduled"])
    check(r["prefills"] == 0 and r["deferred"] == 0 and r["deferred_long"] == 0,
          "no cap slot consumed, nothing deferred: prefills=%d deferred=%d" % (r["prefills"], r["deferred"]))

    print("== 4. thr=8192: 200K + 44K long prefills never share a step ==")
    ns = load2("1", 8192)
    running, waiting = [], [Req("A", 200_000), Req("B", 44_000)]
    steps, max_pre, total_def, total_defl, both_long_shared = 0, 0, 0, 0, 0
    empty = 0
    while steps < 400 and (running or waiting):
        r = step(ns, running, waiting, 16_384, 8_192, 1, max(1, len(running) + len(waiting)), "v2")
        steps += 1
        max_pre = max(max_pre, r["prefills"])
        total_def += r["deferred"]
        total_defl += r["deferred_long"]
        empty += 1 if r["ntok"] == 0 else 0
        done = all(q.num_computed_tokens >= q.num_prompt_tokens for q in running) and not waiting
        if done:
            break
    check(max_pre <= 1, "at most ONE long prefill per step across %d steps (max=%d)" % (steps, max_pre))
    check(total_def >= 1, "long prefills WERE serialized: deferred=%d" % total_def)
    check(total_defl == total_def, "every cap deferral is a LONG one (deferred_long==deferred==%d)" % total_def)
    check(empty == 0, "no empty step while work remained")
    fin = {q.request_id: q.num_computed_tokens for q in running}
    check(fin.get("A") == 200_000 and fin.get("B") == 44_000, "both completed: %s" % fin)

    print("== 5. thr=8192: long prefill + 24 decodes + short admitted alongside ==")
    ns = load2("1", 8192)
    pre = Req("A", 200_000, computed=65_536)
    decs = [Req("d%d" % i, 5_000, computed=5_099 + i, outputs=100 + i) for i in range(24)]
    running, waiting = [pre] + decs, [Req("C", 500)]
    r = step(ns, running, waiting, 16_384, 8_192, 1, 3, "v2")
    check(all(d.request_id in r["scheduled"] for d in decs), "all 24 decodes scheduled (ndec-side=%d)" % r["decodes"])
    check("A" in r["scheduled"] and "C" in r["scheduled"],
          "long A and 500-token short C share the step: %s" % sorted(r["scheduled"]))
    check(r["prefills"] == 1 and r["deferred"] == 0,
          "only the long one consumes a slot, nothing deferred: prefills=%d" % r["prefills"])

    print("== 6. mid-prefill dropping below threshold stops consuming a slot ==")
    ns = load2("1", 8192)
    # A: 200K prompt, 193000 computed -> 7000 remaining < 8192: A is now "short".
    running, waiting = [Req("A", 200_000, computed=193_000)], [Req("B", 100_000)]
    r = step(ns, running, waiting, 16_384, 8_192, 1, 2, "v2")
    check(r["prefills"] == 1 and r["decodes"] == 1,
          "A's 7000-token tail is NOT metered (prefills=%d counts only B)" % r["prefills"])
    check(r["scheduled"] == {"A": 7_000, "B": 8_192} and r["deferred"] == 0,
          "A's unmetered tail AND B's first chunk run in the SAME step: %s" % r["scheduled"])
    print("   NOTE: this is the deliberate consequence -- a 200K request finishes")
    print("   its last <threshold chunk 'unmetered', so one step can carry two")
    print("   prefill chunks (7000+8192 tokens here). See report for the bound.")

    print("== 7. env gates ==")
    err = io.StringIO()
    old = sys.stderr
    sys.stderr = err
    try:
        # threshold knob: unset / junk / 0 / negative all read as 0
        for env, want in ((None, 0), ("junk", 0), ("0", 0), ("-5", 0), ("8192", 8192)):
            if env is None:
                os.environ.pop("Q4_PP_LONG_TOKENS", None)
            else:
                os.environ["Q4_PP_LONG_TOKENS"] = env
            fresh = load2("1", None)
            got = fresh["_q4_partial_prefill_long_threshold"]()
            check(got == want, "Q4_PP_LONG_TOKENS=%r -> threshold=%d" % (env, got))
        # cap knob keeps today's off semantics even with a threshold set
        for env, want in ((None, 0), ("0", 0), ("off", 0), ("-1", 0)):
            if env is None:
                os.environ.pop("Q4_MAX_PARTIAL_PREFILLS", None)
            else:
                os.environ["Q4_MAX_PARTIAL_PREFILLS"] = env
            fresh = load2(None, 8192)
            got = fresh["_q4_partial_prefill_limit"]()
            check(got == want, "Q4_MAX_PARTIAL_PREFILLS=%r (thr=8192) -> cap=%d" % (env, got))
        os.environ.pop("Q4_MAX_PARTIAL_PREFILLS", None)
        os.environ["Q4_PP_LONG_TOKENS"] = "8192"
        fresh = load2()  # everything read from env, nothing preset
        running, waiting = [], [Req("A", 120_000), Req("B", 120_000)]
        r = step(fresh, running, waiting, 16_384, 8_192, fresh["_q4_partial_prefill_limit"](), 2, "v2")
        check(r["prefills"] == 2 and r["deferred"] == 0,
              "cap off + thr=8192: upstream npre=2 behaviour, gate inert: %s" % r["scheduled"])
    finally:
        os.environ.pop("Q4_MAX_PARTIAL_PREFILLS", None)
        os.environ.pop("Q4_PP_LONG_TOKENS", None)
        sys.stderr = old
    check("Q4PP GATE" in err.getvalue(), "gate state is announced at first use")

    print("== 8. STEP report line: longthr + deferred_long, rate-limited, getattr-safe ==")
    ns = load2("1", 8192)
    # deliberately NO kv_holding_waiting / _inflight_prefills / skipped_waiting:
    # the getattr form must not raise and must still emit.
    sched = types.SimpleNamespace(running=[1], waiting=[2])
    err = io.StringIO()
    sys.stderr = err
    try:
        for _ in range(1000):
            ns["_q4_partial_prefill_report"](sched, 1, 1, 8, 3, 3, 0, 8_192)
    finally:
        sys.stderr = old
    lines = [x for x in err.getvalue().split(NL) if x.startswith("Q4PP STEP")]
    budget_lines = 1000 // ns["_Q4_PP_MIN_GAP"] + 1000 // ns["_Q4_PP_EVERY"] + 2
    check(0 < len(lines) <= budget_lines, "1000 capped steps -> %d lines (cap %d), getattr survived" % (len(lines), budget_lines))
    check("npre=1" in lines[0] and "ndec=8" in lines[0], "line carries npre/ndec: %s" % lines[0])
    check("longthr=8192" in lines[0], "line carries longthr: %s" % lines[0])
    check("deferred=3" in lines[0] and "deferred_long=3" in lines[0], "line carries deferred and deferred_long")
    step_of = lambda s: int(s.split("step=")[1].split()[0])
    gaps = [step_of(b) - step_of(a) for a, b in zip(lines, lines[1:])]
    check(all(g >= ns["_Q4_PP_MIN_GAP"] for g in gaps), "consecutive lines never closer than %d steps" % ns["_Q4_PP_MIN_GAP"])

    print("ALL CHECKS PASSED  (%d checks)" % CHECKS[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
