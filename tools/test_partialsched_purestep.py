#!/usr/bin/env python3
"""CPU-only logic test for the PURE-STEPS variant (v3) of the Q4 prefill meter.

exec()s the *actual* helper text appended by all three generators --
mkpartialsched.py (validated v1, the regression oracle), mkpartialsched2.py
(v2, loaded only to reproduce the tail-escape that killed the 200K needle)
and mkpartialsched3.py (this variant) -- and drives the same model of the two
scheduling loops (RUNNING chunk loop, scheduler.py:658-887; WAITING admission
loop, scheduler.py:912-1389) plus `_update_after_schedule` (scheduler.py:1627-
1636) and the sampled-token append (scheduler.py:2493).  It asserts:

  1. the static-class battery at thr=1024 (1023 SHORT, 1024 LONG, a 200K
     request at 500 remaining is STILL LONG -- no tail escape -- where v2
     says it is not capped: the exact fact-2 failure), and the pending
     invariant keeps decode out of the counts;
  2. thr=0 degeneracy: v3's gate equals v1's gate predicate-for-predicate
     (with `shorts` pinned at 0, which the count sites guarantee), and every
     v1 scenario yields the IDENTICAL decision trace under v3;
  3. thr=1024: four 11-token prompts all scheduled in ONE step
     (prefills=0, shorts=4, deferred=0);
  4. thr=1024 purity: with a 200K in flight, a 1K needle (1000 SHORT / 1069
     long-by-static) is DEFERRED that step, and admitted the step after the
     200K's prompt completes;
  5. the v2 tail-escape killer (200K@193000 remaining 7000 + 44K@43300
     remaining 700): v2 admits both in one step, v3 defers the 44K (static
     LONG), and a full ~31-step run to completion has max long-per-step == 1,
     zero impure steps, zero empty steps;
  6. two 44K requests never share a step; eight 1K needles all share ONE
     step and all complete;
  7. starvation/FCFS/decodes: deferring never empties a step, keeps queue
     head order, and 24 decodes are scheduled in every step of every mix;
  8. env gates: unset / junk / 0 / negative on both knobs -> cap=0 / thr=0,
     the gate is inert (upstream npre=2 reproduced), NO Q4PP STEP line, and
     the one-time `Q4PP GATE env=0` line is still emitted;
  9. the STEP line prints cap=/npre=/ndec=/nshort=/deferred=/deferred_short=/
     longthr= in order, survives the missing kv_holding_waiting /
     _inflight_prefills attributes (getattr form), is rate-limited (never one
     line per step), and the GATE line matches the announced format.

Run:  python -I test_partialsched_logic3.py
"""
import io
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mkpartialsched  # noqa: E402  validated v1, regression oracle
import mkpartialsched2  # noqa: E402  v2, for the tail-escape contrast only
import mkpartialsched3  # noqa: E402  this variant

DEVNULL = "NUL" if os.name == "nt" else "/dev/null"
NL = chr(10)
CHECKS = [0]


def load(gen, cap=None, thr=None):
    """Fresh namespace running the generator's real HELPER text.

    cap/thr freeze the cached env reads (no subprocess, no torch); None
    leaves them None so the helper itself reads and validates the
    environment exactly as the patched scheduler does.
    """
    src = gen.HELPER.replace("@@PATH@@", repr(DEVNULL))
    ns = {}
    exec(compile(src, "q4_helpers_" + gen.__name__, "exec"), ns)
    if cap is not None:
        ns["_Q4_PP_LIMIT"] = int(cap)
    if thr is not None and gen is not mkpartialsched:
        ns["_Q4_PP_LONG_THRESHOLD"] = int(thr)
    return ns


class Req:
    """The subset of vllm.v1.request.Request the meter reads (request.py:143,184,201)."""

    def __init__(self, rid, prompt, computed=0, outputs=0, spec=0, placeholders=0):
        self.request_id = rid
        self.num_prompt_tokens = prompt
        self.num_computed_tokens = computed
        # num_tokens = prompt + outputs (request.py:295); spec tokens are NOT in it.
        self.num_tokens = prompt + outputs
        self.spec_token_ids = [-1] * spec
        self.num_output_placeholders = placeholders
        self.is_prefill_chunk = computed < prompt  # scheduler.py:1634-1636
        self.status = "RUNNING" if computed else "WAITING"

    @property
    def num_tokens_with_spec(self):  # request.py:299
        return self.num_tokens + len(self.spec_token_ids)

    def __repr__(self):
        return "<%s prompt=%d computed=%d>" % (
            self.request_id,
            self.num_prompt_tokens,
            self.num_computed_tokens,
        )


def step(ns, running, waiting, budget, threshold, cap, n_eligible, style):
    """One scheduling step, mirroring loop order and the six patched sites.

    style="v1": the validated patch (gate on `prefills`, class sites count via
    `_q4_prefill_pending`).  style="v2": the REMAINING-based patch (gate and
    count via `_q4_prefill_capped`).  style="v3": this patch -- the gate takes
    BOTH per-step counters and classification is STATIC.
    `threshold` is vLLM's long_prefill_token_threshold (a token-budget
    starvation guard, a different thing from Q4_PP_LONG_TOKENS which lives
    in ns); scheduler.py:645-649 zero it when only one request is eligible.
    """
    gate, pending = ns["_q4_partial_prefill_gate"], ns["_q4_prefill_pending"]
    capped = ns.get("_q4_prefill_capped")
    is_short = ns.get("_q4_pp_is_short")
    prefills = decodes = deferred = 0
    shorts = deferred_short = deferred_long = 0
    scheduled, admitted, decode_ids = {}, [], set()
    threshold = threshold if n_eligible > 1 else 0

    def gated(request, nct):
        if style == "v3":
            return gate(cap, prefills, shorts, request, nct)
        return gate(cap, prefills, request, nct)

    def note_defer(request):
        nonlocal deferred, deferred_short, deferred_long
        deferred += 1
        if style == "v2":
            # v2's gate only ever fires on remaining>=thr candidates.
            deferred_long += 1
        if style == "v3" and is_short(request):
            deferred_short += 1

    def note_count(request, nct):
        # sites C/E: count the chunk only once it is committed.
        nonlocal prefills, decodes, shorts
        if style == "v1":
            cls = "pre" if pending(request, nct) else "dec"
        elif style == "v2":
            cls = "pre" if capped(request, nct) else "dec"
        else:
            if not pending(request, nct):
                cls = "dec"
            else:
                cls = "short" if is_short(request) else "pre"
        if cls == "pre":
            prefills += 1
        elif cls == "short":
            shorts += 1
        else:
            decodes += 1
            # only a truly NON-pending request is fed a sampled token by the
            # engine; a SHORT prefill chunk is metered apart but does not decode
            if not pending(request, nct):
                decode_ids.add(request.request_id)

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
        if num_new <= 0:  # scheduler.py:755-773: nothing to run, keep scanning
            continue
        if gated(request, request.num_computed_tokens):  # site B
            note_defer(request)
            continue
        scheduled[request.request_id] = num_new
        budget -= num_new
        note_count(request, request.num_computed_tokens)  # site C

    # ---- WAITING requests next (scheduler.py:912-1389)
    # The real loop pops from the queue (admit), or parks the popped item via
    # skip_request() and re-prepends the parked ones at the head at the end of
    # the pass (scheduler.py:904-910, 1391-1395); items never reached stay in
    # the queue in order.
    queue, parked = list(waiting), []
    del waiting[:]
    for idx, request in enumerate(queue):
        if budget <= 0:
            waiting.extend(queue[idx:])  # `while token_budget > 0` exits
            break
        if gated(request, request.num_computed_tokens):  # site D
            note_defer(request)
            parked.append(request)
            continue
        num_computed = request.num_computed_tokens
        num_new = request.num_tokens - num_computed  # scheduler.py:1129
        if 0 < threshold < num_new:
            num_new = threshold
        num_new = min(num_new, budget)
        if num_new <= 0:
            waiting.extend(queue[idx:])  # `break`: this one and the rest stay queued
            break
        request.status = "RUNNING"
        scheduled[request.request_id] = num_new
        budget -= num_new
        admitted.append(request)
        note_count(request, num_computed)  # site E
    for request in reversed(parked):  # prepend_requests(): head kept, order kept
        waiting.insert(0, request)

    # _update_after_schedule (scheduler.py:1627-1636) + sampled token appended
    for request in list(running) + admitted:
        n = scheduled.get(request.request_id, 0)
        request.num_computed_tokens += n
        request.is_prefill_chunk = request.num_computed_tokens < (
            request.num_tokens + request.num_output_placeholders
        )
        if request.request_id in decode_ids:
            request.num_tokens += 1  # update_from_output appends the sample
        if n and request not in running:
            running.append(request)
    return {
        "scheduled": scheduled,
        "ntok": sum(scheduled.values()),
        "prefills": prefills,
        "decodes": decodes,
        "deferred": deferred,
        "shorts": shorts if style == "v3" else None,
        "deferred_short": deferred_short if style == "v3" else None,
        "deferred_long": deferred_long if style == "v2" else None,
        "budget_left": budget,
    }


def traceable(r):
    """The part of a step result that must be identical v1 vs v3(thr=0)."""
    return (
        tuple(sorted(r["scheduled"].items())),
        r["ntok"],
        r["prefills"],
        r["decodes"],
        r["deferred"],
    )


def impure(r):
    """v3 purity: a step may hold several LONGs (<= cap, and then no SHORT), or
    several SHORTs (and then no LONG), but never a mix and never >cap LONGs."""
    return r["prefills"] >= 2 or (r["prefills"] >= 1 and r["shorts"] >= 1)


def run_until(ns, style, cap, budget, thr_llm, running, waiting, limit=400,
              observe=None):
    """Drive steps until every prompt is fully computed.

    Returns (trace, stats): trace is the per-step decision trace (+final
    frontier), stats accumulates the invariants we check over whole runs.
    `observe(r)` can assert per-step properties and raise.
    """
    trace = []
    st = {"steps": 0, "max_pre": 0, "max_shorts": 0, "impure": 0, "empty": 0,
          "total_tok": 0, "deferred": 0, "deferred_short": 0, "min_dec": None}
    while st["steps"] < limit:
        n_elig = len(running) + len(waiting)
        if not n_elig:
            break
        r = step(ns, running, waiting, budget, thr_llm, cap, max(1, n_elig), style)
        st["steps"] += 1
        st["max_pre"] = max(st["max_pre"], r["prefills"])
        st["min_dec"] = r["decodes"] if st["min_dec"] is None else min(st["min_dec"], r["decodes"])
        st["empty"] += 1 if r["ntok"] == 0 else 0
        st["total_tok"] += r["ntok"]
        st["deferred"] += r["deferred"]
        if style == "v3":
            st["max_shorts"] = max(st["max_shorts"], r["shorts"])
            st["impure"] += 1 if impure(r) else 0
            st["deferred_short"] += r["deferred_short"]
        trace.append(traceable(r))
        if observe is not None:
            observe(r)
        if all(q.num_computed_tokens >= q.num_prompt_tokens for q in running) and not waiting:
            break
    trace.append(sorted((q.request_id, q.num_computed_tokens) for q in running))
    return trace, st


def check(cond, label):
    CHECKS[0] += 1
    print("   %s  %s" % ("ok  " if cond else "FAIL", label))
    if not cond:
        raise AssertionError(label)


def regression(name, fn, cap="1"):
    """Run fn(ns, style, cap) under v1 and under v3 with thr=0; traces must match."""
    t1 = fn(load(mkpartialsched, cap), "v1", int(cap or 0))
    t3 = fn(load(mkpartialsched3, cap, 0), "v3", int(cap or 0))
    check(t1 == t3, "regression thr=0 == v1: %s" % name)
    return t1


def main():
    print("== 1. static class + pending invariant (thr=1024) ==")
    ns3 = load(mkpartialsched3, "1", 1024)
    is_short, pending = ns3["_q4_pp_is_short"], ns3["_q4_prefill_pending"]
    check(is_short(Req("s", 1023)), "prompt 1023 < longthr 1024 -> SHORT")
    check(not is_short(Req("l", 1024)), "prompt 1024 -> LONG (strictly-below rule)")
    check(not is_short(Req("L", 200_000, computed=199_500)),
          "200K with a 500-token TAIL is STILL LONG: static class, no tail escape")
    check(is_short(Req("s2", 1000, computed=999)),
          "a 1K request is still SHORT on its final chunk (harmless class, consistent)")
    check(not is_short(Req("p", 200_000, computed=0, outputs=7)),
          "preempted 200K (computed reset to 0) keeps its LONG class")
    check(is_short(Req("d", 11)) and not is_short(Req("L", 120_000, computed=119_999)),
          "thr=1024: 11-token prompt SHORT, and a 120K with ONE token left still LONG")
    ns0 = load(mkpartialsched3, "1", 0)
    check(not ns0["_q4_pp_is_short"](Req("s", 11)),
          "thr=0: even an 11-token prompt is LONG -> everything is metered (v1 semantics)")
    ns2 = load(mkpartialsched2, "1", 1024)
    check(ns2["_q4_prefill_capped"](Req("L", 200_000, computed=199_500), 199_500) is False,
          "v2 called that SAME tail uncapped -> the escape that killed the 200K needle (fact 2)")
    check(pending(Req("x", 120_000, 50_000), 50_000), "mid-prompt -> pending")
    check(pending(Req("t", 120_000, 119_999), 119_999), "final prefill chunk -> pending (metered)")
    check(not pending(Req("d", 120_000, computed=120_000, outputs=1), 120_000),
          "decoding (num_tokens=prompt+outputs>computed) -> NOT pending")
    check(not pending(Req("a", 120_000, computed=120_001, outputs=1, placeholders=1), 120_001),
          "async-scheduling placeholder overrun -> NOT pending")
    check(not pending(Req("m", 120_000, computed=120_000, outputs=1, spec=1), 120_000),
          "MTP spec tokens sit above the frontier -> NOT pending")
    check(not pending(Req("n", 120_000, 0), -1), "num_computed_tokens < 0 guard")
    check(pending(Req("r", 120_000, computed=0, outputs=5), 0),
          "preempted request re-prefills -> pending (metered as its static class)")

    print("== 2. thr=0 degeneracy: v3 gate == v1 gate ==")
    v1, v3 = load(mkpartialsched, "3"), load(mkpartialsched3, "3", 0)
    g1, g3 = v1["_q4_partial_prefill_gate"], v3["_q4_partial_prefill_gate"]
    same, total = 0, 0
    for capv in (1, 2, 3):
        for pv in range(capv + 2):
            for prompt in (11, 70, 1_000, 1_023, 1_024, 120_000, 200_000):
                for nct in (0, 5, 69, 70, 119_999, 120_000, 199_500, 200_000):
                    r = Req("b", prompt, computed=nct)
                    total += 1
                    if g1(capv, pv, r, nct) == g3(capv, pv, 0, r, nct):
                        same += 1
    check(same == total,
          "thr=0 (shorts pinned at 0 by the count sites): v3 gate == v1 gate on all %d combos" % total)

    print("== 3. regression: every v1 scenario, thr=0 -> identical v3 trace ==")

    def two_120k(ns, style, cap):
        running, waiting = [], [Req("A", 120_000), Req("B", 120_000)]
        tr, st = run_until(ns, style, cap, 16_384, 8_192, running, waiting)
        return tr, st["max_pre"], st["empty"], st["steps"]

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
        return [traceable(r), sorted(d.request_id for d in decs if d.request_id in r["scheduled"])]

    regression("200K-mid + 24 decodes + 2 waiting prefills", long_plus_decodes)

    def thr_interplay(ns, style, cap):
        out = []
        for thr, n_elig in ((4096, 2), (4096, 1), (0, 2)):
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
                d.num_computed_tokens -= 1  # rejection rollback (scheduler.py:2126)
            flips += 1 if naive(d) else 0
        out.append((counted, flips, d.num_computed_tokens, d.num_tokens))
        return out

    regression("20 MTP decode steps with rejections", mtp_decodes)

    print("== 3b. thr=0: the SHORT counter stays pinned at 0 ==")
    tr, st = run_until(
        load(mkpartialsched3, "1", 0), "v3", 1, 16_384, 8_192,
        [], [Req("A", 120_000), Req("B", 120_000)],
    )
    check(st["max_shorts"] == 0 and st["max_pre"] == 1 and st["impure"] == 0
          and st["steps"] == 30,
          "thr=0 two 120K cap=1: %d steps, max long-per-step %d, shorts always 0 -> "
          "the gate never saw a short and is exactly v1's prefills>=cap" % (st["steps"], st["max_pre"]))

    print("== 4. thr=1024: four 11-token prompts share ONE step ==")
    ns = load(mkpartialsched3, "1", 1024)
    running, waiting = [], [Req("A", 11), Req("B", 11), Req("C", 11), Req("D", 11)]
    r = step(ns, running, waiting, 16_384, 0, 1, 4, "v3")
    check(r["scheduled"] == {"A": 11, "B": 11, "C": 11, "D": 11},
          "all four admitted in one step: %s" % r["scheduled"])
    check(r["prefills"] == 0 and r["shorts"] == 4 and r["deferred"] == 0,
          "prefills=0 shorts=4 deferred=0 (the 106.6 tok/s N=4 shape, fact 1's fix)")
    # what v1 cap=1 did to the same shape: the 62 tok/s N=4 collapse (fact 1);
    # fresh copies, the v3 step above already admitted and advanced these
    run_v1, wait_v1 = [], [Req("A", 11), Req("B", 11), Req("C", 11), Req("D", 11)]
    rv1 = step(load(mkpartialsched, "1"), run_v1, wait_v1, 16_384, 0, 1, 4, "v1")
    check(rv1["deferred"] == 3 and len(rv1["scheduled"]) == 1,
          "v1 cap=1 serializes them: 3 deferred, 1 admitted -> why N=4 fell to 62 tok/s")

    print("== 5. thr=1024 purity: short needles wait behind a 200K, ride after it ==")
    ns = load(mkpartialsched3, "1", 1024)
    running, waiting = [Req("A", 200_000, computed=183_616)], [Req("n1", 1000), Req("n2", 1069)]
    r1 = step(ns, running, waiting, 16_384, 8_192, 1, 3, "v3")
    check(r1["scheduled"] == {"A": 8_192} and r1["prefills"] == 1 and r1["deferred"] == 2
          and r1["deferred_short"] == 1 and r1["shorts"] == 0,
          "step1: the 200K's chunk makes the step long-only; the 1000-short and the "
          "1069-long-by-static needles are BOTH deferred: %s" % r1)
    r2 = step(ns, running, waiting, 16_384, 8_192, 1, 3, "v3")
    check(r2["scheduled"] == {"A": 8_192} and r2["prefills"] == 1 and r2["deferred"] == 2,
          "step2: still waiting behind the long (its prompt is not done yet)")
    check(all(q.num_computed_tokens == 200_000 for q in running if q.request_id == "A"),
          "the 200K's prompt just finished at the end of step2")
    r3 = step(ns, running, waiting, 16_384, 8_192, 1, 3, "v3")
    check(r3["scheduled"] == {"n1": 1000} and r3["shorts"] == 1 and r3["prefills"] == 0
          and r3["deferred"] == 1 and r3["deferred_short"] == 0,
          "step3 (the step after the 200K finishes): the short needle n1 is ADMITTED; "
          "the long needle n2 yields to keep the step pure: %s" % r3["scheduled"])
    r4 = step(ns, running, waiting, 16_384, 8_192, 1, 3, "v3")
    check(r4["scheduled"] == {"n2": 1069} and r4["prefills"] == 1 and r4["deferred"] == 0,
          "step4: n2 admitted once the step is empty again")
    check(len(waiting) == 0, "no needle lost; queue drained, deferrals were skips, not rejections")

    print("== 6. the v2 tail-escape killer: 200K@193000 || 44K(remaining 700) ==")
    # v2: the 44K's 700-token tail is SHORT (remaining < 1024) -> it shares the
    # step with a 200K chunk.  This is exactly what failed the needle.
    ns2 = load(mkpartialsched2, "1", 1024)
    running, waiting = [Req("A", 200_000, computed=193_000)], [Req("B", 44_000, computed=43_300)]
    r2 = step(ns2, running, waiting, 16_384, 1_024, 1, 2, "v2")
    check(r2["scheduled"] == {"A": 1_024, "B": 700} and r2["deferred"] == 0,
          "v2 reproduces the killer step: long 200K chunk + unmetered 44K tail in ONE step: %s" % r2["scheduled"])
    # v3: 44K is STATIC long -> never shares a step with the 200K
    ns = load(mkpartialsched3, "1", 1024)
    running, waiting = [Req("A", 200_000, computed=193_000)], [Req("B", 44_000, computed=43_300)]
    r3 = step(ns, running, waiting, 16_384, 1_024, 1, 2, "v3")
    check(r3["scheduled"] == {"A": 1_024} and r3["deferred"] == 1 and r3["deferred_short"] == 0
          and r3["shorts"] == 0,
          "v3 defers the 44K: its TOTAL prompt is long even though 700 remain")
    # ... and a full run to completion (chunked at 256): ~31 steps, pure throughout
    running, waiting = [Req("A", 200_000, computed=193_000)], [Req("B", 44_000, computed=43_300)]
    tr, st = run_until(ns, "v3", 1, 1_024, 256, running, waiting)
    fin = {q.request_id: q.num_computed_tokens for q in running}
    check(st["steps"] == 31 and fin == {"A": 200_000, "B": 44_000},
          "run to completion: %d steps, both prompts fully computed: %s" % (st["steps"], fin))
    check(st["max_pre"] == 1 and st["impure"] == 0 and st["empty"] == 0,
          "max long-per-step == 1, zero impure steps, zero empty steps over the whole run")
    check(st["deferred"] >= 28, "the 44K's tail was gated on %d steps while the 200K ran" % st["deferred"])

    print("== 7. two 44K never share a step; eight 1K needles all share one ==")
    ns = load(mkpartialsched3, "1", 1024)
    running, waiting = [], [Req("A", 44_000), Req("B", 44_000)]

    def one_at_a_time(r):
        if len(r["scheduled"]) > 1:
            raise AssertionError("two 44K prefills shared one step: %s" % r["scheduled"])

    tr, st = run_until(ns, "v3", 1, 16_384, 8_192, running, waiting, observe=one_at_a_time)
    fin = {q.request_id: q.num_computed_tokens for q in running}
    check(st["steps"] == 12 and fin == {"A": 44_000, "B": 44_000},
          "serialized 6+6 steps of 8192, both complete: %s" % fin)
    check(st["max_pre"] == 1 and st["impure"] == 0 and st["empty"] == 0 and st["deferred"] == 6,
          "never shared, never empty, B deferred on all 6 of A's steps")

    ns = load(mkpartialsched3, "1", 1024)
    running, waiting = [], [Req("n%d" % i, 1_000) for i in range(8)]
    tr, st = run_until(ns, "v3", 1, 16_384, 0, running, waiting)
    fin = {q.request_id: q.num_computed_tokens for q in running}
    check(st["steps"] == 1 and all(v == 1_000 for v in fin.values()) and len(fin) == 8,
          "eight 1K needles: ONE step, all eight prompts fully computed")
    r0 = tr[0]
    check(r0[2] == 0 and r0[4] == 0,
          "that step spent no long slots and deferred nothing (prefills=%s deferred=%s)" % (r0[2], r0[4]))

    print("== 8. starvation, FCFS and decode concurrency under the purity rule ==")
    ns = load(mkpartialsched3, "1", 1024)
    # (a) an unschedulable running prefill does NOT spend a slot
    running, waiting = [Req("A", 120_000, computed=120_000, outputs=0)], [Req("B", 120_000)]
    r = step(ns, running, waiting, 8_192, 8_192, 1, 2, "v3")
    check(r["prefills"] == 1 and r["scheduled"].get("B") == 8_192 and r["deferred"] == 0,
          "stuck running prefill does not spend the long slot: %s" % r)
    # (b) 12 steps where the CAP (not the budget) defers the second long
    ns = load(mkpartialsched3, "1", 1024)
    running, waiting = [Req("A", 120_000, computed=8_192)], [Req("B", 120_000)]
    empty_steps = capped_steps = budget_left_steps = 0
    for _ in range(12):
        r = step(ns, running, waiting, 16_384, 8_192, 1, 2, "v3")
        empty_steps += 1 if r["ntok"] == 0 else 0
        capped_steps += 1 if r["deferred"] and r["budget_left"] >= 8_192 else 0
        budget_left_steps += 1 if r["budget_left"] >= 8_192 else 0
    check(budget_left_steps == 12 and capped_steps == 12 and empty_steps == 0,
          "budget had room 12/12, the purity rule deferred B 12/12, A's chunk ran every step")
    # (c) a deferred request keeps its FCFS position
    ns = load(mkpartialsched3, "1", 1024)
    running, waiting = [Req("A", 120_000, computed=114_688)], [Req("B", 120_000), Req("C", 120_000)]
    r1 = step(ns, running, waiting, 16_384, 8_192, 1, 3, "v3")
    check(r1["scheduled"] == {"A": 5_312} and r1["deferred"] == 2,
          "A's last 5312-token chunk runs (still LONG: static class)")
    check([q.request_id for q in waiting] == ["B", "C"],
          "both deferrals re-queued in order: %s" % [q.request_id for q in waiting])
    r2 = step(ns, running, waiting, 16_384, 8_192, 1, 3, "v3")
    check(r2["scheduled"] == {"B": 8_192},
          "B is admitted first the step A's prompt is done: FCFS kept, no reorder")
    # (d) 24 decodes keep their slots in every step of the richest mix
    ns = load(mkpartialsched3, "1", 1024)
    pre = Req("A", 200_000, computed=65_536)
    decs = [Req("d%d" % i, 5_000, computed=5_099 + i, outputs=100 + i) for i in range(24)]
    running, waiting = [pre] + decs, [Req("B", 120_000), Req("C", 1_000)]
    dec_ok = [0]

    def decodes_run(r):
        if r["decodes"] != 24:
            raise AssertionError("decode concurrency broken: ndec=%d" % r["decodes"])
        dec_ok[0] += 1

    tr, st = run_until(ns, "v3", 1, 16_384, 8_192, running, waiting, limit=6, observe=decodes_run)
    check(st["steps"] == 6 and dec_ok[0] == 6 and st["min_dec"] == 24,
          "all 24 decodes scheduled in every one of the 6 steps (min ndec=%s)" % st["min_dec"])
    check(st["max_pre"] == 1 and st["impure"] == 0 and st["empty"] == 0,
          "and every one of those steps stayed pure (long A only, B and C deferred)")
    check(st["deferred_short"] == 6,
          "the 1K needle was deferred all 6 steps -- purity, and A still finishes on time")

    print("== 9. env gates: unset / junk / 0 / negative on both knobs ==")
    err = io.StringIO()
    old = sys.stderr
    sys.stderr = err
    try:
        for cap_env, thr_env, want_cap, want_thr in (
            (None, None, 0, 0),
            ("0", "0", 0, 0),
            ("off", "junk", 0, 0),
            ("-1", "-5", 0, 0),
            (None, "1024", 0, 1024),
            ("junk", None, 0, 0),
        ):
            for key, val in (("Q4_MAX_PARTIAL_PREFILLS", cap_env),
                             ("Q4_PP_LONG_TOKENS", thr_env)):
                if val is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = val
            fresh = load(mkpartialsched3)  # nothing frozen: the helper reads env
            got_cap = fresh["_q4_partial_prefill_limit"]()
            got_thr = fresh["_q4_partial_prefill_long_threshold"]()
            check(got_cap == want_cap and got_thr == want_thr,
                  "cap_env=%r thr_env=%r -> cap=%d thr=%d" % (cap_env, thr_env, got_cap, got_thr))
            if got_cap == 0:
                running, waiting = [], [Req("A", 120_000), Req("B", 120_000)]
                tr, st = run_until(fresh, "v3", got_cap, 16_384, 8_192, running, waiting)
                check(st["max_pre"] == 2 and st["deferred"] == 0 and st["empty"] == 0,
                      "cap off: gate inert, upstream npre=2 reproduced (%d steps)" % st["steps"])
        os.environ["Q4_MAX_PARTIAL_PREFILLS"] = "1"
        os.environ["Q4_PP_LONG_TOKENS"] = "1024"
        fresh = load(mkpartialsched3)
        fresh["_q4_partial_prefill_limit"]()  # site A first-call, emits the GATE line
        short = Req("s", 1_000)
        longr = Req("L", 200_000, computed=199_000)
        check(fresh["_q4_partial_prefill_gate"](1, 0, 0, short, 0) is False
              and fresh["_q4_partial_prefill_gate"](1, 1, 0, short, 0) is True,
              "env-read knobs drive the gate: short admits on an empty step, waits on a long one")
        check(fresh["_q4_partial_prefill_gate"](1, 0, 1, longr, 199_000) is True,
              "env-read: the 200K's 1000-token tail cannot join a short-only step (static LONG)")
    finally:
        os.environ.pop("Q4_MAX_PARTIAL_PREFILLS", None)
        os.environ.pop("Q4_PP_LONG_TOKENS", None)
        sys.stderr = old
    lines = err.getvalue().split(NL)
    # _q4_pp_note renders "Q4PP <kind> step=<n> <detail> t=<epoch>"
    check(any("Q4PP GATE step=0 env=0 cap=0 longthr=0 short_below=none" in l for l in lines),
          "Q4PP GATE env=0 line still emitted (unset and explicit 0)")
    check(any("Q4PP GATE step=0 env=off cap=0 longthr=0 short_below=none" in l for l in lines),
          "junk env reads as off but is still announced")
    check(any("Q4PP GATE step=0 env=1 cap=1 longthr=1024 short_below=prompt" in l for l in lines),
          "GATE announces env, cap, longthr and the static short rule once at first use")
    check(not any(l.startswith("Q4PP STEP") for l in lines),
          "no STEP line while the meter is off (cap<=0: site F skips the report)")

    print("== 10. STEP report line: nshort=/longthr= present, getattr-safe, rate-limited ==")
    ns = load(mkpartialsched3, "1", 1024)
    # deliberately NO kv_holding_waiting / _inflight_prefills / skipped_waiting:
    # the getattr form must not raise and must still emit (this build lacks them).
    sched = types.SimpleNamespace(running=[1, 2, 3], waiting=[4, 5])
    err = io.StringIO()
    sys.stderr = err
    try:
        for _ in range(1000):
            ns["_q4_partial_prefill_report"](sched, 1, 1, 24, 2, 3, 1, 8_192, 9_050)
    finally:
        sys.stderr = old
    lines = [x for x in err.getvalue().split(NL) if x.startswith("Q4PP STEP")]
    budget_lines = 1000 // ns["_Q4_PP_MIN_GAP"] + 1000 // ns["_Q4_PP_EVERY"] + 2
    check(0 < len(lines) <= budget_lines,
          "1000 capped steps -> %d counter lines (cap %d), missing attrs survived" % (len(lines), budget_lines))
    pat = (r"Q4PP STEP step=\d+ cap=1 npre=1 ndec=24 nshort=2 deferred=3 "
           r"deferred_short=1 longthr=1024 ntok=9050 budget_left=8192 "
           r"running=3 waiting=2 inflight_pre=0 t=\d+$")
    check(re.fullmatch(pat, lines[0]) is not None,
          "line has the announced field order incl. nshort= and longthr=: %s" % lines[0])
    step_of = lambda s: int(s.split("step=")[1].split()[0])
    check(step_of(lines[0]) == 1, "heartbeat line at step 1")
    gaps = [step_of(b) - step_of(a) for a, b in zip(lines, lines[1:])]
    check(gaps and all(g >= ns["_Q4_PP_MIN_GAP"] for g in gaps),
          "consecutive lines never closer than %d steps -> never one line per step" % ns["_Q4_PP_MIN_GAP"])

    print("ALL CHECKS PASSED  (%d checks)" % CHECKS[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
