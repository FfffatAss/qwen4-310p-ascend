#!/usr/bin/env python3
"""CPU-only logic test for the Q4 partial-prefill cap (no torch, no vllm).

It exec()s the *actual* helper text that mkpartialsched.py appends to
scheduler.py, then drives a small model of the two scheduling loops (RUNNING
chunk loop, scheduler.py:658-887; WAITING admission loop, scheduler.py:912-1389)
plus `_update_after_schedule` (scheduler.py:1627-1636) and the sampled-token
append (`_update_request_with_output`, scheduler.py:2493), and asserts:

  1. `_q4_prefill_pending` separates prefill from decode under MTP spec tokens,
     async-scheduling output placeholders, rejections and invalid-block
     recompute -- and that the tempting `num_tokens`-based form would NOT;
  2. at most `Q4_MAX_PARTIAL_PREFILLS` still-prefilling requests take a chunk in
     one step, for every mix of long/short prefills;
  3. decode is never deferred by the cap;
  4. deferring never empties a step (no starvation): when the gate fires, that
     same step already carries a committed prefill chunk;
  5. with the cap off (env unset/0/junk) the old npre=2 behaviour is reproduced;
  6. the Q4PP counter line is rate-limited, never one per step.

Run:  python -I test_partialsched_logic.py
"""
import io
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mkpartialsched  # noqa: E402

DEVNULL = "NUL" if os.name == "nt" else "/dev/null"
NL = chr(10)


def load(env_value=None):
    """Fresh namespace with the real patch helpers; env frozen at env_value."""
    src = mkpartialsched.HELPER.replace("@@PATH@@", repr(DEVNULL))
    ns = {}
    exec(compile(src, "q4_partial_prefill_helpers", "exec"), ns)
    if env_value is not None:
        # stand in for the one-time env read (no subprocess, no torch)
        ns["_Q4_PP_LIMIT"] = int(env_value)
    return ns


class Req:
    """The subset of vllm.v1.request.Request the cap reads (request.py:143,184,201)."""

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


def step(ns, running, waiting, budget, threshold, cap, n_eligible):
    """One scheduling step, mirroring loop order and the six patched sites."""
    gate, pending = ns["_q4_partial_prefill_gate"], ns["_q4_prefill_pending"]
    prefills = decodes = deferred = 0
    scheduled, admitted, decode_ids = {}, [], set()
    # scheduler.py:645-649: long_prefill_token_threshold is a token-budget
    # starvation guard and is zeroed when only one request is eligible.
    threshold = threshold if n_eligible > 1 else 0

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
        if gate(cap, prefills, request, request.num_computed_tokens):  # site B
            deferred += 1
            continue
        scheduled[request.request_id] = num_new
        budget -= num_new
        if pending(request, request.num_computed_tokens):  # site C
            prefills += 1
        else:
            decodes += 1
            decode_ids.add(request.request_id)

    # ---- WAITING requests next (scheduler.py:912-1389)
    # The real loop pops from the queue (admit), or parks the popped item via
    # skip_request() and re-prepends the parked ones at the head at the end of
    # the pass (scheduler.py:904-910, 1391-1395); items never reached stay in the
    # queue in order.
    queue, parked = list(waiting), []
    del waiting[:]
    for idx, request in enumerate(queue):
        if budget <= 0:
            waiting.extend(queue[idx:])  # `while token_budget > 0` exits
            break
        if gate(cap, prefills, request, request.num_computed_tokens):  # site D
            deferred += 1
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
        if pending(request, num_computed):  # site E
            prefills += 1
        else:
            decodes += 1
            decode_ids.add(request.request_id)
    for request in reversed(parked):  # prepend_requests(): head of the queue, order kept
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
        "npre": len(scheduled),
        "prefills": prefills,
        "decodes": decodes,
        "deferred": deferred,
        "budget_left": budget,
    }


def check(cond, label):
    print("   %s  %s" % ("ok  " if cond else "FAIL", label))
    if not cond:
        raise AssertionError(label)


def run_until_prefills_done(ns, cap, budget, threshold, running, waiting, limit=400):
    """Drive steps until every prompt is fully computed. Returns step stats."""
    steps, max_pre, empty, total_tok = 0, 0, 0, 0
    while steps < limit:
        n_elig = len(running) + len(waiting)
        if not n_elig:
            break
        r = step(ns, running, waiting, budget, threshold, cap, max(1, n_elig))
        steps += 1
        max_pre = max(max_pre, r["prefills"])
        empty += 1 if r["ntok"] == 0 else 0
        total_tok += r["ntok"]
        if all(q.num_computed_tokens >= q.num_prompt_tokens for q in running) and not waiting:
            break
    return steps, max_pre, empty, total_tok


def main():
    print("== 1. the predicate: what separates prefill from decode ==")
    ns = load("1")
    pending = ns["_q4_prefill_pending"]
    long_p = Req("long", 120_000, 50_000)
    last_chunk = Req("tail", 120_000, computed=119_999)
    # vLLM decode invariant: the last sampled token is appended but not yet
    # computed, so num_computed_tokens == num_tokens - 1 for a decoding request.
    dec_sync = Req("dec", 120_000, computed=120_000, outputs=1)
    dec_mtp = Req("decM", 120_000, computed=120_000, outputs=1, spec=1)
    dec_async = Req("decA", 120_000, computed=120_001, outputs=1, placeholders=1)
    dec_rej = Req("decR", 120_000, computed=120_000, outputs=1, spec=0)
    resumed = Req("preempt", 120_000, computed=0, outputs=5)
    recompute = Req("kvbad", 120_000, computed=119_000)  # hit lost, prompt left
    check(pending(long_p, long_p.num_computed_tokens), "mid-prompt chunk -> prefill")
    check(pending(last_chunk, 119_999), "final prefill chunk -> prefill (it runs prompt)")
    for r in (dec_sync, dec_async, dec_mtp, dec_rej):
        check(not pending(r, r.num_computed_tokens), "%s -> decode, not counted" % r)
    check(pending(resumed, 0), "preempted request (num_computed=0) -> prefill")
    check(pending(recompute, 119_000), "invalid-block recompute -> prefill")
    # A decode request's `num_tokens` moves with every sampled token and with
    # every rejected draft, so a num_tokens-relative test is a moving target;
    # `num_prompt_tokens` never moves after admission, so the prompt-relative
    # test cannot drift into counting decode work.
    naive = lambda r: r.num_tokens > r.num_computed_tokens
    check(
        all(naive(r) for r in (dec_sync, dec_mtp, dec_rej)),
        "a num_tokens-relative test calls EVERY decoding request a partial prefill "
        "(while decoding, computed == num_tokens - 1); the prompt-relative one does not",
    )
    ns2 = load("1")
    running, waiting = [Req("d", 5_000, computed=5_000, outputs=1)], []
    flips, counted = 0, 0
    for _ in range(20):  # 20 MTP decode steps, half of them with a rejected draft
        r = step(ns2, running, waiting, budget=64, threshold=64, cap=1, n_eligible=1)
        counted += r["prefills"]
        d = running[0]
        if _ % 2:
            d.num_computed_tokens -= 1  # rejection rollback (scheduler.py:2126)
        flips += 1 if naive(d) else 0
    check(counted == 0, "20 MTP decode steps: the cap never counted one as prefill")
    check(flips > 0, "the same steps flip a num_tokens-relative test: %d/20" % flips)

    print("== 2. case: one long prefill alone ==")
    for cap in (1, 2):
        ns = load("1")
        c = cap
        running, waiting = [], [Req("A", 200_000)]
        r = step(ns, running, waiting, budget=16_384, threshold=8_192, cap=c, n_eligible=1)
        check(
            r["prefills"] == 1 and r["ntok"] == 16_384 and r["deferred"] == 0,
            "cap=%d: sole 200K prefill takes the whole budget (threshold zeroed at "
            "n_eligible=1), deferred=0 -> %s" % (c, r),
        )

    print("== 3. case: one long prefill + N decodes (decode never capped) ==")
    ns = load("1")
    cap = ns["_q4_partial_prefill_limit"]()
    prefill = Req("A", 200_000, computed=65_536)
    # decode invariant: computed == prompt + outputs - 1
    decs = [Req("d%d" % i, 5_000, computed=5_099 + i, outputs=100 + i) for i in range(24)]
    running, waiting = [prefill] + decs, [Req("B", 120_000), Req("C", 44_000)]
    r = step(ns, running, waiting, budget=16_384, threshold=8_192, cap=cap, n_eligible=4)
    check(r["prefills"] <= cap, "npre=%d <= cap=%d" % (r["prefills"], cap))
    check(r["decodes"] == 24, "all 24 decode requests scheduled (ndec=%d)" % r["decodes"])
    check(r["deferred"] == 2, "both waiting prefills deferred this step")
    check(r["ntok"] > 0, "step made progress: ntok=%d" % r["ntok"])
    check(
        all(d.request_id in r["scheduled"] for d in decs),
        "no decode request dropped from num_scheduled_tokens",
    )

    print("== 4. case: two long prefills (the 120K||120K corruption) ==")
    for cap in (0, 1):
        ns = load(str(cap))
        got_cap = ns["_q4_partial_prefill_limit"]()
        # budget 16384 > threshold 8192 so a step CAN hold two 8192-token chunks:
        # the only thing that stops the second one is the cap.
        running, waiting = [], [Req("A", 120_000), Req("B", 120_000)]
        steps, max_pre, empty, total = run_until_prefills_done(ns, got_cap, 16_384, 8_192, running, waiting)
        tag = "cap=%d" % got_cap
        want_pre = got_cap if got_cap else 2  # cap off == upstream: two per step
        check(max_pre == want_pre, "%s: max prefills in any step = %d (want %d)" % (tag, max_pre, want_pre))
        check(empty == 0, "%s: no empty step while work remained" % tag)
        check(total == 240_000, "%s: 240000 prompt tokens computed, %d steps" % (tag, steps))
        if got_cap == 0:
            check(max_pre == 2 and steps == 15, "%s: upstream shares steps -> %d steps" % (tag, steps))
        else:
            check(max_pre == 1 and steps == 30, "%s: serialized -> %d steps, npre always 1" % (tag, steps))
            check(
                all(q.num_computed_tokens >= q.num_prompt_tokens for q in running) and len(running) == 2,
                "%s: both 120K prefills completed" % tag,
            )

    print("== 5. case: one long + one short prefill in one step ==")
    for cap in (0, 1, 2):
        ns = load(str(cap))
        lim = ns["_q4_partial_prefill_limit"]()
        running, waiting = [Req("A", 120_000, computed=8_192)], [Req("short", 70)]
        r = step(ns, running, waiting, budget=16_384, threshold=8_192, cap=lim, n_eligible=2)
        if cap == 0:
            check(
                r["prefills"] == 2 and r["deferred"] == 0,
                "cap off: upstream npre=2 (70-token short prefill joins) -> %s" % r["scheduled"],
            )
        elif lim == 1:
            check(
                r["prefills"] == 1 and r["deferred"] == 1 and "short" not in r["scheduled"],
                "cap=1: npre=1, the 70-token prefill is deferred (slower but safe)",
            )
        else:
            check(
                r["prefills"] == 2 and r["deferred"] == 0 and r["scheduled"].get("short") == 70,
                "cap=2: the harmless short prefill still joins (npre=2, ntok=70)",
            )

    print("== 6. case: long_prefill_token_threshold interplay ==")
    ns = load("1")
    cap = ns["_q4_partial_prefill_limit"]()
    for thr, n_elig, want in ((4096, 2, 4096), (4096, 1, 16_384), (0, 2, 16_384)):
        running, waiting = [Req("A", 120_000, computed=0)], []
        r = step(ns, running, waiting, budget=16_384, threshold=thr, cap=cap, n_eligible=n_elig)
        got = r["scheduled"].get("A")
        check(
            got == want and r["prefills"] == 1 and r["deferred"] == 0,
            "threshold=%d n_eligible=%d -> chunk=%d (want %d), npre=1, nothing deferred"
            % (thr, n_elig, got, want),
        )
    running, waiting = [Req("A", 120_000, computed=0)], [Req("B", 120_000, computed=0)]
    r = step(ns, running, waiting, budget=16_384, threshold=4096, cap=cap, n_eligible=2)
    check(
        r["prefills"] == 1 and r["scheduled"] == {"A": 4096} and r["deferred"] == 1,
        "threshold clips the chunk, the cap clips the count: %s" % r,
    )

    print("== 7. case: the cap cannot starve the engine ==")
    ns = load("1")
    cap = ns["_q4_partial_prefill_limit"]()
    # (a) the running prefill has nothing runnable this step (0 tokens): it must
    #     not spend the slot, so the waiting long prefill runs.
    stuck = Req("A", 120_000, computed=120_000, outputs=0)
    running, waiting = [stuck], [Req("B", 120_000)]
    r = step(ns, running, waiting, budget=8_192, threshold=8_192, cap=cap, n_eligible=2)
    check(
        r["prefills"] == 1 and r["scheduled"].get("B") == 8_192 and r["deferred"] == 0,
        "unschedulable running prefill does not spend the slot: %s" % r,
    )
    # (b) deferring is not rejecting: the request stays queued, and the next
    #     step admits it.
    ns = load("1")
    running, waiting = [Req("A", 120_000, computed=8_192)], [Req("B", 120_000)]
    # budget is deliberately big enough for both: the cap, not the budget, defers
    r1 = step(ns, running, waiting, budget=16_384, threshold=8_192, cap=cap, n_eligible=2)
    r2 = step(ns, running, waiting, budget=16_384, threshold=8_192, cap=cap, n_eligible=2)
    check(r1["deferred"] == 1 and len(waiting) == 1, "deferred request stays queued")
    check(r2["prefills"] == 1 and r2["ntok"] > 0, "next step still moves: ntok=%d" % r2["ntok"])
    check(waiting[0].request_id == "B", "queue head preserved (FCFS), no reorder")
    # (c) the only candidates are two long prefills and there is no decode at
    #     all. budget is 2x the chunk size, so B really is examined every step
    #     and is turned away by the CAP (not by the budget) -- and every step
    #     still runs A's chunk.
    ns = load("1")
    running, waiting = [Req("A", 120_000, computed=8_192)], [Req("B", 120_000)]
    empty_steps, capped_steps, budget_left_steps = 0, 0, 0
    for _ in range(12):  # < 14: A is still prefilling in every one of these steps
        r = step(ns, running, waiting, budget=16_384, threshold=8_192, cap=cap, n_eligible=2)
        empty_steps += 1 if r["ntok"] == 0 else 0
        capped_steps += 1 if r["deferred"] and r["budget_left"] >= 8_192 else 0
        budget_left_steps += 1 if r["budget_left"] >= 8_192 else 0
    check(budget_left_steps == 12, "budget always had room for a second chunk (12/12)")
    check(capped_steps == 12, "so the cap, not the budget, deferred B in 12/12 steps")
    check(empty_steps == 0, "and every one of those steps still ran A's chunk")

    print("== 8. cap=2 admits two prefills but forbids a third ==")
    ns = load("2")
    cap = ns["_q4_partial_prefill_limit"]()
    running, waiting = [Req("A", 120_000, computed=8_192)], [Req("B", 60_000), Req("C", 44_000)]
    r = step(ns, running, waiting, budget=24_576, threshold=8_192, cap=cap, n_eligible=4)
    check(
        r["prefills"] == 2 and r["deferred"] == 1 and r["budget_left"] == 8_192 and "C" not in r["scheduled"],
        "cap=2 -> npre=2 with 8192 tokens of budget still free, third deferred: %s" % r,
    )

    print("== 9. env gate: unset / junk / 0 / negative all mean off ==")
    err = io.StringIO()
    old = sys.stderr
    sys.stderr = err
    try:
        for env, want in ((None, 0), ("0", 0), ("1", 1), ("3", 3), ("off", 0), ("-1", 0)):
            if env is None:
                os.environ.pop("Q4_MAX_PARTIAL_PREFILLS", None)
            else:
                os.environ["Q4_MAX_PARTIAL_PREFILLS"] = env
            fresh = load()  # _Q4_PP_LIMIT is None -> the helper reads the env
            got = fresh["_q4_partial_prefill_limit"]()
            check(got == want, "Q4_MAX_PARTIAL_PREFILLS=%r -> cap=%d" % (env, got))
    finally:
        os.environ.pop("Q4_MAX_PARTIAL_PREFILLS", None)
        sys.stderr = old
    check("Q4PP GATE" in err.getvalue(), "gate state is announced once at first use")

    print("== 10. counter line is rate-limited, never one per step ==")
    ns = load("1")
    sched = types.SimpleNamespace(
        running=[1], waiting=[2], kv_holding_waiting=[], _inflight_prefills=set()
    )
    err = io.StringIO()
    sys.stderr = err
    try:
        for _ in range(1000):
            ns["_q4_partial_prefill_report"](sched, 1, 1, 8, 1, 0, 8_192)
    finally:
        sys.stderr = old
    lines = [x for x in err.getvalue().split(NL) if x.startswith("Q4PP STEP")]
    budget_lines = 1000 // ns["_Q4_PP_MIN_GAP"] + 1000 // ns["_Q4_PP_EVERY"] + 2
    check(0 < len(lines) <= budget_lines, "1000 capped steps -> %d counter lines (cap %d)" % (len(lines), budget_lines))
    check("npre=1" in lines[0] and "ndec=8" in lines[0], "line carries npre/ndec: %s" % lines[0])
    step_of = lambda s: int(s.split("step=")[1].split()[0])
    gaps = [step_of(b) - step_of(a) for a, b in zip(lines, lines[1:])]
    check(all(g >= ns["_Q4_PP_MIN_GAP"] for g in gaps), "consecutive lines never closer than %d steps: %s" % (ns["_Q4_PP_MIN_GAP"], gaps[:6]))

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
