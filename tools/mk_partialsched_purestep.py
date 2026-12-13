#!/usr/bin/env python3
"""Q4 partial-prefill cap generator -- PURE-STEPS variant (v3).

Copy of the validated mkpartialsched.py / mkpartialsched2.py with a new
classification rule and the SAME six anchors, the SAME insertion discipline
and the SAME guard pipeline.

Why.  On 8x310P3 with image vllm-ascend v0.32.0rc1-310p, serving
Qwen4-35B-A3B (hybrid GDN + QSA), two requests still inside their prefill in
the SAME scheduler step corrupt (120K||120K -> garbage answer, 200K||44K ->
engine dies).  Machine evidence that picked this variant:

  1. v1 (meter EVERY still-prefilling request, cap=1, BLOCKS=2600): every
     concurrency shape PASSes and correctness scores 16/16, but N=4 aggregate
     falls to 62 tok/s (TTFT 1.8-3.0 s) because four 11-token prompts are also
     serialized, and a canary can wait ~250 s behind one 200K prefill.
  2. v2 (meter by REMAINING prompt >= Q4_PP_LONG_TOKENS): N=4 recovers to
     106.6 tok/s, BUT the 200K needle FAILED in 200K||1K and 200K||44K --
     there only the 44K's <threshold-token TAIL was allowed to share a step.
     A long request's tail escaping metering re-opens the original bug: the
     trigger is "two partial prefills in one step", not the chunk size.
  3. Measured harmless: two very small partial prefills sharing a step
     (npre=2 ntok=70) scores 16/16, and four 11-token prompts share a step at
     the 106.6 tok/s rate.

What THIS variant enforces (pure steps, static classification).  A pending
request is SHORT iff its TOTAL prompt is below the threshold:

    _q4_pp_is_short(request) == (thr > 0 and request.num_prompt_tokens < thr)

Static on purpose (fact 2): the class NEVER changes mid-flight, so a 44K
request whose last 700 tokens dangle is still LONG and can never ride along
with a 200K chunk.  Per step we count LONG pending chunks
(`_q4_pp_prefills`), SHORT pending chunks (`_q4_pp_shorts`) and decodes (which
count in neither).  A candidate is gated exactly when admitting it would make
the step impure:

    LONG candidate : prefills >= cap  OR  shorts >= 1
    SHORT candidate: prefills >= 1

so a step carries either at most `cap` LONG prefill chunks, or any number of
SHORT ones (fact 3), never a mix.  With `Q4_PP_LONG_TOKENS <= 0` every
pending request is LONG and `_q4_pp_shorts` can never leave 0, so the rule is
bit-identical to the validated v1 patch (`prefills >= cap`); the test proves
the degeneracy scenario-for-scenario against v1.

Deferral stays "skip this step, never reject": RUNNING candidates use
`req_index += 1; continue` (site B), WAITING candidates use the built-in
`skip_request()` + end-of-pass prepend (site D).  Nothing is allocated for a
deferred request, so nothing can leak, and its queue position (FCFS) is kept.

Idiom (same as the rest of the campaign): module-level `_q4_*` helpers
appended at the END of the file, one env read per knob
(`Q4_MAX_PARTIAL_PREFILLS`, `Q4_PP_LONG_TOKENS`) via
`__import__("os").environ`, and every inserted statement inside an
`if _q4_...` gate, so with the env unset the patched file behaves
bit-identically.  The first schedule() call emits a one-time liveness line
`Q4PP GATE env=... cap=... longthr=... short_below=...`; the STEP report line
prints `cap= npre= ndec= nshort= deferred= deferred_short= longthr=` and
keeps the `getattr(scheduler, 'x', None) or ()` form: this v0.32.0rc1 build
has neither `kv_holding_waiting` nor `_inflight_prefills`, and the report sits
inside try/except, so a bare attribute access would silently kill EVERY
liveness line.

Guards applied before anything is written (copied verbatim from v1/v2):
  * every anchor must match exactly once, and whole-line (else SystemExit);
  * the patched source must `compile(text, path, "exec")`;
  * insert-only proof: difflib opcodes may only be `equal`/`insert`, and
    every original non-comment line must still appear verbatim;
  * every inserted line outside the appended helper block must lie inside an
    `if` whose test references `_q4_` (ast proof, continuations covered);
  * required gate/counter tokens (now incl. `_q4_pp_shorts` and
    `_q4_pp_deferred_short`) must appear in the inserted blocks;
  * module-level helper names and every `global` name must be bound;
  * inserted lines must stay <= 88 columns.

Usage (on the machine, image-identical source):

    docker cp <running-container>:/vllm-workspace/vllm/vllm/v1/core/sched/scheduler.py \
        /home/user/qwen4-port/partialsched3/scheduler.src.py
    python3 $P/q4fetch/mkpartialsched3.py --check \
        --src $P/partialsched3/scheduler.src.py
    python3 $P/q4fetch/mkpartialsched3.py \
        --src $P/partialsched3/scheduler.src.py
    # -> writes $P/partialsched3/scheduler.q4pp3.py, probe log path
    #    $P/q4_partial_prefill3.txt (baked in as _Q4_PP_LOG), and prints the row
    #    for the release mount table:
    #      /vllm-workspace/vllm/vllm/v1/core/sched/scheduler.py<TAB>/home/user/qwen4-port/partialsched3/scheduler.q4pp3.py
    # then: bash $P/checkmounts.sh $P/mounts19Xpp3.txt
    # and start with: Q4_MAX_PARTIAL_PREFILLS=1 Q4_PP_LONG_TOKENS=1024

The default --out/--log are DIFFERENT from v1/v2, so this variant never
overwrites the validated artifacts.  The generator writes nothing unless all
six anchors matched exactly once, the result compiles (the image is
python3.12, same as the parse check in checkmounts.sh), the diff is
insert-only, and every inserted line is inside an `if _q4_...` gate.
"""
import argparse
import ast
import difflib
import hashlib
import os
import re
import sys

P = "/home/user/qwen4-port"
# The file inside the image that a bind mount would shadow.
SRC = "/vllm-workspace/vllm/vllm/v1/core/sched/scheduler.py"
DEST = SRC
OUT = P + "/partialsched3/scheduler.q4pp3.py"
LOG = P + "/q4_partial_prefill3.txt"

# ------------------------------------------------------------------ helpers --
HELPER = "\n".join(
    [
        "",
        "",
        "# ==========================================================================",
        "# q4 partial-prefill meter, PURE-STEPS variant v3 (insert-only; env-",
        "# gated; OFF unless Q4_MAX_PARTIAL_PREFILLS >= 1).  A step is PURE when",
        "# it carries either at most Q4_MAX_PARTIAL_PREFILLS LONG still-prefilling",
        "# chunks, or any number of SHORT ones, never a mix: two partial prefills",
        "# in one step corrupt Qwen4-35B-A3B on 8x310P3 (120K||120K -> garbage",
        "# answer, 200K||44K -> engine dies), while small partial prefills sharing",
        "# a step were MEASURED harmless (npre=2 ntok=70 -> 16/16; four 11-token",
        "# prompts -> 106.6 tok/s).",
        "# Classification is STATIC: SHORT == TOTAL prompt length <",
        "# Q4_PP_LONG_TOKENS.  Deliberately NOT the REMAINING prompt (v2): a long",
        "# request's sub-threshold TAIL then escaped metering and shared a step",
        "# with another long prefill, and the 200K needle died again",
        "# (200K||1K and 200K||44K FAILED at threshold=1024).  A static class",
        "# cannot change mid-flight: once LONG, always LONG.",
        "# Pendingness stays prompt-based: num_prompt_tokens > num_computed_tokens,",
        "# read BEFORE _update_after_schedule advances num_computed_tokens.",
        "# With Q4_PP_LONG_TOKENS <= 0 nothing is short, `shorts` is pinned at 0,",
        "# and the rule degenerates to exactly the validated v1 patch (gate iff",
        "# prefills >= cap).  Decodes count in neither prefill counter.",
        "# ==========================================================================",
        "_Q4_PP_LOG = @@PATH@@",
        "_Q4_PP_LIMIT = None",
        "_Q4_PP_LONG_THRESHOLD = None",
        "_Q4_PP_STEPS = 0",
        "_Q4_PP_EMITTED_STEP = -(1 << 30)",
        # Heartbeat line every _Q4_PP_EVERY capped steps; a "the meter bit" line
        # at most every _Q4_PP_MIN_GAP steps.  Never one line per step.
        "_Q4_PP_EVERY = 256",
        "_Q4_PP_MIN_GAP = 32",
        "",
        "",
        "def _q4_pp_note(kind, detail):",
        '    """One probe line to the log file and to stderr (serve log captures)."""',
        "    global _Q4_PP_EMITTED_STEP",
        "    try:",
        "        import time as _q4_pp_time",
        "",
        '        line = "Q4PP %s step=%d %s t=%d" % (',
        "            kind, _Q4_PP_STEPS, detail, int(_q4_pp_time.time())",
        "        )",
        '        with open(_Q4_PP_LOG, "a") as _q4_pp_fh:',
        "            _q4_pp_fh.write(line + chr(10))",
        "        import sys as _q4_pp_sys",
        "",
        "        _Q4_PP_EMITTED_STEP = _Q4_PP_STEPS",
        "        _q4_pp_sys.stderr.write(line + chr(10))",
        "    except Exception:",
        "        pass",
        "",
        "",
        "def _q4_partial_prefill_limit():",
        '    """Cap for this process; 0 disables the patch. Env is read once.',
        "",
        "    The first call (from site A of the first schedule()) also resolves",
        "    the LONG threshold and emits the one-time GATE liveness line.",
        '    """',
        "    global _Q4_PP_LIMIT",
        "    if _Q4_PP_LIMIT is None:",
        '        _q4_pp_mode = __import__("os").environ.get(',
        '            "Q4_MAX_PARTIAL_PREFILLS", "0"',
        "        )",
        "        try:",
        "            _q4_pp_val = int(_q4_pp_mode)",
        "        except ValueError:",
        "            _q4_pp_val = 0",
        "        if _q4_pp_val < 1:",
        '            # A cap of 0 would forbid prefill forever; read it as "off".',
        "            _q4_pp_val = 0",
        "        _Q4_PP_LIMIT = _q4_pp_val",
        "        _q4_pp_thr0 = _q4_partial_prefill_long_threshold()",
        "        _q4_pp_note(",
        '            "GATE",',
        '            "env=%s cap=%d longthr=%d short_below=%s"',
        "            % (",
        "                _q4_pp_mode,",
        "                _Q4_PP_LIMIT,",
        "                _q4_pp_thr0,",
        '                "prompt" if _q4_pp_thr0 > 0 else "none",',
        "            ),",
        "        )",
        "    return _Q4_PP_LIMIT",
        "",
        "",
        "def _q4_partial_prefill_long_threshold():",
        '    """TOTAL prompt tokens strictly BELOW this are SHORT; 0 == none.',
        "",
        "    0 (default, unset, junk or negative) classifies every pending",
        "    request as LONG, and the step rule is then exactly the validated v1",
        "    cap.  Env is read once, cached the same way as the limit.",
        '    """',
        "    global _Q4_PP_LONG_THRESHOLD",
        "    if _Q4_PP_LONG_THRESHOLD is None:",
        '        _q4_thr_raw = __import__("os").environ.get(',
        '            "Q4_PP_LONG_TOKENS", "0"',
        "        )",
        "        try:",
        "            _q4_thr = int(_q4_thr_raw)",
        "        except ValueError:",
        "            _q4_thr = 0",
        "        if _q4_thr < 0:",
        '            # A negative threshold would make nothing short; read as 0.',
        "            _q4_thr = 0",
        "        _Q4_PP_LONG_THRESHOLD = _q4_thr",
        "    return _Q4_PP_LONG_THRESHOLD",
        "",
        "",
        "def _q4_partial_prefill_enabled():",
        "    return _q4_partial_prefill_limit() > 0",
        "",
        "",
        "def _q4_prefill_pending(request, num_computed_tokens):",
        '    """True if `num_computed_tokens` has not reached the end of the prompt.',
        "",
        "    Prompt-based on purpose: `request.num_tokens` (prompt + outputs) grows",
        "    past `num_computed_tokens` for a decoding request, so a prompt-relative",
        "    compare is the one that keeps decode out of the count. Spec tokens",
        "    (`num_tokens_with_spec`) and async-scheduling output placeholders both",
        "    sit above the prompt frontier, so neither MTP nor async scheduling can",
        "    flip the comparison the wrong way.",
        '    """',
        "    return request.num_prompt_tokens > num_computed_tokens >= 0",
        "",
        "",
        "def _q4_pp_is_short(request):",
        '    """STATIC class: SHORT iff the TOTAL prompt is < Q4_PP_LONG_TOKENS.',
        "",
        "    Never the REMAINING prompt: metering remaining made a 200K or 44K",
        "    request SHORT at its last sub-threshold chunk, that tail then shared",
        "    a step with another long prefill, and the needle failed again (v2,",
        "    threshold=1024).  `num_prompt_tokens` is fixed after admission, so",
        "    the class cannot flip mid-prefill, and it survives preemption",
        "    (num_computed_tokens resets to 0, the prompt does not).",
        '    """',
        "    _q4_thr = _q4_partial_prefill_long_threshold()",
        "    return _q4_thr > 0 and request.num_prompt_tokens < _q4_thr",
        "",
        "",
        "def _q4_partial_prefill_gate(cap, prefills, shorts, request, nct):",
        '    """True if this step may not give the PENDING `request` a chunk.',
        "",
        "    Pure-steps rule:",
        "      LONG  candidate -> gated if prefills >= cap OR shorts >= 1",
        "      SHORT candidate -> gated if prefills >= 1",
        "    so one step is either long-only (at most `cap` of them) or short-",
        "    only, never mixed.  A deferred request can never be why the step",
        "    made no progress: the gate only fires once this step already",
        "    carries a committed chunk of the blocking class.  With threshold",
        "    <= 0 nothing is short and `shorts` is pinned at 0 by the counters,",
        "    so this is exactly v1: prefills >= cap.",
        '    """',
        "    if cap <= 0:",
        "        return False",
        "    if not _q4_prefill_pending(request, nct):",
        "        return False",
        "    if _q4_pp_is_short(request):",
        "        return prefills >= 1",
        "    return prefills >= cap or shorts >= 1",
        "",
        "",
        "def _q4_partial_prefill_report(",
        "    scheduler,",
        "    cap,",
        "    prefills,",
        "    decodes,",
        "    shorts,",
        "    deferred,",
        "    deferred_short,",
        "    budget_left,",
        "    total_tokens,",
        "):",
        '    """Rate-limited one-line counter; the proof the meter is live."""',
        "    global _Q4_PP_STEPS",
        "    if cap <= 0:",
        "        return",
        "    _Q4_PP_STEPS += 1",
        "    if not (",
        "        _Q4_PP_STEPS % _Q4_PP_EVERY == 1",
        "        or (",
        "            deferred",
        "            and _Q4_PP_STEPS - _Q4_PP_EMITTED_STEP >= _Q4_PP_MIN_GAP",
        "        )",
        "    ):",
        "        return",
        "    _q4_pp_note(",
        '        "STEP",',
        '        "cap=%d npre=%d ndec=%d nshort=%d deferred=%d "',
        '        "deferred_short=%d longthr=%d ntok=%d budget_left=%d "',
        '        "running=%d waiting=%d inflight_pre=%d"',
        "        % (",
        "            cap,",
        "            prefills,",
        "            decodes,",
        "            shorts,",
        "            deferred,",
        "            deferred_short,",
        "            _q4_partial_prefill_long_threshold(),",
        "            total_tokens,",
        "            budget_left,",
        # getattr, not attribute access: this v0.32.0rc1 build has neither
        # `kv_holding_waiting` nor `_inflight_prefills` on Scheduler, and the
        # whole report sits inside try/except -- an AttributeError there would
        # swallow every Q4PP line and we would have NO proof the meter is live.
        "            len(getattr(scheduler, 'running', None) or ()),",
        "            len(getattr(scheduler, 'waiting', None) or ())",
        "            + len(getattr(scheduler, 'kv_holding_waiting', None) or ()),",
        "            len(getattr(scheduler, '_inflight_prefills', None)",
        "                 or getattr(scheduler, 'skipped_waiting', None) or ()),",
        "        ),",
        "    )",
        "",
    ]
)
# NOTE: HELPER keeps the `@@PATH@@` placeholder; patch() substitutes repr(--log).
# (The test exec()s HELPER with the path pointed at NUL, so it can prove the
# GATE/STEP line formats without writing any file.)

COUNTERS = (
    "_q4_pp_cap, _q4_pp_prefills, _q4_pp_shorts, _q4_pp_decodes"
)

# --------------------------------------------------------------- insertions --
# (name, anchor, inserted block).  The block goes immediately AFTER the anchor
# text; the anchor itself is never modified.  Anchors are byte-identical to the
# validated v1/v2 patches.

ANCHOR_A = "\n".join(
    [
        "        # Whether the running batch contains any prefill requests.",
        "        prefill_scheduled = False",
    ]
)
INSERT_A = "\n".join(
    [
        "",
        "        # q4 partial-prefill purity: per-step counters -- cap, LONG",
        "        # pending chunks scheduled, SHORT pending chunks scheduled,",
        "        # decodes (in neither prefill count), candidates deferred by",
        "        # the purity rule (all, and among them the SHORT ones).",
        "        if _q4_partial_prefill_enabled():",
        "            _q4_pp_cap, _q4_pp_prefills, _q4_pp_shorts, _q4_pp_decodes = (",
        "                _q4_partial_prefill_limit(),",
        "                0,",
        "                0,",
        "                0,",
        "            )",
        "            _q4_pp_deferred, _q4_pp_deferred_short = 0, 0",
        "        else:",
        "            _q4_pp_cap, _q4_pp_prefills, _q4_pp_shorts, _q4_pp_decodes = (",
        "                0,",
        "                0,",
        "                0,",
        "                0,",
        "            )",
        "            _q4_pp_deferred, _q4_pp_deferred_short = 0, 0",
    ]
)

ANCHOR_B = "\n".join(
    [
        "            if defer_prefills and request.is_prefill_chunk:",
        "                # DP prefill balancing: defer this in-progress prefill chunk to a",
        "                # cadence-aligned step; decodes still run to fill this step.",
        "                req_index += 1",
        "                continue",
    ]
)
INSERT_B = "\n".join(
    [
        "",
        "            if _q4_partial_prefill_gate(",
        "                _q4_pp_cap,",
        "                _q4_pp_prefills,",
        "                _q4_pp_shorts,",
        "                request,",
        "                request.num_computed_tokens,",
        "            ):",
        "                # q4: admitting this chunk would make the step impure --",
        "                # it is a LONG riding next to a SHORT, a SHORT riding",
        "                # next to a LONG, or a second LONG past the cap.  Defer",
        "                # this chunk only: the request stays in self.running with",
        "                # the blocks it already owns, nothing is allocated here,",
        "                # and the requests after it (decodes, same-class chunks)",
        "                # still get scheduled.",
        "                _q4_pp_deferred += 1",
        "                if _q4_pp_is_short(request):",
        "                    _q4_pp_deferred_short += 1",
        "                req_index += 1",
        "                continue",
    ]
)

ANCHOR_C = "\n".join(
    [
        "            # Schedule the request.",
        "            scheduled_running_reqs.append(request)",
        "            prefill_scheduled |= request.is_prefill_chunk",
    ]
)
INSERT_C = "\n".join(
    [
        "",
        "            if _q4_pp_cap:",
        "                # Counted only after the chunk is committed, so a request",
        "                # that turned out to be unschedulable never spends a",
        "                # slot.  The class is static (TOTAL prompt), so the",
        "                # bucket cannot flip mid-prefill and no long tail hides.",
        "                if _q4_prefill_pending(request, request.num_computed_tokens):",
        "                    if _q4_pp_is_short(request):",
        "                        _q4_pp_shorts += 1",
        "                    else:",
        "                        _q4_pp_prefills += 1",
        "                else:",
        "                    _q4_pp_decodes += 1",
    ]
)

ANCHOR_D = "\n".join(
    [
        "                ready_to_schedule = self._handle_blocked_waiting_request(request)",
        "                if not ready_to_schedule:",
        "                    skip_request(request_queue)",
        "                    continue",
    ]
)
INSERT_D = "\n".join(
    [
        "",
        "                if _q4_partial_prefill_gate(",
        "                    _q4_pp_cap,",
        "                    _q4_pp_prefills,",
        "                    _q4_pp_shorts,",
        "                    request,",
        "                    request.num_computed_tokens,",
        "                ):",
        "                    # q4: this step is already pure (long-only or",
        "                    # short-only) and admitting this chunk would break",
        "                    # that.  Deferred before any prefix-cache lookup or",
        "                    # allocation, so nothing has been touched:",
        "                    # skip_request() parks it and the end-of-pass prepend",
        "                    # puts it back at the head of its queue for a later",
        "                    # step (FCFS kept).",
        "                    _q4_pp_deferred += 1",
        "                    if _q4_pp_is_short(request):",
        "                        _q4_pp_deferred_short += 1",
        "                    skip_request(request_queue)",
        "                    continue",
    ]
)

ANCHOR_E = "\n".join(
    [
        "                request.status = RequestStatus.RUNNING",
        "                request.num_computed_tokens = num_computed_tokens",
    ]
)
INSERT_E = "\n".join(
    [
        "",
        "                if _q4_pp_cap:",
        "                    # `num_computed_tokens` here is the pre-chunk value",
        "                    # (prefix-cache hit + external hit), which is exactly",
        "                    # the frontier the chunk starts from.  The class is",
        "                    # static (TOTAL prompt), so a long request admitted",
        "                    # near the end of its prompt still spends a long slot.",
        "                    if _q4_prefill_pending(request, num_computed_tokens):",
        "                        if _q4_pp_is_short(request):",
        "                            _q4_pp_shorts += 1",
        "                        else:",
        "                            _q4_pp_prefills += 1",
        "                    else:",
        "                        _q4_pp_decodes += 1",
    ]
)

ANCHOR_F = "\n".join(
    [
        "        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(",
        "            scheduled_running_reqs",
        "        ) <= len(self.running)",
    ]
)
INSERT_F = "\n".join(
    [
        "",
        "        if _q4_pp_cap:",
        "            _q4_partial_prefill_report(",
        "                self,",
        "                _q4_pp_cap,",
        "                _q4_pp_prefills,",
        "                _q4_pp_decodes,",
        "                _q4_pp_shorts,",
        "                _q4_pp_deferred,",
        "                _q4_pp_deferred_short,",
        "                token_budget,",
        "                total_num_scheduled_tokens,",
        "            )",
    ]
)

SITES = [
    ("A-init-counters", ANCHOR_A, INSERT_A),
    ("B-running-defer", ANCHOR_B, INSERT_B),
    ("C-running-count", ANCHOR_C, INSERT_C),
    ("D-waiting-defer", ANCHOR_D, INSERT_D),
    ("E-waiting-count", ANCHOR_E, INSERT_E),
    ("F-report", ANCHOR_F, INSERT_F),
]

HELPERS = [
    "_q4_pp_note",
    "_q4_partial_prefill_limit",
    "_q4_partial_prefill_long_threshold",
    "_q4_partial_prefill_enabled",
    "_q4_prefill_pending",
    "_q4_pp_is_short",
    "_q4_partial_prefill_gate",
    "_q4_partial_prefill_report",
]


def gate_line_ranges(tree):
    """Line ranges covered by an `if` whose test mentions _q4_ (incl. else)."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "_q4_" in ast.unparse(node.test):
            out.append((node.lineno, node.end_lineno or node.lineno))
    return out


def patch(src_path, out_path, log_path, write):
    if not os.path.exists(src_path):
        raise SystemExit("FATAL: source not found: %s" % src_path)
    src = open(src_path, encoding="utf-8").read()
    if "_q4_partial_prefill_limit" in src:
        raise SystemExit(
            "FATAL: %s already carries a q4 partial-prefill patch" % src_path
        )

    text = src
    for name, anchor, insert in SITES:
        n = text.count(anchor)
        # `anchor + newline` must also be unique: without that, an anchor that is
        # only a PREFIX of a drifted line would match and silently rewrite it.
        nb = text.count(anchor + "\n")
        if n != 1 or nb != 1:
            # Refuse to write anything: an anchor that is missing, ambiguous or
            # not line-aligned means this image's scheduler is not the one the
            # patch was cut for.
            raise SystemExit(
                "FATAL anchor %s matched %d times, %d whole-line (need 1 and 1) in %s"
                % (name, n, nb, src_path)
            )
        text = text.replace(anchor, anchor + insert, 1)
    if not text.endswith("\n"):
        raise SystemExit("FATAL: %s does not end with a newline" % src_path)
    helper = HELPER.replace("@@PATH@@", repr(log_path))
    text = text + helper

    # 1. must be valid python for this interpreter
    compile(text, out_path, "exec")
    tree = ast.parse(text)

    # 2. insert-only proof over line lists: equal/insert only, nothing rewritten
    src_lines, new_lines = src.split("\n"), text.split("\n")
    sm = difflib.SequenceMatcher(None, src_lines, new_lines, autojunk=False)
    kinds, n_diff_inserted = set(), 0
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        kinds.add(tag)
        if tag == "insert":
            n_diff_inserted += j2 - j1
        elif tag != "equal":
            raise SystemExit("FATAL not insert-only: opcode %s in %s" % (tag, src_path))
    for line in src_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            assert stripped in text, "line vanished: %s" % stripped[:90]

    # 3. exact inserted ranges (independent of diff alignment), then the gating
    #    proof: every inserted statement outside the appended helper block must
    #    fall inside an `if` whose test references _q4_.
    blocks = []
    for name, anchor, insert in SITES:
        combo = anchor + insert
        if text.count(combo) != 1:
            raise SystemExit("FATAL inserted block %s not found verbatim once" % name)
        off = text.find(combo)
        first = text.count("\n", 0, off + len(anchor) + 1) + 1
        lines = insert.split("\n")[1:]  # insert starts with a newline
        blocks.append((name, first, first + len(lines) - 1, lines))
    n_block_lines = sum(len(b[3]) for b in blocks)
    helper_lines = helper.split("\n")[1:]  # appended block, minus the merged blank line
    expected = n_block_lines + len(helper_lines)
    if len(new_lines) != len(src_lines) + expected or n_diff_inserted != expected:
        raise SystemExit(
            "FATAL inserted-line accounting: blocks=%d helper=%d diff=%d total=%d"
            % (n_block_lines, len(helper_lines), n_diff_inserted, len(new_lines))
        )
    helper_start = len(new_lines) - len(helper_lines) + 1
    if new_lines[helper_start - 1 :] != helper_lines:
        raise SystemExit("FATAL appended helper block does not match HELPER verbatim")
    for name, first, last, lines in blocks:
        if new_lines[first - 1 : first - 1 + len(lines)] != lines:
            raise SystemExit("FATAL block %s not at its recorded line range" % name)
    gates = gate_line_ranges(tree)
    inside = lambda no: any(a <= no <= b for a, b in gates)
    for name, first, last, lines in blocks:
        for k, t in enumerate(lines):
            if t.strip() and not t.lstrip().startswith("#") and not inside(first + k):
                raise SystemExit(
                    "FATAL ungated inserted line %d in %s: %r" % (first + k, name, t.strip()[:80])
                )
    joined = "\n".join(t for b in blocks for t in b[3])
    # v3: the two NEW per-step counters must be present wherever they meter, and
    # the static short-class predicate must be consulted at both defer sites and
    # both count sites.
    for token in (
        "_q4_partial_prefill_enabled()",
        "_q4_partial_prefill_gate(",
        COUNTERS,
        "_q4_pp_deferred, _q4_pp_deferred_short = 0, 0",
        "_q4_pp_is_short(request):",
        "_q4_pp_shorts += 1",
        "_q4_pp_prefills += 1",
        "_q4_pp_deferred += 1",
        "_q4_pp_deferred_short += 1",
    ):
        if token not in joined:
            raise SystemExit("FATAL missing gate token %r" % token)

    # 4. helpers are module level, and every `global` name is bound
    names = {
        n.name
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    missing = [h for h in HELPERS if h not in names]
    if missing:
        raise SystemExit("FATAL helpers not module level: %s" % missing)
    for name in re.findall(r"^[ \t]*global[ \t]+(\w+)", HELPER, flags=re.M):
        if not re.search(r"^%s[ \t]*=" % re.escape(name), text, flags=re.M):
            raise SystemExit("FATAL `global %s` has no module-level binding" % name)

    # 5. style: vLLM keeps lines <= 88 columns
    for name, first, last, lines in blocks:
        for k, t in enumerate(lines):
            if len(t) > 88:
                raise SystemExit("FATAL inserted line %d in %s is %d cols" % (first + k, name, len(t)))

    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    print(
        "%s %s -> %s  %d -> %d lines  inserted=%d sites=%d gated_ifs=%d"
        % (
            os.path.basename(out_path),
            md5(src),
            md5(text),
            len(src_lines),
            len(new_lines),
            n_diff_inserted,
            len(SITES),
            len(gates),
        )
    )
    for name, first, last, lines in blocks:
        print("   site %s -> lines %d-%d" % (name, first, last))
        for k, t in enumerate(lines):
            if t.strip():
                print("   +%d  %s" % (first + k, t.rstrip()))
    print("helpers appended at line %d (%d lines)" % (helper_start, len(helper_lines)))
    if not write:
        print("CHECK-OK anchors=%d/%d compile=ok insert-only=ok gating=ok (nothing written)"
              % (len(SITES), len(SITES)))
        print("mount row that --out would need (TAB separated):")
        print("   %s\t%s" % (DEST, out_path))
        print("enable with: export Q4_MAX_PARTIAL_PREFILLS=1 Q4_PP_LONG_TOKENS=1024")
        return
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    open(out_path, "w", encoding="utf-8").write(text)
    print("wrote %s" % out_path)
    print("probe log file baked into the copy: %s" % log_path)
    print("append to the release mount table (TAB separated <container>\t<host>):")
    print("   %s\t%s" % (DEST, out_path))
    print("and to that table's .checks file, one line:")
    print("   %s" % DEST)
    print("enable with: export Q4_MAX_PARTIAL_PREFILLS=1 Q4_PP_LONG_TOKENS=1024")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC, help="unpatched scheduler.py (image or copy)")
    ap.add_argument("--out", default=OUT, help="where to write the patched copy")
    ap.add_argument("--log", default=LOG, help="probe log path baked into the copy")
    ap.add_argument(
        "--check",
        action="store_true",
        help="anchor/compile/insert-only/gating verification only; write nothing",
    )
    args = ap.parse_args()
    patch(args.src, args.out, args.log, write=not args.check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
