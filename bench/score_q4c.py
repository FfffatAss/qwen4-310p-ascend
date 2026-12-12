"""M1/M1-long quality gate: 16 exact-answer cases + depth-parameterised needle.

Why a second scorer: score_q4b's 8 cases prove the server answers, but a ported
model can be fluent and still numerically wrong. These 16 cases are chosen to
expose that (multi-digit arithmetic, exact counts, code identifiers, CJK, a
two-hop logic chain), and the needle test exercises the long-context path that
the PLE / mrope / KV-block code actually touches.

Usage:
  python3 score_q4c.py [base_url] [--needle-tokens N] [--skip-needle]
"""

import argparse
import json
import re
import sys
import time
import urllib.request

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

CASES = [
    ("What is 17*23? Answer with just the number.", ["391"]),
    ("What is 1234 + 5678? Just the number.", ["6912"]),
    ("What is 987654 / 3? Just the number.", ["329218"]),
    ("法国的首都是哪里？只回答城市名。", ["巴黎"]),
    ("中国最大的湖泊是哪个？只回答名称。", ["青海湖"]),
    ("Complete the sequence: 2, 3, 5, 8, 13, ___. 只给数字。", ["21"]),
    ("2的10次方是多少？只给数字。", ["1024"]),
    ("7的4次方是多少？只给数字。", ["2401"]),
    ("Answer yes or no only: if all cats are mammals and all mammals are animals, are cats animals?", ["yes"]),
    ("Answer yes or no only: Mia's father has five daughters: Nana, Nene, Nini, Nono. What is the fifth daughter's name? Is it Nunu?", ["no"]),
    ("用一句话解释什么是梯度下降。", ["梯度", "迭代|下降|优化|极小"]),
    ("写一个 Python 函数 is_palindrome(s)。", ["def is_palindrome"]),
    ("写一个 Python 函数 fib(n) 返回第 n 个斐波那契数（迭代实现）。", ["def fib", "for|while"]),
    ("One watermelon costs 4 yuan, how much for 12? Just the number.", ["48"]),
    ("A train leaves at 9:15 and travels 2 hours 45 minutes. Give the arrival time as HH:MM.", ["12:00"]),
    ("Translate to English: 今天天气很好。", ["weather"]),
]

FILLER = (
    "The Ascend 310P3 accelerator exposes a static-graph execution mode, an "
    "HCCS interconnect between chips, and a CANN operator library whose fused "
    "MoE primitives are reached through aclnn bindings. "
)


def build_prompt(prompt):
    return (
        IM_START + "system\nYou are a helpful assistant." + IM_END + "\n"
        + IM_START + "user\n" + prompt + IM_END + "\n"
        + IM_START + "assistant\n"
    )


def complete(BASE, MODEL, prompt, max_tokens=96, temperature=0.0, stop=True):
    body = {
        "model": MODEL,
        "prompt": build_prompt(prompt),
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if stop:
        body["stop"] = [IM_END]
    req = urllib.request.Request(
        BASE + "/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    # 3600 -> 600: same wedge guard as prefillsweep.py (win82 `cap2`). A
    # 200,000-token needle at ~600 tok/s needs ~350 s, so this keeps the largest
    # capacity probe I run inside the timeout while bounding a hung engine to 10 min.
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read())
    choice = data["choices"][0]
    text = re.split(re.escape(IM_END), choice.get("text", ""))[0]
    return text, data.get("usage", {}), time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", nargs="?", default="http://127.0.0.1:8030/v1")
    ap.add_argument("model", nargs="?", default="Qwen4")
    ap.add_argument(
        "--needle-tokens",
        type=int,
        default=8000,
        help="approximate prompt tokens for the buried-fact test (chars/4.5)",
    )
    ap.add_argument("--skip-cases", action="store_true", help="needle test only")
    ap.add_argument("--needle-variant", type=int, default=0,
                    help="rotate the needle payload (same length, different content)")
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Qwen4 answers after a reasoning preamble; 96 tokens truncates it",
    )
    ap.add_argument("--skip-needle", action="store_true")
    args = ap.parse_args()

    passed = 0
    ttotal = 0.0
    ntok = 0
    cases = [] if args.skip_cases else CASES
    fails: list[str] = []
    for idx, (prompt, needles) in enumerate(cases):
        try:
            text, usage, dt = complete(args.base, args.model, prompt, max_tokens=args.max_tokens)
        except Exception as exc:  # noqa: BLE001
            print("ERR  %-42s %s: %s" % (prompt[:42], type(exc).__name__, str(exc)[:150]))
            fails.append("#%d ERR:%s" % (idx, type(exc).__name__))
            continue
        low = text.lower()
        ok = all(any(alt in low for alt in needle.split("|")) for needle in needles)
        passed += 1 if ok else 0
        ttotal += dt
        ctok = int(usage.get("completion_tokens", 0) or 0)
        ntok += ctok
        print("%s %5.1fs out=%3s %-42s -> %r" % ("PASS" if ok else "FAIL", dt, ctok, prompt[:42], text[:110]))
        if not ok:
            # TRUNC = the answer ran into --max-tokens, so this fail may be truncation
            fails.append("#%d%s %s" % (idx, " TRUNC" if ctok >= args.max_tokens else "", prompt[:24].replace("\n", " ")))
    # win48i.sh pipes this tool through `tail -4`, so anything I want to see in the
    # per-stage digest must be printed in the last 4 lines.
    print("FAILED %d max_tokens=%d: %s" % (len(fails), args.max_tokens, " | ".join(fails) if fails else "none"))
    print("SCORE %d/%d wall=%.1fs tokens=%d agg_decode=%.1f tok/s" % (passed, len(CASES), ttotal, ntok, (ntok / ttotal) if ttotal else 0.0))

    if not args.skip_needle:
        rep = max(1, int(args.needle_tokens * 4.5) // len(FILLER))
        needle = "Secret product code: ZEBRA-4417-KX. "
        if args.needle_variant <= 0:
            mid = len(FILLER) * (rep // 2)
            big = (FILLER * (rep // 2)) + needle + (FILLER * (rep - rep // 2))
        else:
            # --needle-variant K: SAME token budget, DIFFERENT content and a
            # different needle depth.  This is what separates "a long request
            # poisons the engine" from "the SAME long prompt seen twice poisons
            # it" (content-keyed reuse), which win42 made a live question:
            # 44,714 PASS then an identical 44,714 turned into garbage and every
            # later request including an 11-token canary stayed garbage.
            body = FILLER * rep
            shift = (args.needle_variant * 1301) % len(body)
            body = body[shift:] + body[:shift]
            mid = (len(body) * (31 + 7 * (args.needle_variant % 9))) // 100
            big = body[:mid] + needle + body[mid:]
            assert len(big) == len(FILLER) * rep + len(needle), "variant changed the length"
        q = big + "\nQuestion: What is the secret product code in the text above? Answer with just the code."
        for depth in ("mid",):
            try:
                text, usage, dt = complete(args.base, args.model, q, max_tokens=32)
            except Exception as exc:  # noqa: BLE001
                print("NEEDLE %s ~%dtok ERR %s: %s" % (depth, args.needle_tokens, type(exc).__name__, str(exc)[:150]))
                continue
            ok = "4417" in text
            print(
                "NEEDLE %s prompt_tokens=%s wall=%.1fs %s -> %r"
                % (depth, usage.get("prompt_tokens"), dt, "PASS" if ok else "fail", text[:80])
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
