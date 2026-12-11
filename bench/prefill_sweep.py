"""Prefill-only sweep: TTFT as a function of prompt length, max_tokens=1.

Isolates the prefill cost from decode so a window answers "is this prefill-bound
or decode-bound" without needing a profiler. Prompt token counts come back from
the server, so the measured rate is exact rather than an estimate.

Usage: python3 prefillsweep.py [port] [--lens 256,1024,4096,8192] [--budget 900]
"""

import argparse
import json
import sys
import time
import urllib.request

FILLER = "The 310P3 accelerator exposes a static graph mode and an HCCS link. "


def ask(port, prompt, max_tokens, timeout):
    body = json.dumps(
        {
            "model": "Qwen4",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
    ).encode()
    t0 = time.time()
    req = urllib.request.Request(
        "http://127.0.0.1:%s/v1/completions" % port,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    # NOTE 12-09 15:08 (win82 `cap2`): this was timeout=3600, so when the engine
    # wedges -- worker stuck in gumbel_sample while /health still answers 200 --
    # the sweep sat for an hour and ate the whole window. Here the longest
    # legitimate single request is a ~61k-token prompt at ~600 tok/s (~2 min), so
    # 300 s is 2.5x headroom; the --budget below bounds the sweep as a whole.
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return data.get("usage", {}), time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", default="8030")
    ap.add_argument("--lens", default="256,1024,4096,8192")
    ap.add_argument("--budget", type=float, default=900.0,
                    help="total seconds the sweep may take; remaining lens are skipped")
    ap.add_argument("--req-timeout", type=float, default=300.0)
    args = ap.parse_args()

    t_start = time.time()
    errs = 0
    for target in (int(x) for x in args.lens.split(",")):
        if time.time() - t_start > args.budget:
            print("SWEEP-ABORT budget=%.0fs elapsed=%.0fs: skipping len~%d and beyond"
                  % (args.budget, time.time() - t_start, target))
            return 3
        rep = max(1, int(target * 1.35) // len(FILLER))
        prompt = FILLER * rep + "\nQ: Reply OK."
        try:
            usage, dt = ask(args.port, prompt, 1, args.req_timeout)
            errs = 0
        except Exception as exc:  # noqa: BLE001
            errs += 1
            print("len~%-6d ERR %s: %s" % (target, type(exc).__name__, str(exc)[:120]))
            # Two consecutive failures = the engine is wedged or gone; every
            # further request would just burn another req-timeout.
            if errs >= 2:
                print("SWEEP-ABORT consecutive_errors=%d" % errs)
                return 3
            continue
        pt = int(usage.get("prompt_tokens", 0) or 0)
        print(
            "len~%-6d prompt_tokens=%-7d wall=%.2fs prefill_tok_s=%s"
            % (target, pt, dt, "%.1f" % (pt / dt) if dt and pt else "?")
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
