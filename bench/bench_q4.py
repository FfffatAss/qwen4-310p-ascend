"""Concurrency + prefill benchmark for the Qwen4Exp-on-310P endpoint.

One window on q4-node is the scarce resource, so a single run has to answer:
  * decode throughput at N=1/2/4 (aggregate tok/s, per-stream tok/s, TTFT)
  * prefill throughput for a short and a long prompt
  * whether prefix caching actually reuses a shared prompt (cache hit ratio)

Streaming is used so TTFT and generation time are separable. Stdlib only:
the container/host has no requests-free guarantees worth depending on.

Usage: python3 bench_q4.py <port> [--n 1,2,4] [--maxtok 128] [--longtok 8000]
"""

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

MODEL = "Qwen4"


def stream_one(base, prompt, maxtok, temperature=0.0, out=None):
    """Return (ttft, tokens, wall, err). tokens counted from SSE chunks."""
    body = json.dumps(
        {
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": maxtok,
            "temperature": temperature,
            "stream": True,
        }
    ).encode()
    t0 = time.time()
    ttft = None
    ntok = 0
    err = None
    try:
        req = urllib.request.Request(
            base + "/v1/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except ValueError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                piece = choices[0].get("text") or ""
                if piece and ttft is None:
                    ttft = time.time() - t0
                ntok += len(piece)
    except urllib.error.HTTPError as exc:
        err = "HTTP %s: %s" % (exc.code, exc.read()[:200])
    except Exception as exc:  # noqa: BLE001 - benchmark must not die
        err = "%s: %s" % (type(exc).__name__, exc)
    wall = time.time() - t0
    if ttft is None:
        ttft = wall
    if out is not None:
        out.append((ttft, ntok, wall, err))
    return ttft, ntok, wall, err


def run_conc(base, n, prompt, maxtok):
    results = []
    threads = [
        threading.Thread(target=stream_one, args=(base, prompt, maxtok, 0.0, results))
        for _ in range(n)
    ]
    t0 = time.time()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.time() - t0
    ok = [r for r in results if not r[3]]
    tok_chars = sum(r[1] for r in ok)
    # chars -> tokens approximation is unreliable; ask the engine instead.
    return {
        "n": n,
        "ok": len(ok),
        "wall": wall,
        "ttft_max": max((r[0] for r in ok), default=0.0),
        "ttft_med": statistics.median([r[0] for r in ok]) if ok else 0.0,
        "chars_per_s": tok_chars / wall if wall else 0.0,
        "errs": [r[3] for r in results if r[3]][:3],
    }


def counters(base):
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=15) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        return {}, str(exc)
    want = (
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:num_requests_running",
    )
    out = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in want:
            out[name] = float(line.rsplit(" ", 1)[-1])
    return out, None


def delta_tokens(base):
    """Real token deltas are only meaningful between two snapshots, so callers
    take before/after snapshots via counters() and diff them."""
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("--n", default="1,2,4")
    ap.add_argument("--maxtok", type=int, default=128)
    ap.add_argument("--longtok", type=int, default=8000)
    ap.add_argument("--shared-prompt", action="store_true")
    args = ap.parse_args()
    base = "http://127.0.0.1:%s" % args.port

    short = "Q: What is the capital of France? A:"
    # ~1 token per 3-4 chars for English prose; good enough to size the prefill.
    longp = "You are a documentation assistant. Reference material:\n" + (
        "Ascend 310P3 has 95GB/s HBM bandwidth and no Triton backend. " * (args.longtok // 14)
    ) + "\nQ: Summarize the key constraint above in one sentence. A:"

    print("=== BENCH %s ===" % time.strftime("%H:%M:%S", time.gmtime()))
    for tag, prompt in (("short", short), ("long", longp)):
        before, err = counters(base)
        ttft, ntok, wall, e = stream_one(base, prompt, args.maxtok)
        after, _ = counters(base)
        pt = after.get("vllm:prompt_tokens_total", 0) - before.get("vllm:prompt_tokens_total", 0)
        gt = after.get("vllm:generation_tokens_total", 0) - before.get("vllm:generation_tokens_total", 0)
        print(
            "prefill[%s] prompt_tokens=%s gen_tokens=%s ttft=%.2fs prefill_tok_s=%s decode_tok_s=%s %s"
            % (
                tag,
                pt,
                gt,
                ttft,
                "%.1f" % (pt / ttft) if ttft and pt else "?",
                "%.1f" % (gt / (wall - ttft)) if wall > ttft and gt else "?",
                e or "",
            )
        )

    shared = "You are a helpful assistant. Follow these rules strictly.\n" + (
        "Rule %d: never fabricate a citation. " % 0
    ) * 200 + "\nQ: What is 17*23? A:"
    for n in (int(x) for x in args.n.split(",")):
        before, _ = counters(base)
        res = run_conc(base, n, shared if args.shared_prompt else short, args.maxtok)
        after, _ = counters(base)
        gt = after.get("vllm:generation_tokens_total", 0) - before.get("vllm:generation_tokens_total", 0)
        pt = after.get("vllm:prompt_tokens_total", 0) - before.get("vllm:prompt_tokens_total", 0)
        pq = after.get("vllm:prefix_cache_queries_total", 0) - before.get("vllm:prefix_cache_queries_total", 0)
        ph = after.get("vllm:prefix_cache_hits_total", 0) - before.get("vllm:prefix_cache_hits_total", 0)
        print(
            "N=%d ok=%d wall=%.1fs prompt_tok=%s gen_tok=%s decode_agg_tok_s=%s prefill_tok_s=%s "
            "ttft_med=%.2fs ttft_max=%.2fs prefix_hit=%.3f %s"
            % (
                n,
                res["ok"],
                res["wall"],
                pt,
                gt,
                "%.1f" % (gt / res["wall"]) if res["wall"] and gt else "?",
                "%.1f" % (pt / res["wall"]) if res["wall"] and pt else "?",
                res["ttft_med"],
                res["ttft_max"],
                (ph / pq) if pq else 0.0,
                "; ".join(res["errs"]),
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
