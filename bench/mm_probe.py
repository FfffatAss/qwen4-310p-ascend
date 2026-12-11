#!/usr/bin/env python3
"""Multimodal acceptance probe for the frozen Qwen4 service.

The must-hit requirement is "图片问答返回正确颜色/内容", so this does not stop
at "the endpoint accepted an image": it generates solid-colour PNGs on the fly
(pure stdlib: zlib + struct) and requires the model to NAME the colour.

usage: python3 -I q4mmprobe.py [base_url] [--reps N]
exit 0 only if every colour question came back right.
"""
import base64
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

BASE = "http://127.0.0.1:8033/v1"
REPS = 1
# vLLM refuses a request-supplied chat template unless the server was started
# with --trust-request-chat-template, so the default path is the chat_template.json
# installed into the mm checkpoint directory. MM_SEND_TEMPLATE=1 keeps the
# per-request variant available for servers that do trust it.
SEND_TEMPLATE = os.environ.get("MM_SEND_TEMPLATE", "") == "1"


_NL = chr(10)   # chr(10) so the template never depends on escape handling here
CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}" + _NL +
    "{% if message['content'] is string %}{{ message['content'] }}" +
    "{% else %}{% for part in message['content'] %}" +
    "{% if part['type'] == 'text' %}{{ part['text'] }}" +
    "{% elif part['type'] == 'image_url' %}" +
    "<|vision_start|><|image_pad|><|vision_end|>" +
    "{% endif %}{% endfor %}{% endif %}<|im_end|>" + _NL +
    "{% endfor %}<|im_start|>assistant" + _NL
)

def png_solid(w, h, rgb):
    """Minimal truecolor (bit depth 8, no interlace) PNG, no dependencies."""
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


def post(path, payload, timeout=300):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode()), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:400], time.time() - t0
    except Exception as e:                                            # noqa: BLE001
        return "ERR", repr(e)[:300], time.time() - t0


def ask_image(img_rgb, question, expect, tag, with_image=True):
    """One colour question. Returns (correct, prompt_tokens).

    256x256 is deliberate: patch_size 16 and merge_size 2 give 8x8 = 64 image
    tokens, and 256*256 = 65536 is exactly the processor's `shortest_edge`
    (an area), so the image is neither upscaled nor downscaled and the token
    arithmetic is unambiguous. prompt_tokens is reported because an
    image-vs-no-image delta is what proves the image reached the model at all.
    """
    # max_tokens must be generous: Qwen4 thinks in a preamble before it
    # names the colour, and at 24 tokens the colour word is cut off -- which
    # earlier made a genuinely-correct vision path look like 2/4 FAIL on the
    # frozen config (win17). 96 tokens is enough to reach the answer.
    payload = {"model": "Qwen4", "max_tokens": 96, "temperature": 0,
               # The Qwen4 checkpoints ship NO chat template of their own, so a
               # per-request template is the fallback; it needs the server flag
               # --trust-request-chat-template, hence MM_SEND_TEMPLATE is opt-in
               # and the normal path is the chat_template.json installed in the
               # checkpoint directory.
               **({"chat_template": CHAT_TEMPLATE} if SEND_TEMPLATE else {})}
    if with_image:
        uri = "data:image/png;base64," + base64.b64encode(
            png_solid(256, 256, img_rgb)).decode()
        payload["messages"] = [{"role": "user", "content": [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": uri}}]}]
    else:
        payload["messages"] = [{"role": "user", "content": question}]
    st, body, dt = post("/chat/completions", payload, 300)
    if st != 200:
        print("  %-14s FAIL status=%s %.1fs %s" % (tag, st, dt, str(body)[:200]))
        return False, -1
    try:
        txt = body["choices"][0]["message"]["content"]
        ptok = int(body.get("usage", {}).get("prompt_tokens", -1))
    except Exception:                                                 # noqa: BLE001
        txt, ptok = json.dumps(body)[:200], -1
    ok = expect.lower() in txt.lower()
    print("  %-14s %s %.1fs prompt_tokens=%s answer=%r"
          % (tag, "PASS" if ok else "FAIL", dt, ptok, txt[:150]))
    return ok, ptok


def main():
    global BASE, REPS
    args = [a for a in sys.argv[1:]]
    i = 0
    while i < len(args):
        if args[i] == "--reps":
            REPS = int(args[i + 1]); i += 2
        elif args[i].startswith("http"):
            BASE = args[i].rstrip("/"); i += 1
        else:
            i += 1
    print("mm probe base=%s reps=%d" % (BASE, REPS))
    results = []
    q = "What colour is this image? Answer with one word."
    for rep in range(REPS):
        ok, tok = ask_image((220, 20, 20), q, "red", "red")
        results.append(ok)
        # No-image control on the SAME question: if the model still says "red",
        # the colour came from the prior rather than from the pixels, and a
        # zero prompt_tokens delta means the image never reached the model.
        ok_c, tok_c = ask_image((0, 0, 0), q, "@@none@@", "no-image ctl",
                                with_image=False)
        print("  prompt_tokens image=%s no-image=%s delta=%s"
              % (tok, tok_c, tok - tok_c if tok >= 0 and tok_c >= 0 else "?"))
        results.append(ask_image((20, 170, 40), q, "green", "green")[0])
        results.append(ask_image((30, 60, 220), q, "blue", "blue")[0])
    # text control in the same serve: proves the vision path did not break LM weights
    st, body, dt = post("/completions", {
        "model": "Qwen4", "prompt": "What is 17*23? Answer with just the number.",
        "max_tokens": 16, "temperature": 0}, 120)
    txt = body["choices"][0]["text"] if st == 200 else str(body)[:120]
    ok = "391" in str(txt)
    print("  %-14s %s %.1fs answer=%r" % ("text canary", "PASS" if ok else "FAIL", dt, txt[:60]))
    results.append(ok)
    n_ok = sum(1 for r in results if r)
    print("MM PROBE %d/%d correct" % (n_ok, len(results)))
    print("MM_PROBE " + ("PASS" if n_ok == len(results) else "FAIL"))
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
