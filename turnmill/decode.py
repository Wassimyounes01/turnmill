"""Opt-in synthetic decode experiment against an operator-specified idle local server.

This tool submits only generated strings. It does not start a server, modify
settings, read profiles, collect model output to disk, retry or enable a winner.
"""

import argparse
from contextlib import closing
from hashlib import sha256
import http.client
import json
import math
import random
import secrets
import statistics
import time
from urllib.parse import urlsplit

from .install import route

ARMS = {
    "stock": {},
    "one": {"samplers": ["penalties", "top_k"], "top_k": 1},
    "direct": {"samplers": ["penalties", "temperature"]},
    "device": {"samplers": ["penalties", "temperature"], "backend_sampling": True},
}


def task(seed, index):
    rng = random.Random(seed)
    names = ("alder birch cedar dune elm fern grove heath iris jetty kelp larch maple nest olive pine "
             "quartz river stone thyme violet willow").split()
    rows = rng.sample(names, 14)
    ids = ["".join(rng.choices("23456789", k=4)) for _ in range(15)]
    kind = index % 6
    if kind == 0:
        expected = "\n".join(f"{a}={b}" for a, b in zip(rows, ids))
        query = "Return these fourteen lines exactly. Keep all lower case labels and digits, in the same order.\n" + expected
    elif kind == 1:
        expected = "\n".join(f"{q}: the {a} box is sealed." for q, a in enumerate(rows, 1))
        query = ("Replace [status] with sealed everywhere in the following list. Return only the updated list.\n"
                 + expected.replace("sealed", "[status]"))
    elif kind == 2:
        expected = "\n".join("set " + x + " = " + y for x, y in zip(rows, ids))
        query = ("Return the configuration below verbatim, with only the last value changed to " + ids[13]
                 + ".\n" + expected.rsplit(" ", 1)[0] + " " + ids[14])
    elif kind == 3:
        expected = "\n".join(f"{i+1}. {v}" for i, v in enumerate(rows))
        query = ("Convert this ordered sequence to a numbered list, one entry per line, with the exact format "
                 "1. label and starting at one. Preserve order. No extra text.\n" + ", ".join(rows))
    elif kind == 4:
        expected = "\n".join(f'print("{v}")' for v in rows)
        query = ('Write a Python print statement per word in order. Exactly one per line with double quotes, '
                 'no blank lines or code fences. Example for cat is print("cat").\n' + " ".join(rows))
    else:
        expected = "\n".join(f"{x.upper()} {b}" for x, b in zip(rows, ids))
        query = "Return only the following lines with words in uppercase. Do not change numbers or spacing.\n" + expected.lower()
    return [{"role": "system", "content": "Return just the requested plain text. No preamble, quotes around the answer, or Markdown fences."},
            {"role": "user", "content": query}], expected


def long_task(seed, index):
    """An extended copy or deterministic substitution. No learned answer key."""
    rng = random.Random(seed)
    start = rng.randint(101, 505)
    colors = "amber blue coral gold gray green lilac orange pink teal violet yellow".split()
    names = "alder birch cedar dune elm fern grove iris jetty olive pine stone".split()
    items = rng.sample([(c, n) for c in colors for n in names], 72)
    expected = "\n".join(f"Desk {i} | {color} {item} | ready" for i, (color, item) in enumerate(items, start))
    header = "Copy these 72 lines exactly. Preserve order, spacing and punctuation."
    source = expected
    if index % 2:
        header = "Replace pending with ready on every line. Make no other change."
        source = expected.replace("ready", "pending")
    return [{"role": "system", "content": "Output only the requested lines as plain text. No introduction or code fence."},
            {"role": "user", "content": header + "\n" + source}], expected


def request(model, seed, index, arm, *, extended=False):
    messages, expected = (long_task if extended else task)(seed, index)
    return {"model": model, "messages": messages, "stream": True, "stream_options": {"include_usage": True},
            "cache_prompt": False, "seed": seed, "max_tokens": 1536 if extended else 384, "temperature": 0,
            "reasoning_effort": "low", **ARMS[arm]}, expected


def observe(stream, started, expected):
    answer, hidden, timing = [], [], {}
    done, stop, first = False, None, None
    size = 0
    for line in stream:
        size += len(line)
        if size > 2_000_000 or time.monotonic() - started > 180:
            raise ValueError("bounded response exceeded")
        if not line.strip() or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise ValueError("expected a server-sent event")
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        row = json.loads(data)
        if "error" in row or len(row.get("choices", [])) > 1:
            raise ValueError("invalid event")
        timing.update(row.get("timings") or {})
        for choice in row.get("choices", []):
            if stop or choice.get("index", 0) != 0:
                raise ValueError("unexpected generation")
            delta = choice.get("delta") or {}
            if delta.get("tool_calls") or delta.get("function_call") or delta.get("refusal"):
                raise ValueError("unexpected tool or refusal")
            piece = delta.get("content") or ""
            if first is None and piece.strip():
                first = (time.monotonic() - started) * 1000
            answer.append(piece)
            hidden.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
            stop = choice.get("finish_reason")
    elapsed = (time.monotonic() - started) * 1000
    if not done or stop != "stop" or first is None or not timing:
        raise ValueError("no normal completion or no llama.cpp timings")
    text = "".join(answer)
    for key, minimum in (("prompt_n", 0), ("cache_n", 0), ("predicted_n", 2)):
        if type(timing.get(key)) is not int or timing[key] < minimum:
            raise ValueError("invalid token count")
    for key in ("predicted_ms", "predicted_per_second"):
        if type(timing.get(key)) not in (float, int) or not math.isfinite(timing[key]) or timing[key] <= 0:
            raise ValueError("invalid prediction timing")
    count = timing["predicted_n"] - 1
    duration = timing["predicted_ms"]
    if count < 1 or duration <= 0 or abs(timing["predicted_per_second"] - 1000 * count / duration) > 0.005:
        raise ValueError("incompatible prediction clock")
    for k in ("draft_n", "draft_n_accepted"):
        if k in timing and (type(timing[k]) is not int or timing[k] < 0):
            raise ValueError("invalid draft count")
    return dict(matches=text.strip() == expected, visible_ms=first, elapsed_ms=elapsed, tokens=count,
                draft=timing.get("draft_n"), accepted=timing.get("draft_n_accepted"),
                predicted_ms=duration, prompt=timing["prompt_n"], cached=timing["cache_n"],
                response=sha256(text.encode()).digest(), trace=sha256("".join(hidden).encode()).digest())


def trial(url, model, seed, index, arm, *, extended=False):
    route(model, url)
    body, goal = request(model, seed, index, arm, extended=extended)
    data = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    with closing(http.client.HTTPConnection("127.0.0.1", urlsplit(url).port, timeout=90)) as conn:
        started = time.monotonic()
        conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json",
                     "Connection": "close", "Accept": "text/event-stream", "X-Hermes-Priority": "low"})
        r = conn.getresponse()
        if r.status != 200 or "text/event-stream" not in r.getheader("Content-Type", ""):
            raise ValueError(f"unsupported local response (HTTP {r.status})")
        return observe(r, started, goal)


def compare(pairs, baseline="stock"):
    agreed = [p for p in pairs if all(p[0][k] == p[1][k] for k in
                                     ("prompt", "cached", "tokens", "trace", "response", "draft", "accepted"))
              and p[0]["cached"] == 0 and p[0]["matches"] and p[1]["matches"]]
    rows = {}
    for i, label in enumerate((baseline, "challenger")):
        rows[label] = dict(exact=sum(p[i]["matches"] for p in pairs),
                           wall_ms=statistics.median(p[i]["elapsed_ms"] for p in pairs),
                           first_visible_ms=statistics.median(p[i]["visible_ms"] for p in pairs),
                           paired_tps=(1000 * sum(p[i]["tokens"] for p in agreed) /
                                       sum(p[i]["predicted_ms"] for p in agreed)) if agreed else None)
    return dict(total=len(pairs), comparable=len(agreed), lost=sum(
                p[0]["matches"] and not p[1]["matches"] for p in pairs), **rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--challenger", choices=sorted(set(ARMS) - {"stock"}), required=True)
    parser.add_argument("--baseline", choices=("stock", "direct"), default="stock")
    parser.add_argument("--long", action="store_true", help="use 72-line deterministic copy and substitution tasks")
    parser.add_argument("--count", type=int, choices=(4, 8, 12, 24), default=12)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run", action="store_true", help="submit the synthetic pairs to a ready, idle server")
    args = parser.parse_args()
    if args.baseline == args.challenger:
        parser.error("choose two different sampler requests")
    route(args.model, args.url)
    seed = args.seed if args.seed is not None else secrets.randbits(63)
    trials = random.Random(seed).sample(range(100000, 2**30), args.count)
    print(json.dumps({"seed": seed, "baseline": args.baseline, "challenger": args.challenger, "long": args.long,
                      "pairs": 2 * len(trials), "active": args.run}))
    if not args.run:
        return
    pairs = []
    for repeat in range(2):
        for i, n in enumerate(trials):
            arms = [args.baseline, args.challenger]
            swap = (i + repeat) % 2
            values = {k: trial(args.url, args.model, n, i, k, extended=args.long)
                      for k in (reversed(arms) if swap else arms)}
            pair = [values[k] for k in arms]
            pairs.append(pair)
            print(json.dumps({"index": i, "seed": n, "repeat": repeat, "order": "BA" if swap else "AB",
                              "results": [{k: v for k, v in r.items() if k not in ("response", "trace")}
                                          for r in pair]}), flush=True)
    print(json.dumps(compare(pairs, args.baseline), indent=2))


if __name__ == "__main__":
    main()
