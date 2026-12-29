"""Compare full, native and extractive views on one synthetic conversation.

Offline by default. The optional live trial sends generated text only to the
operator's explicit, already-running loopback model. No arbitrary tools.
"""

import argparse
import json
from pathlib import Path
import random
import secrets
import sys
import time

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE), str(BASE.parent)]

from lab import worker
from turnmill import trial
from turnmill.install import route


def full(seed, case):
    rows, query, target = trial.scenario(seed, case)
    if query is None:
        assert case == "inflight" and rows[-1]["role"] == "tool"
        return rows, target
    return [*rows, {"role": "user", "content": query}], target


def score(result, handoff_ms, aux_ms):
    return {**result, "handoff_ms": handoff_ms, "summary_ms": aux_ms,
            "first_answer_ms": handoff_ms + aux_ms + result["answer_first_ms"],
            "end_to_end_ms": handoff_ms + aux_ms + result["answer_ms"]}


def losses(data):
    out = {}
    for other in ("full", "fresh"):
        prior, after = data[other], data["cpu"]
        if len(prior["fields"]) != len(after["fields"]):
            raise ValueError("Different cases cannot be compared.")
        out[other] = {"answer_lost": prior["exact"] and not after["exact"],
                      "fields_lost": [i+1 for i, (a, b) in enumerate(zip(prior["fields"], after["fields"]))
                                      if a and not b]}
    return out


def validate_archive(case, channel, sid):
    if case == "inflight":
        # The worker checks both exact source rows after the database reopens.
        denied = channel.read("session_search", {"session_id": "different", "query": "inspection"})
        assert not json.loads(denied["result"])["success"]
        return
    term = "courier" if case in ("archive", "recent") else "inspection"
    q = channel.read("session_search", {"session_id": sid, "query": term, "limit": 1, "detail": "full",
                                        "role_filter": "user,assistant,tool"})
    result = json.loads(q["result"])
    item = result["results"][0]
    assert item["session_id"] == sid
    anchor = item["match_message_id"]
    page = channel.read("session_search", {"session_id": sid, "around_message_id": anchor, "window": 1})
    scroll = json.loads(page["result"])
    assert scroll["session_id"] == sid and scroll["around_message_id"] == anchor
    assert len([m for m in scroll["messages"] if m["id"] == anchor and m.get("anchor") is True]) == 1
    miss = channel.read("session_search", {"around_message_id": anchor})
    assert not json.loads(miss["result"])["success"]
    denied = channel.read("session_search", {"session_id": "different", "query": term})
    assert not json.loads(denied["result"])["success"]


def compare(source, packages, case, seed, *, printer=print, api=None, marker=False, model="local-example",
            order=None, python=None):
    """Measure the serial answer path, excluding scratch process creation and verification."""
    history, target = full(seed, case)
    if order is None:
        order = random.Random(seed).sample(trial.ARMS, len(trial.ARMS))
    assert sorted(order) == sorted(trial.ARMS)
    options = dict(source=source, packages=packages, case=case, seed=seed, python=python)
    inference_seed = 1 + seed % (2**30 - 2)
    start = time.monotonic()
    printer({"case": case, "seed": seed, "order": order, "live": api is not None})
    with worker(**options) as (cpu, reader):
        assert cpu["messages"][-1] == history[-1]
        validate_archive(case, reader, cpu["sid"])
        with worker(**options, native=True) as (base, _):
            aux = base["summary_input"]
            assert base["tools"] == cpu["tools"]
        printer({"rows": cpu["rows"], "archive_verified": True, "active": len(cpu["messages"]),
                 "fixture_and_preflight_ms": (time.monotonic() - start) * 1000,
                 "stored_originals": cpu["originals"], "handoff_ms": cpu["ms"], "summary_input_rows": len(aux)})
        if api is None:
            return None
        data = {}
        for kind in order:
            arm_start = time.monotonic()
            extra = handoff = 0.0
            if kind == "fresh":
                request = trial.build(model, aux, inference_seed, checkpoint=True, marker=marker)
                response = api("aux", request)
                if response["finish"] != "stop" or response["message"].get("tool_calls"):
                    raise RuntimeError("Incomplete native summary.")
                extra = response["total"]
                with worker(**options, native=True, summary=response["message"]["content"]) as (applied, _):
                    if applied["summary_input"] != aux:
                        raise RuntimeError("Native summary input changed. Refusing a stale reply.")
                    rows = applied["messages"]
                    handoff = applied["ms"]
            elif kind == "cpu":
                rows = cpu["messages"]
                handoff = cpu["ms"]
            else:
                rows = history
            assert rows[-1] == history[-1]

            def invoke(messages, tools, step):
                body = trial.build(model, messages, inference_seed, tools)
                return api(f"{kind}-{step}", body)

            result = trial.solve(rows, cpu["tools"], target, invoke, reader.read)
            data[kind] = score(result, handoff, extra)
            data[kind]["driver_wall_ms"] = (time.monotonic() - arm_start) * 1000
            printer({"arm": kind, **data[kind]})
    lost = losses(data)
    printer({"lost_from": lost, "complete": all(x["exact"] for x in data.values())})
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--packages", required=True, type=Path)
    parser.add_argument("--case", choices=trial.KINDS, default="ledger")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run", action="store_true", help="submit synthetic tasks to the specified local model")
    parser.add_argument("--model")
    parser.add_argument("--url")
    parser.add_argument("--checkpoint-flag", action="store_true",
                        help="only for relays implementing the hermes_checkpoint extension")
    args = parser.parse_args()
    if sys.flags.optimize:
        parser.error("use Python without optimization")
    if args.run:
        if not args.model or not args.url:
            parser.error("a live trial requires an explicit model and loopback URL")
        route(args.model, args.url)
    seed = args.seed if args.seed is not None else secrets.randbits(120)
    if not 0 <= seed < 2**128:
        parser.error("seed must be a nonnegative 128-bit integer")
    result = compare(args.source, args.packages, args.case, seed,
                     model=args.model, marker=args.checkpoint_flag,
                     printer=lambda obj: print(json.dumps(obj, allow_nan=False), flush=True),
                     api=(lambda _, body: trial.send(args.url, body)) if args.run else None)
    if result is not None and (not all(x["exact"] for x in result.values())):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
