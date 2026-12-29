"""Run from the checkout or an optional local installation."""

import argparse
import json
import re
from pathlib import Path
import sys
import time

from . import __version__
from .extract import checkpoint, strict_history, well_formed
from .fixtures import ledger
from .install import check, install, verify, remove
from .pins import REVISION


def demo(seed):
    rows, question, expected = ledger(seed, rounds=96, entries=38)
    before = json.dumps(rows, ensure_ascii=False)
    t0 = time.perf_counter_ns()
    if not strict_history(rows) or not well_formed(rows):
        raise ValueError("unexpected fixture")
    body = checkpoint(rows[1:158], question)
    elapsed = (time.perf_counter_ns() - t0) / 1e6
    if json.dumps(rows, ensure_ascii=False) != before:
        raise RuntimeError("selector changed its input")
    if not body:
        # Selection may decline ambiguous evidence. Keep that outcome visible
        # and separate from a verified checkpoint or a corrupted source.
        print(json.dumps({"status": "declined", "seed": seed, "rows": len(rows),
                          "source_unchanged": True, "selection_ms": round(elapsed, 2),
                          "reason": "No checkpoint selected. Keep the original history."}, indent=2))
        return 1
    # This demo deliberately includes the protected head, tail and user quotes.
    # The real integration test obtains those from the actual Hermes engine.
    view = body + "\n" + "\n".join(m["content"] for i, m in enumerate(rows)
                                    if m["role"] == "user" or i < 1 or i >= 158)
    selected = len(set(re.findall(r"\b\d{5}\b", view)) & set(expected.split(",")))
    result = {"scope": "synthetic selection only, no database, Hermes or inference",
              "seed": seed, "status": "complete" if selected == 8 else "incomplete",
              "source_unchanged": True,
              "rows": len(rows), "unique_lines": len({s for m in rows for s in m["content"].splitlines()}),
              "input_chars": sum(len(m["content"]) for m in rows), "view_chars": len(view),
              "selected_fields": selected, "fields": 8,
              "selection_ms": round(elapsed, 2)}
    print(json.dumps(result, indent=2))
    return int(result["selected_fields"] != result["fields"])


def main(argv=None):
    cli = argparse.ArgumentParser(prog="turnmill", description="Local, archive-backed context selection for Hermes")
    cli.add_argument("--version", action="version", version=__version__)
    sub = cli.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="run a synthetic CPU selection check")
    p.add_argument("--seed", type=int, default=7351)
    for name in ("check", "install", "verify", "remove"):
        p = sub.add_parser(name)
        if name in ("check", "install"):
            p.add_argument("--source", type=Path, required=True, help="root of the Hermes Agent checkout")
        if name != "check":
            p.add_argument("--home", type=Path, required=True, help="explicit Hermes profile directory")
        if name == "install":
            p.add_argument("--model", required=True, help="exact local server model ID")
            p.add_argument("--url", required=True, help="http://127.0.0.1:PORT/v1")
            p.add_argument("--fresh", action="store_true", help="write an example config in an empty profile")
            p.add_argument("--lines", action="store_true", help="also install the opt-in terminal line codec")
    args = cli.parse_args(argv)
    if args.command == "demo":
        return demo(args.seed)
    if args.command == "check":
        print(f"Matched {check(args.source)} source files at {REVISION}.")
    elif args.command == "install":
        files = install(args.home, args.source, args.model, args.url, lines=args.lines, fresh=args.fresh)
        print(f"Verified {len(files)} new files.")
        if not args.fresh:
            print("Existing settings are untouched. Activate the engine with the documented config.")
    elif args.command == "verify":
        print(f"Verified {len(verify(args.home))} local files. Runtime activation requires the integration check.")
    elif args.command == "remove":
        print(f"Removed {remove(args.home)} verified files.")
    return 0


def cli():
    try:
        return main()
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        print(f"Operation stopped ({type(exc).__name__}). {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(cli())
