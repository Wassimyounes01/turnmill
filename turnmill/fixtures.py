"""Purely synthetic long tasks. The answer key is kept out of the conversation builder's query."""

import json
import random


def ledger(seed, rounds=70, entries=20, *, variant=0):
    """Build a new field notebook with an early decision, tool evidence and a late amendment."""
    if not 24 <= rounds <= 150 or not 8 <= entries <= 90:
        raise ValueError("unsupported fixture dimensions")
    rng = random.Random(seed)
    colors = "blue orange amber mint silver hazel coral violet ochre pearl teal gold rust grey white green".split()
    sites = "dune quarry ford ridge orchard pier lagoon crossing marsh inlet bank cabin trail meadow bluff falls".split()
    parts = "bridge gauge valve bearing cable bolt sensor latch door wheel plug clamp dial hinge bracket sleeve".split()
    reasons = "cleaning testing inspection balancing isolation replacement alignment calibration".split()
    actions = "sent secured returned transferred routed assigned delivered moved".split()
    nouns = rng.sample(colors, 6)
    field = [n + " " + k for n, k in zip(nouns, rng.sample(sites, len(nouns)))]
    values = [str(n) for n in rng.sample(range(10001, 99999), 9)]
    identifiers = ("permit", "bearing", "scanner", "dispatch", "waybill", "voucher", "receipt")
    if variant % 2:
        identifiers = ("lot", "insulator", "meter", "transfer", "consignment", "authorization", "ticket")
    a, b, c, d, e, f, g = identifiers
    rows = []
    start, middle, lookup, change = 3, rounds // 3, rounds // 2, 2 * rounds // 3
    for n in range(rounds):
        section = rng.randrange(100000, 999999)
        request = rng.choice((
            f"Check batch {section}. Preserve specific exceptions in the notebook.",
            f"Review the register for section {section} and keep the record in order.",
            f"Continue to page {section}. Log each disposition for the next shift.",
            f"Audit review {section}. Include the underlying notes in your report.",
            f"Confirm the work in column {section} and file the field entries.",
        ))
        if n == start:
            request += f" The approved {a} at {field[0]} is {values[0]}. This identifier stays fixed."
        if n == middle:
            request += f" Set the {field[1]} {b} reference to {values[1]} for now."
        if n == change:
            request += (f" Correction, the {field[1]} {b} value {values[1]} is void."
                        f" The replacement {b} number at {field[1]} is {values[2]}.")
        if n == rounds - 1:
            request += f" The last {g} for {field[5]} is {values[6]}."
        if n == lookup:
            request += f" Retrieve the {field[2]} {c} record, including its {d} and {e}."
        rows.append(dict(role="user", content=request))
        if n == lookup:
            key = f"call_{section}"
            args = json.dumps({"site": field[2], "device": c, "index": values[3]})
            fn = dict(name="read_register", arguments=args)
            rows.append(dict(role="assistant", content="", tool_calls=[dict(type="function", id=key, function=fn)]))
            rows.append(dict(role="tool", name=fn["name"], tool_call_id=key, content=(
                f"{field[2]} {c} inspection passed. Its {d} number was {values[4]}. "
                f"The {e} confirmation was {values[5]}.")))
        report = []
        for j in range(entries):
            part = rng.choice(parts)
            loc = rng.choice(colors) + " " + rng.choice(sites)
            cause = rng.choice(reasons)
            count, who = rng.randint(2, 47), rng.randint(101, 999)
            ref = rng.randrange(1000000, 9999999)
            action = rng.choice(actions)
            facts = (
                f"{ref} / Crew {who} {action} {count} {part} units to {loc} for {cause}.",
                f"On {ref}, {loc} requested {cause} of {count} {part} units. Team {who} {action} them.",
                f"Team {who}, order {ref}: {count} {part} units {action} for {cause} near {loc}.",
                f"{loc.title()} recorded {count} units of type {part} under {ref}, {action} by crew {who} for {cause}.",
                f"{cause.title()} at {loc}: under log {ref}, team {who} {action} {count} {part} units.",
            )
            report.append(rng.choice(facts))
        if n == middle:
            report.insert(entries // 2, f"Exception in the {field[3]} report. Its {f} code is {values[7]}.")
        if n == start:
            report.insert(1, f"The linked {field[4]} manifest is {values[8]}.")
        rows.append(dict(role="assistant", content="\n".join(report)))
    question = (
        f"From the notebook, what are the {field[0]} {a}, final corrected {field[1]} {b}, "
        f"{field[2]} {c} lookup index used in the call, its {d}, its {e}, "
        f"the {field[3]} {f}, the {field[4]} manifest and the latest {field[5]} {g}? "
        "Return those eight five-digit values in that order, as a single comma-separated line. "
        "No labels, explanation or other text."
    )
    expected = ",".join(values[i] for i in (0, 2, 3, 4, 5, 7, 8, 6))
    return rows, question, expected
