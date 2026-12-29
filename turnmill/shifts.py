"""A single human request, a long run of distinct jobs, then an unseen follow-up."""

import json
import random


def shifts(seed, case="jobs", *, batches=60, lines=42):
    if case not in ("jobs", "followup", "inflight") or not (30 <= batches <= 80 and 12 <= lines <= 80):
        raise ValueError("unsupported shift")
    rng = random.Random(seed)
    pick = rng.choice
    colors = "teal orange peach green crimson copper beige red yellow violet pearl silver navy".split()
    plants = "tulip freesia poppy rose iris lily daisy thyme mint fern lotus basil clover ginger".split()
    fixtures = [" ".join([a, b]) for a in colors for b in plants]
    sites = rng.sample(fixtures, batches)
    verbs = "shipped received filed checked routed archived queued examined transferred measured".split()
    objects = "crates boxes pallets parcels packages records cards bins shipments folders tickets".split()
    routes = "Bayfield Brookdale Cedarmont Northgate Eastwick Lakeview Westport Fairford Highwood".split()
    initial, old, new, final = rng.sample(range(10000, 99999), 4)
    targets = rng.sample(range(100000, 999999), batches)
    readings = rng.sample(range(1000000, 9999999), batches)
    item = 0 if case == "inflight" else rng.randrange(batches // 5, batches // 2)
    rows = [dict(role="user", content=(
        f"Review the warehouse batches. The permanent desk number is {initial}. "
        "Keep the job receipts and any changes of shift so the next clerk can ask about them."))]
    for i, site in enumerate(sites):
        key = f"job_{i+1}"
        args = json.dumps({"site": site, "batch": targets[i]})
        call = dict(type="function", id=key, function=dict(name="inspect_batch", arguments=args))
        progress = ""
        if i == 1:
            progress = f"For this shift the proposed loading bay was {old}."
        elif i == batches//2:
            progress = f"Correction. Bay {old} was canceled. The active loading bay is now {new}."
        elif i % 11 == 0:
            progress = f"I reviewed {i} of the depots. Some inspections remain."
        rows.append(dict(role="assistant", content=progress, tool_calls=[call]))
        report = []
        for j in range(lines):
            who, where = rng.sample(routes, 2)
            ref = rng.randrange(10000000, 99999999)
            n, m = rng.randrange(10, 95), rng.randrange(3, 22)
            report.append(f"Order {ref}. {who} {pick(verbs)} {n} {pick(objects)} for {where} "
                          f"through lane {m} on route {i+1}, stop {j+1}.")
        report.insert(lines//2, f"Inspection of {site} returned warehouse receipt {readings[i]}.")
        if case == "inflight" and i == batches - 1:
            report.append(f"The closing inventory counter reads {final}.")
        body = json.dumps({"output": "\n".join(report), "exit_code": 0, "error": None})
        rows.append(dict(role="tool", name="inspect_batch", tool_call_id=key, content=body))
    if case != "inflight":
        rows.append(dict(role="assistant", content=f"The closing inventory counter reads {final}."))
    if case in ("jobs", "inflight"):
        task = (f"For {sites[item]} what were the six-digit batch argument sent to inspect_batch and the "
                "seven-digit warehouse receipt in its result? Also give the currently active loading bay, "
                "the permanent desk and the closing inventory counter.")
        fields = {"batch": str(targets[item]), "receipt": str(readings[item]), "bay": str(new),
                  "desk": str(initial), "counter": str(final)}
    else:
        task = "What are the active loading bay after the correction, permanent desk and closing inventory counter?"
        fields = {"bay": str(new), "desk": str(initial), "counter": str(final)}
    question = task + " Return a single JSON object with string values. Keys in order: " + ", ".join(fields) + "."
    if case == "inflight":
        # The answer was requested before the run. There is no new final user
        # message. Its early result must be available by exact archive row.
        rows[0]["content"] += " Once the final inventory counter appears, answer the following. " + question
        question = None
    return rows, question, fields
