"""A second synthetic workload. Two follow-ups branch from the same long notebook."""

from itertools import product
import json
import random
import unicodedata

_PLACES = "Linden Portico Rillhaven Eastcliff Halcyon Orchard Summit Tidepool Ironwood Cavern Lindenfield Ember Bluff Leyden Bayview Jasper Glenhaven Alto Cottonwood Hearth Sundial Prairie Tidewater Juniper".split()
_TOPICS = ("loading docks", "exhibition lighting", "entry signs", "print labelling", "late visitors",
           "paint curing", "school groups", "audio guides", "shipping crates", "floor changes")
_NOUNS = ("breathing spaces", "west corridors", "timber rails", "woven curtains", "packing benches",
          "ceramic works", "cotton gloves", "task lights", "counterweights", "glass cabinets",
          "guide maps", "extension leads", "ventilation fans", "wooden racks", "curtain tracks",
          "hinged screens", "overhead blinds", "brass uprights", "paper mockups", "linoleum seams",
          "stepped plinths", "hanging supports", "ticket stations", "storage chests", "velvet ropes")
_VERBS = "raised separated matched installed checked reinforced catalogued located shifted labelled measured covered rejected numbered rebuilt repaired unwrapped sketched surveyed documented".split()
_FLAGS = ("a daylight change", "an uneven threshold", "a motion sensor", "an early coach",
          "wet weather", "a broken seal", "an acoustic leak", "a loose rivet", "a paint test",
          "a delivery delay", "a narrow stair", "a handrail survey", "a rehearsal overrun")
_PEOPLE = "Cleo Rafi Priya Bruno Saskia Lyra Inez Hal Mei Amara Nina Cole Hadi Sima Laurie Nico Farah Jolene Oren Ezra Milton Naomi".split()
_COMPANIES = ("Amber Freight", "Greystone Transit", "Trillium Logistics", "Alpine Road",
              "Starling Cargo", "Sunbeam Transport", "Fox River", "Harbour Express")
_REASON = ("reed fibres", "cedar veneer", "calfskin bindings", "woven silk",
           "birch bark", "rice paper", "starch paste", "chalk pigments")


def exhibit(seed, branch="archive", paragraphs=9):
    if branch not in ("archive", "recent") or not 5 <= paragraphs <= 16:
        raise ValueError("unsupported variant")
    rng = random.Random(seed)
    sites = list(product(_PLACES, _TOPICS))
    rng.shuffle(sites)
    choose = rng.choice
    names = rng.sample(_PEOPLE, 4)
    old, approved, denied = rng.sample(_COMPANIES, 3)
    # Draw the facts first. Proposals never change an authorized state.
    depot = choose("Wrenhurst Belvedere Stonehaven Clocktower Dockside Greyhaven".split())
    reason, other = rng.sample(_REASON, 2)
    phrase = choose("mellow lucid brisk silent subtle open hollow".split()) + " " + choose(
        "raven anchor tulip tempest sail current pebble".split())
    incidents = {
        74: ({'phrase': phrase, 'material': reason, 'courier': old},
             f"At {depot} depot the humidity exception covers {reason}. "
             f"The verbal handoff phrase is {phrase!r}. For now the approved courier is {old}."),
        110: ({'courier': approved},
              f"Correction for {depot} depot. Revoke {old}. The only approved replacement courier is {approved}."),
        143: ({}, f"Someone proposed {denied} for {depot}. Declined. No change to the courier on record."),
        145: ({}, f"Different depot, {depot} Annex. Its exception is for {other} and its phrase is copper star."),
        179: ({'priority': 'translation'}, "The director has moved translation ahead of publicity as our first priority."),
        233: ({'lead': names[3]}, f"The captions lead is {names[3]}. Keep that assignment through opening."),
    }
    facts = {}
    rows = []
    for i, (place, topic) in enumerate(sites):
        if i >= 215:
            topic = "caption placement in " + choose(("the upper room", "the annex", "the entrance", "the refuge"))
        n = rng.randrange(1000, 9000)
        prompt = choose((
            f"What did the {place} team decide on {topic} in file {n}?",
            f"Summarize {place}'s review of {topic} from file {n}.",
            f"For {place}, clarify the open points on {topic} in the {n} log.",
            f"Can we sign off on {topic} at {place}? Check note {n}.",
            f"Read {n} on {topic} and explain the {place} decision.",
            f"Walk me through the {topic} debate at {place}, record {n}.",
        ))
        report = []
        for _ in range(paragraphs):
            actor, reviewer = rng.sample(_PEOPLE, 2)
            a, b, c = rng.sample(_NOUNS, 3)
            verb, issue = choose(_VERBS), choose(_FLAGS)
            amount, days = rng.randint(2, 37), rng.randint(2, 18)
            report.append(choose((
                f"{actor} {verb} the {a} after {issue}, while {reviewer} held {amount} {b} back for a separate trial alongside the {c}.",
                f"With {issue} to account for, {reviewer} set a {days}-day limit for the {b} and {actor} {verb} all {amount} {a}.",
                f"At {place}, {actor} {verb} {amount} {a} near the {b}, prompting {reviewer} to move the {c} until the following week.",
                f"The crew accepted {amount} {c} conditionally because of {issue}, but {reviewer} still wanted the {b} near the {a} for {days} days.",
                f"Before {reviewer} signed the note about {issue}, {actor} {verb} the {a} alongside {amount} {c} to leave space for the {b}.",
                f"Would {amount} {b} fit beside the {a} despite {issue}? {actor} thought so, provided {reviewer} cleared the {c} within {days} days.",
                f"After {actor} {verb} the {c}, {reviewer} found {amount} {b} that had to be isolated for {days} days pending a check of the {a}.",
                f"{reviewer} cited {issue} when asking why the {a} were so far from the {c}, so {actor} {verb} all {amount} {b} again.",
            )))
        if i in incidents:
            update, text = incidents[i]
            facts.update(update)
            report.insert(len(report) // 2, text)
        rows.extend([{"role": "user", "content": prompt}, {"role": "assistant", "content": "\n".join(report)}])
    text = "\n".join(r['content'] for r in rows)
    if text.count(phrase) != 1 or len(set(text.splitlines())) != len(text.splitlines()):
        raise ValueError("fixture collision")
    if branch == "archive":
        labels = ("phrase", "courier", "material", "priority")
        task = (f"Switch back to {depot} depot itself, excluding the Annex. "
                "Give its exact verbal handoff phrase, currently approved courier, "
                "the material covered by the humidity exception and the director's current first priority.")
    else:
        labels = ("lead", "priority")
        task = "Give the captions lead's first name and the director's current first priority."
    question = task + " Return only one JSON object with these keys in order: " + ", ".join(labels) + "."
    return rows, question, {k: facts[k] for k in labels}


def grade(answer, expected):
    """Score each field with a strict schema. Reject duplicate keys and extra text."""
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError("duplicate key")
        return d

    def norm(value):
        return unicodedata.normalize("NFC", value.strip()).casefold()

    try:
        data = json.loads(answer, object_pairs_hook=unique)
        if type(data) is not dict or list(data) != list(expected) or not all(type(v) is str for v in data.values()):
            raise ValueError("incorrect schema")
        return {k: norm(data[k]) == norm(v) for k, v in expected.items()}
    except (ValueError, TypeError, RecursionError):
        return {k: False for k in expected}
