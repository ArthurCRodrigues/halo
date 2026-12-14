"""Generate b010 and its extended tool library without changing generator v9 inputs."""

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

BATCH = "b010"
SEED = 10
ROWS = 480
FIRST = "Alwen Bexen Celyn Darven Elric Fenna Gwenn Halen Ivren Jorva Kaelin Lirra Maelis Nyran Orlen Prynn Quen Riven Saren Torin Ulwen Veyra Wren Xylen Ylva Zoren".split()
LAST = "Ashmere Brindle Caskin Dovell Eversh Fairn Glethen Hestel Irwell Jexley Kendrel Lornell Merrow Norvale Orwick Pellen Quirke Rasker Selwyn Trevick Uldren Vanner Westrell Yarrowfield".split()
# Slots are independently selected so that the actual values must be heard.
SCENARIOS = {
    "queue_workroom_brief": {
        "open": ("Queue a workroom brief", "Put a handoff brief in the workroom", "File a workshop handoff"),
        "lead": ("Leave the", "Set the", "Move the", "Bring the"),
        "subject": ("painted sample case", "spare canvas frame", "boxed hinge kit", "wrapped display panel", "labelled hardware tray", "folded backdrop"),
        "place": ("beside the rolling rack", "under the cork shelf", "next to the sorting bench", "against the padded wall", "near the loading alcove"),
        "follow": ("so the morning crew can check it before opening", "so the installer can match it to the sketch", "and keep the outer wrapping on until pickup"),
        "array": ("proof sheet", "cloth cover", "layout sketch", "sample envelope"),
    },
    "lodge_rehearsal_memo": {
        "open": ("Lodge a rehearsal memo", "Save a memo for rehearsal", "Add a memo to the rehearsal packet"),
        "lead": ("Review the", "Run through the", "Start with the", "Repeat the"),
        "subject": ("closing scene", "entrance sequence", "quiet transition", "opening cue", "curtain call pattern", "spoken introduction"),
        "place": ("in the side studio", "by the practice curtains", "on the marked platform", "away from the main foyer", "in the upstairs hall"),
        "follow": ("and pause after the first signal for the stage lead", "before the late crew comes in to share the floor", "and leave enough time for the cast to ask questions"),
        "array": ("cue notes", "blocking diagram", "running order", "lighting sketch"),
    },
    "record_garden_handoff": {
        "open": ("Record a garden handoff", "Put a handoff in the garden log", "Save a note for the garden crew"),
        "lead": ("Bring the", "Check the", "Leave the", "Move the"),
        "subject": ("planting tray", "bagged seedlings", "covered compost tub", "rain barrel lid", "bundle of labels", "potting scoop"),
        "place": ("near the wooden trellis", "inside the shaded shed", "beside the watering station", "at the gravel entrance", "under the bench by the fence"),
        "follow": ("before the volunteers gather for the afternoon briefing", "and keep the walkway clear for the delivery cart", "so the next crew can finish the remaining beds"),
        "array": ("bed map", "plant checklist", "watering notes", "shed inventory"),
    },
    "file_exhibit_agenda": {
        "open": ("File an exhibit agenda", "Save an agenda for the exhibit crew", "Log an agenda for the exhibit"),
        "lead": ("Start with the", "Review the", "Discuss the", "Look over the"),
        "subject": ("visitor route", "mounting plan", "display label layout", "loan case schedule", "gallery opening notes", "accessibility map"),
        "place": ("in the education room", "near the mock display", "in the back gallery", "at the meeting table", "beside the model entrance"),
        "follow": ("and save time for the volunteers to raise any concerns", "before deciding which tasks need a follow up", "and give the installation crew time to propose changes"),
        "array": ("route sketch", "label proof", "opening program", "room plan"),
    },
}
ROUTING = ("workroom", "rehearsal desk", "garden office", "gallery desk")
PRIORITIES = ("routine", "urgent")
SEPARATORS = {".": "dot", "-": "hyphen", "_": "underscore"}
MAIL_DOMAINS = ("crewmail", "workroompost", "handoffdesk", "fieldnotebox", "studioletter", "taskrelay")
STRING = {"type": "string"}


def tool_entry(name, scenario, structured_key):
    if structured_key == "attachments":
        structured = {"type": "array", "minItems": 2, "maxItems": 2, "uniqueItems": True,
                      "items": {"type": "string", "enum": list(scenario["array"])}}
    else:
        structured = {"type": "object", "additionalProperties": False, "required": ["desk", "priority"],
                      "properties": {"desk": {"type": "string", "enum": list(ROUTING)},
                                     "priority": {"type": "string", "enum": list(PRIORITIES)}}}
    properties = {
        "contact_name": STRING,
        "delivery_email": {"type": "string", "format": "email"},
        "brief": STRING,
        structured_key: structured,
    }
    return {
        "domain": "hard_batch", "split": "train", "confirm_first": False,
        "tool": {"type": "function", "function": {
            "name": name,
            "description": f"{scenario['open'][0]} for an explicitly named contact. Store the complete dictated brief and the requested {structured_key}.",
            "parameters": {"type": "object", "properties": properties, "required": list(properties),
                           "additionalProperties": False},
        }},
    }


def request(index, person, scenario_key, distractors, rng):
    function, structured_key = scenario_key
    scenario = SCENARIOS[function]
    first, last = person
    name = f"{first} {last}"
    spelled = " ".join(name.upper().replace(" ", ""))
    separator = rng.choice(tuple(SEPARATORS))
    domain = rng.choice(MAIL_DOMAINS)
    email = f"{first[0].lower()}{separator}{last.lower()}@{domain}.example"
    spoken_email = f"{first[0]} {SEPARATORS[separator]} {last} at {domain} dot example"
    contact = f"Contact {name}, spelled {spelled}."
    opener = rng.choice(scenario["open"])
    email_lead = rng.choice(("Use the address", "Send the copy to", "The delivery address is"))
    head_written = f"{opener}. {contact} {email_lead} {email}."
    head_spoken = f"{opener}. {contact} {email_lead} {spoken_email}."
    brief = " ".join(rng.choice(scenario[k]) for k in ("lead", "subject", "place", "follow"))
    args = {"contact_name": name, "delivery_email": email, "brief": brief}
    if structured_key == "attachments":
        first_item, second_item = rng.sample(scenario["array"], 2)
        args[structured_key] = [first_item, second_item]
        detail = f"Attach the {first_item} and the {second_item}."
    else:
        desk, priority = rng.choice(ROUTING), rng.choice(PRIORITIES)
        args[structured_key] = {"desk": desk, "priority": priority}
        detail = f"Route it to the {desk} as {priority}."
    tail = f"The brief should say: {brief}. {detail}"
    if index % 4 or len(f"{head_spoken} {tail}".split()) > 60:
        turns = [
            {"role": "user", "written": head_written, "spoken": head_spoken},
            {"role": "assistant", "text": "What should the brief say, and how should I file it?"},
            {"role": "user", "written": tail, "spoken": tail},
        ]
        category = "multi_turn_single_call"
    else:
        turns = [{"role": "user", "written": f"{head_written} {tail}", "spoken": f"{head_spoken} {tail}"}]
        category = "single_turn_single_call"
    offered = [function, *rng.sample(distractors, 7)]
    rng.shuffle(offered)
    return {
        "id": f"{BATCH}-{index:06}", "split": "train", "category": category,
        "context": {"datetime": "2026-12-01T10:00:00", "timezone": "America/Chicago", "locale": "en-US", "currency": "USD"},
        "tools": offered, "turns": turns, "known_answer": {"decision": "tool_call", "tool_calls": [
            {"name": function, "arguments": args},
        ]},
        "hard_values": [
            {"call": 0, "arg": "contact_name", "said": name, "kind": "spelled_name"},
            {"call": 0, "arg": "delivery_email", "said": email, "kind": "email"},
        ],
    }


def audit(rows):
    counts = Counter()
    for row in rows:
        args = row["known_answer"]["tool_calls"][0]["arguments"]
        written = " ".join(turn["written"] for turn in row["turns"] if turn["role"] == "user")
        spoken = " ".join(turn["spoken"] for turn in row["turns"] if turn["role"] == "user")
        leaves = args.get("attachments") or list(args["routing"].values())
        if not all(value in spoken for value in [args["contact_name"], args["brief"], *leaves]):
            raise ValueError(f"{row['id']}: a target value is missing from the audio transcript")
        if not all(value in written for value in [args["delivery_email"], args["brief"], *leaves]):
            raise ValueError(f"{row['id']}: a target value is missing from the written turn")
        if max(len(turn["spoken"].split()) for turn in row["turns"] if turn["role"] == "user") > 60:
            raise ValueError(f"{row['id']}: spoken turn is too long")
        counts.update(value["kind"] for value in row["hard_values"])
        counts["long_free_text"] += len(args["brief"].split()) >= 12
        counts["top_level_arguments"] += len(args)
        counts["scalar_values"] += len(args) - 1 + len(leaves)
        counts["arrays"] += "attachments" in args
        counts["objects"] += "routing" in args
    for key in ("email", "spelled_name", "long_free_text"):
        if 10 * counts[key] < counts["scalar_values"]:
            raise ValueError(f"{key}: below ten percent of scalar values")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-tools", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.base_tools.read_bytes()
    outputs = [args.out / f"{BATCH}{suffix}" for suffix in (".jsonl", "-tools.json", "-manifest.json")]
    if any(path.exists() for path in outputs):
        parser.error("output already exists; use an empty output directory")
    library = json.loads(raw)
    distractors = [entry["tool"]["function"]["name"] for entry in library["tools"] if entry["split"] == "train"]
    rng = random.Random(SEED)
    keys = [(name, "attachments" if i % 2 == 0 else "routing") for i, name in enumerate(SCENARIOS)]
    for name, structured in keys:
        library["tools"].append(tool_entry(name, SCENARIOS[name], structured))
    people = rng.sample(list(itertools.product(FIRST, LAST)), ROWS)
    rows = [request(index, person, keys[(index - 1) % len(keys)], distractors, rng)
            for index, person in enumerate(people, 1)]
    counts = audit(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    rows_body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    tools_body = (json.dumps(library, ensure_ascii=False, indent=2) + "\n").encode()
    outputs[0].write_bytes(rows_body)
    outputs[1].write_bytes(tools_body)
    manifest = {"batch": BATCH, "rows": ROWS, "seed": SEED, "minimum_long_text_words": 12, "counts": counts,
                "rows_sha256": hashlib.sha256(rows_body).hexdigest(),
                "tools_sha256": hashlib.sha256(tools_body).hexdigest(),
                "base_tools_sha256": hashlib.sha256(raw).hexdigest()}
    outputs[2].write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
