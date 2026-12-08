# /// script
# requires-python = ">=3.12"
# dependencies = ["jsonschema>=4.23", "pyarrow>=17"]
# ///
"""Check the tool library and a file of requests built from it.

    uv run competition/tools/check_requests.py \
        --tools competition/data/tools.json --requests competition/data/fifty.jsonl \
        --audiofc ../data/audiofc/v1.0.parquet

Exits 1 and lists every problem found. --audiofc is optional; without it the
near-copy checks against AudioFC's functions and transcripts are skipped.
"""

import argparse
import collections
import difflib
import json
import re
import sys

import pyarrow.parquet as pq
from jsonschema import Draft202012Validator
from request_values import example_values, spoken_stream

SPLITS = {"train", "dev", "fresh"}
# AudioFC's eight task names, so a score by category lines up with the benchmark's.
CATEGORY_DECISION = {
    "single_turn_single_call": "tool_call",
    "single_turn_parallel_calls": "tool_call",
    "multi_turn_single_call": "tool_call",
    "multi_turn_parallel_calls": "tool_call",
    "sequential_dependent_calls": "tool_call",
    "clarification_required": "clarify",
    "confirmation_required": "confirm",
    "no_applicable_tool": "no_tool",
}
HARD_VALUE_KINDS = {"amount", "code", "date", "digits", "email", "phone", "spelled_name", "time"}
NEAR_COPY_RATIO = 0.8
# Kinds whose characters are said one by one, so the spoken turns can be read back and compared with the argument.
READ_BACK_KINDS = {"code", "digits", "email", "phone", "spelled_name"}
# A generated row's id is its batch and number. Hand-written rows say values in ways the read-back does not parse.
GENERATED_ID = re.compile(r"^[a-z]\d{3}-\d{6}$")
SPOKEN_FORBIDDEN = re.compile(r"[0-9@+$€£#%&/=_]")
# The spoken habits a generated row can list in its optional `wording` field.
WORDING = {
    "aside", "correction", "decoy", "doubled_digits", "filler", "hesitation", "lead_in", "refer_back", "restart",
    "spelled_out",
}  # fmt: skip


def load_tools(path, problems):
    with open(path) as f:
        library = json.load(f)
    tools = {}
    for entry in library["tools"]:
        fn = entry["tool"]["function"]
        name = fn["name"]
        if name in tools:
            problems.append(f"tools: {name} appears twice, so it cannot belong to one split only")
        if entry["split"] not in SPLITS:
            problems.append(f"tools: {name} has split {entry['split']!r}, expected one of {sorted(SPLITS)}")
        Draft202012Validator.check_schema(fn["parameters"])
        tools[name] = entry
    return tools


def check_against_audiofc(tools, parquet_path, problems):
    registry = {}
    for cell in pq.read_table(parquet_path, columns=["tools"]).column("tools").to_pylist():
        for raw in cell:
            fn = json.loads(raw)["function"]
            registry[fn["name"]] = fn["description"]
    for name, entry in tools.items():
        desc = entry["tool"]["function"]["description"]
        for afc_name, afc_desc in registry.items():
            name_ratio = difflib.SequenceMatcher(None, name, afc_name).ratio()
            desc_ratio = difflib.SequenceMatcher(None, desc.lower(), afc_desc.lower()).ratio()
            if name_ratio >= NEAR_COPY_RATIO or desc_ratio >= NEAR_COPY_RATIO:
                problems.append(
                    f"tools: {name} is close to AudioFC's {afc_name} (name {name_ratio:.2f}, description {desc_ratio:.2f})"
                )
    return len(registry)


def check_against_audiofc_turns(rows, parquet_path, problems):
    """Refuse a user turn that shares 80% or more of its words with an AudioFC user turn, counted both ways."""
    theirs = []
    for turns in pq.read_table(parquet_path, columns=["turns"]).column("turns").to_pylist():
        theirs += [set(re.findall(r"[a-z0-9']+", t["content"].lower())) for t in turns if t["role"] == "user"]
    holders = collections.defaultdict(list)
    for i, words in enumerate(theirs):
        for word in words:
            holders[word].append(i)
    for r in rows:
        for t in r["turns"]:
            if t["role"] != "user":
                continue
            ours = set(re.findall(r"[a-z0-9']+", t["written"].lower()))
            shared = collections.Counter(i for word in ours for i in holders.get(word, ()))
            for i, n in shared.items():
                if n / (len(ours) + len(theirs[i]) - n) >= NEAR_COPY_RATIO:
                    problems.append(f"{r['id']}: {t['written']!r} is close to an AudioFC turn")
                    break
    return len(theirs)


def check_call(rid, call, offered, tools, problems):
    name = call["name"]
    if name not in offered:
        problems.append(f"{rid}: calls {name}, which is not among the offered tools")
        return
    validator = Draft202012Validator(
        tools[name]["tool"]["function"]["parameters"], format_checker=Draft202012Validator.FORMAT_CHECKER
    )
    for error in validator.iter_errors(call["arguments"]):
        problems.append(f"{rid}: {name} arguments do not fit the schema: {error.message}")


def check_category(r, calls, problems):
    rid, category, turns = r["id"], r["category"], r["turns"]
    if category not in CATEGORY_DECISION:
        problems.append(f"{rid}: unknown category {category!r}")
        return
    decision = r["known_answer"]["decision"]
    if decision != CATEGORY_DECISION[category]:
        problems.append(f"{rid}: category {category} expects decision {CATEGORY_DECISION[category]}, found {decision}")
    if decision != "tool_call":
        return
    after_result = turns[-1]["role"] == "tool"
    if after_result != (category == "sequential_dependent_calls"):
        problems.append(f"{rid}: only a sequential_dependent_calls request ends on a tool result")
    if category == "sequential_dependent_calls":
        return
    users = sum(t["role"] == "user" for t in turns)
    if (users > 1) != category.startswith("multi_turn"):
        problems.append(f"{rid}: category {category} does not fit {users} user turns")
    if (len(calls) > 1) != category.endswith("parallel_calls"):
        problems.append(f"{rid}: category {category} does not fit {len(calls)} known calls")


def check_wording(r, calls, user_written, problems):
    """The optional fields `wording` and `decoys`: a decoy is said, and it is never the value the answer holds."""
    rid, known, decoys = r["id"], r["known_answer"], r.get("decoys", [])
    for tag in set(r.get("wording", [])) - WORDING:
        problems.append(f"{rid}: unknown wording {tag!r}")
    if "wording" in r and bool(decoys) != ("decoy" in r["wording"]):
        problems.append(f"{rid}: the wording field and the decoys field disagree on whether a decoy was said")
    for decoy in decoys:
        if decoy["said"] not in user_written:
            problems.append(f"{rid}: decoy {decoy['said']!r} does not appear in the written user turns")
        if decoy["arg"] in known.get("missing", []):
            problems.append(f"{rid}: decoy for {decoy['arg']}, the detail the user is supposed to leave out")
        for call in calls:
            if call["name"] == decoy["tool"] and call["arguments"].get(decoy["arg"]) == decoy["value"]:
                problems.append(f"{rid}: the known answer holds {decoy['value']!r}, which the user said not to use")


def check_rules(r, tools, rules, problems):
    """A request that says for itself which tools ask first: its descriptions and its `confirm_first` list agree.

    Every offered tool's description, the request's own or the library's, holds one of the library's sentences
    exactly when the request lists the tool, and nothing else of the description changes.
    """
    rid, own, listed = r["id"], r.get("descriptions", {}), r["confirm_first"]
    sentences = sorted({*rules["library"].values(), *rules["per_request"].get(r["split"], [])}, key=len, reverse=True)
    for name in [*own, *listed]:
        if name not in r["tools"]:
            problems.append(f"{rid}: describes or lists {name}, which it does not offer")
    for name in r["tools"]:
        if name not in tools:
            continue
        library = tools[name]["tool"]["function"]["description"]
        shown = own.get(name, library)
        held = [s for s in sentences if s in shown]
        if bool(held) != (name in listed):
            problems.append(f"{rid}: the description of {name} and the confirm_first list disagree")
        bare = library
        for sentence in sentences:
            shown, bare = shown.replace(sentence, ""), bare.replace(sentence, "")
        if " ".join(shown.split()) != " ".join(bare.split()):
            problems.append(f"{rid}: the request's description of {name} changes more than the sentence about asking")


def check_request(r, tools, rules, problems):
    rid = r["id"]
    offered = r["tools"]
    if len(set(offered)) != len(offered):
        problems.append(f"{rid}: a tool is offered twice")
    for name in offered:
        if name not in tools:
            problems.append(f"{rid}: offers unknown tool {name}")
        elif tools[name]["split"] != r["split"]:
            problems.append(f"{rid}: a {r['split']} request offers {name}, a {tools[name]['split']} tool")
    turns = r["turns"]
    if turns[-1]["role"] not in ("user", "tool"):
        problems.append(f"{rid}: the last turn must be the user's or a tool result")
    user_written = " ".join(t["written"] for t in turns if t["role"] == "user")
    said_aloud = spoken_stream(" ".join(t["spoken"] for t in turns if t["role"] == "user"))
    for t in turns:
        if t["role"] == "user" and SPOKEN_FORBIDDEN.search(t["spoken"]):
            problems.append(
                f"{rid}: spoken form holds a symbol or digit a synthesizer would read its own way: {t['spoken']!r}"
            )
        for call in t.get("tool_calls", []):
            check_call(rid, call, offered, tools, problems)

    known = r["known_answer"]
    calls = known.get("tool_calls") or known.get("pending_calls") or []
    for call in calls:
        check_call(rid, call, offered, tools, problems)
    check_category(r, calls, problems)
    decision = known["decision"]
    if "reply" in known and (decision == "tool_call" or not isinstance(known["reply"], str) or not known["reply"]):
        problems.append(f"{rid}: a reply belongs only to an answer that is not a call, and it must be text")
    asked_before = any(t["role"] == "assistant" and "text" in t for t in turns[:-1])
    if "confirm_first" in r:
        check_rules(r, tools, rules, problems)
    for call in calls:
        needs_confirm = tools.get(call["name"], {}).get("confirm_first", False)
        if "confirm_first" in r:
            needs_confirm = call["name"] in r["confirm_first"]
        # A model that copied the example in place of listening would be right. Refused in training rows only:
        # the generator draws those again and leaves development and fresh rows as they were first drawn.
        for arg, value in call["arguments"].items() if r["split"] == "train" else ():
            if call["name"] in tools and str(value) in example_values(tools[call["name"]]["tool"]["function"]):
                problems.append(
                    f"{rid}: the answer's {arg} is the example value the description of {call['name']} shows"
                )
        if decision == "tool_call" and needs_confirm and not asked_before:
            problems.append(f"{rid}: calls {call['name']}, which needs a confirmation turn first")
        if decision == "confirm" and not needs_confirm:
            problems.append(f"{rid}: asks to confirm {call['name']}, which acts without confirmation")
    if decision == "clarify":
        props = tools[known["tool"]]["tool"]["function"]["parameters"]["properties"]
        for missing in known["missing"]:
            if missing not in props:
                problems.append(f"{rid}: missing detail {missing} is not a parameter of {known['tool']}")

    check_wording(r, calls, user_written, problems)
    for h in r["hard_values"]:
        if h["kind"] not in HARD_VALUE_KINDS:
            problems.append(f"{rid}: hard value kind {h['kind']!r} is not one of {sorted(HARD_VALUE_KINDS)}")
        if not isinstance(h.get("corrected", False), bool):
            problems.append(f"{rid}: hard value field corrected must be true or false")
        if h["said"] not in user_written:
            problems.append(f"{rid}: hard value {h['said']!r} does not appear in the written user turns")
        if h["call"] >= len(calls) or h["arg"] not in calls[h["call"]]["arguments"]:
            problems.append(
                f"{rid}: hard value points at call {h['call']} argument {h['arg']}, which the known answer lacks"
            )
        elif GENERATED_ID.match(rid) and h["kind"] in READ_BACK_KINDS and not h.get("corrected"):
            wanted = re.sub(r"[^A-Z0-9]", "", str(calls[h["call"]]["arguments"][h["arg"]]).upper())
            if wanted not in said_aloud:
                problems.append(f"{rid}: the spoken turns do not carry {h['arg']} = {wanted}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tools", required=True)
    parser.add_argument("--requests")
    parser.add_argument("--audiofc")
    args = parser.parse_args()

    problems = []
    report = []
    tools = load_tools(args.tools, problems)
    with open(args.tools) as f:
        rules = json.load(f).get("confirm_rules", {"library": {}, "per_request": {}})
    splits = {s: sum(e["split"] == s for e in tools.values()) for s in sorted(SPLITS)}
    report.append(f"tools: {len(tools)} ({', '.join(f'{n} {s}' for s, n in splits.items())})")
    if args.audiofc:
        report.append(f"compared with {check_against_audiofc(tools, args.audiofc, problems)} AudioFC functions")

    if args.requests:
        with open(args.requests) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        ids = [r["id"] for r in rows]
        for rid in {i for i in ids if ids.count(i) > 1}:
            problems.append(f"{rid}: id used more than once")
        for r in rows:
            check_request(r, tools, rules, problems)
        counts = {}
        for r in rows:
            counts[(r["split"], r["category"])] = counts.get((r["split"], r["category"]), 0) + 1
        report.append(f"requests: {len(rows)}, hard values: {sum(len(r['hard_values']) for r in rows)}")
        if args.audiofc:
            turns = check_against_audiofc_turns(rows, args.audiofc, problems)
            report.append(f"compared with {turns} AudioFC user turns")
        for (split, category), n in sorted(counts.items()):
            report.append(f"  {split:5} {category:26} {n}")

    report += [f"PROBLEM {p}" for p in problems]
    report.append(f"{len(problems)} problems" if problems else "all checks passed")
    sys.stdout.write("\n".join(report) + "\n")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
