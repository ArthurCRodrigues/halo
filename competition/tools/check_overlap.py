# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Check that the training requests and the exam requests share no tool, name, value or sentence.

    uv run competition/tools/check_overlap.py --tools competition/data/tools.json \
        --train competition/data/b001.jsonl --exam competition/data/e001.jsonl

The training side is every row of the --train files whose split is train. The exam side is every row of the
--exam files whose split is dev or fresh. One file can be given to both. Exits 1 and lists every problem.
"""

import argparse
import collections
import json
import math
import re
import sys

EXAM_SPLITS = ("dev", "fresh")
# A sentence shorter than this, such as "Which day?", is common speech and can be on both sides. So can one
# with fewer words than the second number beside a hard value, such as "It's 4." or "At 9:15 a.m."
SENTENCE_WORDS = 4
VALUE_SENTENCE_WORDS = 2
NEAR_COPY_RATIO = 0.8
NEAR_COPY_WORDS = 4
# A code, number, phone or email shorter than this can repeat by chance, as the three characters of "E21" do.
HARD_VALUE_CHARS = 6
LONG_VALUE_KINDS = {"code", "digits", "phone", "email"}
SHARED_PHRASE_WORDS = 4


def load_side(paths, splits):
    rows = []
    for path in paths:
        with open(path) as f:
            rows += [row for row in map(json.loads, filter(str.strip, f)) if row["split"] in splits]
    return rows


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def spoken_texts(row):
    """Everything said in the row: each user turn as written, and each assistant turn that is text."""
    return [t.get("written") or t["text"] for t in row["turns"] if t["role"] == "user" or "text" in t]


def own_words(text, row):
    """The words of a text that are not one of the row's hard values.

    The way a time, a date or a number is said belongs to the language, and the same value can be drawn on both
    sides, so "At 4 o'clock in the afternoon." has one word of its own.
    """
    left = words(text)
    values = [words(h["said"]) for h in [*row["hard_values"], *row.get("decoys", [])]]
    for value in sorted(values, key=len, reverse=True):
        for i in range(len(left) - len(value) + 1):
            if value and left[i : i + len(value)] == value:
                left[i : i + len(value)] = []
                break
    return left


def sentences(row):
    """Each sentence of the row that has enough words of its own to be somebody's wording."""
    found = set()
    for text in spoken_texts(row):
        for sentence in re.split(r"(?<=[.?!])\s+", text):
            own = own_words(sentence, row)
            if len(own) >= (SENTENCE_WORDS if len(own) == len(words(sentence)) else VALUE_SENTENCE_WORDS):
                found.add(" ".join(words(sentence)))
    return found


def calls_of(row):
    known = row["known_answer"]
    calls = [*known.get("tool_calls", []), *known.get("pending_calls", [])]
    return calls + [call for t in row["turns"] for call in t.get("tool_calls", [])]


def names(row, schemas):
    """Argument values that are free text: a title, a place, a person. A schema that fixes the form is not a name."""
    found = set()
    for call in calls_of(row):
        for arg, value in call["arguments"].items():
            schema = schemas[call["name"]].get(arg, {})
            if isinstance(value, str) and not {"enum", "pattern", "format"} & set(schema):
                found.add(value.lower())
    return found


def is_long_kind(schema):
    """Whether a detail holds a code, a number string, a phone or an email, going by its schema.

    A date, a time, an amount or a count can be the same on both sides: how it is said belongs to the language.
    """
    return schema.get("format") == "email" or ("pattern" in schema and ":" not in schema["pattern"])


def long_values(row, schemas):
    said = {h["said"] for h in row["hard_values"] if h["kind"] in LONG_VALUE_KINDS}
    said |= {d["said"] for d in row.get("decoys", []) if is_long_kind(schemas[d["tool"]].get(d["arg"], {}))}
    return {value for value in said if sum(ch.isalnum() for ch in value) >= HARD_VALUE_CHARS}


def gathered(rows, pick):
    """Each thing `pick` finds in a row, with the id of the first row that holds it."""
    seen = {}
    for row in rows:
        for thing in pick(row):
            seen.setdefault(thing, row["id"])
    return seen


def shared(kind, train, exam, pick, problems):
    ours, theirs = gathered(train, pick), gathered(exam, pick)
    for thing in sorted(set(ours) & set(theirs)):
        problems.append(f"{kind} {thing!r} is in training ({ours[thing]}) and in the exam ({theirs[thing]})")
    return len(ours), len(theirs)


def near_copies(train, exam, problems):
    """An exam turn that shares 80% or more of its own words with a training turn, counted both ways.

    Returns the largest share found. Two turns that share half their words have one of the rarer half of
    either in common, so only training turns that hold one of those are compared: a pair under 50% is not seen.
    """
    turns = [(row["id"], set(own_words(text, row))) for row in train for text in spoken_texts(row)]
    turns = [(rid, bag) for rid, bag in turns if len(bag) >= NEAR_COPY_WORDS]
    holders = collections.defaultdict(list)
    for i, (_, bag) in enumerate(turns):
        for word in bag:
            holders[word].append(i)
    closest = 0
    for row in exam:
        for text in spoken_texts(row):
            bag = set(own_words(text, row))
            if len(bag) < NEAR_COPY_WORDS:
                continue
            rarest = sorted(bag, key=lambda word: len(holders.get(word, ())))[: len(bag) - math.ceil(len(bag) / 2) + 1]
            for i in {i for word in rarest for i in holders.get(word, ())}:
                shared = len(bag & turns[i][1])
                ratio = shared / (len(bag) + len(turns[i][1]) - shared)
                closest = max(closest, ratio)
                if ratio >= NEAR_COPY_RATIO:
                    problems.append(f"turn {text!r} of {row['id']} is close to a turn of {turns[i][0]}")
                    break
    return closest


def phrases(rows):
    found = collections.Counter()
    for row in rows:
        for text in spoken_texts(row):
            for sentence in re.split(r"(?<=[.?!])\s+", text):
                run = [w for w in words(sentence) if not w.isdigit()]
                found.update(
                    " ".join(run[i : i + SHARED_PHRASE_WORDS]) for i in range(len(run) - SHARED_PHRASE_WORDS + 1)
                )
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tools", required=True)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--exam", nargs="+", required=True)
    args = parser.parse_args()

    with open(args.tools) as f:
        library = json.load(f)["tools"]
    schemas = {e["tool"]["function"]["name"]: e["tool"]["function"]["parameters"]["properties"] for e in library}
    train, exam = load_side(args.train, ("train",)), load_side(args.exam, EXAM_SPLITS)
    if not train or not exam:
        sys.exit(
            "One side is empty: --train needs rows whose split is train, --exam rows whose split is dev or fresh."
        )

    problems = []
    report = [f"training requests: {len(train)}, exam requests: {len(exam)}"]
    checks = [
        ("tool", lambda row: {*row["tools"], *(call["name"] for call in calls_of(row))}),
        ("name", lambda row: names(row, schemas)),
        ("value", lambda row: long_values(row, schemas)),
        ("sentence", sentences),
    ]
    for kind, pick in checks:
        ours, theirs = shared(kind, train, exam, pick, problems)
        report.append(f"{kind}s: {ours} in training, {theirs} in the exam")
    closest = near_copies(train, exam, problems)
    report.append(f"closest exam turn to any training turn: {closest:.0%} of their own words shared")

    ours, theirs = phrases(train), phrases(exam)
    both = {p: n for p, n in theirs.items() if p in ours}
    share = sum(both.values()) / max(1, sum(theirs.values()))
    report.append(
        f"runs of {SHARED_PHRASE_WORDS} words in the exam that training also holds: {share:.1%} "
        "(common speech such as 'in the morning'; reported, not refused)"
    )
    report += [f"  {n:5} {p}" for p, n in sorted(both.items(), key=lambda item: -item[1])[:15]]
    report += [f"PROBLEM {p}" for p in problems]
    report.append(f"{len(problems)} problems" if problems else "all checks passed")
    sys.stdout.write("\n".join(report) + "\n")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
