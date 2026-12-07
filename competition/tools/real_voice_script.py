# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Choose and order the development requests that people read aloud for the real-voice test.

    uv run competition/tools/real_voice_script.py \
        --exam competition/data/e002.jsonl --excluded competition/data/e002-excluded.json \
        --out competition/data/real-voice-script.jsonl

Every clip we train and score on is synthesized. The real-voice test asks people to read development requests,
so each human recording has a synthesized twin of the same words with a known answer. This tool picks which
requests are read and in which order. It reads no score and no model answer.

The choice follows three rules, since each person records as many requests as they like:

1. The first ``--core`` requests are the same for everyone, in the same order. On them a speaker who is harder
   to understand can be told apart from a request that is harder.
2. The share of each of the eight categories in the script is its share of the scored development set, and
   within a category the requests are drawn evenly across the kinds of value they carry.
3. The order spreads each category, and within it each class of value, evenly along the script. Any first part
   of the script, and any run of it, is then a mix close to the whole, so a person who stops early still leaves
   a balanced sample.

One seed fixes the result. The output has one line per request, in reading order. Each of its ``turns`` is one
clip to record, numbered as the synthesized clips are (``<id>-u<turn>.wav``), with the assistant's line that
comes before it, for the reader to know what they are answering.
"""

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

# A value that has to be heard exactly, character by character; the clip checker looks for these in a clip.
EXACT_KINDS = {"code", "digits", "phone", "email", "spelled_name"}


def unit(seed: int, *parts: str) -> float:
    """A number in [0, 1) fixed by the seed and the parts."""
    digest = hashlib.sha256("|".join([str(seed), *parts]).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def value_class(row: dict) -> str:
    """exact: a code, digit string, phone, email or spelled name; worked: only dates, times, amounts; none."""
    kinds = {value["kind"] for value in row["hard_values"]}
    if kinds & EXACT_KINDS:
        return "exact"
    return "worked" if kinds else "none"


def shares(counts: dict[str, int], total: int) -> dict[str, int]:
    """Split ``total`` in proportion to ``counts``, by largest remainder."""
    whole = sum(counts.values())
    exact = {key: total * count / whole for key, count in counts.items()}
    out = {key: int(value) for key, value in exact.items()}
    by_remainder = sorted(counts, key=lambda key: (-(exact[key] - out[key]), key))
    for key in by_remainder[: total - sum(out.values())]:
        out[key] += 1
    return out


def spread(groups: dict[str, list], seed: int, label: str) -> list:
    """Merge the groups so that each is spread evenly: item j of a group of n sits at (j + 0.5) / n."""
    keyed = []
    for name, items in groups.items():
        for j, item in enumerate(items):
            keyed.append(((j + 0.5) / len(items), unit(seed, label, name, str(j)), item))
    return [item for _, _, item in sorted(keyed, key=lambda entry: entry[:2])]


def draw(rows: list[dict], take: int, seed: int) -> list[dict]:
    """``take`` rows drawn at even steps from the rows sorted by their kinds of value, from a seeded start."""
    ordered = sorted(
        rows, key=lambda row: (sorted({v["kind"] for v in row["hard_values"]}), unit(seed, "draw", row["id"]))
    )
    start = unit(seed, "start", ordered[0]["category"])
    return [ordered[int((i + start) * len(ordered) / take)] for i in range(take)]


def script_line(order: int, core: bool, row: dict) -> dict:
    turns, before, n = [], None, 0
    for turn in row["turns"]:
        if turn["role"] == "user":
            n += 1
            turns.append({"turn": n, "before": before, "spoken": turn["spoken"]})
            before = None
        elif turn["role"] == "assistant" and "text" in turn:
            before = turn["text"]
    return {
        "order": order,
        "core": core,
        "id": row["id"],
        "category": row["category"],
        "values": value_class(row),
        "turns": turns,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--exam", type=Path, required=True, help="the development set, such as competition/data/e002.jsonl"
    )
    parser.add_argument("--excluded", type=Path, required=True, help="the requests left out of every score")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=300, help="requests in the script")
    parser.add_argument("--core", type=int, default=20, help="requests at the start that every speaker reads")
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()

    excluded = {entry["id"] for entry in json.loads(args.excluded.read_text())["excluded"]}
    rows = [json.loads(line) for line in args.exam.read_text().splitlines() if line.strip()]
    scored = [row for row in rows if row["id"] not in excluded]
    by_category = collections.defaultdict(list)
    for row in scored:
        by_category[row["category"]].append(row)

    quota = shares({category: len(found) for category, found in by_category.items()}, args.size)
    chosen = {}
    for category, found in sorted(by_category.items()):
        picked = draw(found, quota[category], args.seed)
        by_class = collections.defaultdict(list)
        for row in sorted(picked, key=lambda row: unit(args.seed, "order", row["id"])):
            by_class[value_class(row)].append(row)
        chosen[category] = spread(dict(sorted(by_class.items())), args.seed, category)
    ordered = spread(chosen, args.seed, "script")

    lines = [script_line(i + 1, i < args.core, row) for i, row in enumerate(ordered)]
    problems = []
    if len({line["id"] for line in lines}) != args.size:
        problems.append("a request was chosen twice")
    for line, row in zip(lines, ordered, strict=True):
        spoken = [turn for turn in row["turns"] if turn["role"] == "user"]
        if len(line["turns"]) != len(spoken) or not 1 <= len(spoken) <= 3:
            problems.append(f"{row['id']}: {len(spoken)} spoken turns")
        if line["turns"][0]["before"] is not None or any(turn["before"] is None for turn in line["turns"][1:]):
            problems.append(f"{row['id']}: a later turn without the assistant's line before it")
    if problems:
        sys.stderr.write("\n".join(problems) + "\n")
        return 1

    args.out.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))

    report = [f"seed {args.seed}; {len(scored)} scored requests of {len(rows)}; wrote {args.out}"]

    def describe(name: str, part: list[dict], source: list[dict]) -> None:
        clips = sum(len(line["turns"]) for line in part)
        words = sum(len(turn["spoken"].split()) for line in part for turn in line["turns"])
        categories = collections.Counter(line["category"] for line in part)
        classes = collections.Counter(line["values"] for line in part)
        kinds = collections.Counter(value["kind"] for row in source for value in row["hard_values"])
        report.append(f"{name}: {len(part)} requests, {clips} clips, {words} words")
        for title, counts in (("categories", categories), ("value classes", classes), ("kinds of value", kinds)):
            report.append(f"  {title}: " + ", ".join(f"{key} {count}" for key, count in sorted(counts.items())))

    describe("scored set", [script_line(0, False, row) for row in scored], scored)
    describe("script", lines, ordered)
    describe("core", lines[: args.core], ordered[: args.core])
    sys.stdout.write("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
