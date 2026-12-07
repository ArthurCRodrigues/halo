"""Score saved answers against the known answers of our development set. Free: no judge, no network.

Each answer is one sample. A request scores the share of its samples that pass; a score over requests is the mean
of those shares, with a bootstrap 95% interval over requests. A ``tool_call`` request passes when every call is
valid for the offered tool's schema and the calls equal the stored calls, call and argument order ignored and
numbers compared as numbers. ``confirm``, ``clarify`` and ``no_tool`` requests pass on a text reply with no call.
An answer the client could not use (cut off, or a call it could not parse) fails everywhere.

``strict`` compares every string exactly. ``normalized`` compares a string the schema leaves free (no enum, pattern
or const) after casefold, accent and punctuation removal and whitespace collapse, and an email after casefold.

    uv run --no-project --with jsonschema python competition/tools/devset_score.py \
        --rows competition/data/e001.jsonl --tools competition/data/tools.json \
        --predictions <predictions.jsonl> --out <score.json>
"""

import argparse
import collections
import json
import random
import re
import statistics
import unicodedata
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

MODES = ("strict", "normalized")
CATEGORIES = (
    "single_turn_single_call",
    "single_turn_parallel_calls",
    "multi_turn_single_call",
    "multi_turn_parallel_calls",
    "sequential_dependent_calls",
    "clarification_required",
    "confirmation_required",
    "no_applicable_tool",
)
BOOTSTRAP_DRAWS = 10_000


def free_text(text: str) -> str:
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(ch))
    return " ".join(re.sub(r"[^\w\s]|_", "", text).split())


def canonical(value, field: dict, normalized: bool):
    """A hashable form of an argument value, compared as ``field`` (its schema) and the mode say."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        if not normalized or field.keys() & {"enum", "pattern", "const"}:
            return value
        return value.casefold() if field.get("format") == "email" else free_text(value)
    if isinstance(value, list):
        return tuple(canonical(item, field.get("items", {}), normalized) for item in value)
    if isinstance(value, dict):
        fields = field.get("properties", {})
        return tuple(sorted((key, canonical(item, fields.get(key, {}), normalized)) for key, item in value.items()))
    raise TypeError(f"unexpected argument value {value!r}")


class Tools:
    """The schemas of tools.json, a validator for each, and calls in comparable form."""

    def __init__(self, path: Path):
        entries = json.loads(path.read_text())["tools"]
        self.functions = {entry["tool"]["function"]["name"]: entry["tool"]["function"] for entry in entries}
        self.validators = {
            name: Draft202012Validator(function["parameters"], format_checker=FormatChecker())
            for name, function in self.functions.items()
        }

    def key(self, call: dict, normalized: bool) -> tuple:
        fields = self.functions[call["name"]]["parameters"]["properties"]
        arguments = call.get("arguments") or {}
        return call["name"], tuple(
            sorted((key, canonical(value, fields.get(key, {}), normalized)) for key, value in arguments.items())
        )

    def schema_error(self, call: dict, offered: list) -> str | None:
        """The JSON Schema keyword the call breaks, or "tool not offered"; ``None`` for a valid call."""
        if call["name"] not in offered:
            return "tool not offered"
        error = next(self.validators[call["name"]].iter_errors(call.get("arguments") or {}), None)
        return None if error is None else error.validator


def unusable(answer: dict) -> str | None:
    """The reason AudioFC's harness would refuse this output (``audio_fc.interaction.output_error``)."""
    meta = answer.get("generation_meta", {})
    if meta.get("input_error"):
        return "input error"
    if meta.get("finish_reason") == "length":
        return "cut off"
    if meta.get("invalid_tool_calls"):
        return "unparsed call"
    return None


def judge(row: dict, answer: dict, tools: Tools, normalized: bool) -> tuple[bool, str]:
    """(passed, fault) for one answer; the fault is empty when it passed."""
    if reason := unusable(answer):
        return False, f"unusable output ({reason})"
    known, calls = row["known_answer"], answer.get("calls") or []
    replied = bool((answer.get("response_text") or "").strip())
    if known["decision"] != "tool_call":
        if calls:
            return False, "called when it should have asked or declined"
        return (True, "") if replied else (False, "no text reply")
    if not calls:
        return False, "asked or declined when it should have called" if replied else "no call and no text"
    if any(tools.schema_error(call, row["tools"]) for call in calls):
        return False, "schema_invalid"
    expected = known["tool_calls"]
    if collections.Counter(tools.key(c, normalized) for c in calls) == collections.Counter(
        tools.key(c, normalized) for c in expected
    ):
        return True, ""
    names, wanted = collections.Counter(c["name"] for c in calls), collections.Counter(c["name"] for c in expected)
    if set(names) - set(wanted):
        return False, "wrong tool"
    if set(wanted) - set(names):
        return False, "left a requested call out"
    if names != wanted:
        return False, "right tools, wrong number of calls"
    return False, "right tool, wrong argument"


def pair_calls(expected: list, calls: list, tools: Tools) -> list:
    """For each stored call, the answer's call of the same tool sharing most strict arguments with it."""
    pool, paired = list(calls), []
    for want in expected:
        target = set(tools.key(want, False)[1])
        same = [call for call in pool if call["name"] == want["name"]]
        got = max(same, key=lambda call: len(target & set(tools.key(call, False)[1])))
        pool.remove(got)
        paired.append(got)
    return paired


def bootstrap(values: list, rng: random.Random) -> list:
    draws = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP_DRAWS))
    return [round(draws[int(0.025 * BOOTSTRAP_DRAWS)], 4), round(draws[int(0.975 * BOOTSTRAP_DRAWS) - 1], 4)]


def load_answers(path: Path, rows: list) -> tuple[dict, dict]:
    """Answers by request id, sample by sample, and the run's settings; refuses a file with a gap or two runs."""
    answers: dict = collections.defaultdict(dict)
    runs = set()
    for record in map(json.loads, path.read_text().splitlines()):
        if record.get("sample", 0) in answers[record["id"]]:
            raise SystemExit(f"{record['id']} sample {record.get('sample', 0)} is answered twice")
        answers[record["id"]][record.get("sample", 0)] = record
        runs.add((record.get("run"), record.get("base_seed"), record.get("samples", 1)))
    if len(runs) != 1:
        raise SystemExit(f"the file mixes runs: {sorted(runs, key=str)}")
    (run, base_seed, samples) = runs.pop()
    gaps = [row["id"] for row in rows if sorted(answers[row["id"]]) != list(range(samples))]
    if gaps:
        raise SystemExit(f"{len(gaps)} requests lack some of their {samples} samples, first {gaps[:5]}")
    return answers, {"run": run, "base_seed": base_seed, "samples_per_request": samples}


def took_decoy(row: dict, calls: list, tools: Tools) -> bool | None:
    """Whether a call carries a value the user named and did not want; ``None`` for a request with no decoy."""
    if not row.get("decoys"):
        return None
    for trap in row["decoys"]:
        field = tools.functions[trap["tool"]]["parameters"]["properties"][trap["arg"]]
        unwanted = canonical(trap["value"], field, False)
        for call in calls:
            given = (call.get("arguments") or {}).get(trap["arg"])
            if call["name"] == trap["tool"] and given is not None and canonical(given, field, False) == unwanted:
                return True
    return False


def hard_value_hits(row: dict, calls: list, tools: Tools) -> list:
    """(kind, exact) for each hard value, when the answer called exactly the stored tools; else nothing."""
    expected = row["known_answer"].get("tool_calls") or []
    names = collections.Counter(call["name"] for call in calls)
    if not expected or names != collections.Counter(call["name"] for call in expected):
        return []
    paired = pair_calls(expected, calls, tools)
    hits = []
    for value in row.get("hard_values") or []:
        want, got = expected[value["call"]], paired[value["call"]]
        field = tools.functions[want["name"]]["parameters"]["properties"][value["arg"]]
        given = (got.get("arguments") or {}).get(value["arg"])
        hits.append(
            (value["kind"], canonical(given, field, False) == canonical(want["arguments"][value["arg"]], field, False))
        )
    return hits


def argument_faults(row: dict, calls: list, tools: Tools) -> list:
    """Each argument that differs, strictly, between paired calls to the right tools: "missing", "extra" or
    "different", then the hard value's kind or else the argument's name."""
    expected = row["known_answer"]["tool_calls"]
    faults = []
    for index, (want, got) in enumerate(zip(expected, pair_calls(expected, calls, tools), strict=True)):
        kinds = {value["arg"]: value["kind"] for value in row.get("hard_values") or [] if value["call"] == index}
        fields = tools.functions[want["name"]]["parameters"]["properties"]
        have, need = got.get("arguments") or {}, want["arguments"]
        for key in sorted(need.keys() | have.keys()):
            if key not in have:
                faults.append(f"missing {kinds.get(key, key)}")
            elif key not in need:
                faults.append(f"extra {key}")
            elif canonical(have[key], fields.get(key, {}), False) != canonical(need[key], fields.get(key, {}), False):
                faults.append(f"different {kinds.get(key, key)}")
    return faults


def score(rows: list, answers: dict, tools: Tools) -> dict:
    shares = {mode: collections.defaultdict(list) for mode in MODES}
    outcomes, schema_keywords, wrong_arguments = collections.Counter(), collections.Counter(), collections.Counter()
    decoys, hard = collections.Counter(), collections.defaultdict(collections.Counter)
    verdicts = []
    for row in rows:
        samples = [answers[row["id"]][index] for index in sorted(answers[row["id"]])]
        results = {mode: [judge(row, answer, tools, mode == "normalized") for answer in samples] for mode in MODES}
        habits = [f"wording: {habit}" for habit in row.get("wording") or ["none"]]
        for mode in MODES:
            share = statistics.fmean(passed for passed, _ in results[mode])
            for group in ("all", row["category"], *habits):
                shares[mode][group].append(share)
        for answer, (_, fault) in zip(samples, results["strict"], strict=True):
            calls = answer.get("calls") or []
            outcomes[fault or "passed"] += 1
            if fault == "schema_invalid":
                schema_keywords.update(filter(None, (tools.schema_error(call, row["tools"]) for call in calls)))
            if (took := took_decoy(row, calls, tools)) is not None:
                decoys["answers to a request with a decoy"] += 1
                decoys["took the decoy"] += took
            if unusable(answer) or any(call["name"] not in tools.functions for call in calls):
                continue
            for kind, exact in hard_value_hits(row, calls, tools):
                hard[kind]["values"] += 1
                hard[kind]["exact"] += exact
            if fault == "right tool, wrong argument":
                wrong_arguments.update(argument_faults(row, calls, tools))
        verdicts.append(
            {
                "id": row["id"],
                "category": row["category"],
                **{mode: round(statistics.fmean(passed for passed, _ in results[mode]), 4) for mode in MODES},
                "faults": [fault for _, fault in results["strict"]],
            }
        )
    rng = random.Random(0)
    groups = [group for group in ("all", *CATEGORIES) if group in shares["strict"]]
    habits = sorted(group for group in shares["strict"] if group.startswith("wording: "))
    return {
        "scores": {
            mode: {
                group: {
                    "requests": len(shares[mode][group]),
                    "pass_rate": round(statistics.fmean(shares[mode][group]), 4),
                    "ci95": bootstrap(shares[mode][group], rng),
                }
                for group in groups
            }
            for mode in MODES
        },
        "pass_rate_by_wording": {
            group.removeprefix("wording: "): {
                "requests": len(shares["strict"][group]),
                **{mode: round(statistics.fmean(shares[mode][group]), 4) for mode in MODES},
            }
            for group in habits
        },
        "answers_by_outcome": dict(outcomes.most_common()),
        "schema_invalid_by_keyword": dict(schema_keywords.most_common()),
        "wrong_arguments": dict(wrong_arguments.most_common()),
        "decoys": dict(decoys),
        "hard_values_exact_when_right_tools": {
            kind: {**counts, "rate": round(counts["exact"] / counts["values"], 4)}
            for kind, counts in sorted(hard.items())
        },
        "verdicts": verdicts,
    }


def paired_difference(verdicts: list, other_path: Path) -> dict:
    """Per request, the other run's pass share minus this run's, averaged over requests with a bootstrap 95%
    interval, overall and per category, in both modes."""
    other = {verdict["id"]: verdict for verdict in json.loads(other_path.read_text())["verdicts"]}
    missing = [verdict["id"] for verdict in verdicts if verdict["id"] not in other]
    if missing:
        raise SystemExit(f"{other_path.name} has no verdict for {len(missing)} requests, first {missing[:5]}")
    rng = random.Random(0)
    result = {"other": other_path.name, "definition": "other run's pass share minus this run's, per request"}
    for mode in MODES:
        groups = collections.defaultdict(list)
        for verdict in verdicts:
            gap = other[verdict["id"]][mode] - verdict[mode]
            for group in ("all", verdict["category"]):
                groups[group].append(gap)
        result[mode] = {
            group: {
                "requests": len(groups[group]),
                "mean": round(statistics.fmean(groups[group]), 4),
                "ci95": bootstrap(groups[group], rng),
            }
            for group in ("all", *CATEGORIES)
            if group in groups
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N requests (a trial run)")
    parser.add_argument("--compare-to", type=Path, help="another run's score file, compared request by request")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    rows = rows[: args.limit] if args.limit else rows
    answers, run = load_answers(args.predictions, rows)
    report = {
        "predictions": args.predictions.name,
        **run,
        "requests": len(rows),
        **score(rows, answers, Tools(args.tools)),
    }
    if args.compare_to:
        report["paired_difference"] = paired_difference(report["verdicts"], args.compare_to)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(f"{run['samples_per_request']} samples per request, base seed {run['base_seed']}, run {run['run']}")  # noqa: T201
    print(f"{'group':<28}{'n':>5}{'strict':>8}{'95% interval':>16}{'normalized':>12}{'95% interval':>16}")  # noqa: T201
    for group, strict in report["scores"]["strict"].items():
        normal = report["scores"]["normalized"][group]
        low, high = strict["ci95"]
        n_low, n_high = normal["ci95"]
        print(  # noqa: T201
            f"{group:<28}{strict['requests']:>5}{strict['pass_rate']:>8.1%}{f'{low:.1%}-{high:.1%}':>16}"
            f"{normal['pass_rate']:>12.1%}{f'{n_low:.1%}-{n_high:.1%}':>16}"
        )
    extra = ("pass_rate_by_wording", "answers_by_outcome", "schema_invalid_by_keyword", "wrong_arguments", "decoys")
    print(json.dumps({key: report[key] for key in (*extra, "hard_values_exact_when_right_tools")}, indent=1))  # noqa: T201
    if args.compare_to:
        print(json.dumps(report["paired_difference"], indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
