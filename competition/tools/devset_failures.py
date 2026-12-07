"""Where the saved answers of several runs fail on the development set, from devset_score.py's own verdicts.

For each run: the faults by category, the score it would have had if every value of one kind had been written as
stored (the answer is otherwise left as it is), and how often each kind of value is right. Runs are compared value
by value on the values both wrote. Nothing is served and no judge is asked: a name the judge never ruled on
counts as wrong, and an answer whose patched form raises a case never ruled on counts as failed.

    uv run --no-project --with jsonschema python competition/tools/devset_failures.py \
        --rows competition/data/e002.jsonl --tools competition/data/tools.json \
        --exclude competition/data/e002-excluded.json --verdicts <judge-verdicts.jsonl> \
        --run base=<predictions> --run run-a=<predictions> --out <failures.json>
"""

import argparse
import collections
import copy
import json
import random
import re
import statistics
from datetime import date
from pathlib import Path

import devset_score as scoring

HARD_KINDS = ("email", "phone", "code", "digits", "spelled_name", "date", "time", "amount")
NAME = "name"
OTHER = "choice or number"
FORGIVEN = (
    ("email",),
    (NAME,),
    ("email", NAME, "spelled_name"),
    ("phone", "code", "digits"),
    ("date", "time"),
    (*HARD_KINDS, NAME),
)
BOOTSTRAP_DRAWS = 4000
SPELLED = re.compile(r"(?:\b[A-Z]\b[ ,]*){3,}")
EXAMPLE = re.compile(r"such as ([^\s,;]*[0-9][^\s,;]*?)\.?(?:\s|$)")
WEEKDAY = re.compile(r"monday|tuesday|wednesday|thursday|friday|saturday|sunday", re.IGNORECASE)
MONTH = re.compile(
    r"january|february|march|april|may|june|july|august|september|october|november|december", re.IGNORECASE
)


class Exam:
    """The scored requests, the tools, the judge's rulings, and the verdict of every answer of a run."""

    def __init__(self, rows: list, tools: scoring.Tools, rulings: dict):
        self.rows = {row["id"]: row for row in rows}
        self.tools, self.rulings = tools, rulings
        self.lookups = scoring.lookup_tools(rows)

    def verdict(self, row: dict, answer: dict) -> tuple[dict, bool]:
        """The scorer's verdict on one answer and whether it passes under the rulings on file."""
        verdict = scoring.assess(row, answer, self.tools, self.lookups)
        cases = scoring.judge_cases(row, verdict, self.tools) if verdict["status"] == "judge" else []
        verdict["keys"] = [scoring.case_key(case) for case in cases]
        return verdict, scoring.settle(verdict, self.rulings)["passed"]

    def kind(self, row: dict, index: int, call: dict, argument: str) -> str:
        """The kind of a stored argument: a dictated hard value, a free-text name, or a choice or number."""
        for value in row.get("hard_values") or []:
            if value["call"] == index and value["arg"] == argument:
                return value["kind"]
        field = self.tools.fields(call["name"]).get(argument, {})
        return NAME if scoring.is_free(field) else OTHER

    def sounds_same(self, stored: str, written: str) -> bool:
        """Whether the judge ruled two forms of a name the same by ear; a pair never ruled on is not."""
        pair = {side: scoring.ARTICLE.sub("", text) for side, text in (("stored", stored), ("candidate", written))}
        ruling = self.rulings.get(scoring.case_key({"question": "sounds_same", **pair}))
        return bool(ruling and ruling["verdict"] == "correct")

    def paired(self, row: dict, answer: dict) -> list | None:
        """The answer's call for each stored call, when it called exactly the stored tools; else nothing."""
        stored = row["known_answer"].get("tool_calls") or []
        wanted = {call["name"] for call in stored}
        made = [
            scoring.bare(call)
            for event in answer["events"]
            for call in event.get("calls") or []
            if call["name"] in wanted
        ]
        if not stored or collections.Counter(call["name"] for call in made) != collections.Counter(
            call["name"] for call in stored
        ):
            return None
        return scoring.pair_calls(stored, made, self.tools)


def fault_of(verdict: dict, passed: bool) -> str:
    if passed:
        return "passed"
    return verdict["fault"] + (", judged incorrect" if verdict["status"] == "judge" else "")


def patched(exam: Exam, row: dict, answer: dict, kinds: set) -> dict:
    """The answer with every argument of the given kinds set to its stored value, wherever the answer calls a
    stored tool. A lookup of the stored chain has its free strings set too when names are among the kinds."""
    answer = copy.deepcopy(answer)
    stored = row["known_answer"].get("tool_calls") or []
    chain = [call for call, _ in scoring.stored_chain(row)]
    for event in answer["events"]:
        calls = event.get("calls") or []
        pool = [call for call in calls if call["name"] in exam.tools.functions]
        for index, want in enumerate(stored):
            same = [call for call in pool if call["name"] == want["name"]]
            if not same:
                continue
            target = set(exam.tools.key(want)[1])
            got = max(same, key=lambda call: len(target & set(exam.tools.key(scoring.bare(call))[1])))
            pool.remove(got)
            got["arguments"] = got.get("arguments") or {}
            for argument, value in want["arguments"].items():
                if argument in got["arguments"] and exam.kind(row, index, want, argument) in kinds:
                    got["arguments"][argument] = value
        if NAME in kinds:
            for want in chain:
                for call in calls:
                    if call["name"] == want["name"] and call.get("arguments"):
                        call["arguments"].update(
                            {k: v for k, v in want["arguments"].items() if k in call["arguments"]}
                        )
    return answer


def value_hits(exam: Exam, answers: dict) -> dict:
    """{(request, call, argument): (kind, [right or wrong, for each sample that called the stored tools])}."""
    hits: dict = {}
    for row_id, samples in answers.items():
        row = exam.rows[row_id]
        stored = row["known_answer"].get("tool_calls") or []
        for answer in samples:
            paired = exam.paired(row, answer)
            if paired is None:
                continue
            for index, (want, got) in enumerate(zip(stored, paired, strict=True)):
                for argument, value in want["arguments"].items():
                    field = exam.tools.fields(want["name"]).get(argument, {})
                    kind = exam.kind(row, index, want, argument)
                    written = (got.get("arguments") or {}).get(argument)
                    right = written is not None and scoring.canonical(written, field) == scoring.canonical(
                        value, field
                    )
                    if not right and kind == NAME and isinstance(written, str):
                        right = exam.sounds_same(value, written)
                    hits.setdefault((row_id, index, argument), (kind, []))[1].append(right)
    return hits


def date_shape(said: str) -> str:
    if WEEKDAY.search(said):
        return "a weekday name"
    if MONTH.search(said):
        return "a month and a day"
    return "another form (the 14th, tomorrow, yesterday)"


def interval(values: list, rng: random.Random) -> list:
    draws = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP_DRAWS))
    return [round(draws[int(0.025 * BOOTSTRAP_DRAWS)], 4), round(draws[int(0.975 * BOOTSTRAP_DRAWS) - 1], 4)]


def schema_examples(tools: scoring.Tools) -> dict:
    """{(tool, argument): the example values its description shows, as in "such as +447700900123"}."""
    shown: dict = collections.defaultdict(set)
    for name, function in tools.functions.items():
        for argument, field in function["parameters"]["properties"].items():
            shown[name, argument].update(EXAMPLE.findall(field.get("description", "")))
    return shown


def is_spelled(address: str, spoken: str) -> bool:
    """Whether the user spells part of the address's name letter by letter, as in "F E R R E I R A"."""
    name = re.sub(r"[^a-z]", "", address.split("@")[0].casefold())
    runs = (re.sub(r"[^A-Z]", "", run).casefold() for run in SPELLED.findall(spoken))
    return any(run in name for run in runs)


def describe(exam: Exam, answers: dict, seconds: dict) -> dict:
    """Everything measured on one run."""
    verdicts = {
        row_id: [exam.verdict(exam.rows[row_id], answer) for answer in samples] for row_id, samples in answers.items()
    }
    shares = {row_id: statistics.fmean(passed for _, passed in results) for row_id, results in verdicts.items()}
    by_category: dict = collections.defaultdict(collections.Counter)
    for row_id, results in verdicts.items():
        for verdict, passed in results:
            by_category[exam.rows[row_id]["category"]][fault_of(verdict, passed)] += 1
    forgiven = {}
    for kinds in FORGIVEN:
        total = 0.0
        for row_id, samples in answers.items():
            row = exam.rows[row_id]
            total += statistics.fmean(
                passed or exam.verdict(row, patched(exam, row, answer, set(kinds)))[1]
                for answer, (_, passed) in zip(samples, verdicts[row_id], strict=True)
            )
        forgiven[" + ".join(kinds)] = round(total / len(answers), 4)
    hits = value_hits(exam, answers)
    kinds: dict = collections.defaultdict(lambda: [0, 0])
    for kind, rights in hits.values():
        kinds[kind][0] += len(rights)
        kinds[kind][1] += sum(rights)
    dates: dict = collections.defaultdict(lambda: [0, 0])
    days_off: collections.Counter = collections.Counter()
    emails: dict = collections.defaultdict(lambda: [0, 0])
    examples, copied = schema_examples(exam.tools), collections.Counter()
    for row_id, samples in answers.items():
        row = exam.rows[row_id]
        stored = row["known_answer"].get("tool_calls") or []
        spoken = " ".join(turn["spoken"] for turn in row["turns"] if turn["role"] == "user")
        wanted = {(call["name"], key): str(value) for call in stored for key, value in call["arguments"].items()}
        for answer in samples:
            for event in answer["events"]:
                for call in event.get("calls") or []:
                    for key, value in (call.get("arguments") or {}).items():
                        if str(value) in examples.get((call["name"], key), ()) and wanted.get((call["name"], key)) != str(value):  # fmt: skip
                            copied[f"{key}: {value}"] += 1
            paired = exam.paired(row, answer)
            if paired is None:
                continue
            for value in row.get("hard_values") or []:
                if value["call"] >= len(stored):
                    continue
                want = stored[value["call"]]["arguments"][value["arg"]]
                written = (paired[value["call"]].get("arguments") or {}).get(value["arg"])
                if value["kind"] == "date":
                    shape = date_shape(str(value["said"]))
                    dates[shape][0] += 1
                    dates[shape][1] += str(written) == str(want)
                    if str(written) != str(want):
                        try:
                            days_off[(date.fromisoformat(str(written)[:10]) - date.fromisoformat(want)).days] += 1
                        except ValueError:
                            days_off["not a date"] += 1
                elif value["kind"] == "email":
                    form = "its name spelled letter by letter" if is_spelled(want, spoken) else "said as words only"
                    emails[form][0] += 1
                    emails[form][1] += isinstance(written, str) and written.casefold() == want.casefold()
    length: dict = collections.defaultdict(list)
    for row_id, share in shares.items():
        if row_id in seconds:
            band = next(label for limit, label in ((6, "under 6 s"), (10, "6 to 10 s"), (15, "10 to 15 s"), (20, "15 to 20 s"), (1e9, "20 s or more")) if seconds[row_id] < limit)  # fmt: skip
            length[band].append(share)
    density: dict = collections.defaultdict(list)
    for row_id, share in shares.items():
        density[min(len(exam.rows[row_id].get("hard_values") or []), 3)].append(share)
    return {
        "score": round(statistics.fmean(shares.values()), 4),
        "answers": sum(len(results) for results in verdicts.values()),
        "faults_by_category": {category: dict(counts.most_common()) for category, counts in by_category.items()},
        "score_if_values_of_a_kind_were_right": forgiven,
        "values_right_when_the_stored_tools_were_called": {
            kind: {"values": total, "right": right, "rate": round(right / total, 4)}
            for kind, (total, right) in sorted(kinds.items())
        },
        "dates_by_how_they_were_said": {
            shape: {"values": total, "right": right} for shape, (total, right) in dates.items()
        },
        "wrong_dates_by_days_off": {str(key): count for key, count in days_off.most_common(8)},
        "emails_by_how_they_were_said": {
            form: {"values": total, "exact": right} for form, (total, right) in emails.items()
        },  # fmt: skip
        "answers_that_copy_an_example_from_the_schema": dict(copied.most_common()),
        "score_by_seconds_of_audio": {
            band: {"requests": len(v), "score": round(statistics.fmean(v), 4)} for band, v in length.items()
        },  # fmt: skip
        "score_by_number_of_dictated_values": {
            ("3 or more" if count == 3 else str(count)): {"requests": len(v), "score": round(statistics.fmean(v), 4)}
            for count, v in sorted(density.items())
        },
        "_shares": shares,
        "_hits": hits,
    }


def compare(base: dict, other: dict, rng: random.Random) -> dict:
    """The other run against the base, value by value on the values both wrote, and request by request."""
    by_kind = {}
    for kind in (*HARD_KINDS, NAME, OTHER):
        keys = [key for key, (value_kind, _) in other["_hits"].items() if value_kind == kind and key in base["_hits"]]
        if not keys:
            continue
        ours = [statistics.fmean(other["_hits"][key][1]) for key in keys]
        theirs = [statistics.fmean(base["_hits"][key][1]) for key in keys]
        by_kind[kind] = {
            "values": len(keys),
            "base": round(statistics.fmean(theirs), 4),
            "other": round(statistics.fmean(ours), 4),
            "difference": round(statistics.fmean(ours) - statistics.fmean(theirs), 4),
            "ci95": interval([a - b for a, b in zip(ours, theirs, strict=True)], rng),
        }
    gaps = [other["_shares"][row_id] - share for row_id, share in base["_shares"].items()]
    lost = [row_id for row_id, share in base["_shares"].items() if share == 1 and other["_shares"][row_id] == 0]
    return {
        "score_difference": round(statistics.fmean(gaps), 4),
        "ci95": interval(gaps, rng),
        "values_both_wrote": by_kind,
        "requests_the_base_always_passes_and_the_other_never": sorted(lost),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--verdicts", type=Path, required=True, help="the judge's rulings (JSON lines)")
    parser.add_argument("--run", action="append", required=True, help="name=predictions file; the first is the base")
    parser.add_argument("--clips", type=Path, help="the clips' manifest (clips.jsonl), for scores by seconds of audio")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    excluded = {entry["id"] for entry in json.loads(args.exclude.read_text())["excluded"]} if args.exclude else set()
    seconds: dict = collections.defaultdict(float)
    if args.clips:
        for clip in map(json.loads, args.clips.read_text().splitlines()):
            seconds[clip["id"]] += clip["seconds"]
    exam = Exam(
        [row for row in rows if row["id"] not in excluded],
        scoring.Tools(args.tools),
        scoring.load_verdicts(args.verdicts),
    )
    report: dict = {"requests": len(exam.rows), "runs": {}, "against_the_first_run": {}}
    for spec in args.run:
        name, _, path = spec.partition("=")
        answers, _ = scoring.load_answers(Path(path), rows)
        kept = {row_id: [answers[row_id][index] for index in sorted(answers[row_id])] for row_id in exam.rows}
        report["runs"][name] = describe(exam, kept, seconds)
    first, *others = report["runs"]
    rng = random.Random(0)
    for name in others:
        report["against_the_first_run"][name] = compare(report["runs"][first], report["runs"][name], rng)
    for run in report["runs"].values():
        del run["_shares"], run["_hits"]
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)  # noqa: T201


if __name__ == "__main__":
    main()
