"""Score saved answers against the known answers of our development set, the way AudioFC scores its own.

An answer is one sample: the model's first response and, where it called a tool, the responses that followed each
result (devset_runner.py). A request scores the share of its samples that pass; a score over requests is the mean
of those shares, with a bootstrap 95% interval over requests.

What is checked here, for free:
- an output the client could not use (cut off, or a call it could not parse) fails;
- a call must be to an offered tool and valid for its schema;
- the calls must be the stored calls, in any order: a number, date, time, code, phone, e-mail or choice that
  differs fails; a string the schema leaves free is equal when it reads the same without case, accents,
  punctuation, spacing and a leading article;
- a ``sequential_dependent_calls`` request starts from the user's words alone: the model has to make the stored
  lookup, wait for its result, make the stored call with it and stop. A lookup that finds nothing is ignored, as
  AudioFC ignores extra reads; any other extra call fails.

What is left to a judge (devset_judge.py): a reply where the answer is a question or a refusal, and calls that
differ only in a free string or in an optional argument one side lacks. The judge answers questions of fact about
each and a rule decides, so that a spelling that sounds the same passes, as AudioFC's judging rules have it. Two
forms of a name are ruled on once, whatever the request they occur in. Rulings are kept in a file, so a score is
reproduced without the judge. ``judged`` is the score: the first response, as in
AudioFC's headline, and the whole chain for a request that stores a lookup. ``local`` is the same with every answer
still waiting for the judge counted as failed. ``continued`` scores all the calls of the interaction for every
request, as AudioFC's mode of that name does: calls spread over two responses pass, a call repeated after its
acknowledgement fails.

    uv run --no-project --with jsonschema python competition/tools/devset_score.py \
        --rows competition/data/e002.jsonl --tools competition/data/tools.json \
        --exclude competition/data/e002-excluded.json \
        --predictions <predictions.jsonl> --verdicts <judge-verdicts.jsonl> --out <score.json>
"""

import argparse
import collections
import gzip
import hashlib
import json
import random
import re
import statistics
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from jsonschema import Draft202012Validator, FormatChecker

MODES = ("judged", "local", "continued")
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
ARTICLE = re.compile(r"^(?:the|an|a)\s+", re.IGNORECASE)
# Hard values whose every character the user dictated: a judge may not wave a difference through.
DICTATED = {"spelled_name", "code", "digits", "phone", "email"}


def free_text(text: str) -> str:
    """A free string without case, accents, punctuation, spacing and a leading article: by ear "on-call phone"
    and "on call phone" are one name, and "Glass Orchard" names the book "The Glass Orchard"."""
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(ch))
    words = re.sub(r"[\W_]+", " ", text).split()
    return "".join(words[1:] if len(words) > 1 and words[0] in ("the", "a", "an") else words)


def is_free(field: dict) -> bool:
    """Whether the schema leaves a value's wording open: a string, or a list of them, with no enum, pattern,
    const or format."""
    if field.get("type") == "array":
        return is_free(field.get("items", {}))
    return field.get("type") == "string" and not field.keys() & {"enum", "pattern", "const", "format"}


def canonical(value, field: dict):
    """A hashable form of an argument value, compared as ``field`` (its schema) allows."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        if field.get("format") == "email":
            return value.casefold()
        return free_text(value) if is_free(field) else value
    if isinstance(value, list):
        return tuple(canonical(item, field.get("items", {})) for item in value)
    if isinstance(value, dict):
        fields = field.get("properties", {})
        return tuple(sorted((key, canonical(item, fields.get(key, {}))) for key, item in value.items()))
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

    def fields(self, name: str) -> dict:
        return self.functions[name]["parameters"]["properties"]

    def key(self, call: dict) -> tuple:
        fields = self.fields(call["name"])
        arguments = call.get("arguments") or {}
        return call["name"], tuple(
            sorted((key, canonical(value, fields.get(key, {}))) for key, value in arguments.items())
        )

    def schema_error(self, call: dict, offered: list) -> str | None:
        """The JSON Schema keyword the call breaks, or "tool not offered"; ``None`` for a valid call."""
        if call["name"] not in offered:
            return "tool not offered"
        error = next(self.validators[call["name"]].iter_errors(call.get("arguments") or {}), None)
        return None if error is None else error.validator


def stored_chain(row: dict) -> list:
    """(call, result) for each lookup a request stores after its last user turn: the steps the model has to take
    itself before its answer."""
    last_user = max(index for index, turn in enumerate(row["turns"]) if turn["role"] == "user")
    tail = row["turns"][last_user + 1 :]
    calls = [call for turn in tail if turn.get("tool_calls") for call in turn["tool_calls"]]
    results = [turn["result"] for turn in tail if turn["role"] == "tool"]
    return list(zip(calls, results, strict=True))


def lookup_tools(rows: list) -> set:
    """The tools that return something to use: every tool one of the rows stores a result of."""
    return {turn["name"] for row in rows for turn in row["turns"] if turn["role"] == "tool"}


def unusable(response: dict) -> str | None:
    """The reason AudioFC's harness would refuse this output (``audio_fc.interaction.output_error``)."""
    meta = response.get("generation_meta", {})
    if meta.get("input_error"):
        return "input error"
    if meta.get("finish_reason") == "length":
        return "cut off"
    if meta.get("invalid_tool_calls"):
        return "unparsed call"
    return None


def bare(call: dict) -> dict:
    return {"name": call["name"], "arguments": call.get("arguments") or {}}


def pair_calls(expected: list, calls: list, tools: Tools) -> list:
    """For each stored call, the answer's call of the same tool sharing most arguments with it."""
    pool, paired = list(calls), []
    for want in expected:
        target = set(tools.key(want)[1])
        same = [call for call in pool if call["name"] == want["name"]]
        got = max(same, key=lambda call: len(target & set(tools.key(call)[1])))
        pool.remove(got)
        paired.append(got)
    return paired


def differences(row: dict, index: int, want: dict, got: dict, tools: Tools) -> tuple[list, list]:
    """(hard, soft) differences between stored call ``index`` and the answer's call to the same tool. A hard one
    is a label. A soft one is a judge's to rule on, and is given whole: a free string that reads differently,
    or an optional argument only one side has."""
    fields = tools.fields(want["name"])
    kinds = {value["arg"]: value["kind"] for value in row.get("hard_values") or [] if value["call"] == index}
    have, need = got.get("arguments") or {}, want["arguments"]
    hard, soft = [], []
    for key in sorted(need.keys() | have.keys()):
        field, label = fields.get(key, {}), kinds.get(key, key)
        item = {"call": want["name"], "argument": key, "stored": need.get(key), "candidate": have.get(key)}
        item |= {"stored_call": need, "candidate_call": have}
        if key not in have:
            soft.append({**item, "label": f"missing {label}"})
        elif key not in need:
            soft.append({**item, "label": f"extra {key}"})
        elif canonical(have[key], field) != canonical(need[key], field):
            if is_free(field) and kinds.get(key) not in DICTATED:
                soft.append({**item, "label": f"different {label}"})
            else:
                hard.append(f"different {label}")
    return hard, soft


def compare(row: dict, expected: list, calls: list, tools: Tools) -> dict:
    """Schema-valid calls against the stored ones: passed, failed, or left to the judge with what differs."""
    names = collections.Counter(call["name"] for call in calls)
    wanted = collections.Counter(call["name"] for call in expected)
    if set(names) - set(wanted):
        return {"status": "fail", "fault": "wrong tool"}
    if set(wanted) - set(names):
        return {"status": "fail", "fault": "left a requested call out"}
    if names != wanted:
        return {"status": "fail", "fault": "right tools, wrong number of calls"}
    paired = pair_calls(expected, calls, tools)
    hard, soft = [], []
    for index, (want, got) in enumerate(zip(expected, paired, strict=True)):
        call_hard, call_soft = differences(row, index, want, got, tools)
        hard += call_hard
        soft += call_soft
    labels = [item["label"] for item in soft]
    if hard:
        return {"status": "fail", "fault": "right tool, wrong argument", "differences": hard + labels}
    if soft:
        targets = [
            {**want, "candidate_indices": [calls.index(got)]} for want, got in zip(expected, paired, strict=True)
        ]
        items = [{key: value for key, value in item.items() if key != "label"} for item in soft]
        return {"status": "judge", "fault": "free wording or an optional argument differs", "differences": labels, "items": items, "targets": targets}  # fmt: skip
    return {"status": "pass", "fault": ""}


def reply_targets(known: dict) -> dict:
    """What a reply has to do, in the fields AudioFC's judge is given for its own reply targets."""
    functions = [known["tool"]] if known.get("tool") else [call["name"] for call in known.get("pending_calls", [])]
    return {
        "required_information": known.get("missing", []),
        "target_functions": functions,
        "decision": known["decision"],
    }


def assess(row: dict, answer: dict, tools: Tools, lookups: set, whole: bool = False) -> dict:
    """One answer's verdict before any judge: status ``pass``, ``fail`` or ``judge``, the fault, and for a judge
    the calls and targets it rules on. A request that stores a lookup is scored on all its responses. Any other
    is scored on its first response, or with ``whole`` on all of them."""
    events = answer.get("events")
    if events is None:
        raise SystemExit(f"{answer['id']}: an answer without its responses; it was made by the first runner")
    known, first, offered = row["known_answer"], events[0], row["tools"]
    chain = stored_chain(row)
    scored = events if chain or whole else events[:1]
    if reason := next(filter(None, map(unusable, scored)), None):
        return {"status": "fail", "fault": f"unusable output ({reason})"}
    made = [bare(call) for event in scored for call in event.get("calls") or []]
    opening = [bare(call) for call in first.get("calls") or []]
    replied = bool((first.get("response_text") or "").strip())
    if known["decision"] != "tool_call":
        if opening:
            return {"status": "fail", "fault": "called when it should have asked or declined"}
        if not replied:
            return {"status": "fail", "fault": "no text reply"}
        return {"status": "judge", "fault": "a reply", "calls": [], "targets": reply_targets(known), "reply": first["response_text"]}  # fmt: skip
    if not opening:
        return {"status": "fail", "fault": "asked or declined when it should have called" if replied else "no call and no text"}  # fmt: skip
    if any(tools.schema_error(call, offered) for call in made):
        return {"status": "fail", "fault": "schema_invalid", "calls": made}
    if len(scored) > 1 and answer.get("stop_reason") == "call limit":
        return {"status": "fail", "fault": "more calls than the limit"}
    if not chain:
        return {**compare(row, known["tool_calls"], made, tools), "calls": made}
    wanted = [tools.key(call) for call, _ in chain]
    found, actions, early, missed = set(), [], False, False
    for event in events:
        returned = set()
        for call in map(bare, event.get("calls") or []):
            if tools.key(call) in wanted:
                returned.add(tools.key(call))
            elif call["name"] in lookups:
                missed = True
            else:
                actions.append(call)
                early = early or len(found) < len(wanted)
        found |= returned
    if not actions:
        fault = "stopped after the lookup" if found else "wrong lookup" if missed else "left a requested call out"
        return {"status": "fail", "fault": fault}
    if early:
        return {"status": "fail", "fault": "answered before the lookup's result"}
    observations = [{"call": call, "result": result} for call, result in chain]
    return {**compare(row, known["tool_calls"], actions, tools), "calls": actions, "observations": observations}


def utc_context(context: dict) -> dict:
    """A request's context as AudioFC's judge reads its own: the instant in UTC, the time zone beside it."""
    local = datetime.fromisoformat(context["datetime"]).replace(tzinfo=ZoneInfo(context["timezone"]))
    return {
        "reference_datetime": local.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "user_timezone": context["timezone"],
        "locale": context["locale"],
        "default_currency": context["currency"],
    }


def judge_cases(row: dict, verdict: dict, tools: Tools) -> list:
    """What the judge is asked about an answer left to it. A reply is one case, with the conversation, the offered
    tools and what the reply had to do. A call is one case for each value that differs: the two forms alone where
    both sides have one, so that a pair is ruled on once wherever it occurs, and the request with the tool's schema
    where one side has none."""
    last_user = max(index for index, turn in enumerate(row["turns"]) if turn["role"] == "user")
    history = [
        {"role": turn["role"], "content": turn["written"] if turn["role"] == "user" else turn["text"]}
        for turn in row["turns"][: last_user + 1]
    ]
    if "reply" in verdict:
        return [
            {
                "task": row["category"],
                "history": history,
                "context": utc_context(row["context"]),
                "tools": [tools.functions[name] for name in row["tools"]],
                "targets": verdict["targets"],
                "candidate_response": verdict["reply"],
            }
        ]
    cases = []
    for item in verdict["items"]:
        if item["stored"] is not None and item["candidate"] is not None:
            # A leading article is not counted by canonical(), so the judge is not shown one either.
            pair = {side: ARTICLE.sub("", item[side]) if isinstance(item[side], str) else item[side] for side in ("stored", "candidate")}  # fmt: skip
            cases.append({"question": "sounds_same", **pair})
            continue
        cases.append(
            {
                "question": "added" if item["stored"] is None else "left_out",
                **item,
                "history": history,
                "context": utc_context(row["context"]),
                "tool": tools.functions[item["call"]],
                "candidate_calls": verdict["calls"],
            }
        )
    return cases


def case_key(case: dict) -> str:
    return hashlib.sha256(json.dumps(case, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]


def load_verdicts(path: Path | None) -> dict:
    """The judge's rulings by case key; a case ruled twice keeps the last ruling."""
    if not path or not path.exists():
        return {}
    return {line["key"]: line for line in map(json.loads, path.read_text().splitlines()) if line}


def settle(verdict: dict, rulings: dict) -> dict:
    """Whether one assessed answer passes, with the judge's rulings so far and without them. An answer left to
    the judge passes when every one of its cases is ruled correct."""
    status, ruling = verdict["status"], None
    if status == "judge":
        given = [rulings.get(key, {}).get("verdict") for key in verdict["keys"]]
        if None not in given:
            ruling = "correct" if all(one == "correct" for one in given) else "incorrect"
    return {
        "passed": status == "pass" or ruling == "correct",
        "local": status == "pass",
        "waiting": status == "judge" and ruling is None,
        "ruling": ruling,
    }


def bootstrap(values: list, rng: random.Random) -> list:
    draws = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP_DRAWS))
    return [round(draws[int(0.025 * BOOTSTRAP_DRAWS)], 4), round(draws[int(0.975 * BOOTSTRAP_DRAWS) - 1], 4)]


def read_lines(path: Path) -> list:
    """The lines of a JSON-lines file, which may be gzipped: a file of answers is kept that way in the repository."""
    text = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    return [line for line in text.splitlines() if line.strip()]


def load_answers(path: Path, rows: list) -> tuple[dict, dict]:
    """Answers by request id, sample by sample, and the run's settings; refuses a file with a gap or two runs."""
    answers: dict = collections.defaultdict(dict)
    runs = set()
    for record in map(json.loads, read_lines(path)):
        if record.get("sample", 0) in answers[record["id"]]:
            raise SystemExit(f"{record['id']} sample {record.get('sample', 0)} is answered twice")
        answers[record["id"]][record.get("sample", 0)] = record
        runs.add((record.get("run"), record.get("base_seed"), record.get("samples", 1), record.get("harness")))
    if len(runs) != 1:
        raise SystemExit(f"the file mixes runs: {sorted(runs, key=str)}")
    (run, base_seed, samples, harness) = runs.pop()
    gaps = [row["id"] for row in rows if sorted(answers[row["id"]]) != list(range(samples))]
    if gaps:
        raise SystemExit(f"{len(gaps)} requests lack some of their {samples} samples, first {gaps[:5]}")
    return answers, {"run": run, "base_seed": base_seed, "samples_per_request": samples, "harness": harness}


def took_decoy(row: dict, calls: list, tools: Tools) -> bool | None:
    """Whether a call carries a value the user named and did not want; ``None`` for a request with no decoy."""
    if not row.get("decoys"):
        return None
    for trap in row["decoys"]:
        field = tools.fields(trap["tool"])[trap["arg"]]
        unwanted = canonical(trap["value"], field)
        for call in calls:
            given = (call.get("arguments") or {}).get(trap["arg"])
            if call["name"] == trap["tool"] and given is not None and canonical(given, field) == unwanted:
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
        field = tools.fields(want["name"])[value["arg"]]
        given = (got.get("arguments") or {}).get(value["arg"])
        hits.append((value["kind"], canonical(given, field) == canonical(want["arguments"][value["arg"]], field)))
    return hits


def score(rows: list, answers: dict, tools: Tools, rulings: dict) -> tuple[dict, list]:
    """The report, and the cases still waiting for the judge."""
    lookups = lookup_tools(rows)
    shares = {mode: collections.defaultdict(list) for mode in MODES}
    outcomes, schema_keywords, differing = collections.Counter(), collections.Counter(), collections.Counter()
    decoys, hard = collections.Counter(), collections.defaultdict(collections.Counter)
    rulings_used, beyond, waiting, verdicts = collections.Counter(), collections.Counter(), {}, []

    def ruled(row: dict, answer: dict, whole: bool) -> tuple[dict, dict]:
        verdict = assess(row, answer, tools, lookups, whole)
        cases = judge_cases(row, verdict, tools) if verdict["status"] == "judge" else []
        verdict["keys"] = [case_key(case) for case in cases]
        for key, case in zip(verdict["keys"], cases, strict=True):
            if key not in rulings:
                waiting[key] = {"key": key, "id": row["id"], "case": case}
        return verdict, settle(verdict, rulings)

    for row in rows:
        samples = [answers[row["id"]][index] for index in sorted(answers[row["id"]])]
        results = [(*ruled(row, answer, False), ruled(row, answer, True)[1]) for answer in samples]
        passes = {
            "judged": [settled["passed"] for _, settled, _ in results],
            "local": [settled["local"] for _, settled, _ in results],
            "continued": [whole["passed"] for _, _, whole in results],
        }
        habits = [f"wording: {habit}" for habit in row.get("wording") or ["none"]]
        for mode in MODES:
            for group in ("all", row["category"], *habits):
                shares[mode][group].append(statistics.fmean(passes[mode]))
        faults = []
        for verdict, settled, whole in results:
            calls = verdict.get("calls") or []
            if verdict["status"] == "judge":
                rulings_used[f"{verdict['fault']}: {settled['ruling'] or 'waiting'}"] += 1
            fault = "" if settled["passed"] else verdict["fault"] if verdict["status"] != "judge" else (
                f"{verdict['fault']}, {'judged ' + settled['ruling'] if settled['ruling'] else 'not judged yet'}"
            )  # fmt: skip
            faults.append(fault)
            outcomes[fault or "passed"] += 1
            if settled["passed"] != whole["passed"]:
                beyond[
                    "only the first response passes" if settled["passed"] else "only the whole interaction passes"
                ] += 1
            if verdict["fault"] == "schema_invalid":
                schema_keywords.update(filter(None, (tools.schema_error(call, row["tools"]) for call in calls)))
            if (took := took_decoy(row, calls, tools)) is not None:
                decoys["answers to a request with a decoy"] += 1
                decoys["took the decoy"] += took
            if not settled["passed"]:
                differing.update(verdict.get("differences", []))
            if all(call["name"] in tools.functions for call in calls):
                for kind, exact in hard_value_hits(row, calls, tools):
                    hard[kind]["values"] += 1
                    hard[kind]["exact"] += exact
        verdicts.append(
            {
                "id": row["id"],
                "category": row["category"],
                **{mode: round(statistics.fmean(passes[mode]), 4) for mode in MODES},
                "faults": faults,
            }
        )
    rng = random.Random(0)
    groups = [group for group in ("all", *CATEGORIES) if group in shares["judged"]]
    habits = sorted(group for group in shares["judged"] if group.startswith("wording: "))
    report = {
        "answers_waiting_for_the_judge": sum(
            count for label, count in rulings_used.items() if label.endswith(": waiting")
        ),
        "cases_waiting_for_the_judge": len(waiting),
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
                "requests": len(shares["judged"][group]),
                "judged": round(statistics.fmean(shares["judged"][group]), 4),
            }
            for group in habits
        },
        "answers_by_outcome": dict(outcomes.most_common()),
        "judge_rulings": dict(sorted(rulings_used.items())),
        "first_response_against_whole_interaction": dict(beyond),
        "schema_invalid_by_keyword": dict(schema_keywords.most_common()),
        "differing_arguments_of_failed_answers": dict(differing.most_common()),
        "decoys": dict(decoys),
        "hard_values_exact_when_right_tools": {
            kind: {**counts, "rate": round(counts["exact"] / counts["values"], 4)}
            for kind, counts in sorted(hard.items())
        },
        "verdicts": verdicts,
    }
    return report, list(waiting.values())


def paired_difference(verdicts: list, other_path: Path) -> dict:
    """Per request, the other run's pass share minus this run's, averaged over requests with a bootstrap 95%
    interval, overall and per category, in each mode."""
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
    parser.add_argument("--verdicts", type=Path, help="the judge's rulings so far (JSON lines)")
    parser.add_argument("--cases-out", type=Path, help="write the cases still waiting for the judge here")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N requests (a trial run)")
    parser.add_argument("--exclude", type=Path, help="a JSON file of requests a review took out of the score")
    parser.add_argument("--compare-to", type=Path, help="another run's score file, compared request by request")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    rows = rows[: args.limit] if args.limit else rows
    answers, run = load_answers(args.predictions, rows)
    excluded = {entry["id"] for entry in json.loads(args.exclude.read_text())["excluded"]} if args.exclude else set()
    rows = [row for row in rows if row["id"] not in excluded]
    scored, waiting = score(rows, answers, Tools(args.tools), load_verdicts(args.verdicts))
    report = {"predictions": args.predictions.name, **run, "requests": len(rows), "excluded": len(excluded), **scored}
    if args.compare_to:
        report["paired_difference"] = paired_difference(report["verdicts"], args.compare_to)
    if args.cases_out:
        args.cases_out.write_text("".join(json.dumps(case, ensure_ascii=False) + "\n" for case in waiting))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(  # noqa: T201
        f"{run['samples_per_request']} samples per request, base seed {run['base_seed']}, run {run['run']}, "
        f"harness {run['harness']}, {len(rows)} requests scored"
    )
    if waiting:
        print(  # noqa: T201
            f"NOT FINAL: {report['answers_waiting_for_the_judge']} answers ({len(waiting)} distinct cases) wait for "
            "the judge and count as failed under 'judged'"
        )
    print(f"{'group':<28}{'n':>5}{'judged':>8}{'95% interval':>16}{'local':>8}{'continued':>11}")  # noqa: T201
    for group, judged in report["scores"]["judged"].items():
        low, high = judged["ci95"]
        print(  # noqa: T201
            f"{group:<28}{judged['requests']:>5}{judged['pass_rate']:>8.1%}{f'{low:.1%}-{high:.1%}':>16}"
            f"{report['scores']['local'][group]['pass_rate']:>8.1%}{report['scores']['continued'][group]['pass_rate']:>11.1%}"
        )
    extra = (
        "pass_rate_by_wording", "answers_by_outcome", "judge_rulings", "first_response_against_whole_interaction",
        "schema_invalid_by_keyword", "differing_arguments_of_failed_answers", "decoys",
        "hard_values_exact_when_right_tools",
    )  # fmt: skip
    print(json.dumps({key: report[key] for key in extra}, indent=1))  # noqa: T201
    if args.compare_to:
        print(json.dumps(report["paired_difference"], indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
