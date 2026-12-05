"""AudioFC prediction and scoring, run inside the benchmark's own environments on Modal.

Prediction keeps the benchmark's request code as published. The "reading" mode differs in one thing only: each user
turn carries its written transcript where the "listening" mode carries its recording.
Scoring keeps the benchmark's grader as published and changes only where the judge is reached and how it is named.
"""

import argparse
import asyncio
import collections
import hashlib
import json
import os
import sys
import time
import traceback
import urllib.request
from functools import partial
from pathlib import Path

import audio_fc.__main__ as bench
from audio_fc import load, predict, read, run
from audio_fc.interaction import decode_row

CANDIDATE_COUNT = 20
COST_PER_QUESTION = 0.014  # measured: $4.34 for 311 GPT-5.4 judge questions through OpenRouter


def as_reading_row(row):
    """The row with each recording replaced by its turn's transcript, for :func:`call_reading` to unwrap."""
    decoded = decode_row(row)
    turns = {turn["id"]: turn for turn in decoded["turns"]}
    row = dict(row)
    for index, turn_id in enumerate(decoded["user_audio_turn_ids"]):
        transcript = turns[turn_id]["content"]
        if not isinstance(transcript, str) or not transcript.strip():
            raise ValueError(f"Row {row['id']!r} turn {turn_id!r} has no written transcript.")
        row[f"user_audio_{index + 1}"] = {"transcript": transcript}
    return row


async def call_reading(messages, tools, *, call, client, model):
    converted = []
    for message in messages:
        message = message.copy()
        if isinstance(message["content"], list):
            message["content"] = [
                {"type": "text", "text": part["audio"]["transcript"]} if part["type"] == "audio" else part
                for part in message["content"]
            ]
        converted.append(message)
    return await call(converted, tools, client=client, model=model)


def _done_ids(out: Path) -> set:
    return {record["id"] for part in sorted(out.glob("predictions.part*.jsonl")) for record in read(part)}


async def run_predict(mode: str, out: Path, limit: int | None) -> None:
    from openai import AsyncOpenAI  # noqa: PLC0415

    from examples._openai import select_served_model  # noqa: PLC0415
    from examples.gemma4.model import call  # noqa: PLC0415
    from examples.gemma4.predict import MODELS  # noqa: PLC0415

    out.mkdir(parents=True, exist_ok=True)
    done = _done_ids(out)
    started, counted = time.monotonic(), 0

    async with AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", timeout=1800) as client:
        model = await select_served_model(client, MODELS)
        infer = partial(call, client=client, model=model)
        if mode == "reading":
            infer = partial(call_reading, call=call, client=client, model=model)

        def pending():
            for row in load(bench.DATASET, bench.REVISION, version=bench.VERSION, audio=True, limit=limit):
                if row["id"] not in done:
                    yield as_reading_row(row) if mode == "reading" else row

        async def pipeline(row):
            nonlocal counted
            record = await predict(
                row, infer, revision=bench.REVISION, version=bench.VERSION, candidate_count=CANDIDATE_COUNT
            )
            counted += 1
            if counted % 25 == 0 or counted <= 5:
                elapsed = time.monotonic() - started
                print(f"[{mode}] {len(done) + counted} done, {elapsed / counted:.1f} s per scenario", flush=True)  # noqa: T201
            return record

        part = out / f"predictions.part{len(list(out.glob('predictions.part*.jsonl')))}.jsonl"
        print(f"[{mode}] model {model}, {len(done)} already done, writing {part.name}", flush=True)  # noqa: T201
        await run(pending(), pipeline, part, concurrency=1)

    records = [record for part in sorted(out.glob("predictions.part*.jsonl")) for record in read(part)]
    expected = limit or 1000
    if len(records) == expected:
        with open(out / "predictions.jsonl", "w") as merged:
            for record in records:
                merged.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        print(f"[{mode}] complete: {expected} predictions in {out / 'predictions.jsonl'}", flush=True)  # noqa: T201
    else:
        print(f"[{mode}] incomplete: {len(records)} of {expected}", flush=True)  # noqa: T201


def _key_usage(field: str = "usage") -> float | None:
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            value = json.load(response)["data"][field]
            return None if value is None else float(value)
    except Exception as error:  # noqa: BLE001 - the cost readout is a convenience, never a reason to stop scoring
        print(f"could not read the key's usage: {type(error).__name__}", flush=True)  # noqa: T201
        return None


def reuse_judge_answers(store: Path) -> dict:
    """Give the scorer a judge client that asks each distinct question once. The two grading modes often send the
    judge the identical request; its answer is kept in ``store``, so a repeat, or a rerun after a crash, costs nothing.
    The grading rules, the judge model and its settings are untouched."""
    from openai.types.chat import ChatCompletion  # noqa: PLC0415

    answers = {}
    if store.exists():
        for line in store.read_text().splitlines():
            entry = json.loads(line)
            answers[entry["key"]] = ChatCompletion.model_validate(entry["answer"])
    stats = {"asked": 0, "reused": 0, "kept_from_earlier_runs": len(answers)}
    real = bench.AsyncOpenAI

    def build(*args, **kwargs):
        client = real(*args, **kwargs)
        ask = client.chat.completions.create

        async def ask_once(**request):
            key = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if key in answers:
                stats["reused"] += 1
                return answers[key]
            answer = await ask(**request)
            stats["asked"] += 1
            if answer.choices and answer.choices[0].message.content:
                answers[key] = answer
                with store.open("a") as handle:
                    handle.write(json.dumps({"key": key, "answer": answer.model_dump(mode="json")}) + "\n")
            return answer

        client.chat.completions.create = ask_once
        return client

    bench.AsyncOpenAI = build
    return stats


def summarize(scores_path: Path) -> dict:
    """Pass counts per mode and task, counting a judgment the judge left uncertain as pending, not as a pass."""
    table: dict = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for record in read(scores_path):
        score = record["score"]
        for group in ("all", score["task"]):
            table[record["mode"]][group][score["status"]] += 1
    return {
        mode: {
            group: {**counts, "n": sum(counts.values()), "pass_rate": round(counts["pass"] / sum(counts.values()), 4)}
            for group, counts in sorted(groups.items())
        }
        for mode, groups in table.items()
    }


def run_score(predictions: Path, limit: int | None) -> None:
    bench.JUDGE_MODEL = os.environ.get("AFC_JUDGE_MODEL", bench.JUDGE_MODEL)
    bench.LIMIT = limit
    # OpenRouter holds credit for every request in flight, so a capped key refuses a burst of 32 at once.
    bench.SCORING_CONCURRENCY = int(os.environ.get("AFC_SCORING_CONCURRENCY", bench.SCORING_CONCURRENCY))
    scores = predictions.with_name("scores.jsonl")
    if scores.exists():
        scores.rename(scores.with_name(f"scores.superseded-{int(time.time())}.jsonl"))
    stats = reuse_judge_answers(predictions.with_name("judge_answers.jsonl"))
    # Refuse a grading the key cannot finish: a run that dies on credit still paid for what it asked.
    local = predictions.with_name("local_summary.json")
    questions = json.loads(local.read_text())["judge_workload"]["distinct_calls"] if local.exists() else 900
    needed = max(questions - stats["kept_from_earlier_runs"], 0) * COST_PER_QUESTION * 1.25
    remaining = _key_usage("limit_remaining")
    left = "unknown" if remaining is None else f"${remaining:.2f}"
    print(f"judge budget: about ${needed:.2f} needed with margin, {left} left on the key", flush=True)  # noqa: T201
    if remaining is not None and remaining < needed:
        raise SystemExit(f"not started: the key has ${remaining:.2f} left and this grading needs about ${needed:.2f}")
    before = _key_usage()
    try:
        asyncio.run(bench.script(predictions))
    except ValueError as error:
        print(f"the benchmark's own summary refused: {error}", flush=True)  # noqa: T201
    after = _key_usage()
    print(f"judge questions: {stats}", flush=True)  # noqa: T201
    if before is not None and after is not None:
        print(f"judge cost for this file: ${after - before:.4f}", flush=True)  # noqa: T201
    summary = summarize(scores)
    predictions.with_name("summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)  # noqa: T201


def run_local(predictions: Path, limit: int | None) -> None:
    """No judge, no cost: the benchmark's own automatic checks. A scenario they fail is a final fail; one they pass
    still needs the judge, so "survives" is an upper bound on the pass rate. Also sizes the judge's workload."""
    from audio_fc import match  # noqa: PLC0415
    from audio_fc.scoring import JUDGE_PROMPT, score_local  # noqa: PLC0415

    saved = read(predictions)
    rows = load(bench.DATASET, bench.REVISION, version=bench.VERSION, limit=limit)
    samples = match(rows, saved, revision=bench.REVISION, version=bench.VERSION, candidate_count=CANDIDATE_COUNT)
    table: dict = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    judge_calls, judge_chars, distinct = 0, 0, set()
    for row, prediction in samples:
        row = decode_row(row)
        body = {key: value for key, value in prediction.items() if key != "id"}
        for mode in ("limited", "continued"):
            result, payload = score_local(
                row, body, mode=mode, revision=bench.REVISION, version=bench.VERSION, candidate_count=CANDIDATE_COUNT
            )
            verdict = "survives" if payload is not None else f"local_{result['status']}"
            for group in ("all", result["task"]):
                table[mode][group][verdict] += 1
            if payload is not None:
                text = json.dumps(payload, ensure_ascii=False)
                judge_calls += 1
                judge_chars += len(text) + len(JUDGE_PROMPT)
                distinct.add(text)
    summary = {
        mode: {
            group: {
                **counts,
                "n": sum(counts.values()),
                "upper_bound": round(counts["survives"] / sum(counts.values()), 4),
            }
            for group, counts in sorted(groups.items())
        }
        for mode, groups in table.items()
    }
    summary["judge_workload"] = {"calls": judge_calls, "distinct_calls": len(distinct), "input_chars": judge_chars}
    predictions.with_name("local_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)  # noqa: T201


def check_rows(count: int) -> None:
    """CPU check: the first rows decode, pair each recording with a written transcript, and offer 20 tools."""
    seen = 0
    for row in load(bench.DATASET, bench.REVISION, version=bench.VERSION, audio=True, limit=count):
        decoded = decode_row(as_reading_row(row))
        recordings = [key for key in row if key.startswith("user_audio_") and key[-1].isdigit() and row[key]]
        assert len(decoded["user_audio_turn_ids"]) <= len(recordings), row["id"]
        assert len(decoded["tool_sets"][str(CANDIDATE_COUNT)]) == CANDIDATE_COUNT, row["id"]
        seen += 1
    print(f"checked {seen} rows: transcripts and {CANDIDATE_COUNT}-tool sets present", flush=True)  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["predict", "score", "local", "check"])
    parser.add_argument("--mode", choices=["listening", "reading"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    row_limit = args.limit or None
    code = 1
    try:
        if args.action == "predict":
            asyncio.run(run_predict(args.mode, args.out, row_limit))
        elif args.action == "score":
            run_score(args.out / "predictions.jsonl", row_limit)
        elif args.action == "local":
            run_local(args.out / "predictions.jsonl", row_limit)
        else:
            check_rows(args.limit or 20)
        code = 0
    except BaseException:  # noqa: BLE001 - reported, then the process leaves through the hard exit below
        traceback.print_exc()
    finally:
        # A streamed dataset read only in part leaves fetch threads that can hold the interpreter open for good.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
