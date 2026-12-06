"""Base Gemma 4 reading our development set: each request's written turns and offered tools, sampled with a seed.

Requests go through AudioFC's own Gemma 4 client (``examples/gemma4/model.py``) with AudioFC's system message and
context, so a score sits beside the benchmark's reading baseline. Each sample is one answer, as in the benchmark's
"limited" score. Runs in the benchmark's ``examples/gemma4`` environment with its checkout on ``PYTHONPATH``.

    python devset_runner.py build --rows e001.jsonl --tools tools.json --limit 5      # CPU: print one request
    python devset_runner.py predict --rows e001.jsonl --tools tools.json --out-dir <dir> --samples 3
"""

import argparse
import asyncio
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from audio_fc.interaction import CONTEXT_PROMPT, SEQUENTIAL_PROMPT, SUBMISSION_PROMPT
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from examples._openai import select_served_model
from examples.gemma4.model import call
from examples.gemma4.predict import MODELS


def audiofc_context(context: dict) -> dict:
    """Our row's context in the form AudioFC's rows carry it: the reference time in UTC, the timezone beside it."""
    local = datetime.fromisoformat(context["datetime"]).replace(tzinfo=ZoneInfo(context["timezone"]))
    return {
        "reference_datetime": local.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "user_timezone": context["timezone"],
        "locale": context["locale"],
        "default_currency": context["currency"],
    }


def build_messages(row: dict) -> list[dict]:
    """The conversation as AudioFC's ``predict`` hands it to the client in reading mode."""
    system = CONTEXT_PROMPT + SUBMISSION_PROMPT
    if row["category"] == "sequential_dependent_calls":
        system += SEQUENTIAL_PROMPT
    system += "Frozen conversation context: " + json.dumps(audiofc_context(row["context"]), ensure_ascii=False)
    messages = [{"role": "system", "content": system}]
    pending: list[dict] = []
    for turn in row["turns"]:
        if turn["role"] == "user":
            messages.append({"role": "user", "content": [{"type": "text", "text": turn["written"]}]})
        elif turn["role"] == "assistant" and turn.get("tool_calls"):
            calls = [
                {
                    "id": f"afc{index:06d}",
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for index, c in enumerate(turn["tool_calls"])
            ]
            messages.append({"role": "assistant", "content": "", "tool_calls": calls})
            pending = list(calls)
        elif turn["role"] == "assistant":
            messages.append({"role": "assistant", "content": turn["text"]})
        elif turn["role"] == "tool":
            answered = pending.pop(0)
            if answered["function"]["name"] != turn["name"]:
                raise ValueError(
                    f"{row['id']}: result of {turn['name']} follows a call to {answered['function']['name']}"
                )
            content = json.dumps(turn["result"], ensure_ascii=False)
            messages.append({"role": "tool", "tool_call_id": answered["id"], "content": content})
        else:
            raise ValueError(f"{row['id']}: unknown turn role {turn['role']!r}")
    return messages


def build_tools(row: dict, schemas: dict) -> list[dict]:
    return [schemas[name] for name in row["tools"]]


def request_seed(base_seed: int, row_id: str, sample: int) -> int:
    return int(hashlib.sha256(f"{base_seed}:{row_id}:{sample}".encode()).hexdigest()[:8], 16) % 2**31


def load_inputs(rows_path: Path, tools_path: Path, limit: int | None) -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    schemas = {
        entry["tool"]["function"]["name"]: entry["tool"] for entry in json.loads(tools_path.read_text())["tools"]
    }
    return rows[:limit] if limit else rows, schemas


class SeededClient:
    """Adds one request's sampling seed to the request AudioFC's client sends, which carries none of its own."""

    def __init__(self, client, seed: int):
        self.client, self.seed = client, seed
        self.chat = self.completions = self

    async def create(self, **request):
        return await self.client.chat.completions.create(**request, seed=self.seed)


class RecordingClient:
    """Stands in for the server on CPU: keeps the request the client would send and answers with plain text."""

    def __init__(self):
        self.requests: list[dict] = []
        self.chat = self.completions = self

    async def create(self, **request):
        self.requests.append(request)
        return ChatCompletion.model_validate(
            {
                "id": "cpu-check",
                "object": "chat.completion",
                "created": 0,
                "model": request["model"],
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "(no model)"}}
                ],
            }
        )


async def run_build(rows: list[dict], schemas: dict, show: str | None) -> None:
    recorder = RecordingClient()
    for row in rows:
        client = SeededClient(recorder, request_seed(0, row["id"], 0))
        await call(build_messages(row), build_tools(row, schemas), client=client, model="cpu-check")
    for row, request in zip(rows, recorder.requests, strict=True):
        roles = [message["role"] for message in request["messages"]]
        print(f"{row['id']} {row['category']}: {len(request['tools'])} tools, roles {roles}")  # noqa: T201
    requests = {row["id"]: request for row, request in zip(rows, recorder.requests, strict=True)}
    print(json.dumps(requests[show or rows[0]["id"]], indent=1, ensure_ascii=False))  # noqa: T201


def run_key(inputs: list[Path], base_seed: int, samples: int) -> str:
    """Names the answers file after this runner's source, its inputs and its settings, so answers from another
    version of the runner never land in the same file."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for path in inputs:
        digest.update(path.read_bytes())
    digest.update(f"{base_seed}:{samples}".encode())
    return digest.hexdigest()[:12]


async def run_predict(rows: list[dict], schemas: dict, out: Path, key: str, settings: dict) -> None:
    """Append one record per answer to ``out`` as it arrives; a rerun skips the answers already there."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], r["sample"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    todo = [(row, s) for row in rows for s in range(settings["samples"]) if (row["id"], s) not in done]
    gate, started, answered = asyncio.Semaphore(settings["concurrency"]), time.monotonic(), 0
    async with AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", timeout=1800) as client:
        model = await select_served_model(client, MODELS)
        print(f"model {model}, writing {out}: {len(done)} answers there, {len(todo)} to go", flush=True)  # noqa: T201
        with out.open("a") as handle:

            async def answer(row: dict, sample: int) -> None:
                nonlocal answered
                seed = request_seed(settings["base_seed"], row["id"], sample)
                async with gate:
                    response = await call(
                        build_messages(row), build_tools(row, schemas), client=SeededClient(client, seed), model=model
                    )
                record = {"id": row["id"], "sample": sample, "seed": seed, "run": key, **settings, **response}
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                answered += 1
                if answered % 100 == 0 or answered <= 3:
                    pace = (time.monotonic() - started) / answered
                    print(f"{len(done) + answered} answers, {pace:.2f} s per answer", flush=True)  # noqa: T201

            async with asyncio.TaskGroup() as tasks:
                for row, sample in todo:
                    tasks.create_task(answer(row, sample))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["build", "predict"])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, help="answers go to <out-dir>/predictions-<run key>.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--samples", type=int, default=3, help="answers per request, each with its own seed")
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--show", help="id of the request to print in full (build); the first one by default")
    args = parser.parse_args()
    rows, schemas = load_inputs(args.rows, args.tools, args.limit or None)
    if args.action == "build":
        asyncio.run(run_build(rows, schemas, args.show))
        return
    key = run_key([args.rows, args.tools], args.base_seed, args.samples)
    settings = {"base_seed": args.base_seed, "samples": args.samples, "concurrency": args.concurrency}
    asyncio.run(run_predict(rows, schemas, args.out_dir / f"predictions-{key}.jsonl", key, settings))


if __name__ == "__main__":
    main()
