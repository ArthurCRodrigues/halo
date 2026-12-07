"""Gemma 4 on our development set, reading each request's written turns or listening to their clips, with a seed.

Requests go through AudioFC's own Gemma 4 client (``examples/gemma4/model.py``) with AudioFC's system message and
context, so a score sits beside the benchmark's own. With ``--clips`` every user turn carries its recording where it
would carry its text, as in the benchmark's listening mode; nothing else changes. Each sample is one answer, as in
the benchmark's "limited" score. Runs in the benchmark's ``examples/gemma4`` environment with its checkout on
``PYTHONPATH``.

    python devset_runner.py build --rows e001.jsonl --tools tools.json --limit 5 [--clips <dir>]   # CPU
    python devset_runner.py predict --rows e001.jsonl --tools tools.json --out-dir <dir> --samples 3 [--clips <dir>]
"""

import argparse
import asyncio
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import soundfile
from audio_fc.interaction import CONTEXT_PROMPT, SEQUENTIAL_PROMPT, SUBMISSION_PROMPT
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from examples._openai import select_served_model
from examples.gemma4.model import MAX_AUDIO_SECONDS, call
from examples.gemma4.predict import MODELS

SERVED = MODELS | {"google/gemma-4-31B-it"}


def audiofc_context(context: dict) -> dict:
    """Our row's context in the form AudioFC's rows carry it: the reference time in UTC, the timezone beside it."""
    local = datetime.fromisoformat(context["datetime"]).replace(tzinfo=ZoneInfo(context["timezone"]))
    return {
        "reference_datetime": local.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "user_timezone": context["timezone"],
        "locale": context["locale"],
        "default_currency": context["currency"],
    }


def clip_path(clips: Path, row: dict, turn: int) -> Path:
    return clips / f"{row['id']}-u{turn}.wav"


def build_messages(row: dict, clips: Path | None = None) -> list[dict]:
    """The conversation as AudioFC's ``predict`` hands it to the client: in reading mode without ``clips``, in
    listening mode with them."""
    system = CONTEXT_PROMPT + SUBMISSION_PROMPT
    if row["category"] == "sequential_dependent_calls":
        system += SEQUENTIAL_PROMPT
    system += "Frozen conversation context: " + json.dumps(audiofc_context(row["context"]), ensure_ascii=False)
    messages = [{"role": "system", "content": system}]
    pending: list[dict] = []
    heard = 0
    for turn in row["turns"]:
        if turn["role"] == "user":
            heard += 1
            if clips is None:
                content = [{"type": "text", "text": turn["written"]}]
            else:
                content = [{"type": "audio", "audio": {"path": str(clip_path(clips, row, heard))}}]
            messages.append({"role": "user", "content": content})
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


def check_clips(clips: Path, rows: list[dict]) -> dict:
    """The synthesizer of each request's clips. Refuses a set in which a clip is missing, unlisted in clips.jsonl,
    unreadable or longer than the client accepts, so that no turn is sent without its recording."""
    listed = {line["path"]: line for line in map(json.loads, (clips / "clips.jsonl").read_text().splitlines())}
    problems, synthesizers = [], {}
    for row in rows:
        turns = sum(turn["role"] == "user" for turn in row["turns"])
        names = set()
        for turn in range(1, turns + 1):
            path = clip_path(clips, row, turn)
            try:
                seconds = soundfile.info(path).duration
            except (OSError, RuntimeError) as error:
                problems.append(f"{path.name}: {error}")
                continue
            if path.name not in listed:
                problems.append(f"{path.name}: not in clips.jsonl")
            elif seconds > MAX_AUDIO_SECONDS:
                problems.append(f"{path.name}: {seconds:.1f} s")
            else:
                names.add(listed[path.name]["synthesizer"])
        synthesizers[row["id"]] = ", ".join(sorted(names))
    if problems:
        raise SystemExit(f"{len(problems)} clips cannot be sent: " + "; ".join(problems[:10]))
    return synthesizers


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


async def run_build(rows: list[dict], schemas: dict, show: str | None, clips: Path | None) -> None:
    recorder = RecordingClient()
    for row in rows:
        client = SeededClient(recorder, request_seed(0, row["id"], 0))
        await call(build_messages(row, clips), build_tools(row, schemas), client=client, model="cpu-check")
    for request in recorder.requests:
        for message in request["messages"]:
            for part in message["content"] if isinstance(message["content"], list) else []:
                if part["type"] == "input_audio":
                    part["input_audio"]["data"] = f"<{len(part['input_audio']['data'])} base64 characters>"
    for row, request in zip(rows, recorder.requests, strict=True):
        roles = [message["role"] for message in request["messages"]]
        print(f"{row['id']} {row['category']}: {len(request['tools'])} tools, roles {roles}")  # noqa: T201
    requests = {row["id"]: request for row, request in zip(rows, recorder.requests, strict=True)}
    print(json.dumps(requests[show or rows[0]["id"]], indent=1, ensure_ascii=False))  # noqa: T201


def run_key(inputs: list[Path], base_seed: int, samples: int, mode: str) -> str:
    """Names the answers file after this runner's source, its inputs and its settings, so answers from another
    version of the runner never land in the same file."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for path in inputs:
        digest.update(path.read_bytes())
    digest.update(f"{base_seed}:{samples}:{mode}".encode())
    return digest.hexdigest()[:12]


async def run_predict(
    rows: list[dict], schemas: dict, out: Path, key: str, settings: dict, clips: Path | None
) -> None:
    """Append one record per answer to ``out`` as it arrives; a rerun skips the answers already there."""
    synthesizers = check_clips(clips, rows) if clips else {}
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], r["sample"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    todo = [(row, s) for row in rows for s in range(settings["samples"]) if (row["id"], s) not in done]
    gate, started, answered = asyncio.Semaphore(settings["concurrency"]), time.monotonic(), 0
    async with AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", timeout=1800) as client:
        model = await select_served_model(client, SERVED)
        print(f"model {model}, writing {out}: {len(done)} answers there, {len(todo)} to go", flush=True)  # noqa: T201
        with out.open("a") as handle:

            async def answer(row: dict, sample: int) -> None:
                nonlocal answered
                seed = request_seed(settings["base_seed"], row["id"], sample)
                async with gate:
                    response = await call(
                        build_messages(row, clips),
                        build_tools(row, schemas),
                        client=SeededClient(client, seed),
                        model=model,
                    )
                heard = {"synthesizer": synthesizers[row["id"]]} if clips else {}
                record = {"id": row["id"], "sample": sample, "seed": seed, "run": key, **settings, **heard, **response}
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
    parser.add_argument("--clips", type=Path, help="a folder of <id>-u<n>.wav clips and clips.jsonl: listening mode")
    parser.add_argument("--show", help="id of the request to print in full (build); the first one by default")
    args = parser.parse_args()
    rows, schemas = load_inputs(args.rows, args.tools, args.limit or None)
    if args.action == "build":
        asyncio.run(run_build(rows, schemas, args.show, args.clips))
        return
    mode = "listening" if args.clips else "reading"
    inputs = [args.rows, args.tools, *([args.clips / "clips.jsonl"] if args.clips else [])]
    key = run_key(inputs, args.base_seed, args.samples, mode)
    settings = {"base_seed": args.base_seed, "samples": args.samples, "concurrency": args.concurrency, "mode": mode}
    if args.clips:
        settings["clips"] = args.clips.name
    out = args.out_dir / f"predictions-{key}.jsonl"
    asyncio.run(run_predict(rows, schemas, out, key, settings, args.clips))


if __name__ == "__main__":
    main()
