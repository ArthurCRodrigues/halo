"""Gemma 4 on our development set, reading each request's written turns or listening to their clips, with a seed.

An answer is an interaction, as in AudioFC's own loop: the model's first response and, after every call it makes,
the tool's answer and its next response, until it replies without a call. A lookup the request stores gets its
stored result when the model makes it; the same lookup with other arguments finds nothing; every other call is
acknowledged. A ``sequential_dependent_calls`` request therefore starts from the user's words alone, and the
model has to make the lookup itself.

``--harness ours`` (the default) gives the instructions and tool descriptions of request_prompt.py, the ones our
training rows carry, so a model is scored under what it was trained under. ``--harness audiofc`` gives AudioFC's
own: its system message, the opening sentence and constraint notes of its Gemma 4 client, and its
acknowledgement. It shows what a model does under the exam's wording on requests that are not the exam's.

With ``--clips`` every user turn carries its recording where it would carry its text. ``--hint`` adds, after the
last recording, the written words of every user turn so far (``TRANSCRIPT_HINT``): the model hears and reads, as the
teacher of self-distillation does. Requests go to the server
with the settings of AudioFC's Gemma 4 client (``examples/gemma4/model.py``). Runs in the benchmark's
``examples/gemma4`` environment with its checkout on ``PYTHONPATH``.

    python devset_runner.py build --rows e002.jsonl --tools tools.json --limit 5 [--clips <dir>]   # CPU
    python devset_runner.py predict --rows e002.jsonl --tools tools.json --out-dir <dir> --samples 3 [--clips <dir>]
"""

import argparse
import asyncio
import base64
import hashlib
import json
import os
import time
from io import BytesIO
from pathlib import Path

import soundfile
from audio_fc.data import audio_bytes
from audio_fc.interaction import ACKNOWLEDGEMENT, CALL_LIMIT, CONTEXT_PROMPT, SEQUENTIAL_PROMPT, SUBMISSION_PROMPT
from devset_score import Tools, stored_chain, unusable, utc_context
from openai import AsyncOpenAI, BadRequestError
from openai.types.chat import ChatCompletion
from request_prompt import offered_tools, shown_tools, system_message

from examples._openai import encode_tool_calls, select_served_model
from examples.gemma4.model import MAX_AUDIO_SECONDS, SETTINGS, call, parse_output
from examples.gemma4.predict import MODELS

SERVED = MODELS | {"google/gemma-4-31B-it"}
HARNESSES = ("ours", "audiofc")
# What an action's tool answers under our harness; the training rows use this and five more of its kind.
ACKNOWLEDGED = '{"status": "ok"}'
NOTHING_FOUND = '{"error": "No match found."}'
# Appended to the last user turn in hinted mode, the same text the self-distillation teacher reads.
TRANSCRIPT_HINT = "\n\nWritten transcript of what the user said: {transcript}"
# Responses asked of the model for one answer. AudioFC stops at its call limit; this bounds a model that keeps
# making lookups that find nothing.
MAX_RESPONSES = 6


def clip_path(clips: Path, row: dict, turn: int) -> Path:
    return clips / f"{row['id']}-u{turn}.wav"


def transcript_hint(row: dict) -> str:
    """The written words of every user turn up to the last, quoted in order."""
    last_user = max(index for index, turn in enumerate(row["turns"]) if turn["role"] == "user")
    spoken = [turn["written"] for turn in row["turns"][: last_user + 1] if turn["role"] == "user"]
    return TRANSCRIPT_HINT.format(transcript=" / ".join(json.dumps(words, ensure_ascii=False) for words in spoken))


def opening_messages(row: dict, clips: Path | None, harness: str, hint: bool = False) -> list[dict]:
    """The conversation up to the user's last turn: in reading mode without ``clips``, in listening mode with
    them, and with ``hint`` the last turn also carries the transcript. Calls and results stored after that turn are
    the model's own to make."""
    if harness == "ours":
        system = system_message(row["context"])
    else:
        system = CONTEXT_PROMPT + SUBMISSION_PROMPT
        if row["category"] == "sequential_dependent_calls":
            system += SEQUENTIAL_PROMPT
        system += "Frozen conversation context: " + json.dumps(utc_context(row["context"]), ensure_ascii=False)
    messages = [{"role": "system", "content": system}]
    last_user = max(index for index, turn in enumerate(row["turns"]) if turn["role"] == "user")
    heard = 0
    for turn in row["turns"][: last_user + 1]:
        if turn["role"] == "user":
            heard += 1
            if clips is None:
                content = [{"type": "text", "text": turn["written"]}]
            else:
                content = [{"type": "audio", "audio": {"path": str(clip_path(clips, row, heard))}}]
            messages.append({"role": "user", "content": content})
        elif turn["role"] == "assistant" and "text" in turn:
            messages.append({"role": "assistant", "content": turn["text"]})
        else:
            raise ValueError(f"{row['id']}: a {turn['role']} turn without text before the user's last turn")
    if hint:
        if clips is None:
            raise ValueError("a transcript hint goes with clips: it is the hinted listening mode")
        messages[-1]["content"].append({"type": "text", "text": transcript_hint(row)})
    return messages


async def send(messages: list[dict], tools: list[dict], *, client, model: str) -> dict:
    """One request under our harness: ``examples.gemma4.model.call`` without the opening sentence it puts before
    the system message and without its constraint notes, both of which request_prompt.py has already written."""
    rendered = []
    for source in messages:
        message = source.copy()
        if isinstance(message["content"], list):
            content = []
            for part in message["content"]:
                if part["type"] != "audio":
                    content.append(part)
                    continue
                audio = audio_bytes(part["audio"])
                seconds = soundfile.info(BytesIO(audio)).duration
                if seconds > MAX_AUDIO_SECONDS:
                    return {
                        "generation_meta": {"input_error": f"Audio exceeds {MAX_AUDIO_SECONDS}s ({seconds:.1f}s)."}
                    }
                encoded = {"data": base64.b64encode(audio).decode(), "format": "wav"}
                content.append({"type": "input_audio", "input_audio": encoded})
            message["content"] = content
        if tool_calls := message.get("tool_calls"):
            message["tool_calls"] = encode_tool_calls(tool_calls)
            if message["content"]:
                rendered.append({"role": "assistant", "content": message["content"]})
            message["content"] = None
        rendered.append(message)
    response = await client.chat.completions.create(
        model=model, messages=rendered, tools=tools, tool_choice="auto", **SETTINGS
    )
    return parse_output(response)


def request_seed(base_seed: int, row_id: str, sample: int, response: int = 0) -> int:
    key = f"{base_seed}:{row_id}:{sample}" + (f":{response}" if response else "")
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 2**31


def load_inputs(rows_path: Path, tools_path: Path, limit: int | None) -> tuple[list[dict], Tools]:
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows, Tools(tools_path)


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
    """Adds one request's sampling seed to the request the client sends, which carries none of its own."""

    def __init__(self, client, seed: int):
        self.client, self.seed = client, seed
        self.chat = self.completions = self

    async def create(self, **request):
        return await self.client.chat.completions.create(**request, seed=self.seed)


class RecordingClient:
    """Stands in for the server on CPU: keeps each request the client would send. It answers the first with the
    request's stored step, so the tool's answer and a second request are built too, and the next with text."""

    def __init__(self, steps: list):
        self.requests: list[dict] = []
        self.steps = list(steps)
        self.chat = self.completions = self

    async def create(self, **request):
        self.requests.append(request)
        message = {"role": "assistant", "content": "(no model)"}
        if self.steps:
            calls = [
                {"id": f"cpu{n}", "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for n, c in enumerate(self.steps.pop(0))
            ]  # fmt: skip
            message = {"role": "assistant", "content": None, "tool_calls": calls}
        reason = "tool_calls" if message.get("tool_calls") else "stop"
        return ChatCompletion.model_validate(
            {
                "id": "cpu-check",
                "object": "chat.completion",
                "created": 0,
                "model": request["model"],
                "choices": [{"index": 0, "finish_reason": reason, "message": message}],
            }
        )


async def interact(row: dict, tools: Tools, clips: Path | None, harness: str, ask, hint: bool = False) -> dict:
    """One answer: every response of the model, with what each of its calls was answered. ``ask(messages, offered,
    response_index)`` returns one response."""
    messages = opening_messages(row, clips, harness, hint)
    library = {name: {"type": "function", "function": tools.functions[name]} for name in row["tools"]}
    schemas = shown_tools(row, library)
    # AudioFC's client adds its own constraint notes to the schemas it is given; ours are added here.
    offered = offered_tools(schemas) if harness == "ours" else schemas
    lookups = {tools.key(lookup): result for lookup, result in stored_chain(row)}
    lookup_names = {lookup["name"] for lookup, _ in stored_chain(row)}
    acknowledged = ACKNOWLEDGED if harness == "ours" else ACKNOWLEDGEMENT
    events, made, stop = [], 0, "response limit"
    for index in range(MAX_RESPONSES):
        try:
            response = await ask(messages, offered, index)
        except BadRequestError as refusal:
            # A request the server will not take, such as more clips than it allows, is one answer lost, not a run.
            response = {"generation_meta": {"input_error": str(refusal)[:300]}}
        event = {**response, "results": []}
        events.append(event)
        calls = response.get("calls") or []
        if unusable(response):
            stop = "unusable output"
            break
        if not calls:
            stop = "reply"
            break
        made += len(calls)
        if made > CALL_LIMIT:
            stop = "call limit"
            break
        if any(tools.schema_error(made_call, row["tools"]) for made_call in calls):
            stop = "invalid call"
            break
        numbered = [
            {
                "id": made_call.get("id") or f"call{made - len(calls) + n}",
                "type": "function",
                "function": {"name": made_call["name"], "arguments": made_call["arguments"]},
            }
            for n, made_call in enumerate(calls)
        ]
        messages.append({"role": "assistant", "content": response.get("response_text") or "", "tool_calls": numbered})
        for made_call, sent in zip(calls, numbered, strict=True):
            if tools.key(made_call) in lookups:
                content = json.dumps(lookups[tools.key(made_call)], ensure_ascii=False)
            else:
                content = NOTHING_FOUND if made_call["name"] in lookup_names else acknowledged
            event["results"].append(content)
            messages.append({"role": "tool", "tool_call_id": sent["id"], "content": content})
    first = {key: events[0].get(key) for key in ("calls", "response_text", "generation_meta")}
    return {**first, "events": events, "stop_reason": stop}


def asker(client, model: str, harness: str, seeds):
    """``ask`` for interact(): one seeded request through our client or AudioFC's."""
    request = send if harness == "ours" else call

    async def ask(messages: list[dict], offered: list[dict], index: int) -> dict:
        return await request(list(messages), offered, client=SeededClient(client, seeds(index)), model=model)

    return ask


async def run_build(  # noqa: PLR0913 - each argument is a command-line option
    rows: list[dict], tools: Tools, show: str | None, clips: Path | None, harness: str, hint: bool = False
) -> None:
    shown = {}
    for row in rows:
        chain = stored_chain(row)
        steps = [[lookup for lookup, _ in chain]] if chain else []
        steps += [row["known_answer"]["tool_calls"]] if row["known_answer"]["decision"] == "tool_call" else []
        recorder = RecordingClient(steps)
        ask = asker(recorder, "cpu-check", harness, lambda index, row=row: request_seed(0, row["id"], 0, index))
        answer = await interact(row, tools, clips, harness, ask, hint)
        for request in recorder.requests:
            for message in request["messages"]:
                for part in message["content"] if isinstance(message["content"], list) else []:
                    if part["type"] == "input_audio":
                        part["input_audio"]["data"] = f"<{len(part['input_audio']['data'])} base64 characters>"
        roles = [message["role"] for message in recorder.requests[-1]["messages"]]
        print(  # noqa: T201
            f"{row['id']} {row['category']}: {len(recorder.requests)} requests, {len(recorder.requests[0]['tools'])} "
            f"tools, last request's roles {roles}, stopped on {answer['stop_reason']}"
        )
        shown[row["id"]] = recorder.requests[-1]
    print(json.dumps(shown[show or rows[0]["id"]], indent=1, ensure_ascii=False))  # noqa: T201


def run_key(inputs: list[Path], base_seed: int, samples: int, mode: str, harness: str) -> str:
    """Names the answers file after this runner's source, its inputs and its settings, so answers from another
    version of the runner never land in the same file."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for path in [*inputs, *(Path(__file__).with_name(name) for name in ("request_prompt.py", "devset_score.py"))]:
        digest.update(path.read_bytes())
    digest.update(f"{base_seed}:{samples}:{mode}:{harness}".encode())
    return digest.hexdigest()[:12]


async def run_predict(rows: list[dict], tools: Tools, out: Path, key: str, settings: dict, clips: Path | None) -> None:
    """Append one record per answer to ``out`` as it arrives; a rerun skips the answers already there."""
    synthesizers = check_clips(clips, rows) if clips else {}
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], r["sample"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    todo = [(row, s) for row in rows for s in range(settings["samples"]) if (row["id"], s) not in done]
    gate, started, answered = asyncio.Semaphore(settings["concurrency"]), time.monotonic(), 0
    server = os.environ.get("VLLM_SERVER_URL", "http://localhost:8000").rstrip("/").removesuffix("/v1")
    async with AsyncOpenAI(base_url=f"{server}/v1", api_key="EMPTY", timeout=1800) as client:
        model = await select_served_model(client, SERVED)
        print(f"model {model}, writing {out}: {len(done)} answers there, {len(todo)} to go", flush=True)  # noqa: T201
        with out.open("a") as handle:

            async def answer(row: dict, sample: int) -> None:
                nonlocal answered

                def seeds(index: int) -> int:
                    return request_seed(settings["base_seed"], row["id"], sample, index)

                async with gate:
                    ask = asker(client, model, settings["harness"], seeds)
                    result = await interact(row, tools, clips, settings["harness"], ask, settings["mode"] == "hinted")
                heard = {"synthesizer": synthesizers[row["id"]]} if clips else {}
                record = {
                    "id": row["id"],
                    "sample": sample,
                    "seed": seeds(0),
                    "run": key,
                    **settings,
                    **heard,
                    **result,
                }
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                answered += 1
                if answered % 100 == 0 or answered <= 3:
                    pace = (time.monotonic() - started) / answered
                    print(f"{len(done) + answered} answers, {pace:.2f} s per answer", flush=True)  # noqa: T201

            async with asyncio.TaskGroup() as tasks:
                for row, sample in todo:
                    tasks.create_task(answer(row, sample))
    refused = [
        r["id"] for r in map(json.loads, out.read_text().splitlines()) if r["generation_meta"].get("input_error")
    ]
    print(f"{len(refused)} answers lost to a request the server refused: {sorted(set(refused))[:10]}", flush=True)  # noqa: T201
    if len(refused) > 0.01 * len(rows) * settings["samples"]:
        raise SystemExit("more than 1% of the answers were refused by the server: the run is not a measurement")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["build", "predict"])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--harness", choices=HARNESSES, default="ours")
    parser.add_argument("--out-dir", type=Path, help="answers go to <out-dir>/predictions-<run key>.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--samples", type=int, default=3, help="answers per request, each with its own seed")
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--clips", type=Path, help="a folder of <id>-u<n>.wav clips and clips.jsonl: listening mode")
    parser.add_argument("--hint", action="store_true", help="with --clips: the last turn also carries the transcript")
    parser.add_argument("--show", help="id of the request to print in full (build); the first one by default")
    args = parser.parse_args()
    rows, tools = load_inputs(args.rows, args.tools, args.limit or None)
    if args.action == "build":
        asyncio.run(run_build(rows, tools, args.show, args.clips, args.harness, args.hint))
        return
    if args.hint and not args.clips:
        raise SystemExit("--hint needs --clips: it is the hinted listening mode")
    mode = ("hinted" if args.hint else "listening") if args.clips else "reading"
    inputs = [args.rows, args.tools, *([args.clips / "clips.jsonl"] if args.clips else [])]
    key = run_key(inputs, args.base_seed, args.samples, mode, args.harness)
    settings = {
        "base_seed": args.base_seed,
        "samples": args.samples,
        "concurrency": args.concurrency,
        "mode": mode,
        "harness": args.harness,
    }
    if args.clips:
        settings["clips"] = args.clips.name
    out = args.out_dir / f"predictions-{key}.jsonl"
    asyncio.run(run_predict(rows, tools, out, key, settings, args.clips))


if __name__ == "__main__":
    main()
