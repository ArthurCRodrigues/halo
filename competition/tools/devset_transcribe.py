"""Have the served model write down what it hears in each clip of a set of requests, one transcript per clip.

    python devset_transcribe.py --rows e002.jsonl --clips <dir> --out transcripts.jsonl
    python devset_transcribe.py rows --rows e002.jsonl --transcripts transcripts.jsonl --out e002-heard.jsonl

The first command asks the model for a transcript of every user turn's clip, with no tools and no system
message, greedily and with a fixed seed. The second writes the requests again with each transcript in place
of the turn's written text, so that the same or another model can be scored reading what the listener heard.
The two together measure a cascade: how much of a request survives the model's own ears.
"""

import argparse
import asyncio
import base64
import json
import sys
from pathlib import Path

PROMPT = "Transcribe this recording word for word, in English. Write only the transcript."
SETTINGS = {
    "max_tokens": 512,
    "temperature": 0.0,
    "seed": 0,
    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
}


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


async def transcribe(args):
    from openai import AsyncOpenAI  # noqa: PLC0415 - only the GPU image has the client

    rows = read_lines(args.rows)[: args.limit or None]
    out = Path(args.out)
    done = {(line["id"], line["turn"]) for line in read_lines(out)} if out.exists() else set()
    clips = [
        (row["id"], n)
        for row in rows
        for n in range(1, sum(turn["role"] == "user" for turn in row["turns"]) + 1)
        if (row["id"], n) not in done
    ]
    gate = asyncio.Semaphore(args.concurrency)
    async with AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", timeout=600) as client:
        model = args.model or (await client.models.list()).data[0].id

        async def one(row_id, n):
            audio = (Path(args.clips) / f"{row_id}-u{n}.wav").read_bytes()
            part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(audio).decode(), "format": "wav"}}
            message = {"role": "user", "content": [part, {"type": "text", "text": PROMPT}]}
            async with gate:
                response = await client.chat.completions.create(model=model, messages=[message], **SETTINGS)
            return {"id": row_id, "turn": n, "text": (response.choices[0].message.content or "").strip()}

        with out.open("a") as written:
            for task in asyncio.as_completed([one(row_id, n) for row_id, n in clips]):
                written.write(json.dumps(await task, ensure_ascii=False) + "\n")
                written.flush()
    print(f"{len(clips)} clips transcribed to {out}", flush=True)  # noqa: T201


def heard_rows(args):
    heard = {(line["id"], line["turn"]): line["text"] for line in read_lines(args.transcripts)}
    out, lost = [], 0
    for row in read_lines(args.rows):
        n, turns = 0, []
        for turn in row["turns"]:
            if turn["role"] == "user":
                n += 1
                text = heard.get((row["id"], n), "")
                lost += not text
                turn = {**turn, "written": text or "(nothing was heard)", "written_before": turn["written"]}
            turns.append(turn)
        out.append({**row, "turns": turns})
    Path(args.out).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out))
    print(f"{len(out)} requests written to {args.out}; {lost} turns have no transcript")  # noqa: T201


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", nargs="?", default="transcribe", choices=("transcribe", "rows"))
    parser.add_argument("--rows", required=True)
    parser.add_argument("--clips")
    parser.add_argument("--transcripts")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()
    if args.step == "rows":
        heard_rows(args)
    elif not args.clips:
        sys.exit("--clips is required to transcribe")
    else:
        asyncio.run(transcribe(args))


if __name__ == "__main__":
    main()
