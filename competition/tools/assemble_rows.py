"""Turn requests and their clips into the rows Halo trains on: messages, tools, audios.

    python competition/tools/assemble_rows.py --requests competition/data/b002.jsonl \
        --clips ../data/clips/b002-kokoro --audio-root /mnt/halo/final/b002/clips --out ../data/rows/b002-run-a.jsonl

A row is the whole conversation, ending in the known answer, and Halo trains on every assistant turn of it:

- a system message from request_prompt.py with the request's time, time zone, locale and currency, without which
  no date and no currency can be worked out;
- the offered tools, each with the request's own description where the request holds one, and each description
  ending with the patterns, formats and ranges that Gemma 4's template leaves out of a tool's declaration;
- each user turn as one audio part, its clip in `audios` in the same order;
- the assistant and tool turns the request holds, so a lookup that comes before its dependent call is learned too;
- the known answer: the calls, or the reply where the answer is a question or a refusal;
- for half the rows whose answer is an action, the tool's acknowledgement and a short closing sentence, so the
  model learns to stop after its answer and not to call again.

A request without a clip for every user turn is left out and counted: check_clips.py drops a request whose
number the recognizer lost twice. With --answers the rows are run B's: the answer is what the reading model
gave, and a request whose reading answer does not match the known one is left out.

With --heard an assistant turn that makes calls first writes down what the user said: one line per user turn
not yet written down, "Heard: " and the turn as it was spoken, which is the text the clip was made from. The
model then learns to act on its own transcript. A reply that is a question or a refusal stays as it is.
"""

import argparse
import collections
import hashlib
import json
from pathlib import Path

from request_prompt import offered_tools, shown_tools, system_message, training_form

CLOSING_RATE = 0.5
ACKNOWLEDGEMENTS = (
    {"status": "ok"}, {"status": "done"}, {"ok": True}, {"result": "success"}, {"status": "recorded"},
    {"status": "accepted"},
)  # fmt: skip
CLOSINGS = (
    "Done.", "All set.", "That's done.", "All done.", "Okay, done.", "Okay, that's taken care of.",
    "That's sorted.", "Done, that's in.",
)  # fmt: skip


def number_from(*key):
    """A number fixed by the key, so a row is built the same way on every run."""
    return int(hashlib.sha256(":".join(map(str, key)).encode()).hexdigest(), 16)


def pick(items, *key):
    return items[number_from(*key) % len(items)]


def call_turn(calls, row_id, label, content=""):
    numbered = [
        {
            "id": f"{row_id}-{label}-{n}",
            "type": "function",
            "function": {"name": c["name"], "arguments": c["arguments"]},
        }
        for n, c in enumerate(calls, start=1)
    ]
    return {"role": "assistant", "content": content, "tool_calls": numbered}


def written_down(spoken):
    """What a call turn says first under --heard: each user turn it has not yet written down, as it was said."""
    return "\n".join(f"Heard: {text}" for text in spoken)


def result_turns(turn, results):
    """One tool message per call of an assistant turn, each with that call's result."""
    return [
        {"role": "tool", "name": call["function"]["name"], "tool_call_id": call["id"], "content": json.dumps(result)}
        for call, result in zip(turn["tool_calls"], results, strict=True)
    ]


def assemble(row, clips, audio_root, schemas, lookups, answer=None, heard=False):
    """The Halo row of one request; `answer` replaces the known answer with the reading model's, and with
    `heard` each turn that makes calls opens with the user's words."""
    row_id = row["id"]
    # As a text part, the way vLLM hands the template a system message: the template then ends it with a space.
    system = system_message(row["context"], training_form(row_id))
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]}]
    audios, user_turns, pending, unwritten = [], 0, None, []
    for turn in row["turns"]:
        if turn["role"] == "user":
            user_turns += 1
            messages.append({"role": "user", "content": [{"type": "audio"}]})
            audios.append({"path": f"{audio_root}/{clips[row_id, f'u{user_turns}']}"})
            unwritten.append(turn["spoken"])
        elif "tool_calls" in turn:
            pending = call_turn(turn["tool_calls"], row_id, "history", written_down(unwritten) if heard else "")
            unwritten = []
            messages.append(pending)
        elif turn["role"] == "tool":
            messages += result_turns(pending, [turn["result"]])
        else:
            messages.append({"role": "assistant", "content": turn["text"]})

    known = row["known_answer"]
    target = answer["answer"] if answer else known
    calls = target.get("tool_calls")
    closed = False
    if not calls:
        messages.append({"role": "assistant", "content": target["text"] if answer else known["reply"]})
    else:
        final = call_turn(calls, row_id, "answer", written_down(unwritten) if heard else "")
        messages.append(final)
        # A lookup's result would have to be told to the user, which the request rows do not hold.
        acts = not any(call["name"] in lookups for call in calls)
        closed = acts and number_from("closing", row_id) % 100 < 100 * CLOSING_RATE
        if closed:
            messages += result_turns(final, [pick(ACKNOWLEDGEMENTS, "ack", row_id, n) for n in range(len(calls))])
            messages.append({"role": "assistant", "content": pick(CLOSINGS, "close", row_id)})
    tools = offered_tools(shown_tools(row, schemas), training_form(row_id))
    built = {"id": row_id, "category": row["category"], "messages": messages, "tools": tools, "audios": audios}
    return built, closed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--requests", required=True)
    parser.add_argument("--clips", required=True, help="the folder holding clips.jsonl")
    parser.add_argument("--audio-root", required=True, help="where the clips are when the rows are trained on")
    parser.add_argument("--out", required=True)
    parser.add_argument("--answers", help="the reading model's answers, for run B")
    parser.add_argument("--heard", action="store_true", help="a turn that makes calls first writes the user's words")
    data = Path(__file__).resolve().parents[1] / "data"
    parser.add_argument("--tools", default=data / "tools.json")
    parser.add_argument("--phrases", default=data / "phrases")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.requests).read_text().splitlines() if line.strip()]
    listing = [
        json.loads(line) for line in (Path(args.clips) / "clips.jsonl").read_text().splitlines() if line.strip()
    ]
    clips = {(clip["id"], clip["turn"]): clip["path"] for clip in listing}
    schemas = {
        entry["tool"]["function"]["name"]: entry["tool"] for entry in json.loads(Path(args.tools).read_text())["tools"]
    }
    lookups = {
        name
        for path in Path(args.phrases).glob("*.json")
        for name, entry in json.loads(path.read_text()).get("tools", {}).items()
        if entry.get("returns")
    }
    answers = None
    if args.answers:
        answers = {a["id"]: a for a in map(json.loads, Path(args.answers).read_text().splitlines()) if a}

    out, counts = [], collections.Counter()
    for row in rows:
        users = sum(turn["role"] == "user" for turn in row["turns"])
        if any((row["id"], f"u{n}") not in clips for n in range(1, users + 1)):
            counts["left out: no clip"] += 1
            continue
        answer = answers.get(row["id"]) if answers is not None else None
        if answers is not None and not (answer and answer["matches_known"]):
            counts["left out: reading answer does not match"] += 1
            continue
        built, closed = assemble(row, clips, args.audio_root.rstrip("/"), schemas, lookups, answer, args.heard)
        counts["rows"] += 1
        counts[f"answer: {row['known_answer']['decision']}"] += 1
        counts["with a closing turn"] += closed
        counts[f"prompt form {training_form(row['id'])}"] += 1
        counts["assistant turns trained on"] += sum(m["role"] == "assistant" for m in built["messages"])
        out.append(json.dumps(built, ensure_ascii=False) + "\n")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(out))
    print(json.dumps(dict(sorted(counts.items())), indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
