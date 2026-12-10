# /// script
# requires-python = ">=3.12"
# dependencies = ["faster-whisper>=1.1", "soundfile>=0.12"]
# ///
"""Check a folder of clips: the form Halo accepts, and what a speech recognizer hears in each clip.

    uv run competition/tools/check_clips.py ../data/clips/fifty-kokoro --requests competition/data/fifty.jsonl

Every file must be mono 16-bit PCM at 16 kHz and 30 seconds at most. Then Whisper large-v3-turbo, a recognizer
that is not Gemma, transcribes each clip twice: once as it likes, and once with its digit tokens switched off,
so that it writes "nine one seven two" as the spoken turn does. The spoken turn and the second transcript are
read by the generator's ``spoken_stream`` and compared character by character. For a code, a digit string, a
phone number, an email or a spelled name, the stored argument must be in one of the two transcripts. A miss is
the synthesizer's mistake or the recognizer's: listen to the clip to tell. Each clip also gets ``english``, the
probability Whisper's language detector gives English, a rough measure of accent: native voices score near 1.

Writes ``check.json`` in the folder and exits 1 on a file Halo would refuse. --no-listen checks the files only.
The recognizer runs on the CPU unless --device cuda is given, which needs the CUDA 12 cuBLAS and cuDNN 9
libraries where ctranslate2 can load them.
"""

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import soundfile
from request_values import ONES, spoken_stream

CLIP_RATE = 16000
MAX_SECONDS = 30.0
READ_BACK_KINDS = {"code", "digits", "email", "phone", "spelled_name"}
# Whisper writes "eighty eight" where the spoken turn has "eighty-eight"; both are one number.
TENS_AND_UNIT = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[ -](one|two|three|four|five|six|seven|eight|nine)\b",
    re.IGNORECASE,
)


def heard_stream(text):
    """A text as the characters said, O and "oh" counted as one sound.

    Written digits are read as their words first, so "2-6-double-5" reads as 26 and 55, as said.
    """
    text = TENS_AND_UNIT.sub(r"\1-\2", text.replace("-", " "))
    text = re.sub(r"[0-9]", lambda digit: f" {ONES[int(digit.group())]} ", text)
    return spoken_stream(text).replace("O", "0")


def edits(a, b):
    """The fewest single-character changes that turn one string into the other."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, start=1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def format_problem(path):
    try:
        info = soundfile.info(path)
    except (RuntimeError, OSError) as error:
        return f"cannot be opened: {error}"
    seconds = info.frames / info.samplerate
    wrong = []
    if info.samplerate != CLIP_RATE or info.channels != 1 or info.subtype != "PCM_16" or info.format != "WAV":
        wrong.append(f"{info.format} {info.subtype}, {info.channels} channel(s) at {info.samplerate} Hz")
    if seconds > MAX_SECONDS:
        wrong.append(f"{seconds:.1f} s long")
    if info.frames == 0:
        wrong.append("empty")
    return "; ".join(wrong)


def load_recognizer(device, precision):
    from faster_whisper import WhisperModel  # noqa: PLC0415

    model = WhisperModel("large-v3-turbo", device=device, compute_type=precision, cpu_threads=8)
    vocabulary = model.hf_tokenizer.get_vocab()
    # Whisper's time marks, such as <|0.00|>, hold digits too and must stay: without them it writes nonsense.
    numerals = [
        token
        for text, token in vocabulary.items()
        if not text.startswith("<|") and any(c in "0123456789$£€%@#+" for c in text)
    ]

    def transcribe(path):
        """What the recognizer writes for a clip, as it likes and with number words spelled out, and how sure
        its language detector is that the clip is English: a strong foreign accent lowers it."""
        wave, _ = soundfile.read(path, dtype="float32")
        english = dict(model.detect_language(audio=wave)[2]).get("en", 0.0)
        texts = []
        for suppressed in ([-1], [-1, *numerals]):
            segments, _ = model.transcribe(
                wave, language="en", beam_size=5, condition_on_previous_text=False, suppress_tokens=suppressed
            )
            texts.append(" ".join(segment.text.strip() for segment in segments))
        return *texts, round(english, 4)

    return transcribe


def wanted_values(row):
    """The stored arguments a listener must be able to hear, as (kind, argument, characters)."""
    known = row["known_answer"]
    calls = known.get("tool_calls") or known.get("pending_calls") or []
    said = heard_stream(" ".join(turn["spoken"] for turn in row["turns"] if turn["role"] == "user"))
    wanted = []
    for value in row.get("hard_values", []):
        if value["kind"] not in READ_BACK_KINDS or value["call"] >= len(calls):
            continue
        argument = calls[value["call"]]["arguments"].get(value["arg"])
        characters = re.sub(r"[^A-Z0-9]", "", str(argument).upper()).replace("O", "0")
        # Only a value the spoken turn itself carries in this form can be looked for in the transcript.
        if characters and characters in said:
            wanted.append((value["kind"], value["arg"], characters))
    return wanted


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", help="a folder with clips.jsonl and its WAV files")
    parser.add_argument("--requests", required=True, help="the JSON-lines request rows the clips were made from")
    parser.add_argument("--no-listen", action="store_true", help="check the files only")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--precision", help="ctranslate2 compute type; default int8 on cpu, float16 on cuda")
    parser.add_argument(
        "--part", help="k/n: check only the requests whose place in the file is k modulo n, into check-k.json"
    )
    args = parser.parse_args()

    folder = Path(args.clips)
    rows = {}
    for line in Path(args.requests).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row
    clips = [json.loads(line) for line in (folder / "clips.jsonl").read_text().splitlines() if line.strip()]
    report_name = "check.json"
    if args.part:
        k, n = map(int, args.part.split("/"))
        rows = {rid: row for i, (rid, row) in enumerate(rows.items()) if i % n == k}
        clips = [clip for clip in clips if clip["id"] in rows]
        report_name = f"check-{k}.json"
    expected = {
        f"{row['id']}-u{n}.wav"
        for row in rows.values()
        for n, turn in enumerate([t for t in row["turns"] if t["role"] == "user"], start=1)
    }
    missing = sorted(expected - {clip["path"] for clip in clips})
    refused = {clip["path"]: problem for clip in clips if (problem := format_problem(folder / clip["path"]))}

    report = {"clips": len(clips), "seconds": round(sum(clip["seconds"] for clip in clips), 1)}
    report["voices"] = len({clip["voice"] for clip in clips})
    report["missing_clips"] = missing
    report["refused_by_halo"] = refused
    if not args.no_listen:
        transcribe = load_recognizer(args.device, args.precision or ("int8" if args.device == "cpu" else "float16"))
        heard_by_row = collections.defaultdict(lambda: ["", ""])
        details, changed, length, same = [], 0, 0, 0
        for clip in clips:
            row = rows[clip["id"]]
            spoken = [t["spoken"] for t in row["turns"] if t["role"] == "user"][int(clip["turn"][1:]) - 1]
            written, worded, english = transcribe(folder / clip["path"])
            said, heard = heard_stream(spoken), heard_stream(worded)
            distance = edits(said, heard)
            changed, length, same = changed + distance, length + len(said), same + (said == heard)
            for n, transcript in enumerate((written, worded)):
                heard_by_row[clip["id"]][n] += heard_stream(transcript)
            line = {**clip, "spoken": spoken, "heard": written, "heard_in_words": worded, "english": english}
            details.append({**line, "characters_said": len(said), "characters_changed": distance})
        values = collections.Counter()
        missed = []
        for rid in sorted(heard_by_row):
            for kind, argument, characters in wanted_values(rows[rid]):
                values[kind, "said"] += 1
                if any(characters in heard for heard in heard_by_row[rid]):
                    values[kind, "heard"] += 1
                else:
                    missed.append({"id": rid, "kind": kind, "argument": argument, "wanted": characters})
        kinds = sorted({kind for kind, _ in values})
        report["turns_heard_exactly"] = same
        report["characters_changed_per_100"] = round(100 * changed / max(length, 1), 2)
        report["english_mean"] = round(sum(d["english"] for d in details) / max(len(details), 1), 4)
        report["values"] = {kind: {"said": values[kind, "said"], "heard": values[kind, "heard"]} for kind in kinds}
        report["values_missed"] = missed
        report["by_clip"] = details
    (folder / report_name).write_text(json.dumps(report, indent=1) + "\n")
    summary = {key: value for key, value in report.items() if key != "by_clip"}
    print(json.dumps(summary, indent=1))  # noqa: T201
    if missing or refused:
        sys.exit(1)


if __name__ == "__main__":
    main()
