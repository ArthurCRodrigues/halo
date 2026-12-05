"""Is the benchmark audio clear where E2B misheard a detail?

An independent speech recognizer (Whisper large-v3-turbo, on CPU) transcribes the clips of scenarios where E2B
reading matched the reference value and E2B listening did not, for values the speaker says aloud. Run
``exact_arguments.py`` first.

    uv run --no-project --with pyarrow --with faster-whisper --with soundfile --with scipy \\
        python competition/tools/analysis/audio_clarity_check.py <audiofc v1.0.parquet> --clips 45
"""

import argparse
import io
import json
import random
import re

import soundfile
from faster_whisper import WhisperModel
from reference_match import RESULTS, kind_of_value, load_rows
from scipy.signal import resample_poly

AUDIO_COLUMNS = ("user_audio_1", "user_audio_2", "user_audio_3")
SPOKEN_DIGITS = dict(zip("zero oh one two three four five six seven eight nine".split(), "00123456789", strict=True))


def squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def digits(text: str) -> str:
    """The text with spoken digits written as digits, so "one zero zero one one" matches "10011"."""
    return squash(" ".join(SPOKEN_DIGITS.get(word, word) for word in re.findall(r"[a-z0-9]+", text.casefold())))


def transcribe(model: WhisperModel, row: dict) -> str:
    texts = []
    for column in AUDIO_COLUMNS:
        clip = row[column]
        if not clip or not clip.get("bytes"):
            continue
        wave, rate = soundfile.read(io.BytesIO(clip["bytes"]), dtype="float32", always_2d=True)
        wave = wave.mean(axis=1)
        if rate != 16000:
            wave = resample_poly(wave, 16000, rate).astype("float32")
        segments, _ = model.transcribe(wave, language="en", beam_size=5)
        texts.append(" ".join(segment.text for segment in segments).strip())
    return " | ".join(texts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parquet", help="AudioFC data/v1.0.parquet at the benchmark's pinned revision")
    parser.add_argument("--clips", type=int, default=45)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    report = json.loads((RESULTS / "exact-arguments.json").read_text())
    # Dates are left out: the speaker says "October 12th" and the model has to supply the year, so a wrong year
    # is not a hearing error. Longer text is left out because the judge, not an exact match, decides it.
    cases = [
        case
        for case in report["e2b"]["misheard_text_values"]
        if kind_of_value(case["said"]) not in ("date or time", "longer text (messages, notes)")
    ]
    random.Random(args.seed).shuffle(cases)
    cases = cases[: args.clips]
    rows = load_rows(args.parquet, AUDIO_COLUMNS)
    model = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=8)

    transcripts, checked = {}, []
    for case in cases:
        if case["id"] not in transcripts:
            transcripts[case["id"]] = transcribe(model, rows[case["id"]])
        heard = transcripts[case["id"]]
        clear = squash(case["said"]) in squash(heard) or digits(case["said"]) in digits(heard)
        checked.append({**case, "whisper_transcript": heard, "whisper_heard_the_reference_value": clear})
        print(f"[{case['id']}] said {case['said']!r}, E2B wrote {case['heard_as']!r}, clear: {clear}")  # noqa: T201

    clear = sum(case["whisper_heard_the_reference_value"] for case in checked)
    summary = {"clips_checked": len(checked), "whisper_heard_the_reference_value": clear, "cases": checked}
    (RESULTS / "audio-clarity-check.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"Whisper heard the reference value in {clear} of {len(checked)} clips")  # noqa: T201


if __name__ == "__main__":
    main()
