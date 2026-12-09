# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Turn the converted recordings into one set of rows and clips that the development-set runner can score.

    uv run competition/tools/real_voice_rows.py --clips ../data/recordings/clips \
        --out-clips ../data/clips/real1 --out-rows competition/data/real1.jsonl

convert_recordings.py leaves one folder per speaker, and several speakers read the same request. The runner
finds a clip by its request's id, so each recorded request becomes a row of its own: `e002-000014` read by
speaker S03 is `s003-000014`, with `speaker` and `source` beside the request's own fields. Only requests of
which a speaker recorded every turn are kept. The same folders give the same rows and the same clip names.
"""

import argparse
import json
import shutil
import wave
from pathlib import Path


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--clips", required=True, help="the folder convert_recordings.py wrote, one folder per speaker"
    )
    parser.add_argument("--out-clips", required=True, help="one flat folder of clips with its clips.jsonl")
    parser.add_argument("--out-rows", required=True)
    parser.add_argument("--expected-rows", type=int, help="refuse to publish a manifest with a different row count")
    args = parser.parse_args()

    out = Path(args.out_clips)
    out.mkdir(parents=True, exist_ok=True)
    rows, listing, wavs = [], [], []
    seen = set()
    for folder in sorted(path for path in Path(args.clips).iterdir() if (path / "requests.jsonl").is_file()):
        speaker = folder.name
        recorded = {(clip["id"], clip["turn"]): clip for clip in lines(folder / "clips.jsonl")}
        for row in lines(folder / "requests.jsonl"):
            source = row["id"]
            row_id = f"s{int(speaker[1:]):03d}-{source.split('-')[1]}"
            if row_id in seen:
                raise ValueError(f"Duplicate real-voice row: {row_id}")
            seen.add(row_id)
            turns = sum(turn["role"] == "user" for turn in row["turns"])
            for n in range(1, turns + 1):
                clip = recorded[source, f"u{n}"]
                name = f"{row_id}-u{n}.wav"
                source_clip = folder / clip["path"]
                with wave.open(str(source_clip), "rb") as wav:
                    if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2) or (
                        wav.getnframes() == 0
                    ):
                        raise ValueError(f"Expected a nonempty 16 kHz mono 16-bit WAV: {source_clip}")
                wavs.append((source_clip, out / name))
                listing.append({**clip, "id": row_id, "path": name})
            rows.append({**row, "id": row_id, "speaker": speaker, "source": source})
    if args.expected_rows is not None and len(rows) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} complete requests, found {len(rows)}")
    for source_clip, destination in wavs:
        shutil.copyfile(source_clip, destination)
    (out / "clips.jsonl").write_text("".join(json.dumps(clip) + "\n" for clip in listing))
    Path(args.out_rows).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    speakers, requests = len({row["speaker"] for row in rows}), len({row["source"] for row in rows})
    print(f"{len(rows)} rows of {requests} requests, {speakers} speakers, {len(listing)} clips")  # noqa: T201


if __name__ == "__main__":
    main()
