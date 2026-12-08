# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "soundfile>=0.12"]
# ///
"""Turn the real-voice recordings into clips Halo accepts, one folder per speaker.

    uv run competition/tools/convert_recordings.py ../data/recordings --requests competition/data/e002.jsonl \
        --level -23

The input is the folder the recording site's pull tool writes: ``raw/<speaker>/<request>-u<turn>.wav`` as the
browser recorded it. Each clip becomes mono 16-bit PCM at 16 kHz in ``clips/<speaker>/``, cut at 30 seconds, the
longest a clip may be. With --level every clip gets one gain that brings its loudness (RMS) to that many dB,
held back where the gain would clip its loudest sample; without it the level stays as recorded. The raw files
are never changed. Each speaker's folder gets ``clips.jsonl`` in the form of the synthesized clips' manifest and
``requests.jsonl``, the requests of which that speaker recorded every turn.
"""

import argparse
import collections
import json
import math
import subprocess
from pathlib import Path

import numpy
import soundfile

CLIP_RATE = 16000
MAX_SECONDS = 30.0
PEAK_CEILING_DB = -1.0


def decibels(value: float) -> float:
    return 20 * math.log10(max(value, 1e-9))


def gain_for(samples: numpy.ndarray, level: float | None) -> float:
    """The gain in dB that brings the clip's RMS to ``level`` without its peak passing the ceiling."""
    if level is None:
        return 0.0
    rms = decibels(float(numpy.sqrt(numpy.mean(samples**2))))
    peak = decibels(float(numpy.max(numpy.abs(samples))))
    return min(level - rms, PEAK_CEILING_DB - peak)


def user_turns(row: dict) -> int:
    return sum(turn["role"] == "user" for turn in row["turns"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", type=Path, help="the folder with raw/<speaker>/ and manifest.json")
    parser.add_argument("--requests", type=Path, required=True, help="the request rows the speakers read from")
    parser.add_argument(
        "--level", type=float, help="bring every clip to this loudness in dB (RMS); default as recorded"
    )
    args = parser.parse_args()
    rows = {row["id"]: row for row in map(json.loads, args.requests.read_text().splitlines()) if row}
    summary = {"level_db": args.level, "speakers": {}}
    for folder in sorted(path for path in (args.recordings / "raw").iterdir() if path.is_dir()):
        out = args.recordings / "clips" / folder.name
        out.mkdir(parents=True, exist_ok=True)
        clips, turns_done, cut = [], collections.defaultdict(set), []
        for raw in sorted(folder.glob("*.wav")):
            request, _, turn = raw.stem.rpartition("-")
            if request not in rows:
                raise SystemExit(f"{raw}: no request {request!r} in {args.requests}")
            samples, rate = soundfile.read(raw, dtype="float64", always_2d=True)
            samples = samples.mean(axis=1)
            gain = gain_for(samples, args.level)
            command = [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(raw),
                "-t",
                str(MAX_SECONDS),
                "-af",
                f"volume={gain:.2f}dB",
            ]
            command += ["-ac", "1", "-ar", str(CLIP_RATE), "-c:a", "pcm_s16le", str(out / raw.name)]
            subprocess.run(command, check=True)
            seconds = soundfile.info(out / raw.name).duration
            if len(samples) / rate > MAX_SECONDS:
                cut.append(raw.name)
            clips.append({"id": request, "turn": turn, "path": raw.name, "voice": folder.name, "seconds": round(seconds, 2), "synthesizer": "human", "gain_db": round(gain, 2)})  # fmt: skip
            turns_done[request].add(turn)
        whole = [
            request
            for request, turns in sorted(turns_done.items())
            if turns == {f"u{index}" for index in range(1, user_turns(rows[request]) + 1)}
        ]
        kept = [clip for clip in clips if clip["id"] in whole]
        (out / "clips.jsonl").write_text("".join(json.dumps(clip) + "\n" for clip in kept))
        (out / "requests.jsonl").write_text(
            "".join(json.dumps(rows[request], ensure_ascii=False) + "\n" for request in whole)
        )
        summary["speakers"][folder.name] = {
            "clips": len(clips),
            "requests_with_every_turn": len(whole),
            "clips_of_unfinished_requests": len(clips) - len(kept),
            "cut_at_30_seconds": cut,
            "gain_db": [
                round(min(clip["gain_db"] for clip in clips), 1),
                round(max(clip["gain_db"] for clip in clips), 1),
            ],
        }
    (args.recordings / "clips" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
