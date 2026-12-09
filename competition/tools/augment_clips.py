# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=1.26", "soundfile>=0.12"]
# ///
"""Copy a synthesized clip set, adding light background noise and room reflections to a share."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile


def add_room_sound(wave, rate, rng):
    result = wave.copy()
    for milliseconds, gain in ((14, 0.10), (27, -0.06), (43, 0.04)):
        delay = round(rate * milliseconds / 1000)
        if delay < len(wave):
            result[delay:] += gain * wave[:-delay]
    noise = rng.standard_normal(len(wave), dtype=np.float32)
    noise[1:] += 0.7 * noise[:-1].copy()
    speech_rms = np.sqrt(np.mean(wave**2))
    noise_rms = np.sqrt(np.mean(noise**2))
    result += noise * (speech_rms * 10 ** (-28 / 20) / noise_rms)
    return result / max(1.0, float(np.max(np.abs(result))) / 0.999)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--share", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.share <= 1:
        parser.error("--share must be between zero and one")
    rows = [json.loads(line) for line in (args.clips / "clips.jsonl").read_text().splitlines()]
    args.out.mkdir(parents=True)
    for row in rows:
        source = args.clips / row["path"]
        target = args.out / row["path"]
        key = f"{args.seed}:{row['path']}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest(), "big"))
        if rng.random() < args.share:
            wave, rate = soundfile.read(source, dtype="float32")
            soundfile.write(target, add_room_sound(wave, rate, rng), rate, subtype="PCM_16")
            row["augmentation"] = {"noise_snr_db": 28, "room_reflections": True, "seed": args.seed}
        else:
            shutil.copyfile(source, target)
    (args.out / "clips.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
