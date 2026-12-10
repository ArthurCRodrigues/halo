# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=1.26", "soundfile>=0.12", "scipy>=1.12"]
# ///
"""Copy a synthesized clip set, applying a seeded mix of audio effects."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile
from scipy import signal


def add_room_sound(wave, rate):
    result = wave.copy()
    for milliseconds, gain in ((14, 0.10), (27, -0.06), (43, 0.04)):
        delay = round(rate * milliseconds / 1000)
        if delay < len(wave):
            result[delay:] += gain * wave[:-delay]
    return result


def add_noise(wave, rng):
    noise = rng.standard_normal(len(wave), dtype=np.float32)
    noise[1:] += 0.7 * noise[:-1].copy()
    speech_rms = np.sqrt(np.mean(wave**2))
    noise_rms = np.sqrt(np.mean(noise**2))
    return wave + noise * (speech_rms * 10 ** (-28 / 20) / noise_rms)


EFFECTS = ("noise", "speed", "room", "phone")


def augment(wave, rate, rng, effect):
    metadata = {"effect": effect}
    if effect == "noise":
        wave = add_noise(wave, rng)
        metadata["noise_snr_db"] = 28
    elif effect == "speed":
        speed = int(rng.choice((95, 105)))
        wave = signal.resample_poly(wave, 100, speed)
        metadata["speed_factor"] = speed / 100
    elif effect == "room":
        wave = add_room_sound(wave, rate)
    elif effect == "phone":
        sos = signal.butter(4, (300, 3400), btype="bandpass", fs=rate, output="sos")
        wave = signal.sosfilt(sos, wave)
        metadata["band_hz"] = [300, 3400]
    return wave / max(1.0, float(np.max(np.abs(wave))) / 0.999), metadata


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
        target.parent.mkdir(parents=True, exist_ok=True)
        key = f"{args.seed}:{row['path']}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest(), "big"))
        if rng.random() < args.share:
            wave, rate = soundfile.read(source, dtype="float32")
            if wave.ndim != 1 or not len(wave) or rate != 16000:
                raise ValueError(f"{source}: expected nonempty mono 16 kHz audio")
            effect = str(rng.choice(EFFECTS))
            wave, metadata = augment(wave, rate, rng, effect)
            soundfile.write(target, wave, rate, subtype="PCM_16")
            row["augmentation"] = {**metadata, "seed": args.seed}
        else:
            shutil.copyfile(source, target)
    (args.out / "clips.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
