# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=1.26", "scipy>=1.11", "soundfile>=0.12"]
# ///
"""Turn the spoken user turns of request rows into clips.

Each spoken user turn becomes ``<id>-u<n>.wav``: mono, 16-bit PCM, 16 kHz, the one form Halo accepts. Each clip
gets a line in ``clips.jsonl``: id, turn, path, voice, seconds, synthesizer. A request keeps one voice for all
its turns. Voices are divided among train, dev and fresh by a hash of the voice's name, the way names are, so
a dev or fresh request is spoken by a voice no training request has.

    uv run --with 'kokoro>=0.9.2' --with "$SPACY_EN" competition/tools/synthesize_clips.py \
        competition/data/fifty.jsonl --synthesizer kokoro --out ../data/clips/fifty-kokoro

The synthesizer's own package comes with ``--with``: ``kokoro`` (and spaCy's ``en_core_web_sm`` wheel, here
``$SPACY_EN``) for ``kokoro``, ``qwen-tts`` for ``qwen3``. ``qwen3`` copies the voices of ``--voices``, a
JSON-lines file of reference clips: voice, audio (a path beside the file), text (what the clip says). A run
that stops can be started again: clips already listed in ``clips.jsonl`` are kept. A clip that comes out over
30 seconds is made again, up to twice: Kokoro speaks it 10% and then 20% faster, Qwen3 draws it again.
"""

import argparse
import hashlib
import json
import re
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile
from request_values import split_of
from scipy.signal import resample_poly

CLIP_RATE = 16000
MAX_SECONDS = 30.0
KOKORO_VOICES = (
    "af_alloy af_aoede af_bella af_heart af_jessica af_kore af_nicole af_nova af_river af_sarah af_sky "
    "am_adam am_echo am_eric am_fenrir am_liam am_michael am_onyx am_puck am_santa "
    "bf_alice bf_emma bf_isabella bf_lily bm_daniel bm_fable bm_george bm_lewis"
).split()

# Two things a synthesizer reads unlike a person, found in the voice bake-off. The letter A in a spelled code
# comes out as the article or is swallowed ("W Y A F" was heard as WYF), and an invented mail domain written as one word, such as larkmail,
# loses its second half and is heard as "larkmill".
DIGIT_WORDS = "zero|oh|one|two|three|four|five|six|seven|eight|nine|double|triple"
SPELLED_A = re.compile(rf"\bA(?= (?:[A-Z]\b|as in\b|dot\b|(?:{DIGIT_WORDS})\b))")
MAIL_WORDS = "inbox|mail|post|box|quill|letter|plane|room"
MAIL_DOMAIN = re.compile(rf"(?<=\bat )(?:([a-z]+?)({MAIL_WORDS})|(mail|post)([a-z]+))(?= dot\b)")


def read_aloud(text):
    """A spoken turn with a comma after a spelled A and a space inside a mail domain: the same words, said clearly."""
    text = SPELLED_A.sub("A,", text)
    return MAIL_DOMAIN.sub(lambda m: " ".join(part for part in m.groups() if part), text)


class Kokoro:
    """Kokoro-82M: fixed voices, American (a) and British (b), named by their first letter."""

    name = "kokoro"

    def __init__(self, model, device, references):
        from kokoro import KPipeline  # noqa: PLC0415

        self.model = model or "hexgrad/Kokoro-82M"
        self.voices = KOKORO_VOICES
        self.pipelines = {}
        self.build = lambda accent: KPipeline(lang_code=accent, repo_id=self.model, device=device)

    def say(self, text, voice, seed, attempt):
        accent = voice[0]
        if accent not in self.pipelines:
            self.pipelines[accent] = self.build(accent)
        spoken = self.pipelines[accent](text, voice=voice, speed=self.speed * (1 + 0.1 * attempt))
        return np.concatenate([np.asarray(chunk.audio) for chunk in spoken]), 24000


class Qwen3:
    """Qwen3-TTS Base: copies the voice of a reference clip. It samples, so each clip gets its own seed."""

    name = "qwen3"

    def __init__(self, model, device, references):
        import torch  # noqa: PLC0415
        from qwen_tts import Qwen3TTSModel  # noqa: PLC0415

        if not references:
            raise SystemExit("qwen3 needs --voices, a JSON-lines file of reference clips")
        self.torch = torch
        self.model = model or "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        self.tts = Qwen3TTSModel.from_pretrained(self.model, device_map=device, dtype=torch.bfloat16)
        self.references = references
        self.voices = sorted(references)
        self.prompts = {}

    def say(self, text, voice, seed, attempt):
        if voice not in self.prompts:
            reference = self.references[voice]
            self.prompts[voice] = self.tts.create_voice_clone_prompt(
                ref_audio=reference["audio"], ref_text=reference["text"], x_vector_only_mode=False
            )
        self.torch.manual_seed(seed + attempt)
        waves, rate = self.tts.generate_voice_clone(
            text=text, language="English", voice_clone_prompt=self.prompts[voice]
        )
        return np.asarray(waves[0]), rate


SYNTHESIZERS = {synthesizer.name: synthesizer for synthesizer in (Kokoro, Qwen3)}


def load_references(path):
    if not path:
        return {}
    folder = Path(path).parent
    lines = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return {line["voice"]: {"audio": str(folder / line["audio"]), "text": line["text"]} for line in lines}


def number_from(*parts):
    """A number fixed by its parts, so the same request gets the same voice and seed on every run."""
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest(), 16)


def voice_for(row, voices, seed):
    pool = [voice for voice in voices if split_of("voices", voice) == row["split"]]
    if not pool:
        raise SystemExit(f"no voice belongs to the {row['split']} split; add voices")
    return pool[number_from("voice", seed, row["id"]) % len(pool)]


def to_clip(wave, rate):
    """Mono float audio at any rate as 16 kHz samples in [-1, 1]."""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if rate != CLIP_RATE:
        ratio = Fraction(CLIP_RATE, rate)
        wave = resample_poly(wave, ratio.numerator, ratio.denominator).astype(np.float32)
    return np.clip(wave, -1.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("requests", help="a JSON-lines file of request rows")
    parser.add_argument("--synthesizer", required=True, choices=sorted(SYNTHESIZERS))
    parser.add_argument("--out", required=True, help="folder for the clips and clips.jsonl")
    parser.add_argument("--model", help="the synthesizer's model, when not its default")
    parser.add_argument("--voices", help="reference clips to copy, for a synthesizer that copies voices")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0, help="changes which voice each request gets")
    parser.add_argument("--speed", type=float, default=1.0, help="Kokoro's speaking speed, for clips made again")
    parser.add_argument("--ids", help="a file of request ids, one per line; other requests are skipped")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.requests).read_text().splitlines() if line.strip()]
    if args.ids:
        wanted = set(Path(args.ids).read_text().split())
        rows = [row for row in rows if row["id"] in wanted]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    listing = out / "clips.jsonl"
    done = set()
    if listing.exists():
        done = {json.loads(line)["path"] for line in listing.read_text().splitlines() if line.strip()}

    synthesizer = SYNTHESIZERS[args.synthesizer](args.model, args.device, load_references(args.voices))
    synthesizer.speed = args.speed
    spoken_seconds, started, too_long = 0.0, time.time(), []
    with listing.open("a") as manifest:
        for row in rows:
            voice = voice_for(row, synthesizer.voices, args.seed)
            turns = [turn for turn in row["turns"] if turn["role"] == "user"]
            for n, turn in enumerate(turns, start=1):
                path = f"{row['id']}-u{n}.wav"
                if path in done:
                    continue
                seed = number_from("clip", args.seed, path) % 2**31
                for attempt in range(3):
                    wave = to_clip(*synthesizer.say(read_aloud(turn["spoken"]), voice, seed, attempt))
                    seconds = round(len(wave) / CLIP_RATE, 2)
                    if seconds <= MAX_SECONDS:
                        break
                else:
                    too_long.append(path)
                soundfile.write(out / path, wave, CLIP_RATE, subtype="PCM_16")
                line = {"id": row["id"], "turn": f"u{n}", "path": path, "voice": voice, "seconds": seconds}
                if attempt:
                    line["attempt"] = attempt + 1
                if args.speed != 1.0:
                    line["speed"] = args.speed
                manifest.write(json.dumps({**line, "synthesizer": f"{synthesizer.name}:{synthesizer.model}"}) + "\n")
                manifest.flush()
                spoken_seconds += seconds
    took = time.time() - started
    print(f"{spoken_seconds:.0f} s of speech in {took:.0f} s, model load included, on {args.device}")  # noqa: T201
    if too_long:
        raise SystemExit(f"{len(too_long)} clips are over {MAX_SECONDS:.0f} s, which Halo refuses: {too_long[:10]}")


if __name__ == "__main__":
    main()
