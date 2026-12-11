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
``$SPACY_EN``) for ``kokoro``, ``qwen-tts`` for ``qwen3``, ``chatterbox-tts`` for ``chatterbox``. ``qwen3`` and
``chatterbox`` copy the voices of ``--voices``, a JSON-lines file of reference clips: voice, audio (a path
beside the file), text (what the clip says, in any language; the clips always speak English). A run
that stops can be started again: clips already listed in ``clips.jsonl`` are kept. A clip that comes out over
30 seconds is made again, up to twice: Kokoro speaks it 10% and then 20% faster, Qwen3 and Chatterbox draw it
again.
"""

import argparse
import hashlib
import json
import re
import time
from fractions import Fraction
from itertools import batched
from pathlib import Path

import numpy as np
import soundfile
from request_values import split_of
from scipy.signal import resample_poly

CLIP_RATE = 16000
MAX_SECONDS = 30.0
# Qwen3-TTS writes 12.5 sound frames a second (24,000 Hz / 1,920). Its default limit, 2,048 frames, lets a
# turn that never says stop run for 164 s while the rest of its batch waits; 400 frames is 32 s, past
# MAX_SECONDS, so every clip that could be kept comes out the same and a runaway costs a fifth as much.
QWEN3_MAX_FRAMES = 400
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

    def prompt_for(self, voice):
        if voice not in self.prompts:
            reference = self.references[voice]
            self.prompts[voice] = self.tts.create_voice_clone_prompt(
                ref_audio=reference["audio"], ref_text=reference["text"], x_vector_only_mode=False
            )
        return self.prompts[voice]

    def say(self, text, voice, seed, attempt):
        prompt = self.prompt_for(voice)
        self.torch.manual_seed(seed + attempt)
        waves, rate = self.tts.generate_voice_clone(
            text=text, language="English", voice_clone_prompt=prompt, max_new_tokens=QWEN3_MAX_FRAMES
        )
        return np.asarray(waves[0]), rate

    def say_batch(self, texts, voices, seed):
        prompts = [self.prompt_for(voice)[0] for voice in voices]
        self.torch.manual_seed(seed)
        try:
            waves, rate = self.tts.generate_voice_clone(
                text=texts, language=["English"] * len(texts), voice_clone_prompt=prompts,
                max_new_tokens=QWEN3_MAX_FRAMES,
            )
            return [(wave, rate) for wave in waves]
        except self.torch.OutOfMemoryError:
            if len(texts) == 1:
                raise

        self.torch.cuda.empty_cache()
        midpoint = len(texts) // 2
        first = self.say_batch(texts[:midpoint], voices[:midpoint], seed)
        second = self.say_batch(texts[midpoint:], voices[midpoint:], seed + 1)
        return first + second


class Chatterbox:
    """Chatterbox Multilingual: copies the voice of a reference clip, and its accent when the reference is in
    another language than the text. It samples, so each clip gets its own seed. Each voice gets its own
    expressiveness (``exaggeration`` from 0.35 to 0.75), so the voices differ in pace and emphasis too."""

    name = "chatterbox"
    revision = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
    files = ("ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt")

    def __init__(self, model, device, references):
        import torch  # noqa: PLC0415
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: PLC0415
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        if not references:
            raise SystemExit("chatterbox needs --voices, a JSON-lines file of reference clips")
        self.torch = torch
        self.model = model or f"ResembleAI/chatterbox@{self.revision}"
        repo, _, revision = self.model.partition("@")
        folder = snapshot_download(repo, revision=revision or None, allow_patterns=list(self.files))
        self.tts = ChatterboxMultilingualTTS.from_local(folder, device)
        self.references = references
        self.voices = sorted(references)
        self.voice = None

    def exaggeration(self, voice):
        return 0.35 + 0.4 * (number_from("exaggeration", voice) % 1000) / 999

    def say(self, text, voice, seed, attempt):
        if voice != self.voice:
            self.tts.prepare_conditionals(self.references[voice]["audio"], exaggeration=self.exaggeration(voice))
            self.voice = voice
        self.torch.manual_seed(seed + attempt)
        wave = self.tts.generate(text, language_id="en", exaggeration=self.exaggeration(voice))
        return wave.squeeze(0).numpy(), self.tts.sr


SYNTHESIZERS = {synthesizer.name: synthesizer for synthesizer in (Kokoro, Qwen3, Chatterbox)}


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


def pending_turns(rows, synthesizer, seed, done):
    for row in rows:
        voice = voice_for(row, synthesizer.voices, seed)
        turns = [turn for turn in row["turns"] if turn["role"] == "user"]
        for n, turn in enumerate(turns, start=1):
            path = f"{row['id']}-u{n}.wav"
            if path not in done:
                yield row["id"], f"u{n}", path, voice, read_aloud(turn["spoken"])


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
    parser.add_argument("--batch-size", type=int, default=1, help="Qwen3 user turns per model call")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.batch_size > 1 and args.synthesizer != "qwen3"):
        parser.error("--batch-size must be positive; only qwen3 supports values above 1")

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
        for group in batched(pending_turns(rows, synthesizer, args.seed, done), args.batch_size):
            if len(group) == 1:
                _, _, path, voice, text = group[0]
                initial = [synthesizer.say(text, voice, number_from("clip", args.seed, path) % 2**31, 0)]
            else:
                batch_seed = number_from("batch", args.seed, *(turn[2] for turn in group)) % 2**31
                initial = synthesizer.say_batch([turn[4] for turn in group], [turn[3] for turn in group], batch_seed)
            for (rid, turn, path, voice, text), raw in zip(group, initial, strict=True):
                seed = number_from("clip", args.seed, path) % 2**31
                wave = to_clip(*raw)
                attempt = 0
                for retry in (1, 2):
                    if len(wave) <= MAX_SECONDS * CLIP_RATE:
                        break
                    attempt = retry
                    wave = to_clip(*synthesizer.say(text, voice, seed, attempt))
                if len(wave) > MAX_SECONDS * CLIP_RATE:
                    too_long.append(path)
                    continue
                seconds = round(len(wave) / CLIP_RATE, 2)
                soundfile.write(out / path, wave, CLIP_RATE, subtype="PCM_16")
                line = {"id": rid, "turn": turn, "path": path, "voice": voice, "seconds": seconds}
                if attempt:
                    line["attempt"] = attempt + 1
                if args.speed != 1.0:
                    line["speed"] = args.speed
                manifest.write(json.dumps({**line, "synthesizer": f"{synthesizer.name}:{synthesizer.model}"}) + "\n")
                manifest.flush()
                spoken_seconds += seconds
    took = time.time() - started
    # A turn still over MAX_SECONDS after three tries is left out and listed; the clip check reports it as
    # missing, and a request with a missing turn is never used.
    if too_long:
        with (out / "too-long.txt").open("a") as listed:
            listed.writelines(f"{path}\n" for path in too_long)
    dropped = f", {len(too_long)} turns over {MAX_SECONDS:.0f} s left out" if too_long else ""
    print(f"{spoken_seconds:.0f} s of speech in {took:.0f} s, model load included, on {args.device}{dropped}")  # noqa: T201


if __name__ == "__main__":
    main()
