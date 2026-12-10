"""Run synthesize_clips.py and check_clips.py on a Modal GPU, for work too large for a desktop.

    modal run --profile <the speech workspace> competition/tools/modal_synthesize.py::main \
        --requests competition/data/fifty.jsonl --voices ../data/voices/libritts_r/refs/voices.jsonl \
        --out ../data/clips/fifty-qwen3
    To fetch the team's pinned LibriTTS-R references inside Modal, use --libritts instead of --voices.
    modal run --profile <the speech workspace> competition/tools/modal_synthesize.py::check \
        --clips ../data/clips/fifty-qwen3

``main`` sends the requests and the reference voices to the volume ``halo-clips``, makes the clips there and
brings them back to --out with their ``clips.jsonl``. The volume keeps the model weights, so the second run
starts sooner. A run that stops can be started again with the same --out: clips already made are kept.
``check`` has the recognizer listen to a run's clips and brings back ``check.json``. For clips made on a
desktop, add --requests and --upload so they go up first. The folder's name is the run's name on the volume.
"""

import json
import subprocess
import sys
import time
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory

import modal

TOOLS = Path(__file__).resolve().parent
ROOT = "/clips"

volume = modal.Volume.from_name("halo-clips", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("sox", "ffmpeg", "libsndfile1")
    .pip_install("qwen-tts==0.1.1", "numpy", "scipy", "soundfile")
    .env({"HF_HOME": f"{ROOT}/hf", "PYTHONPATH": "/tools"})
    .add_local_file(str(TOOLS / "synthesize_clips.py"), "/tools/synthesize_clips.py")
    .add_local_file(str(TOOLS / "request_values.py"), "/tools/request_values.py")
)
# ctranslate2, which runs the recognizer, loads the CUDA 12 cuBLAS and cuDNN 9 libraries from these folders.
NVIDIA = "/usr/local/lib/python3.12/site-packages/nvidia"
check_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("faster-whisper==1.2.1", "soundfile", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.9.0.52")
    .env(
        {"HF_HOME": f"{ROOT}/hf", "PYTHONPATH": "/tools", "LD_LIBRARY_PATH": f"{NVIDIA}/cublas/lib:{NVIDIA}/cudnn/lib"}
    )
    .add_local_file(str(TOOLS / "check_clips.py"), "/tools/check_clips.py")
    .add_local_file(str(TOOLS / "request_values.py"), "/tools/request_values.py")
)
augment_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "soundfile", "scipy")
    .add_local_file(str(TOOLS / "augment_clips.py"), "/tools/augment_clips.py")
)
app = modal.App("halo-synthesize", image=image)
kokoro_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("espeak-ng", "libsndfile1")
    .pip_install(
        "kokoro==0.9.4",
        "misaki[en]==0.9.4",
        "numpy",
        "scipy",
        "soundfile",
        "https://github.com/explosion/spacy-models/releases/download/"
        "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
    )
    .env({"HF_HOME": f"{ROOT}/hf", "PYTHONPATH": "/tools"})
    .add_local_file(str(TOOLS / "synthesize_clips.py"), "/tools/synthesize_clips.py")
    .add_local_file(str(TOOLS / "request_values.py"), "/tools/request_values.py")
)
LIBRITTS_REPO = "ArthurCRodrigues/halo-spoken-tool-calls"
LIBRITTS_REVISION = "c03fe1e6023d81acf049337a1458a0200079e294"


@app.function(
    image=modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub"),
    volumes={ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=600,
)
def fetch_libritts(run: str) -> None:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    snapshot = Path(
        snapshot_download(
            repo_id=LIBRITTS_REPO,
            repo_type="dataset",
            revision=LIBRITTS_REVISION,
            allow_patterns=["voices/libritts_r/refs/*"],
            token=True,
            cache_dir=f"{ROOT}/hf",
        )
    )
    copytree(snapshot / "voices/libritts_r/refs", Path(ROOT) / "runs" / run / "voices", dirs_exist_ok=True)
    volume.commit()


@app.function(gpu="L4", volumes={ROOT: volume}, timeout=7200)
def synthesize(run: str, synthesizer: str, model: str, has_voices: bool, seed: int, batch_size: int = 1) -> str:
    return run_synthesis(run, synthesizer, model, has_voices, seed, batch_size, "cuda:0")


@app.function(image=kokoro_image, volumes={ROOT: volume}, timeout=1800)
def synthesize_kokoro(run: str, model: str, seed: int) -> str:
    return run_synthesis(run, "kokoro", model, False, seed, 1, "cpu")


def run_synthesis(
    run: str, synthesizer: str, model: str, has_voices: bool, seed: int, batch_size: int, device: str,
) -> str:
    volume.reload()
    folder = f"{ROOT}/runs/{run}"
    command = [sys.executable, "/tools/synthesize_clips.py", f"{folder}/requests.jsonl"]
    command += ["--synthesizer", synthesizer, "--out", f"{folder}/clips", "--device", device, "--seed", str(seed)]
    command += ["--batch-size", str(batch_size)]
    if model:
        command += ["--model", model]
    if has_voices:
        command += ["--voices", f"{folder}/voices/voices.jsonl"]
    done = subprocess.run(command, capture_output=True, text=True)
    volume.commit()
    if done.returncode != 0:
        raise RuntimeError("\n".join((done.stdout + done.stderr).splitlines()[-12:]))
    return done.stdout.strip().splitlines()[-1]


@app.local_entrypoint()
def main(
    requests: str,
    out: str,
    synthesizer: str = "qwen3",
    model: str = "",
    voices: str = "",
    seed: int = 0,
    libritts: bool = False,
    batch_size: int = 1,
    download: bool = True,
):
    if libritts and (voices or synthesizer != "qwen3"):
        raise ValueError("--libritts requires qwen3 and replaces --voices")
    if synthesizer == "kokoro" and (voices or batch_size != 1):
        raise ValueError("Kokoro uses its built-in voices and synthesizes one turn at a time")
    run = Path(out).name
    with volume.batch_upload(force=True) as upload:
        upload.put_file(requests, f"runs/{run}/requests.jsonl")
        if voices:
            upload.put_directory(str(Path(voices).parent), f"runs/{run}/voices")
    if libritts:
        fetch_libritts.remote(run)
    if synthesizer == "kokoro":
        summary = synthesize_kokoro.remote(run, model, seed)
    else:
        summary = synthesize.remote(run, synthesizer, model, bool(voices) or libritts, seed, batch_size)
    print(summary)  # noqa: T201
    if not download:
        print(f"clips are in halo-clips:/runs/{run}/clips")  # noqa: T201
        return
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    for entry in volume.iterdir(f"runs/{run}/clips"):
        (target / Path(entry.path).name).write_bytes(b"".join(volume.read_file(entry.path)))
    print(f"clips are in {target}")  # noqa: T201


@app.function(gpu="L4", volumes={ROOT: volume}, timeout=1800)
def compare_batch(run: str) -> dict:
    import soundfile  # noqa: PLC0415
    from synthesize_clips import CLIP_RATE, Qwen3, load_references, read_aloud, to_clip, voice_for  # noqa: PLC0415

    volume.reload()
    folder = Path(ROOT) / "runs" / run
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    model = Qwen3(None, "cuda:0", load_references(folder / "voices" / "voices.jsonl"))
    turns = []
    for row in rows:
        voice = voice_for(row, model.voices, 0)
        model.prompt_for(voice)
        user_turns = (turn for turn in row["turns"] if turn["role"] == "user")
        for index, turn in enumerate(user_turns, 1):
            turns.append((row["id"], f"u{index}", voice, read_aloud(turn["spoken"])))
    if len(turns) != 24:
        raise ValueError(f"Expected 24 user turns, received {len(turns)}")

    model.say(turns[0][3], turns[0][2], 0, 0)
    model.torch.cuda.synchronize()
    timing = {}
    for mode in ("serial", "batch"):
        started = time.perf_counter()
        if mode == "serial":
            waves = [model.say(text, voice, index, 0) for index, (_, _, voice, text) in enumerate(turns)]
        else:
            waves = model.say_batch([text for _, _, _, text in turns], [voice for _, _, voice, _ in turns], 0)
        model.torch.cuda.synchronize()
        timing[mode] = round(time.perf_counter() - started, 2)
        clips = folder / mode
        clips.mkdir(exist_ok=True)
        with (clips / "clips.jsonl").open("w") as listing:
            for (rid, turn, voice, _), (wave, rate) in zip(turns, waves, strict=True):
                path = f"{rid}-{turn}.wav"
                audio = to_clip(wave, rate)
                soundfile.write(clips / path, audio, CLIP_RATE, subtype="PCM_16")
                listing.write(json.dumps({
                    "id": rid, "turn": turn, "path": path, "voice": voice,
                    "seconds": round(len(audio) / CLIP_RATE, 2), "synthesizer": f"qwen3:{model.model}",
                }) + "\n")
        volume.commit()
    return timing


@app.local_entrypoint()
def benchmark(requests: str, out: str):
    target = Path(out)
    run = target.name
    with volume.batch_upload(force=True) as upload:
        upload.put_file(requests, f"runs/{run}/requests.jsonl")
    fetch_libritts.remote(run)
    timing = compare_batch.remote(run)
    print(timing)  # noqa: T201
    for mode in ("serial", "batch"):
        folder = target / mode
        folder.mkdir(parents=True, exist_ok=True)
        for entry in volume.iterdir(f"runs/{run}/{mode}"):
            (folder / Path(entry.path).name).write_bytes(b"".join(volume.read_file(entry.path)))
    (target / "timing.json").write_text(json.dumps(timing) + "\n")


@app.local_entrypoint()
def synthesize_shards(requests_dir: str):
    """Generate independent request shards on Modal, keeping the WAVs in the shared volume."""
    files = sorted(Path(requests_dir).glob("*.jsonl"))
    if not files:
        raise ValueError(f"No request shards in {requests_dir}")
    runs = [f"{file.stem}-qwen24" for file in files]
    for file, run in zip(files, runs, strict=True):
        with volume.batch_upload(force=True) as upload:
            upload.put_file(str(file), f"runs/{run}/requests.jsonl")
    list(fetch_libritts.map(runs))
    arguments = [(run, "qwen3", "", True, 0, 24) for run in runs]
    for run, summary in zip(runs, synthesize.starmap(arguments), strict=True):
        print(f"{run}: {summary}")  # noqa: T201


@app.function(image=check_image, gpu="L4", volumes={ROOT: volume}, timeout=7200)
def listen(run: str, part: str = "") -> str:
    volume.reload()
    folder = f"{ROOT}/runs/{run}"
    command = [sys.executable, "/tools/check_clips.py", f"{folder}/clips", "--requests", f"{folder}/requests.jsonl"]
    command += ["--part", part] if part else []
    done = subprocess.run([*command, "--device", "cuda"], capture_output=True, text=True)
    volume.commit()
    # The checker exits 1 for a clip Halo would refuse and still writes its report; anything else is a failure.
    report = f"check-{part.split('/')[0]}.json" if part else "check.json"
    if done.returncode not in (0, 1) or not Path(f"{folder}/clips/{report}").exists():
        raise RuntimeError("\n".join((done.stdout + done.stderr).splitlines()[-12:]))
    return f"checked {run}, exit code {done.returncode}"


@app.function(image=augment_image, volumes={ROOT: volume}, timeout=1800)
def augment_shard(run: str) -> str:
    volume.reload()
    source = Path(ROOT) / "runs" / run
    target = source.with_name(f"{run}-augmented")
    target.mkdir(exist_ok=True)
    rows = [json.loads(line) for line in (source / "requests.jsonl").read_text().splitlines()]
    expected = {
        f"{row['id']}-u{index}.wav"
        for row in rows
        for index, _ in enumerate((t for t in row["turns"] if t["role"] == "user"), 1)
    }
    manifest = [json.loads(line) for line in (source / "clips" / "clips.jsonl").read_text().splitlines()]
    if len(manifest) != len(expected) or {clip["path"] for clip in manifest} != expected:
        raise ValueError(f"{run} does not contain exactly the expected clips")
    if not (target / "clips" / "clips.jsonl").exists():
        with TemporaryDirectory(dir=target) as staging:
            staged_clips = Path(staging) / "clips"
            subprocess.run(
                [sys.executable, "/tools/augment_clips.py", str(source / "clips"), "--out", str(staged_clips)],
                check=True,
            )
            staged_clips.rename(target / "clips")
    copyfile(source / "requests.jsonl", target / "requests.jsonl")
    volume.commit()
    return target.name


@app.local_entrypoint()
def validate_shards(requests_dir: str, reports_dir: str):
    files = sorted(Path(requests_dir).glob("*.jsonl"))
    if not files:
        raise ValueError(f"No request shards in {requests_dir}")
    runs = [f"{file.stem}-qwen24" for file in files]
    augmented = list(augment_shard.map(runs))
    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    for run, summary in zip(augmented, listen.map(augmented), strict=True):
        print(summary)  # noqa: T201
        report = b"".join(volume.read_file(f"runs/{run}/clips/check.json"))
        (reports / f"{run}.json").write_bytes(report)


@app.local_entrypoint()
def check(clips: str, requests: str = "", upload: bool = False, parts: int = 1):
    """With ``parts`` above 1 the requests are split among that many GPUs, each writing check-k.json, which
    merge_checks() joins into check.json: one GPU listens to about 7 hours of speech in its 2-hour limit."""
    run = Path(clips).name
    if upload:
        with volume.batch_upload(force=True) as batch:
            batch.put_file(requests, f"runs/{run}/requests.jsonl")
            batch.put_directory(clips, f"runs/{run}/clips")
    if parts == 1:
        print(listen.remote(run))  # noqa: T201
        report = b"".join(volume.read_file(f"runs/{run}/clips/check.json"))
        (Path(clips) / "check.json").write_bytes(report)
        return
    for line in listen.starmap([(run, f"{k}/{parts}") for k in range(parts)]):
        print(line)  # noqa: T201
    reports = [json.loads(b"".join(volume.read_file(f"runs/{run}/clips/check-{k}.json"))) for k in range(parts)]
    (Path(clips) / "check.json").write_text(json.dumps(merge_checks(reports), indent=1) + "\n")


def merge_checks(reports):
    """One check.json from the reports of the parts of a set of clips."""
    merged = {"clips": sum(r["clips"] for r in reports), "seconds": round(sum(r["seconds"] for r in reports), 1)}
    merged["voices"] = len({clip["voice"] for r in reports for clip in r.get("by_clip", [])}) or reports[0]["voices"]
    merged["missing_clips"] = sorted(path for r in reports for path in r["missing_clips"])
    merged["refused_by_halo"] = {path: why for r in reports for path, why in r["refused_by_halo"].items()}
    if all("values" in r for r in reports):
        merged["turns_heard_exactly"] = sum(r["turns_heard_exactly"] for r in reports)
        said = sum(clip["characters_said"] for r in reports for clip in r["by_clip"])
        changed = sum(clip["characters_changed"] for r in reports for clip in r["by_clip"])
        merged["characters_changed_per_100"] = round(100 * changed / max(said, 1), 2)
        kinds = sorted({kind for r in reports for kind in r["values"]})
        merged["values"] = {
            kind: {key: sum(r["values"].get(kind, {}).get(key, 0) for r in reports) for key in ("said", "heard")}
            for kind in kinds
        }
        merged["values_missed"] = [value for r in reports for value in r["values_missed"]]
        merged["by_clip"] = [clip for r in reports for clip in r["by_clip"]]
    return merged
