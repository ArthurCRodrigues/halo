"""Run synthesize_clips.py and check_clips.py on a Modal GPU, for work too large for a desktop.

    modal run --profile <the speech workspace> competition/tools/modal_synthesize.py::main \
        --requests competition/data/fifty.jsonl --voices ../data/voices/libritts_r/refs/voices.jsonl \
        --out ../data/clips/fifty-qwen3
    modal run --profile <the speech workspace> competition/tools/modal_synthesize.py::check \
        --clips ../data/clips/fifty-qwen3

``main`` sends the requests and the reference voices to the volume ``halo-clips``, makes the clips there and
brings them back to --out with their ``clips.jsonl``. The volume keeps the model weights, so the second run
starts sooner. A run that stops can be started again with the same --out: clips already made are kept.
``check`` has the recognizer listen to a run's clips and brings back ``check.json``. For clips made on a
desktop, add --requests and --upload so they go up first. The folder's name is the run's name on the volume.
"""

import subprocess
import sys
from pathlib import Path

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
app = modal.App("halo-synthesize", image=image)


@app.function(gpu="L4", volumes={ROOT: volume}, timeout=7200)
def synthesize(run: str, synthesizer: str, model: str, has_voices: bool, seed: int) -> str:
    folder = f"{ROOT}/runs/{run}"
    command = [sys.executable, "/tools/synthesize_clips.py", f"{folder}/requests.jsonl"]
    command += ["--synthesizer", synthesizer, "--out", f"{folder}/clips", "--device", "cuda:0", "--seed", str(seed)]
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
def main(requests: str, out: str, synthesizer: str = "qwen3", model: str = "", voices: str = "", seed: int = 0):
    run = Path(out).name
    with volume.batch_upload(force=True) as upload:
        upload.put_file(requests, f"runs/{run}/requests.jsonl")
        if voices:
            upload.put_directory(str(Path(voices).parent), f"runs/{run}/voices")
    print(synthesize.remote(run, synthesizer, model, bool(voices), seed))  # noqa: T201
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    for entry in volume.iterdir(f"runs/{run}/clips"):
        (target / Path(entry.path).name).write_bytes(b"".join(volume.read_file(entry.path)))
    print(f"clips are in {target}")  # noqa: T201


@app.function(image=check_image, gpu="L4", volumes={ROOT: volume}, timeout=7200)
def listen(run: str) -> str:
    folder = f"{ROOT}/runs/{run}"
    command = [sys.executable, "/tools/check_clips.py", f"{folder}/clips", "--requests", f"{folder}/requests.jsonl"]
    done = subprocess.run([*command, "--device", "cuda"], capture_output=True, text=True)
    volume.commit()
    # The checker exits 1 for a clip Halo would refuse and still writes its report; anything else is a failure.
    if done.returncode not in (0, 1) or not Path(f"{folder}/clips/check.json").exists():
        raise RuntimeError("\n".join((done.stdout + done.stderr).splitlines()[-12:]))
    return f"checked {run}, exit code {done.returncode}"


@app.local_entrypoint()
def check(clips: str, requests: str = "", upload: bool = False):
    run = Path(clips).name
    if upload:
        with volume.batch_upload(force=True) as batch:
            batch.put_file(requests, f"runs/{run}/requests.jsonl")
            batch.put_directory(clips, f"runs/{run}/clips")
    print(listen.remote(run))  # noqa: T201
    report = b"".join(volume.read_file(f"runs/{run}/clips/check.json"))
    (Path(clips) / "check.json").write_bytes(report)
