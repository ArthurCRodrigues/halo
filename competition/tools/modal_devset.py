"""Gemma 4 on our development set on Modal, reading or listening, served by modal_audiofc.serving as for AudioFC.

Answers are appended to the volume as they arrive, in a file named for the runner version and its settings, so a
rerun of the same version resumes and a changed runner starts a file of its own. The local entrypoint saves the
answers; devset_score.py scores them on this machine, for free. Listening reads the clips from the volume, put there
once with ``modal volume put halo-runs <clips folder> /clips/<folder name>``.

    modal run competition/tools/modal_devset.py::check                                  # CPU: 5 requests built
    modal run competition/tools/modal_devset.py::prefetch --size e31b                   # CPU: weights to the volume
    modal run competition/tools/modal_devset.py::predict --mode listening --limit 20    # GPU trial, 20 requests
    modal run competition/tools/modal_devset.py::predict --mode listening               # GPU: all 500, 3 samples
    modal run competition/tools/modal_devset.py::predict --size e31b                    # H200: the 31B reading
    modal run competition/tools/modal_devset.py::predict --rows b002 --samples 1        # E2B reading a training batch
"""

import subprocess
from pathlib import Path

import modal
from modal_audiofc import MODELS, READING_ONLY_MODELS, ROOT, SERVER_PYTHON, image, serving, volume

DATA = Path(__file__).resolve().parents[1] / "data"
RESULTS = Path(__file__).resolve().parents[1] / "project" / "results" / "devset"
CLIENT = ["/bench/examples/gemma4/.venv/bin/python", "/ops/devset_runner.py"]
# The development set, and the training batches whose reading answers run B learns from.
ROWS = ("e001", "b002")
BATCH = 16  # requests the server runs at once; serve.sh runs one
GPUS = {"e2b": "L40S", "e4b": "L40S", "e31b": "H200"}

app = modal.App(
    "devset-reading",
    image=image.add_local_python_source("modal_audiofc")
    .add_local_file(str(Path(__file__).with_name("devset_runner.py")), "/ops/devset_runner.py")
    .add_local_file(str(DATA / "e001.jsonl"), "/data/e001.jsonl")
    .add_local_file(str(DATA / "b002.jsonl"), "/data/b002.jsonl")
    .add_local_file(str(DATA / "tools.json"), "/data/tools.json"),
)


@app.function(cpu=1, timeout=600)
def check_remote() -> None:
    inputs = ["--rows", "/data/e001.jsonl", "--tools", "/data/tools.json"]
    subprocess.run([*CLIENT, "build", *inputs, "--limit", "5"], cwd="/bench", check=True, timeout=500)


@app.function(volumes={ROOT: volume}, cpu=4, memory=8192, timeout=7200)
def prefetch_remote(size: str) -> None:
    """CPU only: the model's weights at their pinned revision into the volume's cache, so no GPU waits for them."""
    repo, revision = {**MODELS, **READING_ONLY_MODELS}[size]
    fetch = f"from huggingface_hub import snapshot_download; print(snapshot_download({repo!r}, revision={revision!r}))"
    subprocess.run([SERVER_PYTHON, "-c", fetch], check=True)
    volume.commit()


@app.function(gpu="L40S", volumes={ROOT: volume}, timeout=2400)
def predict_remote(
    size: str, mode: str, limit: int, samples: int, base_seed: int, clips: str, rows: str = "e001"
) -> tuple[str, str]:
    inputs = ["--rows", f"/data/{rows}.jsonl", "--tools", "/data/tools.json"]
    out = Path(f"{ROOT}/devset/{size}-{mode}-{rows}" + (f"-first{limit}" if limit else ""))
    settings = ["--limit", str(limit), "--samples", str(samples), "--base-seed", str(base_seed)]
    if mode == "listening":
        volume.reload()
        settings += ["--clips", f"{ROOT}/clips/{clips}"]
    with serving(size, max_num_seqs=BATCH, ready_within=900 if size in MODELS else 1800):
        seeds = {part for part in Path("/tmp/server.log").read_text().split() if part.startswith("seed=")}
        print(f"engine {' '.join(sorted(seeds)) or 'seed not logged'}", flush=True)  # noqa: T201
        command = [*CLIENT, "predict", *inputs, "--out-dir", str(out), "--concurrency", str(BATCH), *settings]
        subprocess.run(command, cwd="/bench", check=True)
    written = max(out.glob("predictions-*.jsonl"), key=lambda path: path.stat().st_mtime)
    return written.name, written.read_text()


@app.local_entrypoint()
def check() -> None:
    check_remote.remote()


@app.local_entrypoint()
def prefetch(size: str = "e31b") -> None:
    prefetch_remote.remote(size)


@app.local_entrypoint()
def predict(
    size: str = "e2b",
    mode: str = "reading",
    limit: int = 0,
    samples: int = 3,
    base_seed: int = 0,
    clips: str = "e001-kokoro-v2",
    rows: str = "e001",
) -> None:
    if rows not in ROWS:
        raise SystemExit(f"unknown rows {rows!r}: one of {', '.join(ROWS)}")
    if mode not in ("reading", "listening"):
        raise SystemExit(f"unknown mode {mode!r}: reading or listening")
    if mode == "listening" and size not in MODELS:
        raise SystemExit(f"{size} has no audio tower: it can only read")
    timeout = (1200 if limit else 2400) if size in MODELS else (2400 if limit else 3600)
    run = predict_remote.with_options(gpu=GPUS[size], timeout=timeout)
    name, text = run.remote(size, mode, limit, samples, base_seed, clips, rows)
    path = RESULTS / (f"{size}-{mode}-{rows}" + (f"-first{limit}" if limit else "") + "-predictions.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"{len(text.splitlines())} answers from {name} saved to {path}")  # noqa: T201
