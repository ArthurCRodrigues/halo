"""Base Gemma 4 reading our development set on Modal, served by modal_audiofc.serving as for AudioFC.

Answers are appended to the volume as they arrive, in a file named for the runner version and its settings, so a
rerun of the same version resumes and a changed runner starts a file of its own. The local entrypoint saves the
answers; devset_score.py scores them on this machine, for free.

    modal run competition/tools/modal_devset.py::check                            # CPU: 5 requests built in the client's environment
    modal run competition/tools/modal_devset.py::predict --limit 10 --samples 3   # GPU, 20-minute cap
    modal run competition/tools/modal_devset.py::predict --samples 3              # GPU, 40-minute cap: all 500
"""

import subprocess
from pathlib import Path

import modal
from modal_audiofc import ROOT, image, serving, volume

DATA = Path(__file__).resolve().parents[1] / "data"
RESULTS = Path(__file__).resolve().parents[1] / "project" / "results" / "devset"
CLIENT = ["/bench/examples/gemma4/.venv/bin/python", "/ops/devset_runner.py"]
INPUTS = ["--rows", "/data/e001.jsonl", "--tools", "/data/tools.json"]
BATCH = 16  # requests the server runs at once; serve.sh runs one

app = modal.App(
    "devset-reading",
    image=image.add_local_python_source("modal_audiofc")
    .add_local_file(str(Path(__file__).with_name("devset_runner.py")), "/ops/devset_runner.py")
    .add_local_file(str(DATA / "e001.jsonl"), "/data/e001.jsonl")
    .add_local_file(str(DATA / "tools.json"), "/data/tools.json"),
)


def _predict(size: str, limit: int, samples: int, base_seed: int) -> tuple[str, str]:
    out = Path(f"{ROOT}/devset/{size}-reading-e001" + (f"-first{limit}" if limit else ""))
    settings = ["--limit", str(limit), "--samples", str(samples), "--base-seed", str(base_seed)]
    with serving(size, max_num_seqs=BATCH):
        seeds = {part for part in Path("/tmp/server.log").read_text().split() if part.startswith("seed=")}
        print(f"engine {' '.join(sorted(seeds)) or 'seed not logged'}", flush=True)  # noqa: T201
        command = [*CLIENT, "predict", *INPUTS, "--out-dir", str(out), "--concurrency", str(BATCH), *settings]
        subprocess.run(command, cwd="/bench", check=True)
    written = max(out.glob("predictions-*.jsonl"), key=lambda path: path.stat().st_mtime)
    return written.name, written.read_text()


@app.function(cpu=1, timeout=600)
def check_remote() -> None:
    subprocess.run([*CLIENT, "build", *INPUTS, "--limit", "5"], cwd="/bench", check=True, timeout=500)


@app.function(gpu="L40S", volumes={ROOT: volume}, timeout=1200)
def trial_remote(size: str, limit: int, samples: int, base_seed: int) -> tuple[str, str]:
    return _predict(size, limit, samples, base_seed)


@app.function(gpu="L40S", volumes={ROOT: volume}, timeout=2400)
def full_remote(size: str, samples: int, base_seed: int) -> tuple[str, str]:
    return _predict(size, 0, samples, base_seed)


@app.local_entrypoint()
def check() -> None:
    check_remote.remote()


@app.local_entrypoint()
def predict(size: str = "e2b", limit: int = 0, samples: int = 3, base_seed: int = 0) -> None:
    if limit:
        name, text = trial_remote.remote(size, limit, samples, base_seed)
    else:
        name, text = full_remote.remote(size, samples, base_seed)
    path = RESULTS / (f"{size}-reading-e001" + (f"-first{limit}" if limit else "") + "-predictions.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"{len(text.splitlines())} answers from {name} saved to {path}")  # noqa: T201
