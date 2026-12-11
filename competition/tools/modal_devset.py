"""Gemma 4 on our development set on Modal, reading or listening, served by modal_audiofc.serving as for AudioFC.

Answers are appended to the volume as they arrive, in a file named for the runner version and its settings, so a
rerun of the same version resumes and a changed runner starts a file of its own. The local entrypoint saves the
answers; devset_score.py scores them on this machine, for free, and writes the cases it leaves to a judge.
``judge`` serves Gemma 4 31B and has it rule on those cases by AudioFC's judging rules (devset_judge.py).
Listening reads the clips from the volume, put there once with
``modal volume put halo-runs <clips folder> /clips/<folder name>``.

    modal run competition/tools/modal_devset.py::check                                  # CPU: 5 requests built
    modal run competition/tools/modal_devset.py::prefetch --size e31b                   # CPU: weights to the volume
    modal run competition/tools/modal_devset.py::predict --mode listening --limit 20    # GPU trial, 20 requests
    modal run competition/tools/modal_devset.py::predict --mode listening               # GPU: all of it, 3 samples
    modal run competition/tools/modal_devset.py::predict --harness audiofc              # under AudioFC's own wording
    modal run competition/tools/modal_devset.py::predict --size e31b                    # H200: the 31B reading
    modal run competition/tools/modal_devset.py::predict --rows b002 --samples 1        # E2B reading a training batch
    modal run competition/tools/modal_devset.py::judge --cases <cases.jsonl> --verdicts <judge-verdicts.jsonl>

A trained model is scored where its merged checkpoint is, by naming that workspace's volume for the launch:

    HALO_VOLUME=halo-clips modal run --profile <the workspace> competition/tools/modal_devset.py::predict \
        --checkpoint /mnt/halo/models/<merged folder> --name run-a --mode listening \
        --clips /mnt/halo/runs/e002-kokoro/clips
"""

import gzip
import json
import subprocess
from pathlib import Path

import modal
from modal_audiofc import MODELS, READING_ONLY_MODELS, ROOT, SERVER_PYTHON, image, serving, volume

TOOLS = Path(__file__).resolve().parent
DATA = TOOLS.parent / "data"
RESULTS = TOOLS.parent / "project" / "results" / "devset"
PYTHON = "/bench/examples/gemma4/.venv/bin/python"
CLIENT = [PYTHON, "/ops/devset_runner.py"]
# The development set, the one it replaced, the training batch whose reading answers run B learns from, and the
# development requests people recorded (real_voice_rows.py), the development set as untrained E2B heard it
# (devset_transcribe.py), and the batches whose reading answers round two of self-distillation learns from.
ROWS = ("e002", "e001", "b002", "real1", "e002-heard-e2b", *(f"b{number:03d}" for number in range(3, 10)))
# Mount the reviewed set only after its rows have been rebuilt locally.
if (DATA / "real1-reviewed.jsonl").is_file():
    ROWS += ("real1-reviewed",)
HARNESSES = ("ours", "audiofc")
BATCH = 16  # requests the server runs at once; serve.sh runs one
GPUS = {"e2b": "L40S", "e4b": "L40S", "e31b": "H200"}
JUDGE = "e31b"

mounted = image.add_local_python_source("modal_audiofc")
for script in ("devset_runner.py", "devset_score.py", "devset_judge.py", "devset_transcribe.py", "request_prompt.py"):
    mounted = mounted.add_local_file(str(TOOLS / script), f"/ops/{script}")
for rows_name in ROWS:
    mounted = mounted.add_local_file(str(DATA / f"{rows_name}.jsonl"), f"/data/{rows_name}.jsonl")
app = modal.App("devset-reading", image=mounted.add_local_file(str(DATA / "tools.json"), "/data/tools.json"))


@app.function(cpu=1, timeout=600)
def check_remote(rows: str, harness: str) -> None:
    inputs = ["--rows", f"/data/{rows}.jsonl", "--tools", "/data/tools.json", "--harness", harness]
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
    size: str, mode: str, limit: int, samples: int, base_seed: int, clips: str, rows: str, harness: str,
    checkpoint: str, name: str,
) -> tuple[str, str]:  # fmt: skip
    inputs = ["--rows", f"/data/{rows}.jsonl", "--tools", "/data/tools.json", "--harness", harness]
    out = Path(f"{ROOT}/devset/{name}-{mode}-{rows}-{harness}" + (f"-first{limit}" if limit else ""))
    settings = ["--limit", str(limit), "--samples", str(samples), "--base-seed", str(base_seed)]
    if mode in ("listening", "hinted"):
        volume.reload()
        settings += ["--clips", clips if clips.startswith("/") else f"{ROOT}/clips/{clips}"]
        settings += ["--hint"] if mode == "hinted" else []
    with serving(size, max_num_seqs=BATCH, ready_within=900 if size in MODELS else 1800, checkpoint=checkpoint):
        seeds = {part for part in Path("/tmp/server.log").read_text().split() if part.startswith("seed=")}
        print(f"engine {' '.join(sorted(seeds)) or 'seed not logged'}", flush=True)  # noqa: T201
        command = [*CLIENT, "predict", *inputs, "--out-dir", str(out), "--concurrency", str(BATCH), *settings]
        subprocess.run(command, cwd="/bench", check=True)
    written = max(out.glob("predictions-*.jsonl"), key=lambda path: path.stat().st_mtime)
    return written.name, written.read_text()


@app.function(gpu="L40S", volumes={ROOT: volume}, timeout=2400)
def transcribe_remote(size: str, clips: str, rows: str, limit: int, checkpoint: str, name: str) -> str:
    """What the model writes down for each clip of the rows, one JSON line per clip (devset_transcribe.py)."""
    volume.reload()
    out = Path(f"{ROOT}/devset/{name}-heard-{rows}" + (f"-first{limit}" if limit else "") + ".jsonl")
    folder = clips if clips.startswith("/") else f"{ROOT}/clips/{clips}"
    with serving(size, max_num_seqs=BATCH, checkpoint=checkpoint):
        command = [PYTHON, "/ops/devset_transcribe.py", "--rows", f"/data/{rows}.jsonl", "--clips", folder]
        subprocess.run([*command, "--out", str(out), "--limit", str(limit)], cwd="/bench", check=True)
    return out.read_text()


@app.function(gpu=GPUS[JUDGE], volumes={ROOT: volume}, timeout=5400)
def judge_remote(cases: str) -> str:
    """The rulings of the judge on these cases, one JSON line each."""
    work = Path("/tmp/judge")
    work.mkdir(exist_ok=True)
    (work / "cases.jsonl").write_text(cases)
    repo, _ = READING_ONLY_MODELS[JUDGE]
    with serving(JUDGE, max_num_seqs=BATCH, ready_within=1800):
        command = [PYTHON, "/ops/devset_judge.py", "--cases", str(work / "cases.jsonl"), "--model", repo]
        subprocess.run([*command, "--out", str(work / "verdicts.jsonl"), "--concurrency", str(BATCH)], cwd="/bench", check=True)  # fmt: skip
    return (work / "verdicts.jsonl").read_text()


@app.local_entrypoint()
def check(rows: str = "e002", harness: str = "ours") -> None:
    check_remote.remote(rows, harness)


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
    clips: str = "e002-kokoro",
    rows: str = "e002",
    harness: str = "ours",
    checkpoint: str = "",
    name: str = "",
) -> None:
    if bool(checkpoint) != bool(name):
        raise SystemExit("a trained model needs both --checkpoint, its merged folder on the volume, and --name")
    name = name or size
    if rows not in ROWS:
        raise SystemExit(f"unknown rows {rows!r}: one of {', '.join(ROWS)}")
    if harness not in HARNESSES:
        raise SystemExit(f"unknown harness {harness!r}: one of {', '.join(HARNESSES)}")
    if mode not in ("reading", "listening", "hinted"):
        raise SystemExit(f"unknown mode {mode!r}: reading, listening or hinted (hears the clips and reads the words)")
    if mode != "reading" and size not in MODELS:
        raise SystemExit(f"{size} has no audio tower: it can only read")
    timeout = (1200 if limit else 5400) if size in MODELS else (2400 if limit else 5400)
    run = predict_remote.with_options(gpu=GPUS[size], timeout=timeout)
    written, text = run.remote(size, mode, limit, samples, base_seed, clips, rows, harness, checkpoint, name)
    # Clips other than the rows' usual ones name the file too, so a second voicing never overwrites the first.
    usual = "e002-kokoro" if rows == "e002" else rows
    heard = "" if mode == "reading" or clips == usual else f"-{Path(clips).name}"
    stem = f"{name}-{mode}-{rows}{heard}-{harness}" + (f"-first{limit}" if limit else "")
    path = RESULTS / f"{stem}-predictions.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(text.encode(), mtime=0))
    print(f"{len(text.splitlines())} answers from {written} saved to {path}")  # noqa: T201


@app.local_entrypoint()
def transcribe(
    out: str, size: str = "e2b", clips: str = "e002-kokoro", rows: str = "e002", limit: int = 0,
    checkpoint: str = "", name: str = "",
) -> None:  # fmt: skip
    """Save what a model hears in each clip of the rows: the first half of a cascade, read back by ``predict``."""
    text = transcribe_remote.remote(size, clips, rows, limit, checkpoint, name or size)
    Path(out).write_text(text)
    print(f"{len(text.splitlines())} transcripts saved to {out}")  # noqa: T201


@app.local_entrypoint()
def judge(cases: str, verdicts: str) -> None:
    """Rule on the cases of one or more files (separated by commas) and append the rulings to ``verdicts``."""
    target = Path(verdicts)
    ruled = {json.loads(line)["key"] for line in target.read_text().splitlines()} if target.exists() else set()
    waiting = {}
    for path in cases.split(","):
        for case in map(json.loads, Path(path).read_text().splitlines()):
            if case["key"] not in ruled:
                waiting[case["key"]] = case
    if not waiting:
        print("every case already has a ruling")  # noqa: T201
        return
    print(f"{len(waiting)} cases go to the judge")  # noqa: T201
    rulings = judge_remote.remote("".join(json.dumps(case, ensure_ascii=False) + "\n" for case in waiting.values()))
    # One file holds the rulings of one judge under one set of rules, or a score would mix two judges.
    kept = (
        {json.loads(line)["judge_prompt_sha256"] for line in target.read_text().splitlines()}
        if target.exists()
        else set()
    )
    new = {json.loads(line)["judge_prompt_sha256"] for line in rulings.splitlines()}
    if kept and kept != new:
        target = target.with_name(target.stem + "-other-rules.jsonl")
        print(f"the rules differ from the kept rulings': these go to {target}, to be judged whole again")  # noqa: T201
    with target.open("a") as handle:
        handle.write(rulings)
    print(f"{len(rulings.splitlines())} rulings appended to {target}")  # noqa: T201
