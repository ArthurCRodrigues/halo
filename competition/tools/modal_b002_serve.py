"""Serve the merged B002 E2B checkpoint on AudioFC's pinned vLLM stack and run five scenarios per mode.

From the checkout root:

    modal run --profile juliaborbafsouza competition/tools/modal_b002_serve.py::trial --limit 5

This is a serving smoke test. It writes predictions for five listening and five reading scenarios; it does not score
their quality.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path

import modal

try:
    CHECKOUT = Path(__file__).resolve().parents[2]
except IndexError:  # Modal imports the submitted entrypoint from /root.
    CHECKOUT = Path("/work")

ROOT = "/mnt/halo"
BENCH_COMMIT = "14871d48c967ee2adff5ffff497bb8bb1329aa25"
MERGED_MODEL = "/mnt/halo/models/e2b-b002-merged-20261207T044532Z-adaf1079"
SUMMARY_PATH = CHECKOUT / "competition/project/results/training-tests/g1-b002-serve-summary.json"
SERVER_PYTHON = "/opt/server/bin/python"
CLIENT = ["/bench/examples/gemma4/.venv/bin/python", "/ops/afc_runner.py"]
VOLUME = modal.Volume.from_name("halo-clips", create_if_missing=False, version=2)
# The builder's package-index settings differ from the benchmark lock files.
PLAIN_UV = "env -u UV_INDEX_URL -u UV_DEFAULT_INDEX -u UV_INDEX -u UV_EXTRA_INDEX_URL -u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL uv"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "libsndfile1", "ffmpeg", "build-essential")
    .pip_install("uv")
    .env({"HF_HOME": f"{ROOT}/hf", "PYTHONPATH": "/bench", "UV_LINK_MODE": "copy"})
    .run_commands(
        f"git clone https://github.com/Liquid4All/audio-fc.git /bench && cd /bench && git checkout {BENCH_COMMIT}",
        "env | grep -iE '^(UV|PIP)_' || true",
        f"uv venv /opt/server --python 3.12.12 && uv pip install --python {SERVER_PYTHON} "
        f"'transformers==5.14.1' 'vllm[audio]==0.27.1' && {SERVER_PYTHON} -c "
        "'import vllm, transformers; print(vllm.__version__, transformers.__version__)'",
        f"{SERVER_PYTHON} -c 'import flashinfer.sampling as s; s.get_sampling_module(); print(\"sampling kernel built\")'"
        " || echo 'sampling kernel NOT prebuilt: it will compile on first GPU start'",
        f"cd /bench && {PLAIN_UV} sync --locked --project examples/gemma4 && "
        "examples/gemma4/.venv/bin/python -c 'import audio_fc, soundfile, openai, datasets'",
        f"cd /bench && {PLAIN_UV} sync --locked && .venv/bin/python -c 'import audio_fc, openai, datasets'",
    )
    .add_local_file(str(CHECKOUT / "competition/tools/afc_runner.py"), "/ops/afc_runner.py")
)
app = modal.App("audiofc-b002-g1-serve", image=image)


@app.function(gpu="L40S", volumes={ROOT: VOLUME}, timeout=1500)
def trial_remote(limit: int = 5) -> dict:
    if not (Path(MERGED_MODEL) / "config.json").is_file():
        raise FileNotFoundError(f"Merged E2B checkpoint is missing at {MERGED_MODEL}")
    if limit != 5:
        raise ValueError("This g1-serve smoke run is defined for exactly five scenarios in each mode")

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = Path(ROOT) / "audiofc" / "e2b-b002-g1-serve" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    server_log = Path(f"/tmp/g1-b002-vllm-{run_id}.log")
    command = [
        "/opt/server/bin/vllm",
        "serve",
        MERGED_MODEL,
        "--served-model-name",
        "google/gemma-4-E2B-it",
        "--host",
        "127.0.0.1",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "32768",
        "--max-num-seqs",
        "1",
        "--limit-mm-per-prompt",
        '{"image":16,"audio":3}',
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--worker-cls",
        "examples.gemma4.vllm_worker.Gemma4Worker",
    ]
    env = {
        **os.environ,
        "FLASHINFER_WORKSPACE_BASE": f"{ROOT}/flashinfer",
        "VIRTUAL_ENV": "/opt/server",
        "PATH": "/opt/server/bin:" + os.environ["PATH"],
    }
    server = None
    keep_committing = threading.Event()

    def commit_while_serving() -> None:
        while not keep_committing.wait(120):
            VOLUME.commit()

    threading.Thread(target=commit_while_serving, daemon=True).start()
    started = time.monotonic()
    ready_seconds = None
    try:
        server = subprocess.Popen(command, cwd="/bench", stdout=server_log.open("w"), stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + 900
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited before becoming ready (code {server.returncode})")
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5)
                ready_seconds = round(time.monotonic() - started, 2)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("vLLM did not become ready within 15 minutes") from None
                time.sleep(5)

        predictions = {}
        for mode in ("listening", "reading"):
            output = run_dir / mode
            subprocess.run(
                [*CLIENT, "predict", "--mode", mode, "--out", str(output), "--limit", str(limit)],
                cwd="/bench",
                check=True,
                timeout=900,
            )
            path = output / "predictions.jsonl"
            rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(rows) != limit:
                raise RuntimeError(f"{mode} wrote {len(rows)} predictions; expected {limit}: {path}")
            predictions[mode] = {"count": len(rows), "path": str(path)}
        summary = {
            "status": "five_scenarios_completed",
            "run_id": run_id,
            "model": MERGED_MODEL,
            "base_model": "google/gemma-4-E2B-it",
            "base_revision": "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
            "vllm": "0.27.1",
            "transformers": "5.14.1",
            "benchmark_commit": BENCH_COMMIT,
            "gpu": "L40S",
            "ready_seconds": ready_seconds,
            "server_command": command,
            "server_log": str(Path(ROOT) / "audiofc" / "logs" / f"g1-b002-vllm-{run_id}.log"),
            "predictions": predictions,
            "quality_scored": False,
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        (run_dir / "trial-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        keep_committing.set()
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)
        log_destination = Path(ROOT) / "audiofc" / "logs" / f"g1-b002-vllm-{run_id}.log"
        log_destination.parent.mkdir(parents=True, exist_ok=True)
        if server_log.exists():
            log_destination.write_text(server_log.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
        VOLUME.commit()


@app.function(cpu=1, volumes={ROOT: VOLUME}, timeout=300)
def verify_remote(run_id: str) -> dict:
    if "/" in run_id or ".." in run_id:
        raise ValueError("run_id must be a single run directory name")
    run_dir = Path(ROOT) / "audiofc" / "e2b-b002-g1-serve" / run_id
    predictions = {}
    for mode in ("listening", "reading"):
        path = run_dir / mode / "predictions.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(records) != 5:
            raise RuntimeError(f"{mode} has {len(records)} predictions, expected 5: {path}")
        predictions[mode] = {"count": len(records), "path": str(path)}
    server_log = Path(ROOT) / "audiofc" / "logs" / f"g1-b002-vllm-{run_id}.log"
    if not server_log.is_file():
        raise FileNotFoundError(f"Server log was not committed: {server_log}")
    summary = {
        "status": "five_scenarios_completed",
        "run_id": run_id,
        "model": MERGED_MODEL,
        "base_model": "google/gemma-4-E2B-it",
        "base_revision": "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
        "vllm": "0.27.1",
        "transformers": "5.14.1",
        "benchmark_commit": BENCH_COMMIT,
        "gpu": "L40S",
        "served_model_name": "google/gemma-4-E2B-it",
        "predictions": predictions,
        "server_log": str(server_log),
        "quality_scored": False,
    }
    (run_dir / "trial-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    VOLUME.commit()
    return summary


@app.local_entrypoint()
def trial(limit: int = 5) -> None:
    summary = trial_remote.remote(limit)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))  # noqa: T201


@app.local_entrypoint()
def finalize(run_id: str) -> None:
    """Verify and summarize predictions from a run whose inference completed but local summary return failed."""
    summary = verify_remote.remote(run_id)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))  # noqa: T201
