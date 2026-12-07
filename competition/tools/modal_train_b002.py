"""Train a short, saved Gemma 4 E2B LoRA adapter on Julia's B002 audio dataset.

Run from this checkout with:

    modal run --profile juliaborbafsouza competition/tools/modal_train_b002.py::train

This is a training and checkpoint smoke run on real project rows. It does not
measure model quality or replace the later five-scenario serving benchmark.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import modal

try:
    CHECKOUT = Path(__file__).resolve().parents[2]
except IndexError:  # Modal imports the submitted entrypoint from /root.
    CHECKOUT = Path("/work")

ROOT = "/mnt/halo"
DATASET_PATH = f"{ROOT}/runs/b002-kokoro/halo-splits"
CONFIG_PATH = "competition/project/configs/e2b-tool-calling-audio-pilot.yaml"
RESULT_PATH = CHECKOUT / "competition/project/results/training-tests/g1-b002-adapter-summary.json"
MAX_STEPS = 80

volume = modal.Volume.from_name("halo-clips", create_if_missing=False, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/work",
            "HF_HOME": f"{ROOT}/hf",
            "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets",
            "TMPDIR": f"{ROOT}/tmp",
            "HALO_DATA_ROOT": ROOT,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        str(CHECKOUT),
        remote_path="/work",
        ignore=[
            ".git",
            "**/.git/**",
            ".env",
            "**/.env",
            ".secrets.json",
            "**/.secrets.json",
            ".aws",
            "**/.aws/**",
            ".codex",
            "**/.codex/**",
            ".claude",
            "**/.claude/**",
            "*.log",
            "**/*.log",
            "competition/data/**",
            "competition/project/results/**",
        ],
    )
)
app = modal.App("halo-train-b002-adapter")


def _write_summary(run_dir: Path, run_id: str, started: float, status: str) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_id": run_id,
        "status": status,
        "dataset": DATASET_PATH,
        "model": "google/gemma-4-E2B-it",
        "gpu": "H100",
        "training_method": "SFT with LoRA",
        "max_steps": MAX_STEPS,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "run_log": str(run_dir / "log" / "run.log"),
        "adapter_checkpoint": str(run_dir / f"checkpoint-{MAX_STEPS}"),
    }
    (run_dir / "g1-b002-adapter-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    volume.commit()
    return summary


@app.function(image=image, gpu="H100", volumes={ROOT: volume}, timeout=7200)
def train_remote() -> dict:
    import yaml  # noqa: PLC0415

    os.chdir("/work")
    if not Path(DATASET_PATH, "dataset_dict.json").is_file():
        raise FileNotFoundError(f"Prepared B002 DatasetDict is missing at {DATASET_PATH}")

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = Path(ROOT) / "checkpoints" / f"g1-b002-adapter-{run_id}"
    work_dir = Path(ROOT) / "tmp" / f"g1-b002-training-{run_id}"
    work_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(Path(CONFIG_PATH).read_text(encoding="utf-8"))
    config.update(
        {
            "dataset": [DATASET_PATH],
            "output_dir": str(run_dir),
            "max_steps": MAX_STEPS,
            "eval_strategy": "no",
            "save_strategy": "steps",
            "save_steps": MAX_STEPS,
            "save_total_limit": 1,
            "logging_steps": 10,
            "dataloader_num_workers": 0,
            "enable_efficiency_metrics": True,
            "report_to": "none",
        }
    )
    config_path = work_dir / "g1-b002-adapter.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    started = time.monotonic()
    completed = subprocess.Popen([sys.executable, "scripts/training/sft.py", str(config_path)])
    try:
        while completed.poll() is None:
            time.sleep(30)
    finally:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "training-config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        status = "completed" if completed.poll() == 0 else "interrupted"
        summary = _write_summary(run_dir, run_id, started, status)

    if completed.returncode:
        raise RuntimeError(f"B002 adapter training failed with exit code {completed.returncode}")

    checkpoint = Path(summary["adapter_checkpoint"])
    adapter_weights = list(checkpoint.glob("adapter_model.*"))
    if not adapter_weights or not (checkpoint / "adapter_config.json").is_file():
        raise RuntimeError(f"Training finished, but no complete LoRA adapter was found in {checkpoint}")
    summary["adapter_files"] = [path.name for path in sorted(adapter_weights)] + ["adapter_config.json"]
    summary["status"] = "completed_adapter_verified"
    (run_dir / "g1-b002-adapter-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    volume.commit()
    return summary


@app.local_entrypoint()
def train() -> None:
    summary = train_remote.remote()
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))  # noqa: T201
