"""Run the one-hour E2B throughput trial from the verified Golem audio fixture.

From the checkout root:

    modal run competition/tools/modal_trial.py::main

The fixture lives on the team Modal volume and contains a speech clip, tool definitions,
and an assistant tool call. The run measures Halo's attended-token throughput on one H100.
"""

from __future__ import annotations

import ast
import json
import os
import re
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
DATASET_PATH = f"{ROOT}/tool-calling/splits"
CONFIG_PATH = "competition/project/configs/e2b-tool-calling-audio-pilot.yaml"
RESULT_PATH = CHECKOUT / "competition/project/results/training-tests/g1-trial-summary.json"
H100_DOLLARS_PER_HOUR = 4.29
PROGRESS_INTERVAL_SECONDS = 30
# A live calibration of this exact configuration sustained roughly four reported
# training steps per second.  Fourteen thousand steps is therefore about one H100
# hour once model startup and periodic logging are included.
DEFAULT_STEPS = 14000

volume = modal.Volume.from_name("halo-runs-v2", create_if_missing=False, version=2)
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
app = modal.App("halo-one-hour-trial")


def _throughput_metrics(log_text: str) -> dict[str, float]:
    matches = re.findall(r"\{[^{}\n]*'avg_tokens_per_second'[^{}\n]*\}", log_text)
    if not matches:
        raise RuntimeError("Halo did not log avg_tokens_per_second for the one-hour trial")
    metrics = ast.literal_eval(matches[-1])
    return {
        name: float(metrics[name])
        for name in (
            "avg_tokens_per_second",
            "avg_cluster_tokens_per_second",
            "avg_step_time_seconds",
            "training_peak_allocated_gb",
        )
        if name in metrics
    }


def _write_summary(
    *,
    run_dir: Path,
    trial_id: str,
    config: dict,
    max_steps: int,
    elapsed_seconds: float,
    status: str,
    require_metrics: bool,
) -> dict | None:
    """Persist the latest usable measurements so a cancelled call remains auditable."""
    run_log = run_dir / "log" / "run.log"
    if not run_log.exists():
        return None
    try:
        metrics = _throughput_metrics(run_log.read_text(encoding="utf-8", errors="replace"))
    except RuntimeError:
        if require_metrics:
            raise
        return None

    summary = {
        "trial_id": trial_id,
        "status": status,
        "dataset": DATASET_PATH,
        "model": config["model_name_or_path"],
        "gpu": "H100",
        "max_steps": max_steps,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "h100_dollars_per_hour": H100_DOLLARS_PER_HOUR,
        "estimated_gpu_cost_dollars": round(elapsed_seconds * H100_DOLLARS_PER_HOUR / 3600, 2),
        "run_log": str(run_log),
        "adapter_checkpoint": (
            str(Path(config["output_dir"]) / f"checkpoint-{max_steps}")
            if config["save_strategy"] == "steps"
            else None
        ),
        **metrics,
    }
    (run_dir / "log" / "g1-trial-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    volume.commit()
    return summary


@app.function(image=image, gpu="H100", volumes={ROOT: volume}, timeout=86400)
def run_trial(max_steps: int = DEFAULT_STEPS, save_adapter: bool = False) -> dict:
    import yaml  # noqa: PLC0415

    os.chdir("/work")
    trial_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_name = "g1-adapter" if save_adapter else "g1-trial"
    run_dir = Path(ROOT) / "checkpoints" / f"{run_name}-{trial_id}"
    work_dir = Path(ROOT) / "tmp" / f"g1-trial-{trial_id}"
    work_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(Path(CONFIG_PATH).read_text(encoding="utf-8"))
    config.update(
        {
            "dataset": [DATASET_PATH],
            "output_dir": str(run_dir),
            "max_steps": max_steps,
            "eval_strategy": "no",
            "save_strategy": "steps" if save_adapter else "no",
            "logging_steps": 10,
            "dataloader_num_workers": 0,
            "enable_efficiency_metrics": True,
            "report_to": "none",
        }
    )
    if save_adapter:
        config["save_steps"] = max_steps
        config["save_total_limit"] = 1
    config_path = work_dir / "g1-trial.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    started = time.monotonic()
    completed = subprocess.Popen([sys.executable, "scripts/training/sft.py", str(config_path)])
    try:
        while completed.poll() is None:
            time.sleep(PROGRESS_INTERVAL_SECONDS)
            _write_summary(
                run_dir=run_dir,
                trial_id=trial_id,
                config=config,
                max_steps=max_steps,
                elapsed_seconds=time.monotonic() - started,
                status="running",
                require_metrics=False,
            )
    finally:
        elapsed_seconds = time.monotonic() - started
        summary = _write_summary(
            run_dir=run_dir,
            trial_id=trial_id,
            config=config,
            max_steps=max_steps,
            elapsed_seconds=elapsed_seconds,
            status="completed" if completed.poll() == 0 else "interrupted",
            require_metrics=False,
        )

    if completed.returncode:
        raise RuntimeError(f"One-hour trial failed with exit code {completed.returncode}")
    if summary is None:
        raise RuntimeError("One-hour trial completed without logged throughput metrics")
    return summary


@app.local_entrypoint()
def main(max_steps: int = DEFAULT_STEPS) -> None:
    summary = run_trial.remote(max_steps)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))  # noqa: T201


@app.local_entrypoint()
def save_adapter(max_steps: int = 80) -> None:
    """Train a short LoRA run and persist its final adapter checkpoint."""
    summary = run_trial.remote(max_steps, True)
    adapter_result = RESULT_PATH.with_name("g1-adapter-summary.json")
    adapter_result.parent.mkdir(parents=True, exist_ok=True)
    adapter_result.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))  # noqa: T201
