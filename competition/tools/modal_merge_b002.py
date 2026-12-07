"""Merge the saved B002 E2B LoRA adapter on Julia's persistent Modal volume.

From the checkout root:

    modal run --profile juliaborbafsouza competition/tools/modal_merge_b002.py::merge
"""

from __future__ import annotations

import json
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import modal

try:
    CHECKOUT = Path(__file__).resolve().parents[2]
except IndexError:  # Modal imports the submitted entrypoint from /root.
    CHECKOUT = Path("/work")

ROOT = "/mnt/halo"
ADAPTER_PATH = f"{ROOT}/checkpoints/g1-b002-adapter-20261207T042528Z-5bf25275/checkpoint-80"
SUMMARY_PATH = CHECKOUT / "competition/project/results/training-tests/g1-b002-merge-summary.json"

volume = modal.Volume.from_name("halo-clips", create_if_missing=False, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/work",
            "HF_HOME": f"{ROOT}/hf",
            "HF_HUB_CACHE": f"{ROOT}/hf/hub",
            "TMPDIR": f"{ROOT}/tmp",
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
app = modal.App("halo-merge-b002-adapter")


@app.function(image=image, cpu=8, memory=32768, volumes={ROOT: volume}, timeout=3600)
def merge_remote() -> dict:
    if not (Path(ADAPTER_PATH) / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Saved LoRA adapter not found at {ADAPTER_PATH}")
    if not (Path(ADAPTER_PATH) / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Adapter weights not found at {ADAPTER_PATH}")

    merge_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output_path = f"{ROOT}/models/e2b-b002-merged-{merge_id}"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        ADAPTER_PATH,
        "--output_dir",
        output_path,
        "--streaming",
    ]
    try:
        subprocess.run(command, cwd="/work", check=True)
        merged = Path(output_path)
        weights = sorted(path.name for path in merged.glob("model*.safetensors"))
        required = ("config.json", "tokenizer_config.json", "processor_config.json")
        missing = [name for name in required if not (merged / name).is_file()]
        if not weights or missing:
            raise RuntimeError(f"Merged model verification failed: weights={weights}, missing={missing}")
        summary = {
            "status": "merged_and_verified",
            "source_adapter": ADAPTER_PATH,
            "model": "google/gemma-4-E2B-it",
            "base_revision": "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
            "merge_method": "streaming PEFT merge; retains base tensor dtype",
            "merged_model": output_path,
            "model_weight_files": weights,
            "required_files": list(required),
        }
        (merged / "merge-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        volume.commit()


@app.local_entrypoint()
def merge() -> None:
    summary = merge_remote.remote()
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))  # noqa: T201
