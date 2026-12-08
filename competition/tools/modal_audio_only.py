"""Check audio-module-only SFT on the final Run A audio rows in Gabigol's Modal workspace.

Run from the repository root with:

    modal run --profile gnvr29 competition/tools/modal_audio_only.py::train

This is a 20-step feasibility test. It freezes the language model and trains only
Gemma 4's ``model.audio_tower`` and ``model.embed_audio`` modules. It records the
trainable weight count and loss history, but does not evaluate model quality.
"""

from __future__ import annotations

import json
import os
import runpy
import sys
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

import modal

ROOT = Path("/mnt/halo")
DATASET = ROOT / "final/b002/run-a-c611e187"
AUDIO_MODULE_PATTERNS = ("model.audio_tower", "model.embed_audio")
MAX_STEPS = 20
RESULT_PATH = Path(__file__).resolve().parents[1] / "project/results/training-tests/audio-only-switch-20-step.json"
try:
    CHECKOUT = Path(__file__).resolve().parents[2]
except IndexError:  # Modal imports the uploaded entrypoint from /root.
    CHECKOUT = Path("/work")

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
            "HALO_DATA_ROOT": str(ROOT),
        }
    )
    .add_local_dir(
        str(CHECKOUT),
        "/work",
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
app = modal.App("halo-audio-only-switch")


@app.function(image=image, cpu=1, timeout=300)
def lint_remote() -> None:
    import subprocess  # noqa: PLC0415

    subprocess.run(["ruff", "check", "competition/tools/modal_audio_only.py"], cwd="/work", check=True)


@app.function(
    image=image,
    gpu="H100",
    volumes={str(ROOT): volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=7200,
)
def train_remote(max_steps: int) -> dict:
    import hashlib  # noqa: PLC0415

    import datasets  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import yaml  # noqa: PLC0415

    sys.path.insert(0, "/work")
    from halo.trainers.sft import DistributedSFTTrainer  # noqa: PLC0415

    if max_steps != MAX_STEPS:
        raise ValueError(f"This task requires exactly {MAX_STEPS} optimizer steps")
    if not (DATASET / "dataset_dict.json").is_file():
        raise FileNotFoundError(f"Prepared Run A dataset is missing: {DATASET}")
    dataset = datasets.load_from_disk(str(DATASET))
    counts = {split: len(dataset[split]) for split in ("train", "test")}
    if counts != {"train": 4890, "test": 100}:
        raise ValueError(f"Unexpected Run A split sizes: {counts}")

    os.chdir("/work")
    source_config = Path("competition/project/configs/e2b-tool-calling-audio-full.yaml")
    config = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    for key in ("lora_r", "lora_alpha", "lora_target_modules", "lora_modules_to_save"):
        config.pop(key, None)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "checkpoints" / f"run-a-audio-modules-{run_id}"
    work_dir = ROOT / "tmp" / f"audio-only-switch-{run_id}"
    work_dir.mkdir(parents=True)
    config.update(
        {
            "dataset": [str(DATASET)],
            "model_revision": "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
            "output_dir": str(output),
            "use_peft": False,
            "unfreeze_layers_patterns": list(AUDIO_MODULE_PATTERNS),
            "num_train_epochs": 1,
            "max_steps": max_steps,
            "warmup_steps": min(5, max_steps - 1),
            "save_strategy": "no",
            "eval_strategy": "no",
            "logging_steps": min(10, max_steps),
            "dataloader_num_workers": 0,
            "report_to": "none",
        }
    )
    config_path = work_dir / "audio-only-switch.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    def digest(parameter: torch.nn.Parameter) -> str:
        raw = parameter.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    audit: dict = {}
    original_train = DistributedSFTTrainer.train

    def checked_train(trainer, *args, **kwargs):
        parameters = list(trainer.model.named_parameters())
        trainable = [(name, parameter) for name, parameter in parameters if parameter.requires_grad]
        audio_modules = {
            module: [
                (name, parameter)
                for name, parameter in trainable
                if name.startswith(f"{module}.")
            ]
            for module in AUDIO_MODULE_PATTERNS
        }
        lora = [name for name, _ in trainable if "lora_" in name]
        unexpected = [
            name
            for name, _ in trainable
            if not any(name.startswith(f"{module}.") for module in AUDIO_MODULE_PATTERNS)
        ]
        if any(not parameters for parameters in audio_modules.values()) or unexpected or lora:
            raise RuntimeError(
                f"Audio-only trainability check failed: module tensors="
                f"{ {module: len(parameters) for module, parameters in audio_modules.items()} }, "
                f"unexpected={unexpected[:10]}, LoRA={lora[:10]}"
            )
        before = {
            name: digest(parameter)
            for parameters in audio_modules.values()
            for name, parameter in parameters
        }
        frozen_language = next(
            ((name, parameter) for name, parameter in parameters if "language_model" in name and not parameter.requires_grad),
            None,
        )
        frozen_before = digest(frozen_language[1]) if frozen_language else None
        module_counts = {
            module: {
                "tensor_count": len(module_parameters),
                "parameter_count": sum(parameter.numel() for _, parameter in module_parameters),
            }
            for module, module_parameters in audio_modules.items()
        }
        trainable_parameter_count = sum(counts["parameter_count"] for counts in module_counts.values())
        audit.update(
            {
                "gpu": torch.cuda.get_device_name(),
                "trainable_module_patterns": list(AUDIO_MODULE_PATTERNS),
                "trainable_module_counts": module_counts,
                "trainable_parameter_names": list(before),
                "trainable_tensor_count": len(before),
                "trainable_parameter_count": trainable_parameter_count,
                "all_trainable_parameters_in_audio_modules": not unexpected,
                "lora_parameter_count": len(lora),
                "frozen_language_parameter_checked": frozen_language[0] if frozen_language else None,
                "frozen_language_parameter_sha256_before": frozen_before,
                "audio_parameters_sha256_before": before,
                "dataset_counts": counts,
                "max_steps": max_steps,
                "training_seed": config["seed"],
                "base_revision": config["model_revision"],
                "dataset_revision": "c611e187604c7cc8c9dadf81d54fda7fd0977aa5",
            }
        )
        print(  # noqa: T201
            "Trainable audio modules and parameter counts: "
            + json.dumps(module_counts, sort_keys=True)
            + f"; total={trainable_parameter_count:,}; LoRA={len(lora)}; other trainable tensors={len(unexpected)}",
            flush=True,
        )
        (output / "audio-only-switch-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        result = original_train(trainer, *args, **kwargs)
        after = dict(trainer.model.named_parameters())
        changed = [name for name in before if digest(after[name]) != before[name]]
        frozen_after = digest(after[frozen_language[0]]) if frozen_language else None
        if not changed:
            raise RuntimeError("Training completed but no audio-module weight changed")
        if frozen_before != frozen_after:
            raise RuntimeError("A frozen language-model parameter changed during the audio-only run")
        changed_modules = [
            module for module in AUDIO_MODULE_PATTERNS if any(name.startswith(f"{module}.") for name in changed)
        ]
        audit.update(
            {
                "audio_parameters_changed": changed,
                "audio_modules_with_changed_parameters": changed_modules,
                "frozen_language_parameter_sha256_after": frozen_after,
                "global_step": trainer.state.global_step,
                "training_metrics": result.metrics,
                "loss_history": [
                    {key: item[key] for key in ("step", "loss", "learning_rate") if key in item}
                    for item in trainer.state.log_history
                    if "loss" in item
                ],
            }
        )
        (output / "audio-only-switch-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        return result

    stop = threading.Event()

    def sync_volume() -> None:
        while not stop.wait(120):
            volume.commit()

    output.mkdir(parents=True)
    worker = threading.Thread(target=sync_volume, daemon=True)
    worker.start()
    DistributedSFTTrainer.train = checked_train
    try:
        sys.argv = ["scripts/training/sft.py", str(config_path)]
        runpy.run_path("scripts/training/sft.py", run_name="__main__")
        if not audit.get("audio_parameters_changed"):
            raise RuntimeError("Training did not produce a completed audio-only audit")
        result = {
            "status": "passed",
            "run_id": run_id,
            "output": str(output),
            **audit,
        }
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        volume.commit()
        return result
    finally:
        DistributedSFTTrainer.train = original_train
        stop.set()
        worker.join()
        volume.commit()


@app.local_entrypoint()
def train() -> None:
    result = train_remote.remote(MAX_STEPS)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))  # noqa: T201


@app.local_entrypoint()
def lint() -> None:
    lint_remote.remote()
