"""Audio-only self-distillation of Gemma 4 E2B in Gabigol's Modal workspace.

    modal run --profile gabigol competition/tools/modal_self_distill.py::prepare
    modal run --profile gabigol competition/tools/modal_self_distill.py::train --steps 20 --beta 1.0
    modal run --profile gabigol competition/tools/modal_self_distill.py::train --steps 20 --beta 0

The student hears the request. The teacher is the same frozen model hearing it and reading its written transcript.
Both score the model's own reading answer (Run B's b002 rows). Only ``model.audio_tower`` and ``model.embed_audio``
train, so the language model, and with it every reading answer, stays the base model's. ``--beta 0`` is the control:
audio-only SFT on the same rows. ``--steps 0`` runs the config's two epochs and saves a servable model.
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
SOURCE = ROOT / "final/b002/run-b-c611e187"
# The transcript is given only where the answer is a call. Hearing and reading, base E2B makes up a value where it
# should ask (e002 clarification: 30.0% against 83.9% reading), so a row whose answer is a question or a refusal has a
# blank transcript: Halo then gives its teacher no hint, the teacher is the student, and the OPD term there is zero.
DATASET = ROOT / "final/b002/run-b-sd-calls-c611e187"
COUNTS = {"train": 3695, "test": 70}
REQUESTS = "/work-data/b002.jsonl"
CONFIG = "competition/project/configs/e2b-self-distill-audio-only.yaml"
AUDIO_MODULES = ("model.audio_tower", "model.embed_audio")
SDPG_KEYS = ("sdpg_answer_field", "sdpg_hint_template", "sdpg_loss", "sdpg_temperature", "sdpg_beta_warmup_steps",
             "sdpg_beta_decay_steps", "opd_exclude_eos", "use_chunked_distillation_loss")
try:
    CHECKOUT = Path(__file__).resolve().parents[2]
except IndexError:  # Modal imports the uploaded entrypoint from /root.
    CHECKOUT = Path("/work")
RESULTS = CHECKOUT / "competition/project/results/training-tests"

volume = modal.Volume.from_name("halo-runs-v2", create_if_missing=False, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/work", "HF_HOME": f"{ROOT}/hf", "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets",
          "TMPDIR": f"{ROOT}/tmp", "HALO_DATA_ROOT": str(ROOT)})
    .add_local_file(str(CHECKOUT / "competition/data/b002.jsonl"), REQUESTS)
    .add_local_dir(str(CHECKOUT), "/work", ignore=[
        ".git", "**/.git/**", ".env", "**/.env", ".secrets.json", "**/.secrets.json", ".aws", "**/.aws/**",
        ".codex", "**/.codex/**", ".claude", "**/.claude/**", ".ruff_cache", "**/.ruff_cache/**", "*.log",
        "**/*.log", "competition/data/**", "competition/project/results/**",
    ])
)
app = modal.App("halo-self-distill")


def transcript(request: dict) -> str:
    """The written words of every user turn up to the last, as devset_runner.transcript_hint quotes them."""
    last = max(index for index, turn in enumerate(request["turns"]) if turn["role"] == "user")
    words = [turn["written"] for turn in request["turns"][: last + 1] if turn["role"] == "user"]
    return " / ".join(json.dumps(text, ensure_ascii=False) for text in words)


@app.function(image=image, volumes={str(ROOT): volume}, cpu=4, memory=16384, timeout=3600)
def prepare_remote() -> dict:
    import datasets  # noqa: PLC0415

    if (DATASET / "dataset_dict.json").is_file():
        raise FileExistsError(f"{DATASET} exists; a prepared dataset is never rebuilt in place")
    source = datasets.load_from_disk(str(SOURCE))
    if {split: len(source[split]) for split in source} != COUNTS:
        raise ValueError(f"Unexpected Run B sizes: { {split: len(source[split]) for split in source} }")
    requests = {row["id"]: row for row in map(json.loads, Path(REQUESTS).read_text().splitlines()) if row}

    def add(row):
        request = requests[row["id"]]
        users = sum(turn["role"] == "user" for turn in request["turns"][: max(
            index for index, turn in enumerate(request["turns"]) if turn["role"] == "user") + 1])
        messages = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
        audio_parts = sum(part.get("type") == "audio" for message in messages
                          if message["role"] == "user" for part in message["content"])
        if not (users == audio_parts == len(row["audios"])):
            raise ValueError(f"{row['id']}: {users} user turns, {audio_parts} audio parts, {len(row['audios'])} clips")
        last_user = max(index for index, message in enumerate(messages) if message["role"] == "user")
        answer_is_call = bool(messages[last_user + 1].get("tool_calls"))
        return {"transcript": transcript(request) if answer_is_call else "", "answer_is_call": answer_is_call}

    prepared = source.map(add)
    wrong = [row["id"] for split in prepared for row in prepared[split]
             if bool(row["transcript"].strip()) != row["answer_is_call"]]
    if wrong:
        raise ValueError(f"transcript given where the answer is not a call, or missing where it is: {wrong[:5]}")
    prepared.save_to_disk(str(DATASET))
    volume.commit()
    sample = prepared["train"][0]
    return {"path": str(DATASET), "counts": {split: len(prepared[split]) for split in prepared},
            "columns": prepared["train"].column_names,
            "hinted": {split: sum(prepared[split]["answer_is_call"]) for split in prepared}, "example": {"id": sample["id"], "transcript": sample["transcript"]}}


@app.function(image=image, gpu="H100", volumes={str(ROOT): volume}, secrets=[modal.Secret.from_name("huggingface")],
              timeout=6 * 3600)
def train_remote(steps: int, beta: float, learning_rate: float) -> dict:
    import hashlib  # noqa: PLC0415

    import torch  # noqa: PLC0415
    import yaml  # noqa: PLC0415

    sys.path.insert(0, "/work")
    from halo.trainers.distillation.self_distillation import DistributedSelfDistillationTrainer  # noqa: PLC0415

    os.chdir("/work")
    config = yaml.safe_load(Path(CONFIG).read_text())
    if config["dataset"] != [str(DATASET)]:
        raise ValueError(f"config reads {config['dataset']}, expected {DATASET}")
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    name = f"sd-audio-beta{beta:g}-lr{learning_rate:g}-{'full' if steps == 0 else f'{steps}step'}-{run_id}"
    output = ROOT / "checkpoints" / name
    config.update({"output_dir": str(output), "sdpg_beta_base": beta, "learning_rate": learning_rate})
    if beta == 0:  # the control: the script refuses the hint fields when the OPD term is off
        for key in SDPG_KEYS:
            config.pop(key, None)
    if steps:
        config.update({"max_steps": steps, "save_strategy": "no", "logging_steps": 1})
    config_path = ROOT / "tmp" / f"{name}.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    def digest(parameter) -> str:
        return hashlib.sha256(parameter.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()

    audit: dict = {"run": name, "beta": beta, "learning_rate": learning_rate, "steps": steps,
                   "config": config, "dataset": str(DATASET)}
    original_train = DistributedSelfDistillationTrainer.train

    def checked_train(trainer, *args, **kwargs):
        named = list(trainer.model.named_parameters())
        trainable = [(n, p) for n, p in named if p.requires_grad]
        stray = [n for n, _ in trainable if not n.startswith(tuple(f"{m}." for m in AUDIO_MODULES))]
        if stray or not trainable:
            raise RuntimeError(f"audio-only check failed: {len(trainable)} trainable, outside audio: {stray[:10]}")
        before = {n: digest(p) for n, p in trainable}
        language = [(n, p) for n, p in named if "language_model" in n and not p.requires_grad]
        probes = [language[0], language[len(language) // 2], language[-1]]
        probes_before = {n: digest(p) for n, p in probes}
        audit.update({"trainable_tensors": len(trainable), "trainable_parameters": sum(p.numel() for _, p in trainable),
                      "gpu": torch.cuda.get_device_name()})
        print(f"audio-only: {audit['trainable_tensors']} tensors, {audit['trainable_parameters']:,} parameters",  # noqa: T201
              flush=True)
        result = original_train(trainer, *args, **kwargs)
        after = dict(trainer.model.named_parameters())
        changed = [n for n in before if digest(after[n]) != before[n]]
        moved = [n for n, d in probes_before.items() if digest(after[n]) != d]
        if moved:
            raise RuntimeError(f"frozen language weights changed: {moved}")
        audit.update({
            "audio_tensors_changed": len(changed), "audio_tensors_unchanged": sorted(set(before) - set(changed)),
            "language_probes_unchanged": list(probes_before), "global_step": trainer.state.global_step,
            "metrics": result.metrics,
            "log": [item for item in trainer.state.log_history if "loss" in item or "sft_loss" in item],
        })
        if steps == 0:
            final = ROOT / "models" / name  # where modal_run_ab.py::upload takes a servable model from
            trainer.save_model(str(final))
            trainer.processing_class.save_pretrained(str(final))
            audit["saved"] = str(final)
        (output / "audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
        return result

    stop = threading.Event()

    def sync() -> None:
        while not stop.wait(300):
            volume.commit()

    output.mkdir(parents=True)
    worker = threading.Thread(target=sync, daemon=True)
    worker.start()
    DistributedSelfDistillationTrainer.train = checked_train
    try:
        sys.argv = ["scripts/training/distillation/self_distill.py", str(config_path)]
        runpy.run_path(sys.argv[0], run_name="__main__")
        if "global_step" not in audit:
            raise RuntimeError("training ended without the audit")
        return audit
    finally:
        DistributedSelfDistillationTrainer.train = original_train
        stop.set()
        worker.join()
        volume.commit()


@app.local_entrypoint()
def prepare() -> None:
    print(json.dumps(prepare_remote.remote(), indent=2))  # noqa: T201


@app.local_entrypoint()
def train(steps: int = 20, beta: float = 1.0, learning_rate: float = 1e-4) -> None:
    result = train_remote.remote(steps, beta, learning_rate)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{result['run']}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=2, default=str))  # noqa: T201
