"""Prepare, train, and merge the B002 Run A and B adapters in gnvr29."""

import json
from pathlib import Path

import modal

ROOT = Path("/mnt/halo")
REPO = "ArthurCRodrigues/halo-spoken-tool-calls"
DATA_REVISION = "c611e187604c7cc8c9dadf81d54fda7fd0977aa5"
BASE_REVISION = "3e22461f65e89153144f8adb70e3b8c2cc9845a7"
COUNTS = {"a": {"train": 4890, "test": 100}, "b": {"train": 3695, "test": 70}}
CURVE_SIZES = (500, 1000, 2000)
CURVE_SELECTION_SEED = 20261207
TRAINING_SEED = 42
CURVE_RUNS = {f"curve-{size}": size for size in CURVE_SIZES}
# Run A's recipe on a later batch, from rows assembled on a desktop and sent up by ``prepare_batch``; the -heard rows
# write the user's words before each call (assemble_rows.py --heard).
FULL_RUN = "full-v9"
FULL_BATCHES = ("b003", "b004", "b005", "b006", "b007", "b008", "b009")
BATCH_RUNS = {
    "b003": "final/b003/run-a",
    "b003-heard": "final/b003/run-a-heard",
    FULL_RUN: "final/full-v9/run-a",
}
HELD_OUT = 100
try:
    CHECKOUT = Path(__file__).resolve().parents[2]
except IndexError:
    CHECKOUT = Path("/work")

volume = modal.Volume.from_name("halo-runs-v2", create_if_missing=False, version=2)
secret = modal.Secret.from_name("huggingface")
app = modal.App("halo-run-ab")


def image_for(architecture):
    return (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{architecture}-1.3.0")
        .entrypoint([])
        .env({"PYTHONPATH": "/work", "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
              "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo"})
        .add_local_dir(str(CHECKOUT), "/work", ignore=[
            ".git", "**/.git/**", ".env", "**/.env", ".secrets.json", "**/.secrets.json",
            ".aws", "**/.aws/**", ".codex", "**/.codex/**", ".claude", "**/.claude/**",
            ".ruff_cache", "**/.ruff_cache/**", ".pytest_cache", "**/.pytest_cache/**",
            "*.log", "**/*.log", "competition/data/**", "competition/project/results/**",
        ])
    )


hopper = image_for("hopper")
blackwell = image_for("blackwell")


@app.function(image=hopper, volumes={ROOT: volume}, secrets=[secret], cpu=4, memory=16384, timeout=3600)
def prepare_data():
    import datasets  # noqa: PLC0415

    results = {}
    for name in ("a", "b"):
        path = ROOT / "final/b002" / f"run-{name}-{DATA_REVISION[:8]}"
        if path.exists():
            ds = datasets.load_from_disk(str(path))
        else:
            ds = datasets.load_dataset(REPO, f"b002-run-{name}", revision=DATA_REVISION)
            if {split: len(ds[split]) for split in ("train", "test")} != COUNTS[name]:
                raise ValueError(f"Unexpected Run {name.upper()} dataset sizes")
            ds.save_to_disk(str(path))
        counts = {split: len(ds[split]) for split in ("train", "test")}
        if counts != COUNTS[name]:
            raise ValueError(f"Unexpected Run {name.upper()} dataset sizes: {counts}")
        results[name] = {"path": str(path), "counts": counts}
    volume.commit()
    return results


@app.function(image=hopper, volumes={ROOT: volume}, cpu=4, memory=16384, timeout=7200)
def prepare_batch_remote(run):
    volume.reload()
    return pack_batch(run)


def pack_batch(run):
    """Save Run A rows with embedded clip bytes and 100 requests held out by hash."""
    import hashlib  # noqa: PLC0415

    import datasets  # noqa: PLC0415

    folder = ROOT / BATCH_RUNS[run]
    target = folder / "dataset"
    if (target / "dataset_dict.json").is_file():
        raise FileExistsError(f"{target} exists; a prepared batch is never rebuilt in place")
    rows = [json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines() if line.strip()]
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate row ids")
    held_out = set(sorted(ids, key=lambda x: hashlib.sha256(f"halo-{run}-split-v1:{x}".encode()).digest())[:HELD_OUT])
    features = datasets.Features({
        "id": datasets.Value("string"), "category": datasets.Value("string"), "messages": datasets.Value("string"),
        "tools": datasets.Value("string"), "audios": datasets.List(datasets.Value("binary")),
    })

    def generate(split):
        for row in rows:
            if (row["id"] in held_out) == (split == "test"):
                yield {
                    "id": row["id"], "category": row["category"],
                    "messages": json.dumps(row["messages"], ensure_ascii=False),
                    "tools": json.dumps(row["tools"], ensure_ascii=False),
                    "audios": [Path(item["path"]).read_bytes() for item in row["audios"]],
                }

    splits = {split: datasets.Dataset.from_generator(generate, gen_kwargs={"split": split}, features=features)
              for split in ("train", "test")}
    datasets.DatasetDict(splits).save_to_disk(str(target))
    counts = {split: len(part) for split, part in splits.items()}
    rows_sha256 = hashlib.sha256((folder / "rows.jsonl").read_bytes()).hexdigest()
    (folder / "batch.json").write_text(json.dumps({"counts": counts, "rows_sha256": rows_sha256}, indent=2) + "\n")
    volume.commit()
    return {"path": str(target), "counts": counts, "rows_sha256": rows_sha256}


@app.function(image=hopper, volumes={ROOT: volume}, cpu=4, memory=16384, timeout=7200)
def prepare_curve_data_remote():
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    from datasets import DatasetDict, load_from_disk  # noqa: PLC0415

    source = ROOT / "final/b002" / f"run-a-{DATA_REVISION[:8]}"
    dataset = load_from_disk(str(source))
    counts = {split: len(dataset[split]) for split in ("train", "test")}
    if counts != COUNTS["a"]:
        raise ValueError(f"Unexpected Run A source sizes: {counts}")
    if "id" not in dataset["train"].column_names:
        raise ValueError("Run A rows need IDs so nested subsets can be audited")

    shuffled = dataset["train"].shuffle(seed=CURVE_SELECTION_SEED)
    previous_ids: set[str] = set()
    manifest = {
        "source": str(source),
        "dataset_revision": DATA_REVISION,
        "selection": "one shuffled Run A training order; each smaller split is a prefix of the next",
        "selection_seed": CURVE_SELECTION_SEED,
        "train_sizes": {},
        "test_ids_sha256": hashlib.sha256("\n".join(dataset["test"]["id"]).encode()).hexdigest(),
    }
    for size in CURVE_SIZES:
        selected = shuffled.select(range(size))
        ids = selected["id"]
        current_ids = set(ids)
        if len(current_ids) != size or not previous_ids <= current_ids:
            raise RuntimeError(f"Run A {size}-example subset is not unique and nested")

        target = ROOT / "final/b002" / f"run-a-curve-{size}-seed-{CURVE_SELECTION_SEED}"
        if target.exists():
            saved = load_from_disk(str(target))
            if saved["train"]["id"] != ids or saved["test"]["id"] != dataset["test"]["id"]:
                raise ValueError(f"Existing curve dataset at {target} does not match this selection")
        else:
            DatasetDict({"train": selected, "test": dataset["test"]}).save_to_disk(str(target))

        manifest["train_sizes"][str(size)] = {
            "path": str(target),
            "rows": size,
            "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        }
        previous_ids = current_ids

    manifest_path = ROOT / "final/b002" / "run-a-curve-selection.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    volume.commit()
    return manifest


def train_remote(name, epochs, smoke, gpu, resume, learning_rate, lora_r, variant):
    import hashlib  # noqa: PLC0415
    import os  # noqa: PLC0415
    import runpy  # noqa: PLC0415
    import sys  # noqa: PLC0415
    import threading  # noqa: PLC0415
    import uuid  # noqa: PLC0415
    from datetime import UTC, datetime  # noqa: PLC0415

    import torch  # noqa: PLC0415
    import yaml  # noqa: PLC0415
    from transformers import TrainerCallback  # noqa: PLC0415

    sys.path.insert(0, "/work")
    from halo.trainers.sft import DistributedSFTTrainer  # noqa: PLC0415

    dataset_revision = DATA_REVISION
    if name in COUNTS:
        data = ROOT / "final/b002" / f"run-{name}-{DATA_REVISION[:8]}"
        train_examples = COUNTS[name]["train"]
        selection_seed = None
    elif name in CURVE_RUNS:
        train_examples = CURVE_RUNS[name]
        selection_seed = CURVE_SELECTION_SEED
        data = ROOT / "final/b002" / f"run-a-curve-{train_examples}-seed-{CURVE_SELECTION_SEED}"
    elif name in BATCH_RUNS:
        data = ROOT / BATCH_RUNS[name] / "dataset"
        batch = json.loads((data.parent / "batch.json").read_text())
        train_examples = batch["counts"]["train"]
        if name == FULL_RUN:
            dataset_revision = batch["rows_sha256"]
        selection_seed = None
    else:
        choices = ", ".join(("a", "b", *CURVE_RUNS, *BATCH_RUNS))
        raise ValueError(f"Choose one of {choices}")
    if smoke and resume:
        raise ValueError("The smoke check must start fresh")
    if not (data / "dataset_dict.json").is_file():
        raise FileNotFoundError(f"Missing {data}; run the prepare entrypoint first")
    os.chdir("/work")
    config_path_source = Path("competition/project/configs/e2b-tool-calling-audio-full.yaml")
    config = yaml.safe_load(config_path_source.read_text())
    if epochs is None:
        epochs = int(config["num_train_epochs"] if name in COUNTS or name in BATCH_RUNS else 1)
    if epochs < 1:
        raise ValueError("Choose at least one whole epoch")
    learning_rate = float(config["learning_rate"] if learning_rate is None else learning_rate)
    lora_r = int(config["lora_r"] if lora_r is None else lora_r)
    if lora_r < 1 or learning_rate <= 0:
        raise ValueError("learning_rate and lora_r must be positive")
    if not variant.replace("-", "").replace("_", "").isalnum():
        raise ValueError("variant must contain only letters, numbers, hyphens or underscores")
    sources = (
        Path("/work/competition/tools/modal_run_ab.py"),
        Path("/work/competition/project/configs/e2b-tool-calling-audio-full.yaml"),
    )
    code_hash = hashlib.sha256(b"".join(path.read_bytes() for path in sources)).hexdigest()
    proof_root = data.parent if name == FULL_RUN else ROOT / "final/b002"
    proof = proof_root / f"projector-smoke-{gpu.lower()}-r{lora_r}.json"
    if not smoke:
        if not proof.is_file():
            raise ValueError(f"Run a rank-{lora_r} smoke check on {gpu} first")
        saved = json.loads(proof.read_text())
        if (saved.get("code_sha256") != code_hash or saved.get("dataset_revision") != dataset_revision
                or saved.get("lora_r") != lora_r):
            raise ValueError("The launcher, config, dataset or LoRA rank changed since the smoke check; run it again")
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    if resume:
        checkpoint = Path(resume).resolve()
        root = (ROOT / "checkpoints").resolve()
        if (not checkpoint.is_relative_to(root) or not checkpoint.name.startswith("checkpoint-")
                or not checkpoint.parent.name.startswith(f"run-{name}-")
                or not (checkpoint / "trainer_state.json").is_file()
                or not (checkpoint / "adapter_model.safetensors").is_file()):
            raise ValueError("Resume requires a complete checkpoint for the same run under /mnt/halo/checkpoints")
        output = checkpoint.parent
    else:
        checkpoint = None
        run_label = f"{name}-{variant}" if variant != "base" else name
        output = ROOT / "checkpoints" / f"run-{run_label}-{'smoke-' if smoke else ''}{run_id}"
    work_dir = ROOT / "tmp" / f"run-{name}-{run_id}"
    work_dir.mkdir(parents=True)
    config.update({
        "dataset": [str(data)], "model_revision": BASE_REVISION, "output_dir": str(output),
        "lora_modules_to_save": ["embed_audio"], "num_train_epochs": epochs,
        "learning_rate": learning_rate, "lora_r": lora_r,
        "seed": TRAINING_SEED,
        "max_steps": 1 if smoke else -1, "warmup_steps": 0 if smoke else 5,
        "save_strategy": "steps", "save_steps": 1 if smoke else 100, "save_total_limit": 3,
        "eval_strategy": "no", "logging_steps": 1 if smoke else 10,
        "dataloader_num_workers": 0, "report_to": "none",
    })
    if checkpoint:
        previous = yaml.safe_load((output / "config.yaml").read_text())
        for key in ("dataset", "model_revision", "num_train_epochs", "gradient_accumulation_steps",
                    "learning_rate", "lora_r", "lora_alpha"):
            if previous.get(key) != config.get(key):
                raise ValueError(f"Cannot resume: {key} differs from the original run")
        config["resume_from_checkpoint"] = str(checkpoint)
    config_path = work_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    original = DistributedSFTTrainer.train
    audit = {}

    class SaveAtEpochEnd(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            control.should_save = True
            return control

    def checked_train(trainer, *args, **kwargs):
        names = [key for key, parameter in trainer.model.named_parameters() if parameter.requires_grad]
        projector = [key for key in names if "embed_audio" in key and "modules_to_save" in key]
        adapters = [key for key in names if "lora_" in key]
        unexpected = [key for key in adapters if "language_model" not in key]
        if not projector or not adapters or unexpected:
            raise RuntimeError(f"Trainable parameter check failed: projector={projector}, "
                               f"LoRA count={len(adapters)}, non-language LoRA={unexpected}")
        audit.update({"gpu": torch.cuda.get_device_name(), "projector": projector,
                      "lora_parameter_count": len(adapters), "dataset_revision": dataset_revision,
                      "train_examples": train_examples, "selection_seed": selection_seed,
                      "training_seed": TRAINING_SEED, "run_variant": variant,
                      "learning_rate": learning_rate, "lora_r": lora_r, "num_train_epochs": epochs,
                      "code_sha256": code_hash})
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.yaml").write_text(config_path.read_text())
        (output / "trainable-parameters.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit, indent=2), flush=True)  # noqa: T201
        before = {key: parameter.detach().cpu().clone() for key, parameter in trainer.model.named_parameters()
                  if smoke and key in projector}
        if not smoke:
            trainer.add_callback(SaveAtEpochEnd())
        result = original(trainer, *args, **kwargs)
        if smoke:
            after = dict(trainer.model.named_parameters())
            changed = [key for key, value in before.items() if not torch.equal(value, after[key].detach().cpu())]
            if not changed:
                raise RuntimeError("Smoke step completed, but no projector weight changed")
            audit["projector_changed"] = changed
        return result

    stop = threading.Event()

    def sync():
        while not stop.wait(120):
            volume.commit()

    worker = threading.Thread(target=sync, daemon=True)
    worker.start()
    DistributedSFTTrainer.train = checked_train
    try:
        sys.argv = ["scripts/training/sft.py", str(config_path)]
        runpy.run_path("scripts/training/sft.py", run_name="__main__")
        if not audit:
            raise RuntimeError("Trainer never passed the trainable-parameter check")
        checkpoints = sorted(
            (p for p in output.glob("checkpoint-*") if p.name.removeprefix("checkpoint-").isdigit()),
            key=lambda p: int(p.name.removeprefix("checkpoint-")),
        )
        if not checkpoints:
            raise RuntimeError("Training finished without a checkpoint")
        checkpoint = checkpoints[-1]
        from safetensors import safe_open  # noqa: PLC0415

        with safe_open(checkpoint / "adapter_model.safetensors", framework="pt", device="cpu") as tensors:
            keys = list(tensors.keys())
        if not any("embed_audio" in key for key in keys) or not any("lora_" in key for key in keys):
            raise RuntimeError("Checkpoint does not contain both the audio projector and LoRA weights")
        result = {"run": name, "smoke": smoke, "output": str(output), "checkpoint": str(checkpoint), **audit}
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        if smoke:
            audit["lora_r"] = lora_r
            proof.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)  # noqa: T201
        return result
    finally:
        DistributedSFTTrainer.train = original
        stop.set()
        worker.join()
        volume.commit()


@app.function(image=hopper, gpu="H100", volumes={ROOT: volume}, secrets=[secret], timeout=86400)
def train_hopper(name, epochs, smoke, gpu, resume, learning_rate, lora_r, variant):
    return train_remote(name, epochs, smoke, gpu, resume, learning_rate, lora_r, variant)


@app.function(image=blackwell, gpu="B200", volumes={ROOT: volume}, secrets=[secret], timeout=86400)
def train_blackwell(name, epochs, smoke, gpu, resume, learning_rate, lora_r, variant):
    return train_remote(name, epochs, smoke, gpu, resume, learning_rate, lora_r, variant)


@app.function(image=hopper, volumes={ROOT: volume}, secrets=[secret], cpu=8, memory=32768, timeout=3600)
def merge_remote(checkpoint):
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415
    import uuid  # noqa: PLC0415

    adapter = Path(checkpoint)
    if not adapter.is_relative_to(ROOT / "checkpoints") or not (adapter / "adapter_config.json").is_file():
        raise ValueError("Checkpoint must be a saved adapter under /mnt/halo/checkpoints")
    target = ROOT / "models" / f"{adapter.parent.name}-{adapter.name}-merged-{uuid.uuid4().hex[:8]}"
    try:
        subprocess.run([sys.executable, "scripts/after_training/merge_peft_adapters.py",
                        "--adapter_dir", str(adapter), "--output_dir", str(target), "--streaming",
                        "--base_revision", BASE_REVISION], cwd="/work", check=True)
        if not list(target.glob("model*.safetensors")) or not (target / "config.json").is_file():
            raise RuntimeError("Merged model files are missing")
        print(f"MERGED_CHECKPOINT={target}", flush=True)  # noqa: T201
        return str(target)
    finally:
        volume.commit()


@app.function(image=hopper, volumes={ROOT: volume}, secrets=[secret], cpu=4, memory=8192, timeout=7200)
def upload_remote(merged):
    from huggingface_hub import HfApi  # noqa: PLC0415

    path = Path(merged)
    if not path.is_relative_to(ROOT / "models") or not (path / "config.json").is_file():
        raise ValueError("Merged model must be under /mnt/halo/models and contain config.json")
    api = HfApi()
    if not api.repo_info(REPO, repo_type="dataset").private:
        raise ValueError("The team repository must be private")
    dest = f"checkpoints/{path.name}"
    commit = api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(path), path_in_repo=dest)
    return {"repository": REPO, "path": dest, "revision": commit.oid}


@app.function(image=hopper, volumes={ROOT: volume}, secrets=[secret], cpu=4, memory=8192, timeout=7200)
def download_remote(path, revision):
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    parts = Path(path)
    if parts.is_absolute() or len(parts.parts) != 2 or parts.parts[0] != "checkpoints" or ".." in parts.parts:
        raise ValueError("Path must be checkpoints/<folder> from the upload result")
    out = ROOT / "shared-models"
    snapshot_download(repo_id=REPO, repo_type="dataset", revision=revision,
                      allow_patterns=[f"{path}/*"], local_dir=str(out))
    model = out / path
    if not (model / "config.json").is_file() or not list(model.glob("model*.safetensors")):
        raise RuntimeError("Downloaded merged model is incomplete")
    volume.commit()
    return str(model)


@app.local_entrypoint()
def prepare():
    print(json.dumps(prepare_data.remote(), indent=2))  # noqa: T201


def validate_full_inputs(
    rows: Path, clips: Path, requests: Path, *, existing_b003: bool = False,
) -> None:
    """Require every v9 training request and every referenced audio file before uploading."""
    expected = {}
    for batch in FULL_BATCHES:
        with (requests / f"{batch}.jsonl").open() as handle:
            for row in map(json.loads, handle):
                if row["split"] == "train":
                    expected[row["id"]] = sum(turn["role"] == "user" for turn in row["turns"])

    seen = set()
    audio_root = ROOT / BATCH_RUNS[FULL_RUN] / "clips"
    local_root = clips.resolve()
    with rows.open() as handle:
        for row in map(json.loads, handle):
            row_id = row["id"]
            if row_id in seen or row_id not in expected:
                raise ValueError(f"Unexpected or duplicate full-set row: {row_id}")
            if len(row["audios"]) != expected[row_id]:
                raise ValueError(f"Incorrect number of audio clips for {row_id}")
            root = ROOT / BATCH_RUNS["b003"] / "clips" if existing_b003 and row_id.startswith("b003-") else audio_root
            disk_root = root.resolve() if root != audio_root else local_root
            for audio in row["audios"]:
                relative = Path(audio["path"]).relative_to(root)
                local = (disk_root / relative).resolve()
                if not local.is_relative_to(disk_root) or not local.is_file() or not local.stat().st_size:
                    raise ValueError(f"Missing or invalid clip for {row_id}: {relative}")
            seen.add(row_id)
    if missing := expected.keys() - seen:
        raise ValueError(f"Full set is missing {len(missing)} request rows, e.g. {min(missing)}")


@app.local_entrypoint()
def prepare_batch(run: str, rows: str, clips: str):
    """Send a batch's run A rows (assemble_rows.py, --audio-root /mnt/halo/<BATCH_RUNS folder>/clips) and their
    clips up, then save them as a dataset beside them."""
    folder = BATCH_RUNS[run]
    if run == FULL_RUN:
        validate_full_inputs(Path(rows), Path(clips), CHECKOUT / "competition/data")
    with volume.batch_upload() as upload:
        upload.put_file(rows, f"{folder}/rows.jsonl")
        upload.put_directory(clips, f"{folder}/clips")
    print(json.dumps(prepare_batch_remote.remote(run), indent=2))  # noqa: T201


full_data_image = hopper.add_local_dir(
    str(CHECKOUT / "competition/data/phrases"), "/full-inputs/phrases",
)
for source in (*FULL_BATCHES, "tools"):
    suffix = "json" if source == "tools" else "jsonl"
    filename = f"{source}.{suffix}"
    full_data_image = full_data_image.add_local_file(str(CHECKOUT / "competition/data" / filename),
                                                     f"/full-inputs/{filename}")


@app.function(image=full_data_image, volumes={ROOT: volume}, secrets=[secret], cpu=8, memory=32768, timeout=14400)
def prepare_full_remote(revision: str):
    """Fetch the six published batches directly into gnvr29 and reuse its existing b003."""
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415
    from huggingface_hub.utils import disable_progress_bars  # noqa: PLC0415

    disable_progress_bars()
    volume.reload()
    folder = ROOT / BATCH_RUNS[FULL_RUN]
    if (folder / "dataset/dataset_dict.json").is_file():
        raise FileExistsError(f"{folder}/dataset already exists")
    folder.mkdir(parents=True, exist_ok=True)
    source = Path("/full-inputs")
    batches = FULL_BATCHES[1:]
    info = HfApi().repo_info(REPO, repo_type="dataset", revision=revision)
    if not info.private or not info.sha:
        raise ValueError("Expected a pinned revision of the private training dataset")
    snapshot_download(
        REPO, repo_type="dataset", revision=info.sha, local_dir=folder,
        allow_patterns=[pattern for batch in batches for pattern in (
            f"clips/{batch}/*.wav", f"clips/{batch}/clips.jsonl", f"requests/{batch}.jsonl",
        )],
    )
    print(f"Fetched synthetic clips at {info.sha}", flush=True)  # noqa: T201
    for batch in batches:
        requests = source / f"{batch}.jsonl"
        if requests.read_bytes() != (folder / "requests" / requests.name).read_bytes():
            raise ValueError(f"Hub requests do not match the fork for {batch}")
        clip_dir = folder / "clips" / batch
        subprocess.run([
            sys.executable, "/work/competition/tools/assemble_rows.py",
            "--requests", str(requests), "--clips", str(clip_dir), "--audio-root", str(clip_dir),
            "--tools", str(source / "tools.json"), "--phrases", str(source / "phrases"),
            "--out", str(folder / f"{batch}-rows.jsonl"),
        ], check=True)
    row_files = [ROOT / BATCH_RUNS["b003"] / "rows.jsonl", *(folder / f"{b}-rows.jsonl" for b in batches)]
    rows = folder / "rows.jsonl"
    with rows.open("wb") as target:
        for path in row_files:
            with path.open("rb") as part:
                shutil.copyfileobj(part, target)
    validate_full_inputs(rows, folder / "clips", source, existing_b003=True)
    (folder / "sources.json").write_text(json.dumps({"hub_revision": info.sha, "batches": FULL_BATCHES}, indent=2))
    return pack_batch(FULL_RUN)


@app.local_entrypoint()
def prepare_full(revision: str):
    print(json.dumps(prepare_full_remote.remote(revision), indent=2))  # noqa: T201


@app.function(volumes={ROOT: volume}, cpu=0.125, memory=256, timeout=24 * 3600)
def run_full_remote():
    """Keep all four stages alive in one detached Modal function."""
    import time  # noqa: PLC0415

    folder = ROOT / BATCH_RUNS[FULL_RUN]
    result_path = folder / "full-run-result.json"
    batch_path = folder / "batch.json"
    deadline = time.monotonic() + 3 * 3600
    while True:
        volume.reload()
        if result_path.exists():
            raise FileExistsError(f"Full run already completed: {result_path}")
        if batch_path.is_file() and (folder / "dataset/dataset_dict.json").is_file():
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("Full-v9 preparation did not publish a dataset within 3 hours")
        time.sleep(30)
    batch = json.loads(batch_path.read_text())
    if batch["counts"] != {"train": 34900, "test": 100}:
        raise ValueError(f"Unexpected full-v9 split: {batch['counts']}")
    print(f"Verified full-v9 dataset: {batch}", flush=True)  # noqa: T201
    smoke = train_hopper.with_options(timeout=1200).remote(FULL_RUN, 2, True, "H100", "", 1e-4, 16, "base")
    print(f"One-step smoke passed: {smoke['checkpoint']}", flush=True)  # noqa: T201
    trained = train_hopper.with_options(timeout=17 * 3600).remote(FULL_RUN, 2, False, "H100", "", 1e-4, 16, "base")
    merged = merge_remote.remote(trained["checkpoint"])
    uploaded = upload_remote.remote(merged)
    result = {"smoke": smoke, "training": trained, "merged": merged, "uploaded": uploaded}
    volume.reload()
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.local_entrypoint()
def run_full():
    print(json.dumps(run_full_remote.remote(), indent=2))  # noqa: T201


@app.local_entrypoint()
def prepare_curve():
    print(json.dumps(prepare_curve_data_remote.remote(), indent=2))  # noqa: T201


@app.local_entrypoint()
def train(run: str, gpu: str, epochs: int | None = None, smoke: bool = False, resume: str = "",
          learning_rate: float | None = None, lora_r: int | None = None, variant: str = "base"):
    choices = {"H100": train_hopper, "H200": train_hopper, "B200": train_blackwell}
    gpu = gpu.upper()
    if gpu not in choices:
        raise ValueError(f"Choose one of {', '.join(choices)}")
    timeout = 3600 if run.lower() in CURVE_RUNS else 86400
    result = choices[gpu].with_options(gpu=gpu, timeout=timeout).remote(
        run.lower(), epochs, smoke, gpu, resume, learning_rate, lora_r, variant
    )
    print(json.dumps(result, indent=2))  # noqa: T201


@app.local_entrypoint()
def merge(checkpoint: str):
    print(merge_remote.remote(checkpoint))  # noqa: T201


@app.local_entrypoint()
def upload(merged: str):
    print(json.dumps(upload_remote.remote(merged), indent=2))  # noqa: T201


@app.local_entrypoint()
def download(path: str, revision: str, volume_name: str = "halo-clips"):
    target = modal.Volume.from_name(volume_name, create_if_missing=False, version=2)
    print(download_remote.with_options(volumes={ROOT: target}).remote(path, revision))  # noqa: T201
