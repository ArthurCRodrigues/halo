"""Restore a private team checkpoint to a Modal volume."""

import json
import os
from pathlib import Path

import modal

ROOT = Path("/mnt/halo")
REPO = "ArthurCRodrigues/halo-spoken-tool-calls"
VOLUME_NAME = os.environ.get("HALO_VOLUME", "halo-clips")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False, version=2)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).env(
    {"HF_HOME": "/mnt/halo/hf"}
)
app = modal.App("halo-restore-checkpoint", image=image)


@app.function(volumes={ROOT: volume}, secrets=[modal.Secret.from_name("huggingface")], cpu=4, memory=8192, timeout=7200)
def restore_remote(path: str, revision: str) -> str:
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415

    parts = Path(path)
    if parts.is_absolute() or len(parts.parts) != 2 or parts.parts[0] != "checkpoints" or ".." in parts.parts:
        raise ValueError("Path must be checkpoints/<folder> from the upload result")
    if not HfApi().repo_info(REPO, repo_type="dataset", revision=revision).private:
        raise ValueError("The team repository must be private")
    destination = ROOT / "shared-models"
    snapshot_download(repo_id=REPO, repo_type="dataset", revision=revision,
                      allow_patterns=[f"{path}/*"], local_dir=str(destination))
    model = destination / path
    index_file = model / "model.safetensors.index.json"
    if not (model / "config.json").is_file():
        raise RuntimeError(f"Missing model config in {model}")
    # A model small enough for one file, as E2B's release, has no index.
    shards = set(json.loads(index_file.read_text()).get("weight_map", {}).values()) if index_file.is_file() else {
        "model.safetensors"}
    if not shards or any(not (model / shard).is_file() for shard in shards):
        raise RuntimeError(f"Missing model weight files in {model}")
    volume.commit()
    return str(model)


@app.local_entrypoint()
def restore(path: str, revision: str):
    print(restore_remote.remote(path, revision))  # noqa: T201
