"""Copy the submitted checkpoint from the team's data repository into its own model repository, with its card.

    modal run competition/tools/modal_publish_model.py

The model repository is created private; making it public is a separate, deliberate step on Hugging Face.
"""

import json
from pathlib import Path

import modal

SOURCE = "ArthurCRodrigues/halo-spoken-tool-calls"
SOURCE_REVISION = "88417fac578e7730222eaf3cb996377ca4daf538"
SOURCE_PATH = "checkpoints/sd2-bridge-beta1-lr0.0001-full-20261211T185105Z-19f597a4-served"
TARGET = "ArthurCRodrigues/gemma-4-E2B-it-spoken-tool-calls"
CARD = Path(__file__).resolve().parents[1] / "project" / "model-card.md"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.34")
    .add_local_file(str(CARD), "/inputs/README.md")
)
app = modal.App("halo-publish-model", image=image)


@app.function(secrets=[modal.Secret.from_name("huggingface")], cpu=4, memory=16384, timeout=7200)
def publish_remote() -> dict:
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415 - installed in the image only

    api = HfApi()
    if not api.repo_info(SOURCE, repo_type="dataset").private:
        raise ValueError(f"{SOURCE} must still be private")
    folder = Path(
        snapshot_download(
            SOURCE,
            repo_type="dataset",
            revision=SOURCE_REVISION,
            allow_patterns=[f"{SOURCE_PATH}/*"],
            local_dir="/tmp/source",
        )
    )
    model = folder / SOURCE_PATH
    if not (model / "config.json").is_file():
        raise FileNotFoundError(f"no config.json under {SOURCE_PATH} at {SOURCE_REVISION}")
    (model / "README.md").write_bytes(Path("/inputs/README.md").read_bytes())
    api.create_repo(TARGET, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(TARGET).private:
        raise ValueError(f"{TARGET} is public: this script only writes to a private repository")
    commit = api.upload_folder(
        repo_id=TARGET,
        folder_path=str(model),
        commit_message=f"Round-three bridge from {SOURCE}@{SOURCE_REVISION[:8]}",
    )
    files = sorted(path.name for path in model.iterdir())
    return {"repository": TARGET, "revision": commit.oid, "source": f"{SOURCE}@{SOURCE_REVISION}", "files": files}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(publish_remote.remote(), indent=2))  # noqa: T201
