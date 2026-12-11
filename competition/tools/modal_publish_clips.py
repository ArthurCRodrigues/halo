"""Cut a batch into synthesis parts, and publish a synthesized batch to the team's private dataset repository.

    uv run --with modal python competition/tools/modal_publish_clips.py split competition/data/b005.jsonl <dir>
    modal run --profile <the speech workspace> competition/tools/modal_publish_clips.py \
        --batch b005 --requests competition/data/b005.jsonl

``split`` writes <dir>/<batch>-partNN.jsonl: consecutive requests, each part holding at most 840 user turns,
the size that one L4 synthesizes in about 40 minutes. modal_synthesize.py::synthesize_shards and
::validate_shards take that folder. The publish step joins the batch's augmented parts on the volume halo-clips
(runs/<batch>-partNN-qwen24-augmented/clips) into clips/<batch>/ in the repository, flat like clips/b002: the
WAV files, one clips.jsonl and each part's recognizer report as checks/partNN.json, with requests/<batch>.jsonl
beside it. It refuses a batch whose clips do not match its requests one for one.
Pass ``--suffix cvpt-qwen24`` to publish Qwen3 parts made with Portuguese Common Voice references.
"""

import json
import shutil
import sys
from pathlib import Path

import modal

ROOT = "/clips"
REPO = "ArthurCRodrigues/halo-spoken-tool-calls"
PART_TURNS = 840

volume = modal.Volume.from_name("halo-clips", create_if_missing=True, version=2)
app = modal.App("halo-publish-clips")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=0.30")


def user_turns(row: dict) -> int:
    return sum(turn["role"] == "user" for turn in row["turns"])


def split(requests: Path, out: Path) -> list[int]:
    """Write the batch's parts and return the user turns in each."""
    lines = [line for line in requests.read_text().splitlines() if line.strip()]
    parts, turns = [[]], [0]
    for line in lines:
        count = user_turns(json.loads(line))
        if turns[-1] + count > PART_TURNS:
            parts.append([])
            turns.append(0)
        parts[-1].append(line)
        turns[-1] += count
    out.mkdir(parents=True, exist_ok=True)
    for number, part in enumerate(parts, 1):
        (out / f"{requests.stem}-part{number:02d}.jsonl").write_text("".join(line + "\n" for line in part))
    return turns


@app.function(
    image=image,
    volumes={ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=7200,
    cpu=4,
    memory=8192,
)
def publish(batch: str, requests: str, suffix: str = "qwen24") -> dict:
    from huggingface_hub import HfApi  # noqa: PLC0415

    if suffix not in ("qwen24", "cvpt-qwen24"):
        raise ValueError(f"Unsupported Qwen3 run suffix: {suffix!r}")
    volume.reload()
    rows = [json.loads(line) for line in requests.splitlines() if line.strip()]
    expected = {f"{row['id']}-u{index}.wav" for row in rows for index in range(1, user_turns(row) + 1)}
    parts = sorted(Path(ROOT, "runs").glob(f"{batch}-part[0-9][0-9]-{suffix}-augmented"))
    stage = Path("/tmp/stage")
    out = stage / "clips" / batch
    (out / "checks").mkdir(parents=True)
    listing, seen = [], set()
    for part in parts:
        number = part.name.split("-part")[1][:2]
        for clip in map(json.loads, (part / "clips" / "clips.jsonl").read_text().splitlines()):
            if clip["path"] in seen:
                raise ValueError(f"{clip['path']} appears in two parts")
            seen.add(clip["path"])
            shutil.copyfile(part / "clips" / clip["path"], out / clip["path"])
            listing.append(clip)
        shutil.copyfile(part / "clips" / "check.json", out / "checks" / f"part{number}.json")
    if seen != expected:
        raise ValueError(f"{batch}: {len(expected - seen)} clips missing, {len(seen - expected)} extra")
    listing.sort(key=lambda clip: clip["path"])
    (out / "clips.jsonl").write_text("".join(json.dumps(clip) + "\n" for clip in listing))
    (stage / "requests").mkdir()
    (stage / "requests" / f"{batch}.jsonl").write_text(requests)
    message = f"Add {batch}: {len(listing)} Qwen3-TTS clips with light noise, from the volume halo-clips"
    commit = HfApi().upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(stage), commit_message=message)
    return {"batch": batch, "parts": len(parts), "clips": len(listing), "commit": commit.oid}


@app.local_entrypoint()
def main(batch: str, requests: str, suffix: str = "qwen24"):
    print(publish.remote(batch, Path(requests).read_text(), suffix))  # noqa: T201


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "split":
    print(split(Path(sys.argv[2]), Path(sys.argv[3])))  # noqa: T201
