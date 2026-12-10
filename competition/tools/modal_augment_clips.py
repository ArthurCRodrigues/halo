"""Augment the embedded b002 Run B training WAVs on its Modal volume."""

import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import modal

ROOT = Path("/mnt/halo")
SOURCE = ROOT / "final/b002/run-b-c611e187"
SCRIPT = Path(__file__).with_name("augment_clips.py")
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .add_local_file(str(SCRIPT), "/work/augment_clips.py")
)
VOLUME = modal.Volume.from_name("halo-runs-v2", create_if_missing=False, version=2)
APP = modal.App("halo-b002-augment", image=IMAGE)


@APP.function(volumes={str(ROOT): VOLUME}, cpu=4, memory=8192, timeout=1800)
def augment_remote() -> dict:
    from datasets import load_from_disk  # noqa: PLC0415

    target = ROOT / "final/b002/run-b-c611e187-augmented-seed42"
    if target.exists():
        raise FileExistsError(target)
    rows = load_from_disk(str(SOURCE))["train"]
    if len(rows) != 3695:
        raise ValueError(f"Expected 3695 training rows, got {len(rows)}")
    with tempfile.TemporaryDirectory() as scratch, tempfile.TemporaryDirectory(dir=target.parent) as staging:
        original = Path(scratch)
        phrases = {}
        with (original / "clips.jsonl").open("w") as manifest:
            for row in rows:
                for turn, wav in enumerate(row["audios"], start=1):
                    name = f"{row['id']}-u{turn}.wav"
                    with (original / name).open("xb") as clip:
                        clip.write(wav)
                    manifest.write(json.dumps({"id": row["id"], "turn": f"u{turn}", "path": name}) + "\n")
        stage = Path(staging) / "clips"
        subprocess.run(
            [sys.executable, "/work/augment_clips.py", str(original), "--out", str(stage), "--seed", "42"],
            check=True,
        )
        counts = Counter()
        preview = stage / "preview"
        preview.mkdir()
        for line in (stage / "clips.jsonl").read_text().splitlines():
            item = json.loads(line)
            effect = item.get("augmentation", {}).get("effect", "clean")
            counts[effect] += 1
            if effect != "clean" and effect not in phrases:
                phrases[effect] = item["path"]
                shutil.copyfile(original / item["path"], preview / f"{effect}-original.wav")
                shutil.copyfile(stage / item["path"], preview / f"{effect}-augmented.wav")
        if set(phrases) != {"noise", "speed", "room", "phone"}:
            raise RuntimeError(f"Missing preview effects: {counts}")
        stage.rename(target)
    VOLUME.commit()
    return {"path": str(target), "rows": len(rows), "clips": dict(counts), "preview_sources": phrases}


@APP.local_entrypoint()
def main() -> None:
    print(json.dumps(augment_remote.remote(), indent=2))  # noqa: T201
