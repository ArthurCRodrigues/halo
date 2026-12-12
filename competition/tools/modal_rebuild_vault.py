"""Rebuild the j4-vault source corpus in empty scratch and check it against the published revision."""

import hashlib
import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

COMPETITION = Path(__file__).resolve().parents[1]
REPO = "ArthurCRodrigues/halo-spoken-tool-calls"
REVISION = "668a627dac4f310f965f675969dbfede8be11a6b"
BATCHES = tuple(f"b{number:03d}" for number in range(3, 10))
SOURCE = Path("/clips/runs")
volume = modal.Volume.from_name("halo-clips", create_if_missing=False, version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")
for filename in ("generate_requests.py", "request_values.py"):
    image = image.add_local_file(str(COMPETITION / "tools" / filename), f"/inputs/tools/{filename}")
for filename in ("tools.json", "batches.jsonl"):
    image = image.add_local_file(str(COMPETITION / "data" / filename), f"/inputs/data/{filename}")
image = image.add_local_dir(str(COMPETITION / "data" / "phrases"), "/inputs/data/phrases")
app = modal.App("halo-rebuild-vault", image=image)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_requests(batch, target):
    import subprocess  # noqa: PLC0415

    record = next(row for row in read_jsonl(Path("/inputs/data/batches.jsonl")) if row["batch"] == batch)
    target.parent.mkdir(parents=True)
    actual = subprocess.check_output(
        [
            sys.executable, "/inputs/tools/generate_requests.py",
            "--batch", batch, "--seed", str(record["seed"]), "--train", str(record["counts"]["train"]),
            "--out", str(target), "--mix", ",".join(f"{k}={v}" for k, v in record["mix"].items()),
        ],
        text=True,
    )
    regenerated = json.loads(actual)
    for key in ("rows", "generator_version", "data_sha256", "rows_sha256"):
        if regenerated[key] != record[key]:
            raise ValueError(f"{batch}: regenerated {key} differs from the batch manifest")
    return read_jsonl(target)


def clip_sources(batch, target):
    if batch == "b003":
        for run, prefix in (("b003-kokoro", target), ("b003-remake", target / "remake")):
            original = SOURCE / run / "clips"
            yield prefix, original, {p.name: p.name for p in original.glob("check*.json")}
        return
    parts = sorted(SOURCE.glob(f"{batch}-part[0-9][0-9]-qwen24-augmented"))
    if len(parts) != 8:
        raise ValueError(f"{batch}: expected eight archived source parts, found {len(parts)}")
    for part in parts:
        number = part.name.split("-part")[1][:2]
        yield target, part / "clips", {"check.json": f"part{number}.json"}


def rebuild_clips(batch, target, rows):
    manifests = {}
    copies = []
    expected = {
        f"{row['id']}-u{index}.wav"
        for row in rows
        for index in range(1, 1 + sum(turn["role"] == "user" for turn in row["turns"]))
    }
    for prefix, source, reports in clip_sources(batch, target):
        (prefix / "checks").mkdir(parents=True, exist_ok=True)
        manifest = source / "clips.jsonl"
        listing = manifests.setdefault(prefix, {})
        for clip in read_jsonl(manifest):
            name = clip["path"]
            if name not in expected or name in listing:
                raise ValueError(f"{batch}: unexpected or duplicate clip {name}")
            listing[name] = clip
            copies.append((source / name, prefix / name))
        for original, published in reports.items():
            copies.append((source / original, prefix / "checks" / published))
        if batch == "b003":
            copies.append((manifest, prefix / "clips.jsonl"))
    if set(manifests[target]) != expected:
        raise ValueError(f"{batch}: {len(expected - set(manifests[target]))} missing base clips")
    if batch != "b003":
        listing = manifests[target]
        (target / "clips.jsonl").write_text("".join(json.dumps(listing[name]) + "\n" for name in sorted(listing)))
    with ThreadPoolExecutor(max_workers=16) as pool:
        for _ in pool.map(lambda pair: shutil.copyfile(*pair), copies):
            pass
    return len(expected), len(manifests.get(target / "remake", {}))


def verify_files(stage, published):
    local = {str(path.relative_to(stage)): path for path in stage.rglob("*") if path.is_file()}
    if local.keys() != published.keys():
        raise ValueError(f"File set differs: {len(published.keys() - local.keys())} missing, "
                         f"{len(local.keys() - published.keys())} extra")

    def verify(item):
        name, path = item
        remote = published[name]
        if path.stat().st_size != remote.size:
            raise ValueError(f"{name}: size differs")
        with path.open("rb") as reader:
            if remote.lfs:
                digest = hashlib.file_digest(reader, "sha256").hexdigest()
                expected = remote.lfs.sha256
            else:
                git_blob = hashlib.sha1(f"blob {remote.size}\0".encode(), usedforsecurity=False)
                digest = hashlib.file_digest(reader, lambda: git_blob).hexdigest()
                expected = remote.blob_id
        if digest != expected:
            raise ValueError(f"{name}: content hash differs")
        return remote.size

    with ThreadPoolExecutor(max_workers=16) as pool:
        return len(local), sum(pool.map(verify, sorted(local.items())))


@app.function(volumes={"/clips": volume}, secrets=[modal.Secret.from_name("huggingface")],
              cpu=2, memory=4096, timeout=3600, max_containers=3)
def rebuild_batch(batch: str) -> dict:
    from huggingface_hub import HfApi, RepoFile  # noqa: PLC0415

    api = HfApi()
    info = api.repo_info(REPO, repo_type="dataset", revision=REVISION)
    if not info.private or info.sha != REVISION:
        raise ValueError("Expected the pinned private vault revision")
    volume.reload()
    request = f"requests/{batch}.jsonl"
    folder = f"clips/{batch}"
    published = {
        item.path: item
        for item in api.list_repo_tree(REPO, path_in_repo=folder, repo_type="dataset",
                                       revision=REVISION, recursive=True)
        if isinstance(item, RepoFile)
    }
    request_info, = api.get_paths_info(REPO, [request], repo_type="dataset", revision=REVISION)
    published[request] = request_info
    with tempfile.TemporaryDirectory() as scratch:
        stage = Path(scratch)
        rows = build_requests(batch, stage / request)
        wavs, remakes = rebuild_clips(batch, stage / folder, rows)
        files, size = verify_files(stage, published)
    result = {"batch": batch, "requests": len(rows), "wavs": wavs, "remakes": remakes, "files": files, "bytes": size}
    print(json.dumps(result), flush=True)  # noqa: T201
    return result


@app.local_entrypoint()
def main(report: str, batch: str = ""):
    if batch and batch not in BATCHES:
        raise ValueError(f"Unknown vault batch {batch!r}")
    selected = (batch,) if batch else BATCHES
    results = list(rebuild_batch.map(selected))
    path = Path(report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"repo": REPO, "revision": REVISION, "batches": results}, indent=2) + "\n")
    print(f"Verified {sum(row['files'] for row in results)} files against {REVISION}. Report: {path}")  # noqa: T201
