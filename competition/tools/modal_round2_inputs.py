"""Move round two's clips from the speech workspace to the training workspace, through the team's private repository.

    modal run --profile <the speech workspace> competition/tools/modal_round2_inputs.py::publish
    ROUND2_STEP=fetch modal run --profile <the training workspace> competition/tools/modal_round2_inputs.py::fetch \
        --revision <commit>

``publish`` reads each batch's synthesized parts on the volume halo-clips: the Common Voice Portuguese voices for
the batches in PORTUGUESE, the LibriTTS-R voices for the rest. It keeps the requests whose reading answer matches
the known answer and whose values the recognizer heard in the augmented clips, and uploads one archive per
batch to round2-inputs/ in the repository: reading-answers.jsonl, clips/ (clean) and augmented/, the layout
modal_pack_self_distill.py::prepare reads. ``fetch`` unpacks the archives into final/round2-inputs on halo-runs-v2.
Emails are exempt from the recognizer's test: it misses 65% of them in b004, mostly by writing a spelled name its own
way or mishearing a made-up domain while the clip says it right, against 0 to 3% for codes, phones, digits and
spelled names. Each workspace holds only its own volume, so ROUND2_STEP names the step and with it the volume to mount.

Round three's second voicing goes the same way with ``--voices cvmulti``: the parts voiced by Common Voice speakers
of several languages, into round3-inputs/ in the repository and final/round3-inputs on the volume.
"""

import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import modal

REPO = "ArthurCRodrigues/halo-spoken-tool-calls"
BATCHES = tuple(f"b{number:03d}" for number in range(3, 10))
PORTUGUESE = ("b003", "b008", "b009")
# The repository folder, and the volume folder, of each voicing: "" is round two's.
INPUTS = {"": "round2-inputs", "cvmulti": "round3-inputs"}
DATA = Path(__file__).resolve().parents[1] / "data"

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=0.30")
for batch in BATCHES:
    image = image.add_local_file(str(DATA / f"{batch}-reading-answers.jsonl"), f"/answers/{batch}.jsonl")
app = modal.App("halo-round2-inputs", image=image)
secrets = [modal.Secret.from_name("huggingface")]
VOLUMES = {"publish": ("halo-clips", "/clips"), "fetch": ("halo-runs-v2", "/mnt/halo")}
volume_name, mount = VOLUMES[os.environ.get("ROUND2_STEP", "publish")]
volume = modal.Volume.from_name(volume_name, version=2)


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def pack(batch: str, root: Path, answers: Path, out: Path, voices: str = "", excluded: tuple = ()) -> dict:
    """Write one batch's archive to ``out`` and return its counts, from the parts on the speech volume.
    ``excluded`` holds request ids a review of the clips left out."""
    default = "cvpt-qwen24" if batch in PORTUGUESE else "qwen24"
    suffix = f"{voices}-qwen24" if voices else default
    parts = sorted(root.glob(f"{batch}-part[0-9][0-9]-{suffix}"))
    if not parts:
        raise ValueError(f"{batch}: no parts named {batch}-partNN-{suffix}")
    matched = {answer["id"] for answer in lines(answers) if answer["matches_known"]}
    clean, augmented, missed, incomplete = {}, {}, set(), set()
    for part in parts:
        twin = part.with_name(f"{part.name}-augmented") / "clips"
        report = json.loads((twin / "check.json").read_text())
        missed |= {value["id"] for value in report["values_missed"] if value["kind"] != "email"}
        # A turn the synthesizer left out (over 30 s after three tries) leaves its request incomplete.
        incomplete |= {path.rsplit("-u", 1)[0] for path in report["missing_clips"]}
        for folder, listing in ((part / "clips", clean), (twin, augmented)):
            for clip in lines(folder / "clips.jsonl"):
                key = (clip["id"], clip["turn"])
                if key in listing:
                    raise ValueError(f"{batch}: {key} appears in two parts")
                listing[key] = (folder, clip)
    if clean.keys() != augmented.keys():
        raise ValueError(f"{batch}: clean and augmented parts cover different turns")
    reviewed_out = {row_id for row_id, _ in clean} & set(excluded)
    kept = {row_id for row_id, _ in clean} & matched - missed - incomplete - reviewed_out
    with tarfile.open(out, mode="w") as archive:
        archive.add(answers, f"{batch}/reading-answers.jsonl")
        for kind, listing in (("clips", clean), ("augmented", augmented)):
            chosen = sorted(key for key in listing if key[0] in kept)
            manifest = "".join(json.dumps(listing[key][1]) + "\n" for key in chosen).encode()
            info = tarfile.TarInfo(f"{batch}/{kind}/clips.jsonl")
            info.size = len(manifest)
            archive.addfile(info, io.BytesIO(manifest))
            for key in chosen:
                folder, clip = listing[key]
                archive.add(folder / clip["path"], f"{batch}/{kind}/{clip['path']}")
    counts = {
        "parts": len(parts), "voices": suffix, "requests_with_clips": len({row_id for row_id, _ in clean}),
        "matched": len(matched), "recognizer_missed": len(missed), "incomplete": len(incomplete), "excluded_by_review": len(reviewed_out), "kept_requests": len(kept),
        "kept_turns": sum(row_id in kept for row_id, _ in clean),
        "changed_by_augmentation": sum(bool(augmented[key][1].get("augmentation")) for key in augmented if key[0] in kept),
    }
    return counts


@app.function(
    volumes={mount: volume}, secrets=secrets,
    cpu=4, memory=16384, timeout=7200,
)
def publish_batch(batch: str, voices: str = "", excluded: tuple = ()) -> dict:
    from huggingface_hub import HfApi  # noqa: PLC0415

    path = Path(f"/tmp/{batch}.tar")
    counts = pack(batch, Path("/clips/runs"), Path(f"/answers/{batch}.jsonl"), path, voices, tuple(excluded))
    digest = sha256_of(path)
    commit = HfApi().upload_file(
        path_or_fileobj=str(path), path_in_repo=f"{INPUTS[voices]}/{batch}.tar", repo_id=REPO, repo_type="dataset",
        commit_message=f"{INPUTS[voices]}, {batch}: {counts['kept_requests']} requests, {counts['voices']} voices",
    )
    return {"batch": batch, "inputs": INPUTS[voices], "sha256": digest, "bytes": path.stat().st_size,
            "commit": commit.oid, **counts}


@app.function(
    volumes={mount: volume}, secrets=secrets,
    cpu=4, memory=16384, timeout=7200,
)
def fetch_batch(batch: str, revision: str, sha256: str, inputs: str = INPUTS[""]) -> dict:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    if inputs not in INPUTS.values():
        raise ValueError(f"Unknown inputs folder {inputs}")
    path = hf_hub_download(REPO, f"{inputs}/{batch}.tar", repo_type="dataset", revision=revision)
    digest = sha256_of(Path(path))
    if sha256 and digest != sha256:
        raise ValueError(f"{batch}: archive sha256 {digest} is not the published {sha256}")
    target = Path("/mnt/halo/final") / inputs
    if (target / batch).exists():
        raise FileExistsError(target / batch)
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path) as archive:
        archive.extractall(target, filter="data")
    volume.commit()
    return {"batch": batch, "sha256": digest, "files": sum(1 for _ in (target / batch).rglob("*") if _.is_file())}


@app.local_entrypoint()
def publish(batches: str = ",".join(BATCHES), voices: str = "", exclude: str = ""):
    """``exclude`` is a JSON file whose ``requests`` list holds request ids a review of the clips left out."""
    if voices not in INPUTS:
        raise ValueError(f"--voices is one of {sorted(INPUTS)}")
    chosen = batches.split(",")
    excluded = tuple(json.loads(Path(exclude).read_text())["requests"]) if exclude else ()
    results = list(publish_batch.starmap([(batch, voices, excluded) for batch in chosen]))
    Path(f"{INPUTS[voices]}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))  # noqa: T201


@app.local_entrypoint()
def fetch(revision: str, published: str = "round2-inputs.json"):
    """Each archive must match the sha256 ``publish`` recorded, at a commit at or after the last upload."""
    results = json.loads(Path(published).read_text())
    calls = [(result["batch"], revision, result["sha256"], result.get("inputs", INPUTS[""])) for result in results]
    print(json.dumps(list(fetch_batch.starmap(calls)), indent=1))  # noqa: T201
