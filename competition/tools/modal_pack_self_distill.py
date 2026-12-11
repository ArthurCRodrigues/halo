"""Build self-distillation DatasetDicts from finalized reading answers and WAV manifests.

A second voicing (``--second``) adds, for the batches it holds, one more training row per request spoken by
other voices, under the ID ``<request>-v2``; a request held out keeps its second voicing out of training too."""

import hashlib
import io
import json
import os
import sys
import tempfile
import wave
from pathlib import Path

import modal

ROOT = Path("/mnt/halo")
B002 = ROOT / "final/b002"
OUTPUT = ROOT / "final/self-distill-round2"
BATCHES = tuple(f"b{number:03d}" for number in range(3, 10))
COMPETITION = Path(__file__).resolve().parents[1]
DATA = Path("/work/data")
VOLUME = modal.Volume.from_name("halo-runs-v2", create_if_missing=False, version=2)
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .add_local_file(str(COMPETITION / "tools/assemble_rows.py"), "/work/tools/assemble_rows.py")
    .add_local_file(str(COMPETITION / "tools/request_prompt.py"), "/work/tools/request_prompt.py")
    .add_local_file(str(COMPETITION / "data/tools.json"), str(DATA / "tools.json"))
    .add_local_dir(str(COMPETITION / "data/phrases"), str(DATA / "phrases"))
)
for batch in BATCHES:
    for filename in (f"{batch}.jsonl", f"{batch}-reading-answers.jsonl"):
        IMAGE = IMAGE.add_local_file(str(COMPETITION / "data" / filename), str(DATA / filename))
APP = modal.App("halo-pack-self-distill", image=IMAGE)


def index_jsonl(path, key):
    items = {}
    for line in path.read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            row_key = key(item)
            if row_key in items:
                raise ValueError(f"{path}: duplicate key {row_key}")
            items[row_key] = item
    return items


def reading_batch(data, batch):
    request_path = data / f"{batch}.jsonl"
    answer_path = data / f"{batch}-reading-answers.jsonl"
    requests = index_jsonl(request_path, lambda row: row["id"])
    answers = index_jsonl(answer_path, lambda row: row["id"])
    if requests.keys() != answers.keys():
        raise ValueError(f"{batch}: reading answers must cover the exact request IDs")
    for row_id, answer in answers.items():
        matched = answer["matches_known"]
        if type(matched) is not bool or answer["teacher"] != "google/gemma-4-E2B-it":
            raise ValueError(f"{row_id}: expected a finalized base E2B reading answer")
        if matched and not (answer["answer"].get("tool_calls") or answer["answer"].get("text")):
            raise ValueError(f"{row_id}: accepted reading answer has no completion")
    return requests, answers, {
        "requests_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
        "answers_sha256": hashlib.sha256(answer_path.read_bytes()).hexdigest(),
    }


def clips(folder, *, clean=False):
    items = index_jsonl(folder / "clips.jsonl", lambda row: (row["id"], row["turn"]))
    result = {}
    for key, item in items.items():
        path = (folder / item["path"]).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file():
            raise ValueError(f"{key}: invalid clip path {path}")
        changed = bool(item.get("augmentation"))
        if clean and changed:
            raise ValueError(f"{key}: augmentation in clean clip manifest")
        result[key] = (path, changed)
    return result


def embed_wavs(row, originals, replacements):
    wavs = []
    for turn, original in enumerate(originals, 1):
        key = (row["id"], f"u{turn}")
        data = original if isinstance(original, bytes) else original.read_bytes()
        if key in replacements:
            path, changed = replacements[key]
            replacement = path.read_bytes()
            if changed != (replacement != data):
                raise ValueError(f"{key}: augmentation metadata disagrees with WAV bytes")
            data = replacement
        with wave.open(io.BytesIO(data)) as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000) or not wav.getnframes():
                raise ValueError(f"{key}: expected a nonempty 16 kHz PCM16 mono WAV")
        wavs.append(data)
    return {**row, "audios": wavs}


def save_dataset(target, features, train, test, metadata):
    from datasets import Dataset, DatasetDict  # noqa: PLC0415

    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging, tempfile.TemporaryDirectory() as cache:
        staged = Path(staging) / "dataset"
        splits = DatasetDict({
            split: Dataset.from_generator(generate, features=features, cache_dir=cache)
            for split, generate in (("train", train), ("test", test))
        })
        counts = {split: len(rows) for split, rows in splits.items()}
        if min(counts.values()) <= 0:
            raise ValueError(f"Empty split: {counts}")
        splits.save_to_disk(str(staged))
        audit = {**metadata, "splits": counts}
        (staged / "assembly-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        staged.rename(target)
    return audit


@APP.function(volumes={str(ROOT): VOLUME}, cpu=4, memory=8192, timeout=1800)
def smoke_remote():
    from datasets import load_from_disk  # noqa: PLC0415

    source = load_from_disk(str(B002 / "run-b-sd-calls-c611e187"))
    aug = clips(B002 / "run-b-c611e187-augmented-seed42")
    train = list(source["train"].select(range(32)))
    if not any(len(row["audios"]) > 1 for row in train):
        raise ValueError("Smoke needs a multi-turn row")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "smoke"
        result = save_dataset(
            target, source["train"].features,
            lambda: (embed_wavs(row, row["audios"], aug) for row in train),
            lambda: (embed_wavs(row, row["audios"], {}) for row in source["test"]),
            {},
        )
        saved = load_from_disk(str(target))
        changed = 0
        for split, originals in (("train", train), ("test", source["test"])):
            for row, original in zip(saved[split], originals, strict=True):
                if {**row, "audios": []} != {**original, "audios": []}:
                    raise ValueError(f"{split}: changed non-audio content for {row['id']}")
                for turn, (wav, clean) in enumerate(zip(row["audios"], original["audios"], strict=True), 1):
                    expected = aug[row["id"], f"u{turn}"][0].read_bytes() if split == "train" else clean
                    if wav != expected:
                        raise ValueError(f"{split}: wrong WAV for {row['id']} u{turn}")
                    changed += wav != clean
        if not changed:
            raise ValueError("No augmented WAVs in smoke output")
    return {**result, "changed_train_clips": changed, "test_clips_byte_identical": True}


def lexical_input(path: str) -> Path:
    # Lexical, not resolve(): Modal may mount the volume through a link that leads outside /mnt/halo.
    root = Path(os.path.normpath(path))
    if not root.is_relative_to(ROOT):
        raise ValueError("Use a folder on /mnt/halo")
    return root


@APP.function(volumes={str(ROOT): VOLUME}, cpu=4, memory=16384, timeout=7200)
def prepare_remote(inputs: str, version: str, augmented: bool, held_out: int, second: str = ""):
    from datasets import Features, List, Value  # noqa: PLC0415

    sys.path.insert(0, "/work/tools")
    from assemble_rows import assemble  # noqa: PLC0415

    root = lexical_input(inputs)
    if Path(version).name != version or version in {"", ".", ".."}:
        raise ValueError("Use a single output version name")
    sources = [(root, "", BATCHES)]
    if second:
        second_root = lexical_input(second)
        voiced = tuple(batch for batch in BATCHES if (second_root / batch).is_dir())
        if not voiced:
            raise ValueError(f"{second_root} holds no batch folder")
        sources.append((second_root, "-v2", voiced))
    target = OUTPUT / version
    if target.exists():
        raise FileExistsError(target)
    schemas = {entry["tool"]["function"]["name"]: entry["tool"]
               for entry in json.loads((DATA / "tools.json").read_text())["tools"]}
    lookups = {name for path in (DATA / "phrases").glob("*.json")
               for name, entry in json.loads(path.read_text()).get("tools", {}).items() if entry.get("returns")}
    features = Features({
        "id": Value("string"), "category": Value("string"), "messages": Value("string"), "tools": Value("string"),
        "audios": List(Value("binary")), "transcript": Value("string"), "answer_is_call": Value("bool"),
    })
    metadata = {"inputs": str(root), "second": second, "augmented": augmented, "batches": {}}
    candidates, replacements = {}, {}
    for source, suffix, batches in sources:
        for batch in batches:
            folder = source / batch
            requests, answers, hashes = reading_batch(DATA, batch)
            clean = clips(folder / "clips", clean=True)
            aug = clips(folder / "augmented") if augmented else {}
            if augmented and clean.keys() != aug.keys():
                raise ValueError(f"{batch}: clean and augmented manifests cover different turns")
            unmatched = missing = retained = 0
            for row_id, request in requests.items():
                answer = answers[row_id]
                if not answer["matches_known"]:
                    unmatched += 1
                    continue
                users = sum(turn["role"] == "user" for turn in request["turns"])
                keys = [(row_id, f"u{turn}") for turn in range(1, users + 1)]
                if not users or any(key not in clean for key in keys):
                    missing += 1
                    continue
                key = row_id + suffix
                if key in candidates:
                    raise ValueError(f"Duplicate request across batches: {key}")
                candidates[key] = (request, answer, [clean[clip][0] for clip in keys])
                replacements.update(((key, turn), aug[(row_id, turn)]) for _, turn in keys if (row_id, turn) in aug)
                retained += 1
            if not retained:
                raise ValueError(f"{batch}: no matched requests with complete audio")
            metadata["batches"][batch + suffix] = {
                "retained": retained, "unmatched": unmatched, "missing_audio": missing,
                **hashes,
                "clip_manifest_sha256": hashlib.sha256((folder / "clips/clips.jsonl").read_bytes()).hexdigest(),
            }
            if augmented:
                metadata["batches"][batch + suffix]["augmented_manifest_sha256"] = hashlib.sha256(
                    (folder / "augmented/clips.jsonl").read_bytes()
                ).hexdigest()
    # The holdout is drawn from first voicings only, so it is the same with or without a second voicing.
    firsts = [key for key, (request, _, _) in candidates.items() if key == request["id"]]
    if not 0 < held_out < len(firsts):
        raise ValueError(f"Invalid holdout size {held_out} for {len(firsts)} retained rows")
    ranked = sorted(firsts, key=lambda key: hashlib.sha256(f"halo-self-distill-round2-v1:{key}".encode()).digest())
    test = set(ranked[:held_out])
    metadata["held_out_ids"] = sorted(test)
    dropped = {key for key, (request, _, _) in candidates.items() if key != request["id"] and request["id"] in test}
    metadata["second_voicings_dropped_with_holdout"] = len(dropped)
    if augmented and not any(changed for (key, _), (_, changed) in replacements.items() if key not in test):
        raise ValueError("The training split has no augmented clips")

    def generate(split):
        for key, (request, answer, paths) in candidates.items():
            if key in dropped or (key in test) != (split == "test"):
                continue
            mapping = {(request["id"], f"u{turn}"): path.name for turn, path in enumerate(paths, 1)}
            row, _ = assemble(request, mapping, "", schemas, lookups, answer)
            row["id"] = key
            call = bool(answer["answer"].get("tool_calls"))
            written = (json.dumps(turn["written"], ensure_ascii=False)
                       for turn in request["turns"] if turn["role"] == "user")
            row.update(
                messages=json.dumps(row["messages"], ensure_ascii=False),
                tools=json.dumps(row["tools"], ensure_ascii=False),
                transcript=" / ".join(written) if call else "",
                answer_is_call=call,
            )
            yield embed_wavs(row, paths, replacements if split == "train" else {})

    result = save_dataset(target, features, lambda: generate("train"), lambda: generate("test"), metadata)
    VOLUME.commit()
    return {"path": str(target), **result}


@APP.local_entrypoint()
def smoke():
    print(json.dumps(smoke_remote.remote(), indent=2))  # noqa: T201


@APP.local_entrypoint()
def check_answers():
    counts = {}
    for batch in BATCHES:
        requests, answers, _ = reading_batch(COMPETITION / "data", batch)
        counts[batch] = {"requests": len(requests), "matched": sum(row["matches_known"] for row in answers.values())}
    print(json.dumps(counts, indent=2))  # noqa: T201


@APP.local_entrypoint()
def prepare(inputs: str, version: str, augmented: bool = False, held_out: int = 100, second: str = ""):
    print(json.dumps(prepare_remote.remote(inputs, version, augmented, held_out, second), indent=2))  # noqa: T201
