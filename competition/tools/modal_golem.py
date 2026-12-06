"""Run the g1-golem row smoke test on the team's Halo Modal volume.

From the halo-private checkout root, after ``modal setup``:

    modal run competition/tools/modal_golem.py::prepare_fixture
    modal run competition/tools/modal_golem.py::main

``prepare_fixture`` downloads two public FLEURS speech clips and stores a deliberately small,
structural tool-calling-audio DatasetDict on the team's Modal volume. The main entrypoint then
uses one row, performs two SFT steps, and writes decoded-row and loss-mask evidence into the
private checkout. This fixture is for the Golem integration test, never a training-set substitute.
"""

from __future__ import annotations

import os

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import uuid
from datetime import UTC, datetime
from pathlib import Path

import modal

try:
    CHECKOUT = Path(__file__).resolve().parents[2]
except IndexError:  # Modal imports the submitted entrypoint from /root.
    CHECKOUT = Path("/work")
ROOT = "/mnt/halo"
DATASET_PATH = f"{ROOT}/tool-calling/splits"
CONFIG_PATH = "competition/project/configs/e2b-tool-calling-audio-pilot.yaml"
EVIDENCE_PATH = CHECKOUT / "competition/project/results/training-tests/g1-golem-decoded-row.txt"

volume = modal.Volume.from_name("halo-runs-v2", create_if_missing=False, version=2)
fixture_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "datasets", "numpy", "pyarrow", "soundfile"
)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/work",
            "HF_HOME": f"{ROOT}/hf",
            "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets",
            "TMPDIR": f"{ROOT}/tmp",
            "HALO_DATA_ROOT": ROOT,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        str(CHECKOUT),
        remote_path="/work",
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
app = modal.App("halo-golem-smoke")


@app.function(image=fixture_image, volumes={ROOT: volume}, cpu=2, memory=4096, timeout=1800)
def prepare_fixture_rows() -> dict:
    """Write a two-row, speech-backed tool-call DatasetDict for the structural Golem check."""
    import io  # noqa: PLC0415
    import json  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    import pyarrow.parquet as pq  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    from datasets import load_dataset  # noqa: PLC0415

    root = Path(ROOT) / "tool-calling"
    clips = root / "golem-fixture-clips"
    raw = root / "fleurs-en_us-validation.parquet"
    rows_dir = root / "golem-fixture-jsonl"
    splits = root / "splits"
    for directory in (clips, rows_dir):
        directory.mkdir(parents=True, exist_ok=True)

    if not raw.exists():
        urllib.request.urlretrieve(
            "https://huggingface.co/api/datasets/google/fleurs/parquet/en_us/validation/0.parquet", raw
        )
    records = pq.read_table(raw, columns=["id", "audio", "transcription"]).to_pylist()

    tool = {
        "type": "function",
        "function": {
            "name": "save_spoken_note",
            "description": "Save the speaker's words as a note.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string", "description": "Exact spoken words."}},
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    }
    rows = []
    for record in records:
        samples, rate = sf.read(io.BytesIO(record["audio"]["bytes"]), dtype="float32", always_2d=True)
        text = record["transcription"].strip()
        if rate != 16000 or len(samples) > 30 * rate or not text:
            continue
        clip_path = clips / f"{len(rows):02d}.wav"
        sf.write(clip_path, samples.mean(axis=1), rate, subtype="PCM_16", format="WAV")
        rows.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Save exactly what the speaker says as a note."},
                            {"type": "audio"},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"golem-{len(rows)}",
                                "type": "function",
                                "function": {"name": "save_spoken_note", "arguments": {"text": text}},
                            }
                        ],
                    },
                ],
                "tools": [tool],
                "audios": [{"path": str(clip_path)}],
                "source": {"dataset": "google/fleurs", "split": "en_us/validation", "id": record["id"]},
            }
        )
        if len(rows) == 2:
            break
    if len(rows) != 2:
        raise RuntimeError("Could not find two valid FLEURS 16 kHz clips for the Golem fixture")

    files = {}
    for split, row in zip(("train", "test"), rows, strict=True):
        path = rows_dir / f"{split}.jsonl"
        path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        files[split] = str(path)
    load_dataset("json", data_files=files).save_to_disk(str(splits))
    (root / "GOLEM_FIXTURE.md").write_text(
        "Structural Golem fixture: two public FLEURS en_us validation clips mapped to a local "
        "save_spoken_note tool. It is not a competition training dataset.\n",
        encoding="utf-8",
    )
    volume.commit()
    return {"dataset": str(splits), "rows": {"train": 1, "test": 1}, "clips": [row["source"] for row in rows]}


def _tool_calls(messages: list[dict]) -> list[dict]:
    return [
        call
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
    ]


def _tool_name(call: dict) -> str | None:
    function = call.get("function") or {}
    return function.get("name") or call.get("name")


def _find_sequence(sequence: list[int], pattern: list[int], start: int = 0) -> int:
    if not pattern:
        return -1
    return next(
        (
            index
            for index in range(start, len(sequence) - len(pattern) + 1)
            if sequence[index : index + len(pattern)] == pattern
        ),
        -1,
    )


@app.function(
    image=image,
    gpu="H100",
    volumes={ROOT: volume},
    timeout=3600,
)
def run_golem_smoke() -> dict:
    import runpy  # noqa: PLC0415
    import sys  # noqa: PLC0415

    import yaml  # noqa: PLC0415

    sys.path.insert(0, "/work")
    from datasets import DatasetDict, load_from_disk  # noqa: PLC0415

    from halo.data.collators.vlm import VLMDataCollator  # noqa: PLC0415

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path(ROOT) / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/work")
    dataset = load_from_disk(DATASET_PATH)
    if not isinstance(dataset, DatasetDict) or not {"train", "test"}.issubset(dataset):
        raise ValueError(f"Expected a DatasetDict with train and test at {DATASET_PATH}")
    if not len(dataset["train"]) or not len(dataset["test"]):
        raise ValueError("The tool-calling audio dataset needs non-empty train and test splits")

    train = dataset["train"]
    required_columns = {"messages", "tools", "audios"}
    missing = required_columns.difference(train.column_names)
    if missing:
        raise ValueError(f"Training split is missing required columns: {sorted(missing)}")

    # Scan only text/schema columns first so the search does not decode every audio clip.
    candidate_rows = train.select_columns(["messages", "tools"])
    selected_index = None
    selected_calls = None
    for index, row in enumerate(candidate_rows):
        messages = row.get("messages") or []
        assistant_turns = [message for message in messages if message.get("role") == "assistant"]
        calls = _tool_calls(messages)
        if len(assistant_turns) == 1 and calls and row.get("tools"):
            full_row = train[index]
            if full_row.get("audios"):
                selected_index = index
                selected_calls = calls
                break
    if selected_index is None or selected_calls is None:
        raise ValueError("No single-assistant-turn row with tool_calls, tools, and audios was found")

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = Path(ROOT) / "checkpoints" / f"g1-golem-{run_id}"
    temporary_dir = Path(ROOT) / "tmp" / f"g1-golem-{run_id}"
    smoke_dataset_path = temporary_dir / "splits"
    temporary_dir.mkdir(parents=True, exist_ok=True)

    smoke_test = dataset["test"].select([0])
    DatasetDict(
        {
            "train": train.select([selected_index]),
            "test": smoke_test,
        }
    ).save_to_disk(str(smoke_dataset_path))

    config = yaml.safe_load(Path(CONFIG_PATH).read_text(encoding="utf-8"))
    config["dataset"] = [str(smoke_dataset_path)]
    config["output_dir"] = str(run_dir)
    config["max_steps"] = 2
    config["warmup_steps"] = 1
    config["gradient_accumulation_steps"] = 1
    config["logging_steps"] = 1
    config["dataloader_num_workers"] = 0
    config["log_decoded_samples"] = True
    config["report_to"] = "none"
    smoke_config_path = temporary_dir / "g1-golem.yaml"
    smoke_config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    captured: dict = {}
    original_call = VLMDataCollator.__call__

    def capture_batch(self, examples):
        batch = original_call(self, examples)
        if captured:
            return batch

        input_ids = batch["input_ids"][0].detach().cpu().tolist()
        labels = batch["labels"][0].detach().cpu().tolist()
        active_positions = [index for index, label in enumerate(labels) if label != -100]
        rendered = self.tokenizer.decode(input_ids, skip_special_tokens=False)
        loss_text = self.tokenizer.decode(
            [token for token, label in zip(input_ids, labels, strict=True) if label != -100],
            skip_special_tokens=False,
        )

        assistant_marker = self.tokenizer.encode("<|turn>model\n", add_special_tokens=False)
        response_terminator = self.tokenizer.encode("<|tool_response>", add_special_tokens=False)
        assistant_start = _find_sequence(input_ids, assistant_marker)
        response_end = (
            _find_sequence(input_ids, response_terminator, assistant_start + len(assistant_marker))
            if assistant_start >= 0
            else -1
        )
        assistant_only = (
            bool(active_positions)
            and assistant_start >= 0
            and response_end >= 0
            and all(assistant_start <= position < response_end + len(response_terminator) for position in active_positions)
        )

        expected_names = [name for call in selected_calls if (name := _tool_name(call))]
        markers_present = "<|tool_call>call:" in rendered and "}<tool_call|>" in rendered
        target_has_call = (
            "<|tool_call>call:" in loss_text
            and "}<tool_call|>" in loss_text
            and all(name in loss_text for name in expected_names)
        )
        checks = {
            "Gemma tool-call syntax in rendered row": markers_present and all(name in rendered for name in expected_names),
            "tool call is in the loss-bearing target": target_has_call,
            "loss is confined to the assistant tool-call span": assistant_only,
        }

        sample_path = run_dir / "log" / "train_sample.txt"
        # Runtime VLM rows receive input_ids only at collation, so Halo's dataset-stage
        # decoded-sample logger has nothing to write. Capture this real batch's decode beside
        # the run log, where the Golem evidence expects it.
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        if not sample_path.is_file():
            sample_path.write_text(rendered + "\n", encoding="utf-8")
        decoded_sample = sample_path.read_text(encoding="utf-8")
        sample_has_gemma_call = "<|tool_call>call:" in decoded_sample and "}<tool_call|>" in decoded_sample
        if not sample_has_gemma_call or not all(name in decoded_sample for name in expected_names):
            checks["Gemma tool-call syntax in decoded log sample"] = False
        else:
            checks["Gemma tool-call syntax in decoded log sample"] = True

        evidence = [
            "g1-golem smoke evidence",
            f"run_id: {run_id}",
            f"dataset: {DATASET_PATH}",
            f"train_row_index: {selected_index}",
            f"tool_names: {', '.join(expected_names)}",
            f"run_log: {run_dir}/log/run.log",
            "",
            "Checks:",
            *[f"- {'PASS' if passed else 'FAIL'}: {name}" for name, passed in checks.items()],
            "",
            "Decoded row from log/train_sample.txt:",
            decoded_sample.rstrip(),
            "",
            "Loss-bearing tokens from the actual VLMDataCollator batch:",
            loss_text.rstrip(),
            "",
            f"active_label_tokens: {len(active_positions)}",
            f"assistant_span_token_range: {assistant_start}..{response_end + len(response_terminator) - 1}",
        ]
        evidence_text = "\n".join(evidence) + "\n"
        evidence_path = run_dir / "log" / "g1-golem-evidence.txt"
        evidence_path.write_text(evidence_text, encoding="utf-8")
        captured.update({"evidence": evidence_text, "checks": checks})

        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise RuntimeError(f"g1-golem verification failed: {', '.join(failed)}")
        return batch

    VLMDataCollator.__call__ = capture_batch
    try:
        sys.argv = ["scripts/training/sft.py", str(smoke_config_path)]
        runpy.run_path("scripts/training/sft.py", run_name="__main__")
    finally:
        VLMDataCollator.__call__ = original_call
        volume.commit()

    if not captured:
        raise RuntimeError("The short SFT job completed without passing a batch through VLMDataCollator")
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "row_index": selected_index,
        "evidence": captured["evidence"],
        "checks": captured["checks"],
    }


@app.local_entrypoint()
def main() -> None:
    result = run_golem_smoke.remote()
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text(result["evidence"], encoding="utf-8")
    print(f"g1-golem run: {result['run_id']}")  # noqa: T201
    print(f"Modal output: {result['run_dir']}")  # noqa: T201
    print(f"Saved evidence: {EVIDENCE_PATH}")  # noqa: T201
    for name, passed in result["checks"].items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")  # noqa: T201


@app.local_entrypoint()
def prepare_fixture() -> None:
    result = prepare_fixture_rows.remote()
    print(f"Saved Golem fixture: {result['dataset']}")  # noqa: T201
    print(f"Rows: {result['rows']}")  # noqa: T201
    print(f"FLEURS sources: {result['clips']}")  # noqa: T201
