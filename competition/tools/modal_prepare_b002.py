"""Package Julia's B002 requests and speech clips as a Halo VLM DatasetDict.

Run from this checkout:

    modal run --profile juliaborbafsouza competition/tools/modal_prepare_b002.py::prepare

The request manifests and WAVs stay on the ``halo-clips`` volume.  The prepared
DatasetDict is written beside the source run at ``runs/b002-kokoro/halo-splits``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import modal

try:
    CHECKOUT = Path(__file__).resolve().parents[2]
except IndexError:  # Modal imports the submitted entrypoint from /root.
    CHECKOUT = Path("/work")

ROOT = "/mnt/halo"
B002_SOURCE = f"{ROOT}/runs/b002-kokoro"
REMAKE_SOURCE = f"{ROOT}/runs/b002-remake/clips"
DATASET_PATH = f"{B002_SOURCE}/halo-splits"
LOCAL_B002 = "/work/competition/data/b002.jsonl"
LOCAL_TOOLS = "/work/competition/data/tools.json"
SUMMARY_PATH = CHECKOUT / "competition/project/results/training-tests/b002-halo-dataset-summary.json"

volume = modal.Volume.from_name("halo-clips", create_if_missing=False, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets")
    .env(
        {
            "HF_HOME": f"{ROOT}/hf",
            "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets",
            "TMPDIR": f"{ROOT}/tmp",
            "HALO_DATA_ROOT": ROOT,
        }
    )
    .add_local_file(str(CHECKOUT / "competition/data/b002.jsonl"), remote_path=LOCAL_B002)
    .add_local_file(str(CHECKOUT / "competition/data/tools.json"), remote_path=LOCAL_TOOLS)
)
app = modal.App("halo-prepare-b002", image=image)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@app.function(volumes={ROOT: volume}, timeout=1800)
def prepare_remote() -> dict:
    from datasets import load_dataset, load_from_disk  # noqa: PLC0415

    run_dir = Path(B002_SOURCE)
    requests = _read_jsonl(run_dir / "requests.jsonl")
    local_requests = _read_jsonl(Path(LOCAL_B002))
    if len(requests) != 5000 or len(local_requests) != len(requests):
        raise ValueError(f"Expected 5,000 matching B002 requests, got {len(requests)} and {len(local_requests)}")

    local_by_id = {row["id"]: row for row in local_requests}
    if len(local_by_id) != len(local_requests):
        raise ValueError("B002 request IDs are not unique")
    for row in requests:
        reference = local_by_id.get(row["id"])
        if reference is None or any(row.get(key) != reference.get(key) for key in ("turns", "tools", "known_answer")):
            raise ValueError(f"Julia's request manifest differs from the checked-in B002 row {row['id']}")

    tool_data = json.loads(Path(LOCAL_TOOLS).read_text(encoding="utf-8"))
    tool_map = {entry["tool"]["function"]["name"]: entry["tool"] for entry in tool_data["tools"]}
    base_manifest = _read_jsonl(run_dir / "clips" / "clips.jsonl")
    remake_manifest = _read_jsonl(Path(REMAKE_SOURCE) / "clips.jsonl")
    clips = {(entry["id"], entry["turn"]): (run_dir / "clips" / entry["path"]) for entry in base_manifest}
    replacements = {
        (entry["id"], entry["turn"]): (Path(REMAKE_SOURCE) / entry["path"])
        for entry in remake_manifest
    }
    clips.update(replacements)

    rows = []
    decisions: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    for request in requests:
        request_id = request["id"]
        offered = request["tools"]
        missing_tools = sorted(set(offered).difference(tool_map))
        if missing_tools:
            raise ValueError(f"{request_id} references undefined tools: {missing_tools}")
        schemas = [tool_map[name] for name in offered]
        messages = []
        audios = []
        audio_parts = 0
        user_turn = 0
        call_ids_by_name: dict[str, list[str]] = {}
        calls_by_name: Counter[str] = Counter()

        for turn in request["turns"]:
            if turn["role"] == "user":
                user_turn += 1
                clip_path = clips.get((request_id, f"u{user_turn}"))
                if clip_path is None or not clip_path.is_file():
                    raise FileNotFoundError(f"No audio clip for {request_id} user turn {user_turn}")
                messages.append({"role": "user", "content": [{"type": "audio"}]})
                audios.append({"path": str(clip_path)})
                audio_parts += 1
            elif turn["role"] == "assistant" and isinstance(turn.get("text"), str):
                messages.append({"role": "assistant", "content": turn["text"]})
            elif turn["role"] == "assistant" and isinstance(turn.get("tool_calls"), list):
                formatted_calls = []
                for call in turn["tool_calls"]:
                    name = call["name"]
                    if name not in offered:
                        raise ValueError(f"{request_id} history calls unoffered tool {name!r}")
                    call_id = f"{request_id}-history-{calls_by_name[name] + 1}"
                    calls_by_name[name] += 1
                    call_ids_by_name.setdefault(name, []).append(call_id)
                    formatted_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": call["arguments"]},
                        }
                    )
                messages.append({"role": "assistant", "content": "", "tool_calls": formatted_calls})
            elif turn["role"] == "tool" and isinstance(turn.get("name"), str):
                name = turn["name"]
                pending_ids = call_ids_by_name.get(name, [])
                if not pending_ids:
                    raise ValueError(f"{request_id} has a tool result without a preceding {name!r} call")
                messages.append(
                    {
                        "role": "tool",
                        "name": name,
                        "tool_call_id": pending_ids.pop(0),
                        "content": json.dumps(turn.get("result"), ensure_ascii=False),
                    }
                )
            else:
                raise ValueError(f"Unsupported turn shape in {request_id}: {turn}")

        answer = request["known_answer"]
        decision = answer["decision"]
        decisions[decision] += 1
        categories[request["category"]] += 1
        if decision == "tool_call":
            calls = answer["tool_calls"]
            if not calls or any(call["name"] not in offered for call in calls):
                raise ValueError(f"{request_id} has an empty or unoffered target tool call")
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"{request_id}-target-{index}",
                            "type": "function",
                            "function": {"name": call["name"], "arguments": call["arguments"]},
                        }
                        for index, call in enumerate(calls, start=1)
                    ],
                }
            )
        elif decision in {"clarify", "confirm", "no_tool"}:
            messages.append({"role": "assistant", "content": answer["reply"]})
        else:
            raise ValueError(f"Unknown known-answer decision {decision!r} on {request_id}")

        if audio_parts != len(audios) or audio_parts != user_turn:
            raise ValueError(f"Audio/message alignment failed for {request_id}")
        rows.append(
            {
                "id": request_id,
                "category": request["category"],
                "messages": messages,
                "tools": schemas,
                "audios": audios,
            }
        )

    jsonl_path = Path(ROOT) / "tmp" / "b002-halo" / "train.jsonl"
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

    dataset = load_dataset("json", data_files={"train": str(jsonl_path)})
    dataset.save_to_disk(DATASET_PATH)
    reloaded = load_from_disk(DATASET_PATH)
    train = reloaded["train"]
    if len(train) != len(rows) or not {"messages", "tools", "audios"}.issubset(train.column_names):
        raise RuntimeError("Saved Halo DatasetDict failed row/column verification")
    if not all(len(row["audios"]) == sum(m["role"] == "user" for m in row["messages"]) for row in train):
        raise RuntimeError("Saved audio parts do not align with user turns")

    summary = {
        "status": "prepared",
        "source_volume": "halo-clips (Julia workspace)",
        "source_run": "/runs/b002-kokoro",
        "replacement_run": "/runs/b002-remake/clips",
        "dataset_path": DATASET_PATH,
        "rows": len(train),
        "audio_clips": sum(len(row["audios"]) for row in train),
        "replacement_clips_applied": len(replacements),
        "decisions": dict(decisions),
        "categories": dict(categories),
        "tool_schemas": len(tool_map),
        "train_columns": train.column_names,
    }
    (run_dir / "halo-dataset-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    volume.commit()
    return summary


@app.local_entrypoint()
def prepare() -> None:
    summary = prepare_remote.remote()
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))  # noqa: T201
