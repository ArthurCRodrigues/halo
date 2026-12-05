"""Day-one gate: does audio SFT through the merged Halo checkout learn from real speech?

Builds a small real-speech set from FLEURS (transcript wrapped in a fixed JSON shape the base model does not
emit), then runs a short LoRA SFT from the local checkout on one H100.

    modal run competition/tools/modal_audio_smoke.py::prepare
    modal run competition/tools/modal_audio_smoke.py::train --model google/gemma-4-12B-it
    modal run competition/tools/modal_audio_smoke.py::train --model google/gemma-4-E4B-it
"""

import json
import subprocess
import sys
from pathlib import Path

import modal

CHECKOUT = Path(__file__).resolve().parents[2]
ROOT = "/mnt/halo"
DATA = f"{ROOT}/smoke"
PROMPT = "Call the note tool with exactly what the speaker says."

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

prep_image = modal.Image.debian_slim(python_version="3.12").pip_install("pyarrow", "soundfile", "numpy")

halo_image = (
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
    .add_local_dir(str(CHECKOUT), remote_path="/work", ignore=[".git", "**/__pycache__", "*.log"])
)

app = modal.App("halo-audio-smoke")


@app.function(image=prep_image, volumes={ROOT: volume}, cpu=4, memory=16384, timeout=1800)
def prepare_rows(eval_fraction: float = 0.15) -> dict:
    """FLEURS en_us validation clips as mono PCM16 16 kHz WAV files, with JSON-lines rows naming them by path."""
    import io  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    out = Path(DATA)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    shard = out / "fleurs-en_us-validation.parquet"
    if not shard.exists():
        url = "https://huggingface.co/api/datasets/google/fleurs/parquet/en_us/validation/0.parquet"
        urllib.request.urlretrieve(url, shard)
    table = pq.read_table(shard, columns=["id", "audio", "transcription"]).to_pylist()

    rows, skipped = [], 0
    for record in table:
        samples, rate = sf.read(io.BytesIO(record["audio"]["bytes"]), dtype="float32", always_2d=True)
        if rate != 16000 or len(samples) > 30 * rate:
            skipped += 1
            continue
        clip = out / "clips" / f"{len(rows):05d}.wav"
        sf.write(clip, samples.mean(axis=1), rate, subtype="PCM_16", format="WAV")
        text = record["transcription"].strip()
        target = json.dumps({"tool": "note", "text": text}, ensure_ascii=False)
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": PROMPT}, {"type": "audio"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": target}]},
                ],
                "audios": [{"path": str(clip)}],
                "sentence": text,
            }
        )

    # FLEURS has several speakers read each sentence: split by sentence, so no eval sentence is heard in training
    sentences = sorted({row["sentence"] for row in rows})
    np.random.default_rng(0).shuffle(sentences)
    held_out = set(sentences[: max(1, round(len(sentences) * eval_fraction))])
    splits = {"train": [], "test": []}
    for row in rows:
        splits["test" if row.pop("sentence") in held_out else "train"].append(row)
    for name, picked in splits.items():
        (out / name).mkdir(exist_ok=True)
        with open(out / name / "rows.jsonl", "w", encoding="utf-8") as handle:
            for row in picked:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    volume.commit()
    return {
        "clips": len(rows),
        "sentences": len(sentences),
        "skipped": skipped,
        **{k: len(v) for k, v in splits.items()},
    }


def _config(model: str, output_dir: str, max_steps: int) -> str:
    return f"""
model_name_or_path: {model}
attn_implementation: sdpa
dataset:
- {DATA}/splits
conversation_field: messages
max_length: 2048
train_on_completions_only: true
assistant_message_template: "<|turn>model\\n"
pad_token: <pad>
per_device_train_batch_size: 4
per_device_eval_batch_size: 4
gradient_accumulation_steps: 1
max_steps: {max_steps}
learning_rate: 1.0e-4
lr_scheduler_type: cosine
warmup_steps: 5
use_peft: true
lora_target_modules:
- q_proj
- k_proj
- v_proj
- o_proj
output_dir: {output_dir}
eval_strategy: steps
eval_steps: 20
save_strategy: "no"
logging_steps: 5
logging_first_step: true
report_to: none
dataloader_num_workers: 2
remove_unused_columns: false
"""


@app.function(image=halo_image, gpu="H100", volumes={ROOT: volume}, timeout=3600)
def train_lora(model: str, max_steps: int = 80) -> int:
    for sub in ("hf/datasets", "tmp", "checkpoints"):
        (Path(ROOT) / sub).mkdir(parents=True, exist_ok=True)
    name = model.rsplit("/", 1)[-1].lower()
    output_dir = f"{ROOT}/checkpoints/smoke-{name}"
    config = Path(f"{ROOT}/tmp/smoke-{name}.yaml")
    config.write_text(_config(model, output_dir, max_steps))
    import datasets  # noqa: PLC0415

    files = {name: f"{DATA}/{name}/rows.jsonl" for name in ("train", "test")}
    datasets.load_dataset("json", data_files=files).save_to_disk(f"{DATA}/splits")
    subprocess.run([sys.executable, "-c", "import halo; print('halo from', halo.__file__)"], cwd="/work", check=True)
    code = subprocess.run([sys.executable, "scripts/training/sft.py", str(config)], cwd="/work").returncode
    volume.commit()
    return code


@app.local_entrypoint()
def prepare() -> None:
    print(prepare_rows.remote())  # noqa: T201


@app.local_entrypoint()
def train(model: str = "google/gemma-4-12B-it", max_steps: int = 80) -> None:
    code = train_lora.remote(model, max_steps)
    print("training exit code:", code)  # noqa: T201
    if code != 0:
        raise SystemExit(code)
