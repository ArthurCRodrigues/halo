"""Run competition/eval/run_eval.sh as the organizers will: in the Halo vLLM image, on one GPU, timed.

    modal run competition/eval/modal_eval_check.py --seed 0 --limit 40          # a trial on 40 requests
    modal run competition/eval/modal_eval_check.py --seeds 0,1,2                 # three seeds of base E2B, in turn

The container is the public Halo vLLM image with Modal's client added (human-docs/modal.md, "Serving with vLLM"),
so the command starts its own vLLM from that image. The checkout's competition folder is copied in; the clips
come from the private Hugging Face dataset with the secret `huggingface`, and new judge rulings go to OpenRouter
with the secret `openrouter`. Model weights are cached on the volume `halo-runs`. Each seed's score, its log and
its wall time are brought back to competition/eval/checks/.
"""

import os
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# Inside the container this file sits alone in /root; the checkout is only read on the local side.
REPO = HERE.parents[1] if len(HERE.parents) > 1 else Path("/repo")
ROOT = "/mnt/halo"
volume = modal.Volume.from_name("halo-runs", create_if_missing=False, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    # Modal finds the image's interpreter as `python`; the image has only `python3`.
    .run_commands(
        "command -v python || ln -s \"$(command -v python3)\" /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{ROOT}/hf"})
    .add_local_dir(
        str(REPO / "competition"),
        "/repo/competition",
        ignore=["**/*.gz", "project/results/devset/*-score.json", "**/__pycache__/**", "eval/checks/**"],
    )
)
app = modal.App("halo-eval-check", image=image)


@app.function(
    gpu="L40S",
    volumes={ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface"), modal.Secret.from_name("openrouter")],
    timeout=3 * 3600,
)
def run_seed(model: str, seed: int, rows: str, limit: int) -> dict:
    env = {"EVAL_WORK": "/tmp/halo-eval", "EVAL_LIMIT": str(limit)}
    started = time.time()
    done = subprocess.run(
        ["bash", "/repo/competition/eval/run_eval.sh", model, str(seed), rows],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
    )
    seconds = round(time.time() - started)
    name = rows.replace(":", "-")
    score = Path(f"/tmp/halo-eval/runs/{name}-seed{seed}/score.json")
    server = Path("/tmp/halo-eval/server.log")
    return {
        "seed": seed,
        "seconds": seconds,
        "exit": done.returncode,
        "log": (done.stdout + done.stderr)[-20000:],
        "score": score.read_text() if score.exists() else "",
        "server": server.read_text()[-20000:] if server.exists() else "",
    }


@app.local_entrypoint()
def main(model: str = "google/gemma-4-E2B-it", seed: int = 0, seeds: str = "", rows: str = "e002", limit: int = 0):
    out = HERE / "checks"
    out.mkdir(exist_ok=True)
    for s in [int(x) for x in seeds.split(",")] if seeds else [seed]:
        result = run_seed.remote(model, s, rows, limit)
        stem = f"{model.split('/')[-1]}-{rows.replace(':', '-')}-seed{s}" + (f"-first{limit}" if limit else "")
        (out / f"{stem}.log").write_text(result["log"] + "\n--- server log, end ---\n" + result["server"])
        if result["score"]:
            (out / f"{stem}-score.json").write_text(result["score"])
        tail = "\n".join(result["log"].strip().splitlines()[-14:])
        print(f"seed {s}: exit {result['exit']}, {result['seconds']} s\n{tail}\n")  # noqa: T201
