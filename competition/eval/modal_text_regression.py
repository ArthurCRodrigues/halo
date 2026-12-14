"""Score the frozen text regression suite on base E2B and a merged checkpoint.

Run from the checkout root in Arthur's scoring workspace:

    modal run --profile arthurcrodrigues competition/eval/modal_text_regression.py \
      --checkpoint /mnt/halo/shared-models/checkpoints/<merged-folder> \
      --revision <private-hub-revision>

Both models use the same Halo vLLM image, L40S, served-model name, and deterministic
text scorer. The local entrypoint saves both reports and server logs under eval/checks/.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

try:
    CHECKOUT = Path(__file__).resolve().parents[2]
except IndexError:  # Modal imports the submitted entrypoint from /root.
    CHECKOUT = Path("/repo")

ROOT = "/mnt/halo"
BASE_MODEL = "google/gemma-4-E2B-it"
BASE_REVISION = "3e22461f65e89153144f8adb70e3b8c2cc9845a7"
VOLUME = modal.Volume.from_name("halo-runs", create_if_missing=False, version=2)
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        'command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{ROOT}/hf"})
    .add_local_dir(str(CHECKOUT / "competition"), "/repo/competition")
)
APP = modal.App("halo-text-regression", image=IMAGE)


def stop_server(server: subprocess.Popen | None, log_file) -> None:
    if server is not None and server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=10)
    if log_file is not None:
        log_file.close()


def serve_and_score(
    model_path: str,
    label: str,
    output: Path,
    log_path: Path,
    compare_to: Path | None = None,
) -> tuple[dict, str, float]:
    command = [
        "vllm", "serve", model_path,
        "--served-model-name", BASE_MODEL,
        "--dtype", "bfloat16",
        "--max-model-len", "32768",
        "--max-num-seqs", "16",
        "--limit-mm-per-prompt", '{"image":16,"audio":3}',
        "--enable-auto-tool-choice",
        "--tool-call-parser", "gemma4",
    ]
    if model_path == BASE_MODEL:
        command += ["--revision", BASE_REVISION, "--tokenizer-revision", BASE_REVISION]

    log_file = log_path.open("w", encoding="utf-8")
    server = subprocess.Popen(command, cwd="/repo", stdout=log_file, stderr=subprocess.STDOUT,
                              env={**os.environ, "HF_HOME": f"{ROOT}/hf"})
    started = time.monotonic()
    deadline = started + 900
    try:
        while True:
            if server.poll() is not None:
                log_file.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                raise RuntimeError(f"vLLM exited before becoming ready (code {server.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    log_file.flush()
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                    raise TimeoutError(f"vLLM did not become ready within 15 minutes:\n{tail}") from None
                time.sleep(5)

        scoring_command = [
            sys.executable, "/repo/competition/eval/text_regression.py",
            "--model", BASE_MODEL, "--label", label, "--out", str(output),
        ]
        if compare_to is not None:
            scoring_command += ["--compare-to", str(compare_to)]
        scoring = subprocess.run(
            scoring_command,
            cwd="/repo", capture_output=True, text=True, timeout=900, check=False,
        )
        if scoring.returncode:
            raise RuntimeError(f"Text scorer failed for {label}:\n{scoring.stdout}\n{scoring.stderr}")
        report = json.loads(output.read_text(encoding="utf-8"))
        return report, scoring.stdout, round(time.monotonic() - started, 2)
    finally:
        stop_server(server, log_file)


@APP.function(
    gpu="L40S",
    volumes={ROOT: VOLUME},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=3600,
)
def score_remote(checkpoint: str, revision: str) -> dict:
    checkpoint_path = Path(checkpoint)
    expected_root = Path(ROOT) / "shared-models" / "checkpoints"
    if not checkpoint_path.is_relative_to(expected_root) or not (checkpoint_path / "config.json").is_file():
        raise ValueError(f"Merged checkpoint must be a complete model under {expected_root}")

    work = Path("/tmp/halo-text-regression")
    work.mkdir(parents=True, exist_ok=True)
    base_path = work / "base.json"
    trained_path = work / "full-v9-run-a.json"
    base, base_summary, base_seconds = serve_and_score(
        BASE_MODEL, f"base-e2b-{BASE_REVISION[:8]}", base_path, work / "base-vllm.log",
    )
    trained, trained_summary, trained_seconds = serve_and_score(
        str(checkpoint_path), revision, trained_path, work / "full-v9-vllm.log", base_path,
    )
    return {
        "base": base,
        "trained": trained,
        "base_summary": base_summary,
        "trained_summary": trained_summary,
        "base_seconds": base_seconds,
        "trained_seconds": trained_seconds,
        "base_server_log": (work / "base-vllm.log").read_text(encoding="utf-8", errors="replace")[-30000:],
        "trained_server_log": (work / "full-v9-vllm.log").read_text(encoding="utf-8", errors="replace")[-30000:],
    }


@APP.local_entrypoint()
def main(checkpoint: str, revision: str) -> None:
    result = score_remote.remote(checkpoint, revision)
    out = CHECKOUT / "competition/eval/checks"
    out.mkdir(parents=True, exist_ok=True)
    base_path = out / "text-regression-base-e2b.json"
    trained_path = out / "text-regression-full-v9-run-a.json"
    base_path.write_text(json.dumps(result["base"], indent=2) + "\n", encoding="utf-8")
    trained_path.write_text(json.dumps(result["trained"], indent=2) + "\n", encoding="utf-8")
    (out / "text-regression-base-e2b-vllm.log").write_text(result["base_server_log"], encoding="utf-8")
    (out / "text-regression-full-v9-run-a-vllm.log").write_text(
        result["trained_server_log"], encoding="utf-8",
    )
    print(json.dumps({  # noqa: T201
        "base": result["base"]["scores"],
        "trained": result["trained"]["scores"],
        "comparison": result["trained"].get("comparison"),
        "base_seconds": result["base_seconds"],
        "trained_seconds": result["trained_seconds"],
        "reports": [str(base_path), str(trained_path)],
    }, indent=2))  # noqa: T201
