"""Run Halo CPU tests from the local checkout inside the public Halo image on Modal (no GPU).

modal run competition/tools/modal_cpu_tests.py --targets "tests/cpu/conventions tests/cpu/data"
"""

import os
import subprocess
import sys
from pathlib import Path

import modal

# HALO_CHECKOUT points the run at another tree, such as a worktree of the base commit.
CHECKOUT = Path(os.environ.get("HALO_CHECKOUT", Path(__file__).resolve().parents[2]))

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/work", "HF_HOME": "/tmp/hf", "HALO_DATA_ROOT": "/tmp/halo"})
    .add_local_dir(str(CHECKOUT), remote_path="/work", ignore=[".git", "**/__pycache__", "*.log"])
)

app = modal.App("halo-cpu-tests", image=image)


@app.function(cpu=16, memory=65536, timeout=3600)
def run_tests(targets: str, extra: str) -> int:
    probe = subprocess.run(
        [sys.executable, "-c", "import halo, sys; print('halo from', halo.__file__)"], cwd="/work", text=True
    )
    if probe.returncode != 0:
        return probe.returncode
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-m",
        "cpu",
        "-q",
        "--no-header",
        "-p",
        "no:cacheprovider",
        "--tb=no",
        "-rfE",
    ]
    command += extra.split() + targets.split()
    print("$", " ".join(command), flush=True)  # noqa: T201
    # Modal drops output past its rate limit, so keep the full log in the container and print the summary only.
    with open("/tmp/pytest.log", "w") as log:
        code = subprocess.run(command, cwd="/work", stdout=log, stderr=subprocess.STDOUT).returncode
    lines = Path("/tmp/pytest.log").read_text().splitlines()
    summary = [
        line for line in lines if line.startswith(("FAILED", "ERROR")) or " passed" in line or " failed" in line
    ]
    print("\n".join(summary[-200:]) or "\n".join(lines[-40:]), flush=True)  # noqa: T201
    return code


@app.local_entrypoint()
def main(targets: str = "tests/cpu/conventions", extra: str = "") -> None:
    code = run_tests.remote(targets, extra)
    print("pytest exit code:", code)  # noqa: T201
    if code != 0:
        raise SystemExit(code)
