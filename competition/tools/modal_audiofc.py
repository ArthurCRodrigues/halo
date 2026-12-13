"""AudioFC on base Gemma 4 E2B / E4B, listening (audio) and reading (transcript), with the benchmark's own code.

Cost order: everything that can fail is checked on CPU first; the GPU starts only for prediction.

    modal run competition/tools/modal_audiofc.py::prefetch                       # CPU: weights at the pinned revisions, row checks
    modal run competition/tools/modal_audiofc.py::trial --size e2b               # GPU, 25-minute cap: 5 scenarios, both modes
    modal run competition/tools/modal_audiofc.py::score --size e2b --limit 5     # CPU: judge through OpenRouter, prints its cost
    modal run competition/tools/modal_audiofc.py::full --size e2b                # GPU, capped: 1,000 scenarios, both modes, resumable

A trained model is examined the same way: ``--checkpoint`` names its merged folder on the volume, served under the
base model's name with serve.sh's settings, and ``--name`` names its output folder, audiofc/<name>/<mode>. Give the
same ``--name`` to ``local`` and ``score``. ``--repeat 3`` adds two more listening passes (``listening-r2``,
``listening-r3``): sampling runs at temperature 1 without a seed, so repeats show how far one pass moves by chance.

    modal run competition/tools/modal_audiofc.py::full --checkpoint <folder> --name <name> --revision <HF revision>

The submission's exam is one command: listening on all 1,000 scenarios, then the judge. ``--checkpoint`` takes a
Hugging Face repository ID; without it the base model sits the exam. The judge reads OPENROUTER_API_KEY from the
Modal secret named by HALO_JUDGE_SECRET (default ``openrouter``).

    modal run competition/tools/modal_audiofc.py::exam --name base
    modal run competition/tools/modal_audiofc.py::exam --name submission \
        --checkpoint ArthurCRodrigues/gemma-4-E2B-it-spoken-tool-calls
"""

import contextlib
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import modal

ROOT = "/mnt/halo"
BENCH_COMMIT = "14871d48c967ee2adff5ffff497bb8bb1329aa25"
MODELS = {
    "e2b": ("google/gemma-4-E2B-it", "3e22461f65e89153144f8adb70e3b8c2cc9845a7"),
    "e4b": ("google/gemma-4-E4B-it", "ee0ef6023621cff504d758262d4e04895a5af4a2"),
}
# No audio tower: served for reading our development set only, never for AudioFC.
READING_ONLY_MODELS = {"e31b": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475")}
MODES = ("listening", "reading")
SERVER_PYTHON = "/opt/server/bin/python"
CLIENT = ["/bench/examples/gemma4/.venv/bin/python", "/ops/afc_runner.py"]
SCORER = ["/bench/.venv/bin/python", "/ops/afc_runner.py"]
# The builder's package-index settings differ from the ones the benchmark's lock files were made with.
PLAIN_UV = "env -u UV_INDEX_URL -u UV_DEFAULT_INDEX -u UV_INDEX -u UV_EXTRA_INDEX_URL -u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL uv"

# The volume with weights, clips and outputs. A trained model is scored in the workspace whose volume holds its
# merged checkpoint, by setting HALO_VOLUME to that volume's name for the launch.
VOLUME_NAME = os.environ.get("HALO_VOLUME", "halo-runs")
# The Modal secret holding OPENROUTER_API_KEY for the judge. A teammate's credit is used by naming their secret
# for the launch: HALO_JUDGE_SECRET=openrouter-<name> modal run ...::score
JUDGE_SECRET = modal.Secret.from_name(os.environ.get("HALO_JUDGE_SECRET", "openrouter"))
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
# The built environment without local files, for a launcher that adds build steps of its own.
built = (
    # The serving software compiles its sampling kernel on first use, which needs the CUDA compiler: a devel base.
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "libsndfile1", "ffmpeg", "build-essential")
    .pip_install("uv")
    .env({"HF_HOME": f"{ROOT}/hf", "PYTHONPATH": "/bench", "UV_LINK_MODE": "copy"})
    .run_commands(
        f"git clone https://github.com/Liquid4All/audio-fc.git /bench && cd /bench && git checkout {BENCH_COMMIT}",
        "env | grep -iE '^(UV|PIP)_' || true",
        # serve.sh's own pins, installed now so no GPU minute is spent installing them.
        f"uv venv /opt/server --python 3.12.12 && uv pip install --python {SERVER_PYTHON} "
        f"'transformers==5.14.1' 'vllm[audio]==0.27.1' && {SERVER_PYTHON} -c "
        "'import vllm, transformers; print(vllm.__version__, transformers.__version__)'",
        # Compile that kernel now, on CPU, so a GPU job does not pay for it; a failure here is reported, not fatal.
        f"{SERVER_PYTHON} -c 'import flashinfer.sampling as s; s.get_sampling_module(); print(\"sampling kernel built\")'"
        " || echo 'sampling kernel NOT prebuilt: it will compile on first GPU start'",
        f"cd /bench && {PLAIN_UV} sync --locked --project examples/gemma4 && "
        "examples/gemma4/.venv/bin/python -c 'import audio_fc, soundfile, openai, datasets'",
        f"cd /bench && {PLAIN_UV} sync --locked && .venv/bin/python -c 'import audio_fc, openai, datasets'",
    )
)
image = built.env({"HALO_VOLUME": VOLUME_NAME}).add_local_file(
    str(Path(__file__).with_name("afc_runner.py")), "/ops/afc_runner.py"
)
app = modal.App("audiofc-baseline", image=image)


def _out(name: str, mode: str, limit: int) -> str:
    return f"{ROOT}/audiofc/{name}/{mode}" + (f"-first{limit}" if limit else "")


def _passes(modes: tuple, repeat: int) -> list:
    """Each mode once, then the extra listening passes, each with its own folder name."""
    return [*modes, *(f"listening-r{n}" for n in range(2, repeat + 1) if "listening" in modes)]


@app.function(volumes={ROOT: volume}, cpu=4, memory=16384, timeout=3600)
def prefetch_remote() -> None:
    """CPU only: both models at the benchmark's pinned revisions, the runner under both environments, real rows."""
    for repo, revision in MODELS.values():
        fetch = f"from huggingface_hub import snapshot_download; snapshot_download({repo!r}, revision={revision!r})"
        subprocess.run([SERVER_PYTHON, "-c", fetch], check=True, stdout=subprocess.DEVNULL)
        print(f"cached {repo} at {revision[:8]}", flush=True)  # noqa: T201
    for name, python in (("client", CLIENT), ("scorer", SCORER)):
        print(f"checking rows in the {name} environment", flush=True)  # noqa: T201
        subprocess.run([*python, "check", "--limit", "20"], cwd="/bench", check=True, timeout=600)
    volume.commit()


def _server_failure(reason: str) -> RuntimeError:
    """Keep the whole server log on the volume and show the engine's own lines, where the root cause is printed."""
    text = Path("/tmp/server.log").read_text()
    saved = Path(f"{ROOT}/audiofc/logs/server-{int(time.time())}.log")
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(text)
    engine = [line for line in text.splitlines() if "EngineCore" in line or "Error" in line or "error" in line]
    return RuntimeError(f"{reason}; full log saved to {saved}\n" + "\n".join(engine[-80:])[-9000:])


@contextlib.contextmanager
def serving(size: str, max_num_seqs: int = 1, ready_within: int = 900, checkpoint: str = ""):
    """The model served on localhost:8000 from start to ready, the volume committed every two minutes; stopped on
    exit. ``max_num_seqs`` 1 is serve.sh's own setting. A reading-only model is offered no audio. ``checkpoint``
    is a merged model of that size, a folder on the volume or a Hugging Face repository ID, served under the base
    model's name so the clients accept it."""
    log = open("/tmp/server.log", "w")  # noqa: SIM115 - held for the server's lifetime
    repo, revision = {**MODELS, **READING_ONLY_MODELS}[size]
    media = '{"image":16,"audio":3}' if size in MODELS else '{"image":16}'
    if checkpoint.startswith("/") and not Path(checkpoint, "config.json").is_file():
        raise FileNotFoundError(f"no merged model at {checkpoint}")
    source = [checkpoint, "--served-model-name", repo] if checkpoint else [repo, "--revision", revision, "--tokenizer-revision", revision]  # fmt: skip
    # examples/gemma4/serve.sh's arguments, run from the environment the image built with the same pins.
    serve = [
        "/opt/server/bin/vllm", "serve", *source,
        "--host", "127.0.0.1", "--dtype", "bfloat16", "--max-model-len", "32768", "--max-num-seqs", str(max_num_seqs),
        "--limit-mm-per-prompt", media, "--enable-auto-tool-choice",
        "--tool-call-parser", "gemma4", "--worker-cls", "examples.gemma4.vllm_worker.Gemma4Worker",
    ]  # fmt: skip
    # The compiled sampling kernel is kept on the volume, so only the first GPU start pays for compiling it.
    # serve.sh runs inside the environment, so its tools (ninja, for that compile) are on PATH: keep that true here.
    env = {
        **os.environ,
        "FLASHINFER_WORKSPACE_BASE": f"{ROOT}/flashinfer",
        "VIRTUAL_ENV": "/opt/server",
        "PATH": "/opt/server/bin:" + os.environ["PATH"],
    }
    server = subprocess.Popen(serve, cwd="/bench", stdout=log, stderr=log, env=env)
    stop = threading.Event()

    def keep_committing():
        while not stop.wait(120):
            volume.commit()

    threading.Thread(target=keep_committing, daemon=True).start()
    try:
        deadline = time.monotonic() + ready_within
        while True:
            if server.poll() is not None:
                raise _server_failure("vLLM exited before serving")
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise _server_failure(f"vLLM not ready after {ready_within // 60} minutes") from None
                time.sleep(5)
        print(f"server ready after {ready_within - (deadline - time.monotonic()):.0f} s", flush=True)  # noqa: T201
        yield
    finally:
        stop.set()
        server.terminate()
        volume.commit()


def _predict(  # noqa: PLR0913 - each argument is a launch option
    size: str,
    limit: int,
    modes: tuple = MODES,
    checkpoint: str = "",
    name: str = "",
    revision: str = "",
    repeat: int = 1,
) -> None:
    name = name or size
    with serving(size, checkpoint=checkpoint):
        for folder in _passes(modes, repeat):
            out = _out(name, folder, limit)
            # Which weights answered, so a result can always be traced to a published revision.
            Path(out).mkdir(parents=True, exist_ok=True)
            provenance = {
                "size": size,
                "checkpoint": checkpoint or None,
                "revision": revision or (None if checkpoint else MODELS[size][1]),
            }
            Path(out, "run.json").write_text(json.dumps({**provenance, "started": time.time()}, indent=2))
            mode = folder.split("-")[0]
            command = [*CLIENT, "predict", "--mode", mode, "--out", out, "--limit", str(limit)]
            subprocess.run(command, cwd="/bench", check=True)


@app.function(gpu="L40S", volumes={ROOT: volume}, timeout=900)
def servercheck_remote(size: str) -> None:
    """The cheapest GPU check: start the server, see it answer, stop."""
    _predict(size, 0, modes=())


@app.function(gpu="L40S", volumes={ROOT: volume}, timeout=1500)
def trial_remote(size: str, limit: int, checkpoint: str = "", name: str = "", revision: str = "") -> None:
    _predict(size, limit, checkpoint=checkpoint, name=name, revision=revision)


@app.function(gpu="L40S", volumes={ROOT: volume}, timeout=6000)
def full_remote(  # noqa: PLR0913 - each argument is a launch option
    size: str,
    checkpoint: str = "",
    name: str = "",
    revision: str = "",
    modes: str = "listening,reading",
    repeat: int = 1,
) -> None:
    _predict(size, 0, tuple(modes.split(",")), checkpoint=checkpoint, name=name, revision=revision, repeat=repeat)


@app.function(volumes={ROOT: volume}, cpu=2, memory=8192, timeout=3600, secrets=[JUDGE_SECRET])
def score_remote(size: str, limit: int, modes: str = "listening,reading", name: str = "") -> None:
    env = {
        **os.environ,
        "OPENAI_API_KEY": os.environ["OPENROUTER_API_KEY"],
        "OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
        "AFC_JUDGE_MODEL": "openai/gpt-5.4",
        "AFC_SCORING_CONCURRENCY": "4",
    }
    for mode in modes.split(","):
        out = _out(name or size, mode, limit)
        if not Path(out, "predictions.jsonl").exists():
            print(f"no complete predictions in {out}: skipped", flush=True)  # noqa: T201
            continue
        print(f"=== {name or size} {mode}", flush=True)  # noqa: T201
        subprocess.run([*SCORER, "score", "--out", out, "--limit", str(limit)], cwd="/bench", check=True, env=env)
    volume.commit()


@app.local_entrypoint()
def prefetch() -> None:
    prefetch_remote.remote()


@app.local_entrypoint()
def servercheck(size: str = "e2b") -> None:
    servercheck_remote.remote(size)


@app.local_entrypoint()
def trial(size: str = "e2b", limit: int = 5, checkpoint: str = "", name: str = "", revision: str = "") -> None:
    trial_remote.remote(size, limit, checkpoint, name, revision)


@app.local_entrypoint()
def full(  # noqa: PLR0913 - each argument is a launch option
    size: str = "e2b",
    checkpoint: str = "",
    name: str = "",
    revision: str = "",
    modes: str = "listening,reading",
    repeat: int = 1,
) -> None:
    full_remote.remote(size, checkpoint, name, revision, modes, repeat)


@app.local_entrypoint()
def score(size: str = "e2b", limit: int = 0, modes: str = "listening,reading", name: str = "") -> None:
    score_remote.remote(size, limit, modes, name)


@app.function(cpu=1, timeout=300)
def versions_remote() -> None:
    probe = (
        "import torch, flashinfer, vllm, importlib.metadata as m; "
        "print('torch', torch.__version__, 'cuda', torch.version.cuda, 'flashinfer', flashinfer.__version__, "
        "'vllm', vllm.__version__); "
        "print([d.name + '==' + d.version for d in m.distributions() if d.name.startswith(('nvidia-', 'flashinfer'))])"
    )
    subprocess.run([SERVER_PYTHON, "-c", probe], check=True, timeout=240)
    subprocess.run(
        "ls -la /opt/server/bin/ninja; which nvcc g++ cc; ls /opt/server/bin | tr '\\n' ' '; "
        "ls $(dirname $(readlink -f /opt/server/bin/python))/../include | head -3",
        shell=True,
        check=False,
    )


@app.local_entrypoint()
def versions() -> None:
    versions_remote.remote()


@app.function(cpu=1, timeout=120, secrets=[JUDGE_SECRET])
def keyusage_remote() -> dict:
    import json  # noqa: PLC0415

    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)["data"]
    return {key: data.get(key) for key in ("usage", "usage_daily", "limit", "limit_remaining", "is_free_tier")}


@app.local_entrypoint()
def keyusage() -> None:
    print(keyusage_remote.remote())  # noqa: T201


@app.function(volumes={ROOT: volume}, cpu=2, memory=8192, timeout=1800)
def local_remote(size: str, limit: int, name: str = "", repeat: int = 1) -> None:
    """CPU, no judge: the benchmark's automatic checks on saved predictions, and the size of the judge's workload."""
    for mode in _passes(MODES, repeat):
        out = _out(name or size, mode, limit)
        if not Path(out, "predictions.jsonl").exists():
            print(f"no complete predictions in {out}: skipped", flush=True)  # noqa: T201
            continue
        print(f"=== {name or size} {mode}", flush=True)  # noqa: T201
        subprocess.run([*SCORER, "local", "--out", out, "--limit", str(limit)], cwd="/bench", check=True, timeout=1500)
    volume.commit()


@app.local_entrypoint()
def local(size: str = "e2b", limit: int = 0, name: str = "", repeat: int = 1) -> None:
    local_remote.remote(size, limit, name, repeat)


@app.local_entrypoint()
def exam(name: str, checkpoint: str = "") -> None:
    """AudioFC listening on one model, base E2B or ``checkpoint``, then its judged score, under audiofc/<name>."""
    if name in MODELS:
        raise ValueError(f"--name {name!r} is the base model's own output folder: choose another name")
    full_remote.remote("e2b", checkpoint, name, "", "listening", 1)
    score_remote.remote("e2b", 0, "listening", name)
