"""Talk to base Gemma 4 E2B and our trained model side by side from a browser: the same recording goes to both,
under the system message, tools and sampling settings our development set is scored with.

Each try draws a one-turn request from e002, whose tools never appear in training. The page shows the sentence
to say and loads the request's synthesized clip; record your own voice over it, or run the clip as it is. Both
models are served by vLLM on one L40S, as modal_audiofc.serving serves one, each with under half the GPU.

    modal run competition/tools/modal_talk_both.py::selftest       # GPU, a few minutes: three e002 clips, both models
    TALK_PASSWORD=<pick one> modal serve competition/tools/modal_talk_both.py    # the page, while the command runs
"""

import base64
import io
import json
import os
import random
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from modal_audiofc import MODELS, ROOT, built, volume

DATA = Path(__file__).resolve().parents[1] / "data"
CHECKPOINT = f"{ROOT}/shared-models/checkpoints/run-b003-20261208T195644Z-1df9b844-checkpoint-2450-merged-b2052d7c"
CLIPS = f"{ROOT}/clips/e002-kokoro"
REPO, REVISION = MODELS["e2b"]
# Port of each server; the trained model is served under the base model's name, as for scoring.
PORTS = {"base": 8000, "ours": 8001}
MAX_SECONDS = 30
# examples/gemma4/model.py's SETTINGS in the pinned benchmark, with a fixed seed so both models draw alike.
SETTINGS = {
    "max_tokens": 2048,
    "temperature": 1.0,
    "top_p": 0.95,
    "seed": 0,
    "extra_body": {"top_k": 64, "stop_token_ids": [1, 106, 50], "chat_template_kwargs": {"enable_thinking": False}},
}

app = modal.App(
    "gemma-talk-both",
    image=built.pip_install("openai", "gradio", "fastapi[standard]", "librosa", "soundfile")
    .env({"TALK_PASSWORD": os.environ.get("TALK_PASSWORD", "")})
    .add_local_python_source("modal_audiofc", "request_prompt")
    .add_local_file(str(DATA / "e002.jsonl"), "/data/e002.jsonl")
    .add_local_file(str(DATA / "tools.json"), "/data/tools.json"),
)


def _requests() -> list[dict]:
    """e002's requests with one user turn, the kind a single recording can stand for."""
    rows = [json.loads(line) for line in Path("/data/e002.jsonl").read_text().splitlines() if line.strip()]
    return [row for row in rows if len(row["turns"]) == 1 and row["turns"][0]["role"] == "user"]


def _schemas() -> dict:
    entries = json.loads(Path("/data/tools.json").read_text())["tools"]
    return {entry["tool"]["function"]["name"]: entry["tool"] for entry in entries}


def _expected(row: dict) -> str:
    answer = row["known_answer"]
    if answer["decision"] == "tool_call":
        return "\n".join(_call_text(c["name"], c["arguments"]) for c in answer["tool_calls"])
    if answer["decision"] == "confirm":
        pending = "\n".join(_call_text(c["name"], c["arguments"]) for c in answer["pending_calls"])
        return f"Ask for a yes first, then:\n{pending}"
    return f"No call. {answer['decision'].replace('_', ' ')}: {answer.get('reply', '')}".strip()


def _call_text(name: str, arguments: dict) -> str:
    return f"{name}({json.dumps(arguments, ensure_ascii=False)})"


def _wav(path: str) -> str:
    """The recording as base64 mono 16 kHz PCM16 WAV, cut at the 30-second limit the scoring client keeps."""
    import librosa  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    samples, _ = librosa.load(path, sr=16000, mono=True, duration=MAX_SECONDS)
    buffer = io.BytesIO()
    sf.write(buffer, samples, 16000, subtype="PCM_16", format="WAV")
    return base64.b64encode(buffer.getvalue()).decode()


def _start(name: str, source: list[str], log) -> subprocess.Popen:
    # examples/gemma4/serve.sh's arguments as modal_audiofc.serving gives them, with the GPU shared in two.
    serve = [
        "/opt/server/bin/vllm", "serve", *source, "--port", str(PORTS[name]),
        "--host", "127.0.0.1", "--dtype", "bfloat16", "--max-model-len", "16384", "--max-num-seqs", "1",
        "--gpu-memory-utilization", "0.44", "--limit-mm-per-prompt", '{"image":16,"audio":3}',
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
        "--worker-cls", "examples.gemma4.vllm_worker.Gemma4Worker",
    ]  # fmt: skip
    env = {
        **os.environ,
        "FLASHINFER_WORKSPACE_BASE": f"{ROOT}/flashinfer",
        "VIRTUAL_ENV": "/opt/server",
        "PATH": "/opt/server/bin:" + os.environ["PATH"],
    }
    return subprocess.Popen(serve, cwd="/bench", stdout=log, stderr=log, env=env)


def _ready(name: str) -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORTS[name]}/v1/models", timeout=5)
    except OSError:
        return False
    return True


@app.cls(gpu="L40S", volumes={ROOT: volume}, timeout=3600, scaledown_window=600, max_containers=1)
@modal.concurrent(max_inputs=8)
class Talk:
    @modal.enter()
    def boot(self) -> None:
        """Both servers start one after the other in the background, so the page answers while they load."""
        if not Path(CHECKPOINT, "config.json").is_file():
            raise FileNotFoundError(f"no merged model at {CHECKPOINT}")
        self.rows, self.schemas = _requests(), _schemas()
        self.status = "loading the untrained model"
        self.failure = ""
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        sources = {
            "base": [REPO, "--revision", REVISION, "--tokenizer-revision", REVISION],
            "ours": [CHECKPOINT, "--served-model-name", REPO],
        }
        for name, source in sources.items():
            log_path = f"/tmp/server-{name}.log"
            server = _start(name, source, open(log_path, "w"))  # noqa: SIM115 - held for the server's lifetime
            deadline = time.monotonic() + 900
            while not _ready(name):
                if server.poll() is not None or time.monotonic() > deadline:
                    tail = Path(log_path).read_text()[-4000:]
                    self.failure = f"the {name} server did not start:\n{tail}"
                    return
                time.sleep(3)
            self.status = "loading our model" if name == "base" else "ready"

    def _wait(self) -> None:
        deadline = time.monotonic() + 1200
        while self.status != "ready":
            if self.failure:
                raise RuntimeError(self.failure)
            if time.monotonic() > deadline:
                raise TimeoutError("the models did not load within 20 minutes")
            time.sleep(2)

    def _ask(self, name: str, row: dict, audio: str) -> str:
        from openai import OpenAI  # noqa: PLC0415
        from request_prompt import offered_tools, shown_tools, system_message  # noqa: PLC0415

        client = OpenAI(base_url=f"http://127.0.0.1:{PORTS[name]}/v1", api_key="none", timeout=300)
        messages = [
            {"role": "system", "content": system_message(row["context"])},
            {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}}]},
        ]
        tools = offered_tools(shown_tools(row, self.schemas))
        start = time.monotonic()
        response = client.chat.completions.create(
            model=REPO, messages=messages, tools=tools, tool_choice="auto", **SETTINGS
        )
        message = response.choices[0].message
        lines = [_call_text(c.function.name, json.loads(c.function.arguments)) for c in message.tool_calls or []]
        if message.content and message.content.strip():
            lines.append(f'Says: "{message.content.strip()}"')
        return "\n".join(lines or ["(empty reply)"]) + f"\n\n({time.monotonic() - start:.1f} s)"

    def answer(self, row: dict, recording: str) -> tuple[str, str]:
        """What each model does on hearing ``recording`` as the user's turn of ``row``."""
        self._wait()
        audio = _wav(recording)
        with ThreadPoolExecutor(2) as pool:
            base, ours = pool.map(lambda name: self._ask(name, row, audio), ("base", "ours"))
        return base, ours

    @modal.method()
    def selftest(self, count: int) -> list[dict]:
        picked = random.Random(0).sample(self.rows, count)
        out = []
        for row in picked:
            base, ours = self.answer(row, f"{CLIPS}/{row['id']}-u1.wav")
            out.append({"id": row["id"], "said": row["turns"][0]["written"], "expected": _expected(row), "base": base, "ours": ours})  # fmt: skip
        return out

    @modal.asgi_app()
    def ui(self):
        import gradio as gr  # noqa: PLC0415
        from fastapi import FastAPI  # noqa: PLC0415

        def draw():
            row = random.choice(self.rows)
            tools = ", ".join(row["tools"])
            clip = f"{CLIPS}/{row['id']}-u1.wav"
            prompt = f"### Say this\n> {row['turns'][0]['written']}\n\n<small>{row['id']} · {row['category']}</small>"
            return row, prompt, clip, _expected(row), tools, "", ""

        def run(row, recording):
            if not row:
                return "Press New request first.", ""
            if not recording:
                return "Record your voice, or keep the loaded clip.", ""
            try:
                return self.answer(row, recording)
            except Exception as error:  # noqa: BLE001 - shown on the page, where the person is
                return f"Failed: {error}", ""

        with gr.Blocks(title="Untrained vs ours") as demo:
            gr.Markdown(
                "## Untrained Gemma 4 E2B vs our model, hearing the same voice\n"
                "Press **New request**, then record yourself saying the sentence (or say it your own way), and"
                " press **Run**. The synthesized clip of the request is loaded already, so Run also works without"
                " recording. Right after the page opens, both models need about 5 minutes to load."
            )
            row = gr.State(None)
            status = gr.Markdown()
            with gr.Row():
                draw_button = gr.Button("New request")
                status_button = gr.Button("Are the models ready?", size="sm")
            prompt = gr.Markdown()
            recording = gr.Audio(
                sources=["microphone", "upload"], type="filepath", label="Your voice (replaces the loaded clip)"
            )
            run_button = gr.Button("Run", variant="primary")
            with gr.Row():
                base = gr.Textbox(label="Untrained E2B", lines=7)
                ours = gr.Textbox(label="Ours (Run A on b003)", lines=7)
            with gr.Accordion("The stored right answer", open=False):
                expected = gr.Textbox(show_label=False, lines=3)
            with gr.Accordion("Tools offered to both", open=False):
                tools = gr.Markdown()
            draw_button.click(draw, None, [row, prompt, recording, expected, tools, base, ours])
            run_button.click(run, [row, recording], [base, ours])
            status_button.click(lambda: f"**Models:** {self.failure or self.status}", None, status)

        password = os.environ.get("TALK_PASSWORD")
        if not password:
            # Every container builds the page, the self-test's too; without a password it serves nothing.
            locked = FastAPI()
            locked.get("/")(
                lambda: {"error": "Serve with TALK_PASSWORD set: the page is open to anyone with its address."}
            )
            return locked
        return gr.mount_gradio_app(FastAPI(), demo, path="/", auth=("team", password), allowed_paths=[CLIPS])


@app.local_entrypoint()
def selftest(count: int = 3) -> None:
    for result in Talk().selftest.remote(count):
        print(f"--- {result['id']}: {result['said']}\nexpected: {result['expected']}")  # noqa: T201
        print(f"untrained: {result['base']}\nours:      {result['ours']}")  # noqa: T201
