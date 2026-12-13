"""Compare base and trained Gemma 4 on the same recording, or explore hearing versus reading.

    modal run competition/tools/modal_talk_demo.py::selftest        # one clip through both models
    TALK_PASSWORD=<pick one> modal serve competition/tools/modal_talk_demo.py   # browser demo while the command runs
"""

import os
import tempfile
from pathlib import Path

import modal

ROOT = "/mnt/halo"
MODELS = {"E2B": "google/gemma-4-E2B-it", "E4B": "google/gemma-4-E4B-it"}
BASE_REVISION = "3e22461f65e89153144f8adb70e3b8c2cc9845a7"
ROUND_THREE = f"{ROOT}/shared-models/checkpoints/sd2-bridge-beta1-lr0.0001-full-20261211T185105Z-19f597a4-served"
MAX_SECONDS = 30
TASKS = {
    "Transcribe": "Transcribe the following speech segment in its original language. Only output the transcription.",
    "Answer": "Listen to the speaker and answer their request directly and briefly.",
    "Call a tool": "Listen to the speaker and call the tool that fulfils their request. If no tool fits, say so.",
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties)[:required]},
        },
    }
    for name, description, properties, required in [
        ("set_timer", "Start a countdown timer.", {"minutes": {"type": "number"}, "label": {"type": "string"}}, 1),
        (
            "send_message",
            "Send a text message to a contact.",
            {"contact": {"type": "string"}, "text": {"type": "string"}},
            2,
        ),
        ("play_music", "Play music by artist, song or genre.", {"query": {"type": "string"}}, 1),
        (
            "set_thermostat",
            "Set a room's target temperature in Celsius.",
            {"room": {"type": "string"}, "celsius": {"type": "number"}},
            2,
        ),
        ("navigate_to", "Start navigation to a destination.", {"destination": {"type": "string"}}, 1),
        (
            "create_event",
            "Add a calendar event.",
            {"title": {"type": "string"}, "date": {"type": "string"}, "time": {"type": "string"}},
            2,
        ),
        ("turn_lights", "Switch a room's lights.", {"room": {"type": "string"}, "state": {"type": "string"}}, 2),
        ("get_weather", "Get the weather forecast for a city.", {"city": {"type": "string"}}, 1),
    ]
]

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "espeak-ng")
    .pip_install(
        "torch",
        "torchvision",
        "transformers~=5.24",
        "accelerate",
        "librosa",
        "soundfile",
        "pillow",
        "gradio",
        "fastapi[standard]",
    )
    .env({"HF_HOME": f"{ROOT}/hf", "TALK_CHECKPOINT": os.environ.get("TALK_CHECKPOINT", ROUND_THREE)})
)
app = modal.App("gemma-talk-demo", image=image)

_loaded: dict = {}


def _load(size: str):
    """One model on the GPU at a time: an L4 holds E2B or E4B in bf16, not both."""
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    if size not in _loaded:
        _loaded.clear()
        torch.cuda.empty_cache()
        auto = getattr(transformers, "AutoModelForMultimodalLM", transformers.AutoModelForImageTextToText)
        source = os.environ["TALK_CHECKPOINT"] if size == "trained" else MODELS[size]
        if size == "trained" and not Path(source, "config.json").is_file():
            raise FileNotFoundError(f"No trained checkpoint at {source}")
        revision = {"revision": BASE_REVISION} if size == "E2B" else {}
        processor = transformers.AutoProcessor.from_pretrained(source, **revision)
        model = auto.from_pretrained(source, dtype=torch.bfloat16, device_map="cuda", **revision).eval()
        _loaded[size] = (processor, model)
    return _loaded[size]


def _clip(path: str, out: str) -> str:
    """The recording as mono 16 kHz PCM16 WAV, cut at the model's 30-second limit."""
    import librosa  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    samples, _ = librosa.load(path, sr=16000, mono=True, duration=MAX_SECONDS)
    sf.write(out, samples, 16000, subtype="PCM_16", format="WAV")
    return out


def _generate(size: str, task: str, *, audio: str | None = None, text: str | None = None) -> str:
    """One reply. With ``audio`` the model hears the request; with ``text`` it reads it."""
    import torch  # noqa: PLC0415

    processor, model = _load(size)
    if audio is not None:
        content = [{"type": "text", "text": TASKS[task]}, {"type": "audio", "audio": audio}]
    else:
        content = [{"type": "text", "text": f"{TASKS[task]}\n\nThe speaker says: {text}"}]
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tools=TOOLS if task == "Call a tool" else None,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    reply = processor.decode(output[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=task != "Call a tool")
    for marker in ("<turn|>", "<eos>", "<pad>"):
        reply = reply.replace(marker, "")
    return reply.strip()


def respond(size: str, task: str, recording: str | None, typed: str):
    """What the model heard, what it did hearing you, and what it did reading the same words."""
    if not recording:
        return "Record or upload a clip first.", "", ""
    with tempfile.TemporaryDirectory() as tmp:
        clip = _clip(recording, str(Path(tmp) / "input.wav"))
        heard = _generate(size, "Transcribe", audio=clip)
        if task == "Transcribe":
            return heard, "(same as the transcript)", "(nothing to compare: reading the words is the answer)"
        from_audio = _generate(size, task, audio=clip)
        reference = typed.strip() or heard
        from_text = _generate(size, task, text=reference)
        return heard, from_audio, from_text


def compare(recording: str | None):
    """Send the same normalized audio and tool schemas to both models."""
    if not recording:
        return "Record or upload a clip first.", ""
    with tempfile.TemporaryDirectory() as tmp:
        clip = _clip(recording, str(Path(tmp) / "input.wav"))
        replies = (_generate(size, "Call a tool", audio=clip) for size in ("E2B", "trained"))
        return tuple(
            reply.replace("<|tool_call>call:", "").replace("<tool_call|>", "").replace('<|"|>', '"').strip()
            for reply in replies
        )


@app.function(gpu="L4", volumes={ROOT: volume}, timeout=1800)
def selftest_remote(size: str = "") -> dict:
    if not size:
        import subprocess  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            clip = str(Path(tmp) / "timer.wav")
            subprocess.run(["espeak-ng", "-v", "en-us", "-w", clip, "Set a timer for seven minutes."], check=True)
            base, trained = compare(clip)
        if not base or not trained:
            raise ValueError("Both models must return a nonempty response")
        return {"base": base, "trained": trained}
    clip = f"{ROOT}/smoke/clips/00000.wav"
    return {task: respond(size, task, clip, "") for task in TASKS}


@app.function(
    gpu="L4", volumes={ROOT: volume}, timeout=3600, scaledown_window=900, max_containers=1,
    secrets=[modal.Secret.from_dict({"TALK_PASSWORD": os.environ.get("TALK_PASSWORD", "")})],
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def ui():
    import gradio as gr  # noqa: PLC0415
    from fastapi import FastAPI  # noqa: PLC0415

    with gr.Blocks(title="Gemma 4 spoken tool calls") as demo:
        gr.Markdown("## Compare spoken tool calls\nRecord or upload up to 30 seconds in English.")
        recording = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your voice")
        run = gr.Button("Compare models", variant="primary")
        with gr.Row():
            base = gr.Textbox(label="Base Gemma 4 E2B", lines=6, interactive=False)
            trained = gr.Textbox(label="Trained Gemma 4 E2B", lines=6, interactive=False)
        run.click(compare, recording, [base, trained], concurrency_id="model", concurrency_limit=1)
        gr.Markdown("Tools available in 'Call a tool': " + ", ".join(t["function"]["name"] for t in TOOLS))
        with gr.Accordion("Explore hearing versus reading", open=False):
            with gr.Row():
                size = gr.Radio(list(MODELS), value="E2B", label="Model")
                task = gr.Radio(list(TASKS), value="Call a tool", label="Task")
            typed = gr.Textbox(label="Reference transcript (optional)")
            explore = gr.Button("Run audio and text")
            heard = gr.Textbox(label="Transcription", interactive=False)
            with gr.Row():
                from_audio = gr.Textbox(label="Audio response", lines=6, interactive=False)
                from_text = gr.Textbox(label="Text response", lines=6, interactive=False)
            explore.click(
                respond, [size, task, recording, typed], [heard, from_audio, from_text],
                concurrency_id="model", concurrency_limit=1,
            )

    password = os.environ.get("TALK_PASSWORD")
    if not password:
        raise RuntimeError("Set TALK_PASSWORD before serving: the page is reachable by anyone who has its address.")
    # HTTP Basic login: the browser sends it with every request, so it survives a container restart, where
    # Gradio's own login lives in one container's memory and the next container answers 401.
    import base64  # noqa: PLC0415
    import hmac  # noqa: PLC0415

    from fastapi import Request, Response  # noqa: PLC0415

    expected = "Basic " + base64.b64encode(f"team:{password}".encode()).decode()
    web = FastAPI()

    @web.middleware("http")
    async def login(request: Request, call_next):
        if hmac.compare_digest(request.headers.get("authorization", ""), expected):
            return await call_next(request)
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="talk demo"'})

    return gr.mount_gradio_app(web, demo, path="/")


@app.local_entrypoint()
def selftest(size: str = "") -> None:
    for label, result in selftest_remote.remote(size).items():
        print(f"{label}: {result}")  # noqa: T201
