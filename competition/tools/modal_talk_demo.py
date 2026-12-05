"""Talk to base Gemma 4 E2B / E4B from a browser, and compare what it does when it hears you with what it does when
it reads the same words.

    modal run competition/tools/modal_talk_demo.py::selftest        # one clip from the smoke set through every mode
    TALK_PASSWORD=<pick one> modal serve competition/tools/modal_talk_demo.py   # browser demo while the command runs
"""

import os

import modal

ROOT = "/mnt/halo"
MODELS = {"E2B": "google/gemma-4-E2B-it", "E4B": "google/gemma-4-E4B-it"}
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
    .apt_install("ffmpeg")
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
    .env({"HF_HOME": f"{ROOT}/hf", "TALK_PASSWORD": os.environ.get("TALK_PASSWORD", "")})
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
        processor = transformers.AutoProcessor.from_pretrained(MODELS[size])
        model = auto.from_pretrained(MODELS[size], dtype=torch.bfloat16, device_map="cuda").eval()
        _loaded[size] = (processor, model)
    return _loaded[size]


def _clip(path: str) -> str:
    """The recording as mono 16 kHz PCM16 WAV, cut at the model's 30-second limit."""
    import librosa  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    samples, _ = librosa.load(path, sr=16000, mono=True, duration=MAX_SECONDS)
    out = f"{path}.16k.wav"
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
    clip = _clip(recording)
    heard = _generate(size, "Transcribe", audio=clip)
    if task == "Transcribe":
        return heard, "(same as the transcript)", "(nothing to compare: reading the words is the answer)"
    from_audio = _generate(size, task, audio=clip)
    reference = typed.strip() or heard
    from_text = _generate(size, task, text=reference)
    return heard, from_audio, from_text


@app.function(gpu="L4", volumes={ROOT: volume}, timeout=1800)
def selftest_remote(size: str = "E2B") -> dict:
    clip = f"{ROOT}/smoke/clips/00000.wav"
    return {task: respond(size, task, clip, "") for task in TASKS}


@app.function(gpu="L4", volumes={ROOT: volume}, timeout=3600, scaledown_window=300, max_containers=1)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def ui():
    import gradio as gr  # noqa: PLC0415
    from fastapi import FastAPI  # noqa: PLC0415

    with gr.Blocks(title="Gemma 4: hearing vs reading") as demo:
        gr.Markdown(
            "## Does small Gemma understand you as well when it listens as when it reads?\n"
            "Record up to 30 seconds. The first reply to a model takes about a minute while it loads."
        )
        with gr.Row():
            size = gr.Radio(list(MODELS), value="E2B", label="Model")
            task = gr.Radio(list(TASKS), value="Call a tool", label="Task")
        recording = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your voice")
        typed = gr.Textbox(
            label="What you actually said (optional)",
            info="Leave empty to compare against the model's own transcript.",
        )
        run = gr.Button("Run", variant="primary")
        heard = gr.Textbox(label="What it heard (its transcript)")
        with gr.Row():
            from_audio = gr.Textbox(label="Its reply when it LISTENS (audio only)", lines=6)
            from_text = gr.Textbox(label="Its reply when it READS the words", lines=6)
        gr.Markdown("Tools available in 'Call a tool': " + ", ".join(t["function"]["name"] for t in TOOLS))
        run.click(respond, [size, task, recording, typed], [heard, from_audio, from_text])

    password = os.environ.get("TALK_PASSWORD")
    if not password:
        raise RuntimeError("Set TALK_PASSWORD before serving: the page is reachable by anyone who has its address.")
    return gr.mount_gradio_app(FastAPI(), demo, path="/", auth=("team", password))


@app.local_entrypoint()
def selftest(size: str = "E2B") -> None:
    for task, (heard, from_audio, from_text) in selftest_remote.remote(size).items():
        print(f"--- {task}\n heard:      {heard}\n from audio: {from_audio}\n from text:  {from_text}")  # noqa: T201
