# Can Gemma teach itself to listen by reading?

> "Could you make a hands-free call for me?"

Gemma 4 E2B read that request and asked whom to call. Given the audio, it sent the phone tool
a request to call `O'brien` on mobile. The speaker had never named anyone.

We played the same recording after training. Gemma asked, "Who would you like to call?"

Those are simulated calls from `afc-171` in Liquid AI's [AudioFC](https://huggingface.co/datasets/LiquidAI/audio-fc).
It tests whether a model can choose a tool, supply the right details and recognize when to ask a question.
Across 1,000 English scenarios, the same model passed 67.9% by reading and 54.2% by listening.
We used Gemma's own written answers to teach it to act on speech. Listening rose to **60.5%**.
We recovered 46% of the gap by changing one layer between the audio encoder and the language model.
The biggest surprise was how often the fix involved a year nobody said.

[Model](https://huggingface.co/ArthurCRodrigues/gemma-4-E2B-it-spoken-tool-calls) ·
[Training data](https://huggingface.co/datasets/ArthurCRodrigues/halo-spoken-tool-calls) ·
[Code](https://github.com/ArthurCRodrigues/halo/tree/work/competition) ·
[Scores](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/results/scores.tsv)

Team lead: @ArthurCRodrigues

Team members: @gnvr29 and @juliaborbaf

## Why listening matters

Speaking is how people use an assistant when typing is hard: while driving or cooking, with low vision or
a motor disability, or when reading and writing take effort. E2B is small enough to run on a phone, so it
has to understand speech without help from a server.

Writing the speech down first does not rescue it. On our development set, base E2B passed 73.6% reading each
written request. Listening, it passed 50.2%. When it [transcribed each recording and then read its own
transcript](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/12-real-voices-and-the-cascade.md#the-cascade),
it passed 50.2% again. Its transcript held no more than its ears had caught, so the fix had to be in the
listening.

## A 29-point gain that almost disappeared

Our first approach gained 29.4 percentage points on our development set. On AudioFC it gained half a point.

| Model | Dev | AudioFC | Phones |
|---|---:|---:|---:|
| Base Gemma 4 E2B | 50.2% | 54.2% | 28.3% |
| Full v9 | 79.6% | 54.7% | 45.2% |
| Audio bridge | 65.5% | 60.5% | 36.3% |

Our development set and the 323 reviewed phone recordings shared a script generator with training.
AudioFC gave us a different author, different tools and a different speech synthesizer. It also let us compare speech with the transcript of the very same request.

In [full v9](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/14-the-audiofc-exam.md),
we trained the audio bridge and small additions to the language model called LoRA adapters. We used
our generator's answers as targets. On AudioFC, errors in the choice of tools fell from 146 to 104.
But the model dropped details. It searched for a place and left out "in Chicago". It listed subscriptions
and forgot the filter for active ones. The gains on tool choice barely covered the new mistakes.

Could we improve listening with the language model frozen?

## One layer, two ways to answer

Gemma's audio encoder turns speech into a sequence of numbers. A layer called `model.embed_audio`
converts those numbers into inputs the language model can use. We trained just those 2,359,296 weights.
Our [training audit](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/results/training-tests/sd2-bridge-beta1-lr0.0001-full-20261211T185105Z-19f597a4.json)
shows that the bridge was the only array of weights that changed. Text-only requests bypass it entirely.

Our program chose an answer first and built an English request around it. We generated 35,000
requests across 70 tools. Base E2B read each request. We kept its own answers when they passed checks against the known
answer. Nobody had to label a recording. We kept AudioFC out of training and model selection. Our
[overlap check](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/14-the-audiofc-exam.md#how-it-was-run)
found no matches at the 80% similarity threshold for tool names, descriptions or user turns.

During training, Halo ran the same model twice. On the first pass it heard the recording and learned to
produce the saved answer. On the second pass it also saw the transcript when the answer called a tool.
We trained the first pass to match the second pass's probabilities for each next piece of the answer.
We call this self-distillation. At test time, Gemma gets the spoken request without a transcript.

Why withhold the transcript for questions and refusals? In a pilot, given "get me a data pass" with
no size or duration, Gemma reading alone asked for details. With both inputs it tried to buy 1 GB for seven days.
Across 60 development requests missing information, adding the transcript to speech cut the pass rate
from 67.8% to 30.0%.

In [round two](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/15-audio-only-self-distillation.md#round-two-with-the-teacher-off),
we switched off the second pass while keeping the training examples and settings fixed. The second pass added 2.7 points on synthetic development speech and 0.4 on reviewed phone recordings (95% interval
−2.4 to +3.3). We did not test that control on AudioFC, so we cannot assign the 6.3 points to distillation alone.

We used Qwen3-TTS to speak the requests in voices drawn from LibriTTS-R and Common Voice. The final
36,086 training rows include 12,693 second recordings of existing requests. We varied noise, speed,
room acoustics and phone filtering. Whisper checked details such as codes and phone numbers. We exempted
emails because the recognizer often misspelled them.

[Reviewing the clips](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/15-audio-only-self-distillation.md#review-of-the-round-three-clips)
caught a problem the number checks missed. Some synthetic speakers recited part of their reference
sentence before the request. We excluded 388 requests from the new recordings because of repeated reference speech
or faulty openings. We later found 148 faulty openings in the earlier Portuguese batch. Those rows stayed
in both rounds so we could compare the effect of adding voices.

## Where the 63 extra passes came from

On AudioFC, the bridge passed 129 scenarios that base failed and lost 66 that base passed.
The net gain was 6.3 percentage points, with a paired 95% interval of +3.6 to +9.0.

![AudioFC pass rates for base listening, trained listening and base reading across all eight tasks](https://huggingface.co/spaces/ArthurCRodrigues/halo-writeup/resolve/main/submission-by-task.svg)

The largest percentage-point gain was on requests like the hands-free call. When a detail was missing, Gemma
went from asking correctly in 18 of 60 cases to 33. It still guessed. In `afc-305`, the speaker asked
to go backward in the current episode. Base asked how far. Our model chose ten seconds.

Asking permission was harder. When the assistant needed confirmation before acting, base passed 8 of
40 and the bridge passed 9. Even reading, base passed only 11. In our training data, just 51 of 1,400
confirmation requests survived the written-answer checks. Relying on Gemma to supply good answers
left us few examples of a skill it already struggled with.

### The year nobody said

In `afc-8`, the speaker wanted a rental car from October 10 to October 12. The system date was
September 29, 2026. Base searched for the right days in 2024. The bridge searched in 2026.

After seeing errors like this, we grouped the scenarios by whether any reference call contained a date
in `YYYY-MM-DD` form. We used the benchmark answers to define the groups, independently of which model won.

| Reference calls | Base passes | Bridge passes | Net change |
|---|---:|---:|---:|
| With a date | 53 / 216 | 93 / 216 | +40 |
| All others | 489 / 784 | 512 / 784 | +23 |

All 216 dated scenarios used 2026 in the reference calls. Base returned at least one 2024 date in
53 of those scenarios. The bridge did so once. Other arguments also changed, so we cannot credit all 40 extra passes to
the year. Across the other 784 scenarios, the gain was 2.9 points.

The speaker never said "2026" in the rental request. Changing the audio bridge
affected how Gemma used written context, even when it already had the spoken days right.
We still don't know why.

## What carried over to people

Seventeen volunteers, mostly Brazilian, recorded English requests on their phones with consent. On 323
reviewed recordings, the bridge gained **8.0 points** over base (95% interval +3.9 to +12.2). On the
earlier 240 recordings as received, it went from 29.2% to 34.9%. Neither set went into training.

These were scripted requests. On the 14 reviewed recordings where none of the tools applied, the score
fell from 76.2% to 52.4%. We would want a voice assistant to handle that case reliably before letting it
act on someone's behalf.

We also tried training the encoder with the bridge, 307 million weights in all. That model beat the
bridge on reviewed recordings (40.6% versus 36.3%) and lost on synthetic development speech
(63.7% versus 65.5%). The next test we would run is to ask people to describe a goal in their own
words and compare both models on those recordings.

## Why we chose 60.5% when we had 61.1%

Round three added English recordings in the voices of speakers of ten more languages. Before training it, we agreed to replace round two if the new model gained more than one
point on our development set. Within a point, the original phone recordings would decide. The extra
voices took the development score from 64.4% to 65.5%. That picked round three. The same rule later
kept the bridge over the larger encoder run, which never went to AudioFC.

On AudioFC, round two scored 61.1% and round three scored 60.5%. The paired difference was −0.6 points
(95% interval −3.0 to +1.8). We have no clear evidence that the extra voices improved AudioFC.
The useful finding held in both rounds. We could improve spoken tool use while leaving every weight
in the language model untouched.

## How to reproduce

From the root of the [work branch](https://github.com/ArthurCRodrigues/halo/tree/work), check the
headline against the saved judgments with Python alone. This takes no GPU or API key.

```bash
results=competition/project/results/audiofc
python competition/tools/analysis/afc_paired.py \
  "$results/e2b-listening-judged-scores.jsonl" \
  "$results/sd3-bridge-b1-listening-judged-scores.jsonl"
```

We report AudioFC's first response (`limited`). Scoring the full interaction (`continued`) gave 53.8%
and 60.4%. The benchmark offered 20 tools and sampled at temperature 1, top-p 0.95 and top-k 64
without a fixed decoding seed. We judged one pass per model. Two further bridge passes ran automatic
checks only. The paired normal interval measures variation across scenarios in the judged pass.

Our [development tests](https://github.com/ArthurCRodrigues/halo/blob/work/competition/data/README.md#scoring-the-development-set)
used three samples per request and Gemma 4 31B as judge. We resampled requests to calculate paired
intervals. On the phone tests we resampled recordings, so the interval does not measure uncertainty
across new speakers. The development set had 985 scored requests. When we synthesized those scripts
using new Common Voice speakers, base scored 38.5% and the bridge 53.1%.

### Run AudioFC again

Each [evaluation](https://github.com/ArthurCRodrigues/halo/blob/work/competition/tools/modal_audiofc.py)
needs Modal, an L40S GPU and a Modal secret named `openrouter` containing `OPENROUTER_API_KEY`.
Allow about 45 minutes per model and budget for GPU time and judging. Use fresh output names for repeats.

```bash
modal run competition/tools/modal_audiofc.py::exam --name base
modal run competition/tools/modal_audiofc.py::exam --name submission \
  --checkpoint ArthurCRodrigues/gemma-4-E2B-it-spoken-tool-calls
```

### Retrain the bridge

Follow the [archive and packing commands](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/13-final-run-checks.md#the-submitted-round-3-run)
with your active Modal profile and `huggingface` secret to build `r3-v1` on the `halo-runs-v2` volume. The packer
holds out 100 requests and excludes their second recordings. The [launcher](https://github.com/ArthurCRodrigues/halo/blob/work/competition/tools/modal_self_distill.py)
overrides the [Halo config](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/configs/e2b-self-distill-audio-only.yaml)
to train the bridge alone. We used supervised loss plus reverse KL divergence at equal weight, seed 42,
one epoch, a batch of four and a cosine learning rate schedule starting with five warmup steps.

```bash
HALO_SELF_DISTILL_GPU='H100!' modal run competition/tools/modal_self_distill.py::train \
  --modules bridge --beta 1 --learning-rate 1e-4 --epochs 1 --steps 0 \
  --dataset /mnt/halo/final/self-distill-round2/r3-v1
```

A rebuild matched all 20 steps of a separate H100 trial exactly. An H200 repeat differed by up to
0.03375 in loss. We have not repeated the full 9,022-step training run.

### Check the date split

Run this from the same checkout with PyArrow installed and [AudioFC v1.0](https://huggingface.co/datasets/LiquidAI/audio-fc/blob/960a9181620488a1770e61376643aef218ee9f41/data/v1.0.parquet)
saved as `v1.0.parquet`. It groups the existing judgments without calling the judge again.

```python
import json
import re

from competition.tools.analysis import afc_paired as paired
from competition.tools.analysis.reference_match import RESULTS, load_predictions, load_rows

rows = load_rows("v1.0.parquet")
dated = {
    key for key, row in rows.items()
    if any(re.search(r"\d{4}-\d{2}-\d{2}", str(json.loads(step)["expected_function_calls"]))
           for step in row["expected_outputs"])
}
runs = []
for name in ("e2b", "sd3-bridge-b1"):
    scores = paired.load(RESULTS / f"{name}-listening-judged-scores.jsonl")["limited"]
    calls = load_predictions(name, "listening")
    assert rows.keys() == scores.keys() == calls.keys()
    print(name, sum(bool(re.search(r"2024-\d\d-\d\d", str(calls[k]["calls"]))) for k in dated))
    runs.append(scores)
for group in (dated, rows.keys() - dated):
    print(paired.compare(*({k: run[k] for k in group} for run in runs)))
```

## Third-party materials

| Material | Version and use |
|---|---|
| [Halo](https://github.com/whitecircle/halo) | 1.3.0, base `b33183ca`, with [audio support by @isHeSatoshi](https://github.com/whitecircle/halo/pull/345) |
| [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it) | `3e22461f`, base and training answers |
| [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it) | `842da379`, development judge |
| [AudioFC](https://huggingface.co/datasets/LiquidAI/audio-fc) | v1.0, data `960a9181`, [code](https://github.com/Liquid4All/audio-fc/tree/14871d48c967ee2adff5ffff497bb8bb1329aa25) `14871d48`, scorer `semantic_v32` |
| [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | 12Hz 1.7B Base, qwen-tts 0.1.1, training speech |
| [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) | 82M, kokoro 0.9.4, early runs and development speech |
| [LibriTTS-R](https://www.openslr.org/141/) | Koizumi et al. (2023), reference clips at `c03fe1e6`, CC BY 4.0 |
| [Mozilla Common Voice](https://huggingface.co/datasets/fsicoli/common_voice_17_0) | 17.0, `8262c16b`, reference speakers in 11 languages |
| Whisper | large-v3-turbo, faster-whisper 1.2.1, speech checks |
| GPT-5.4 | `openai/gpt-5.4`, AudioFC judge with medium reasoning effort |

## Platforms used

- **Modal** ran [speech synthesis and checks](https://github.com/ArthurCRodrigues/halo/blob/work/competition/tools/modal_synthesize.py),
  training and evaluation. The submitted run took 3.4 hours on one H100 80 GB.
- **OpenRouter** served GPT-5.4 for [AudioFC judging](https://github.com/ArthurCRodrigues/halo/blob/work/competition/tools/modal_audiofc.py).
  The submitted model's judged pass cost $11.78.
- **Cloudflare** hosted our volunteer recording page and stored the recordings in R2.
- **Hugging Face** hosts the checkpoint, datasets and writeup. **GitHub** hosts the code and run records.
