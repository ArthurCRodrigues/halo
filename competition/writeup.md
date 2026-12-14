# Can Gemma teach itself to listen by reading?

> "Could you make a hands-free call for me?"

Gemma 4 E2B **read** that request and asked whom to call. However when **listening**, it sent the phone tool
a request to call `O'brien` on mobile. The speaker had never named anyone.

After training, we played the same audio again. Gemma asked, "Who would you like to call?"

Those are simulated calls from `afc-171` in Liquid AI's [AudioFC](https://huggingface.co/datasets/LiquidAI/audio-fc).
It tests whether a model can choose a tool, supply the right details and recognize when to ask a question.

Before working on Gemma, we ran initial benchmarks: across 1,000 English scenarios, the same model passed 67.9% by reading and 54.2% by listening. Text reaches the language model as exact token embeddings, while speech arrives as soft tokens built by the audio encoder. That conversion loses detail. Listening, the model acts on a blurrier request than when it reads.

We used Gemma's own written answers to teach it to act on speech, changing only the layer between the audio
encoder and the language model. Listening rose to **60.5%**. About half of that gain came from somewhere we did
not expect: the trained model stopped writing dates in the wrong year ([Date arguments](#date-arguments)). The
rest is Gemma acting better on what it hears, and on real volunteers' voices it passed 8 points more.

[Model](https://huggingface.co/ArthurCRodrigues/gemma-4-E2B-it-spoken-tool-calls) ·
[Training data](https://huggingface.co/datasets/ArthurCRodrigues/halo-spoken-tool-calls) ·
[Code](https://github.com/ArthurCRodrigues/halo/tree/work/competition) ·
[Scores](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/results/scores.tsv)

**Team:** [Arthur Rodrigues](https://github.com/ArthurCRodrigues), [Júlia Borba](https://github.com/juliaborbaf)
and [Gabriel N. V. Resende](https://github.com/gnvr29)

**Team lead:** [@ArthurCRodrigues](https://github.com/ArthurCRodrigues)

## Why listening matters

People rely on voice controls when driving or cooking, or when limited mobility makes typing
difficult. In the call example, a perfect transcript still leaves the recipient unknown.
The assistant needs to ask for a name before it can use the phone tool.

We tested whether Gemma could handle speech better by transcribing it first. On our development
set, base E2B passed 73.6% of requests when it read the original text and 50.2% when it heard
the recording. When we [gave it its own transcript](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/12-real-voices-and-the-cascade.md#the-cascade),
it passed 50.2% again (paired difference 0.0 points, 95% interval −2.8 to +3.2). The two failed
different requests, but neither did better overall: the loss happens when sound becomes what the model reads.

During training we had both the recording and the original request. That let us train Gemma
to give the same answer from audio that it gave from text.

## Comparing two training approaches

We started with **supervised fine-tuning (SFT)**. We paired each spoken request with a target
answer and trained Gemma to predict that answer one token at a time.

Both approaches trained the **audio bridge**, the layer that projects the audio encoder's
output into the language model's text embedding space.

- **[Standard SFT](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/14-the-audiofc-exam.md).**
  Our request generator supplied the target answers. Alongside the bridge, we trained small
  sets of weights in the language model's attention layers using low-rank adaptation (LoRA).
- **SFT + self-distillation.** For our submission, we trained only the bridge. We used Gemma's
  own answers to the written requests as the SFT targets. For tool calls, we also taught Gemma
  to match the predictions it made when it could read the transcript while listening.

| Model | Development set | Volunteer recordings | AudioFC |
|---|---:|---:|---:|
| Base Gemma 4 E2B | 50.2% | 28.3% | 54.2% |
| Standard SFT (bridge + LoRA) | **79.6%** | **45.2%** | 54.7% |
| SFT + self-distillation (bridge only) | 65.5% | 36.3% | **60.5%** |

The standard SFT model performed best on both sets we created. Our development requests and
the scripts volunteers read came from the same generator we used for training. AudioFC uses
different wording, tools and a different speech synthesizer. It also lets us test the same
request in speech and in writing.

On AudioFC, the standard SFT model corrected more of base Gemma's mistakes than the submitted
model did. It also failed about twice as many scenarios that base Gemma had passed.

| Compared with base Gemma | Newly passed | Newly failed | Net gain |
|---|---:|---:|---:|
| Standard SFT (bridge + LoRA) | 138 | 133 | +5 |
| SFT + self-distillation (bridge only) | 129 | 66 | +63 |

For example, in `afc-56` all three models called the defogger and destination search tools.
Base Gemma searched for `Lake Shore Plaza, Chicago`. The submitted model searched for
`Lakeshore Plaza, Chicago`. The judge accepted both spellings. The standard SFT model failed
because its query, `Lakeshore Plaza`, left out the city.

The two approaches differed in training data, target answers and trainable layers. To measure
what self-distillation added to SFT, we also ran a separate experiment holding all three fixed.

## Training the submitted model

Only the 2,359,296 weights in [`model.embed_audio`](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/13-final-run-checks.md#the-submitted-round-3-run)
receive updates. Text-only requests bypass this layer.

### Preparing the SFT targets and recordings

Our generator picked a target action and built an English request around it. Base E2B read each
request. We kept its answer if it passed checks against the target. This gave us a way to train
on Gemma's own phrasing without asking anyone to label recordings. We kept AudioFC out of training
and checkpoint selection and [checked for overlap](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/14-the-audiofc-exam.md#how-it-was-run)
in tool names, descriptions and user turns. We found no matches at the 80% similarity threshold.

We synthesized speech with Qwen3-TTS using reference voices from LibriTTS-R and Common Voice.
Of the 36,086 training examples, 12,693 were second recordings of existing requests. We varied
speed, background noise, room acoustics and phone filtering. We used Whisper to check codes and
phone numbers. We excluded email addresses from this check because of transcription errors.

During [audio review](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/15-audio-only-self-distillation.md#review-of-the-round-three-clips),
we found that some synthetic voices repeated part of the reference clip before the request. We excluded
388 requests from the new batch for this or other faulty openings. We later found the same fault in
the earlier batch of Portuguese reference voices: 9 of its 1,207 voices leaked, and 148 requests had a faulty
opening, about 1% of that batch. We kept that batch unchanged when
we added the second recordings so we could measure the effect of the extra voices.

### Adding self-distillation to SFT

We used Gemma as its own teacher. Halo runs the current model twice on each training example.

1. The **student** hears the recording and predicts each token of the saved answer.
2. The **teacher** uses the current model with gradients disabled. It hears the same recording.
   When the target answer is a tool call, it also reads the transcript.

We kept the SFT loss, which rewards the student for predicting the next token in the saved
answer. We added a second term, reverse KL divergence, with equal weight (`beta = 1`). It
measures how far the student's next-token probabilities diverge from the teacher's at each
answer position. At inference, Gemma gets no transcript.

We limited the transcript to tool calls because it sometimes encouraged guessing. In a pilot,
Gemma read "get me a data pass" and asked for details. Given both the recording and the text,
it tried to buy 1 GB for seven days. Across 60 development requests with missing information,
adding the transcript to the audio reduced the pass rate from 67.8% to 30.0%. For questions
and refusals, both passes therefore receive the same audio input.

### How much did self-distillation add?

In a [controlled comparison](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/15-audio-only-self-distillation.md#round-two-with-the-teacher-off),
we trained only the bridge in both runs. Both used one recording per request and the
same written answers from Gemma. We changed only the weight on the distillation term.

| Training objective | Development set | Volunteer recordings |
|---|---:|---:|
| SFT alone (`beta = 0`) | 61.7% | 34.1% |
| SFT + self-distillation (`beta = 1`) | 64.4% | 34.5% |

Adding self-distillation helped more on the development set than on volunteer recordings.
We did not run this control on AudioFC, so we cannot say how much of the benchmark gain
came from self-distillation.

## AudioFC results

The submitted model improved over base Gemma by **6.3 percentage points** (paired 95% confidence
interval +3.6 to +9.0); about half of it is dates ([below](#date-arguments)). The largest gain was in
asking for missing details, as in the opening example. Gemma passed 33 of 60 cases after training, up from 18.

![AudioFC pass rates for base listening, trained listening and base reading across all eight tasks](https://huggingface.co/spaces/ArthurCRodrigues/halo-writeup/resolve/main/submission-by-task.svg)

Some requests still prompted a guess. In `afc-305`, the speaker asked to go back in the current
episode. Base Gemma asked how far. The trained model chose ten seconds.

When Gemma needed permission before acting, it passed 8 of 40 cases before training and 9
afterward. Even with the original text, base Gemma passed only 11. That weakness also affected
our training data. Few of Gemma's written answers to confirmation requests passed our checks.

### Date arguments

In `afc-8`, the speaker asked for a rental car from October 10 to October 12. The system
provided September 29, 2026 as the current date. Both models got the month and days right.
Base Gemma searched in 2024 and the trained model searched in 2026.

After reviewing the errors, we grouped scenarios by whether a reference tool call contained
a date in `YYYY-MM-DD` format.

| Reference calls | Base Gemma | Submitted model | Net change |
|---|---:|---:|---:|
| With a date | 53 / 216 | 93 / 216 | +40 |
| All others | 489 / 784 | 512 / 784 | +23 |

Base Gemma returned a 2024 date in 53 of the dated scenarios. The trained model did so once. Other
arguments changed too, so we cannot attribute all 40 extra passes to the year.

The judge's reason for a failure names the year in 51 of base Gemma's scenarios and 3 of the
submitted model's. Leaving out those 52 scenarios, the submitted model still gains **3.1 points**
(95% interval +0.4 to +5.8, paired bootstrap over scenarios). So about half of the 6.3 points is
the year. In the other half, asking for missing details is the largest part (33 of 60 cases
passed, up from 18). Base Gemma also wrote the wrong year when it
*read* the request, in 25 scenarios, so this is not a hearing error: training the bridge changed
how the frozen language model uses the date in the system prompt, although no training example
used AudioFC's prompt. We do not know why yet.

Every reference date falls in 2026. That leaves two explanations open. The trained model may
use the system date more reliably, or it may favor 2026. Our training requests argue against
the second: 41% of them are set in 2027, where writing 2026 would be wrong. Replaying the same
recordings with different system dates would settle it.

## Volunteer recordings

Seventeen volunteers, mostly Brazilian, recorded English requests on their phones with consent.
On 323 reviewed recordings, the pass rate rose from 28.3% to 36.3% (paired gain of 8.0 points,
95% confidence interval +3.9 to +12.2). On the earlier set of 240 recordings before review,
the scores were 29.2% and 34.9%. We used no volunteer audio for training.

On the 14 reviewed recordings where none of the available tools could help, the pass rate fell
from 76.2% to 52.4%. Before deploying this model, we would test that failure mode on a larger
set of unscripted requests.

## How we selected the submitted model

We compared two versions of the bridge-only model. The first trained on one recording per
request. For the second, we added another recording of some requests, using reference voices
from speakers of ten more languages. All requests remained in English.

Before training with the extra voices, we agreed to switch models if the development score
improved by more than one percentage point. If the scores were within a point, the original
volunteer recordings would decide. The development score rose from 64.4% to 65.5%, so we
selected the model trained with extra voices.

On AudioFC, the model trained with one recording per request scored 61.1%. The submitted model
scored 60.5%. The paired difference was −0.6 points (95% confidence interval −3.0 to +1.8).
Both models improved over base Gemma. We have no clear evidence that adding voices improved
AudioFC performance.

We also tried updating the audio encoder along with the bridge. That model scored higher than
the submitted model on the reviewed recordings (40.6% versus 36.3%) and lower on the development
set (63.7% versus 65.5%). Under the same selection rule, we kept the bridge-only model and
did not evaluate the larger model on AudioFC.

## How to reproduce

From the root of the [work branch](https://github.com/ArthurCRodrigues/halo/tree/work), run the
following command with Python. It compares base Gemma first with the standard SFT model
and then with the submitted model. In each comparison, `only a` counts scenarios that only
base Gemma passed and `only b` counts scenarios that only the trained model passed.

```bash
results=competition/project/results/audiofc
for model in full-v9-run-a sd3-bridge-b1; do
  python competition/tools/analysis/afc_paired.py \
    "$results/e2b-listening-judged-scores.jsonl" \
    "$results/$model-listening-judged-scores.jsonl"
done
```

We report AudioFC's `limited` score, which focuses on the first response. For the full interaction
(`continued`), base Gemma passed 53.8% and the submitted model passed 60.4%. Each scenario
offered 20 tools. We sampled at temperature 1, top-p 0.95 and top-k 64 without a fixed decoding
seed. GPT-5.4 judged one pass per model. We ran only automatic checks on two more passes of
the submitted model. The paired 95% interval uses a normal approximation across scenarios
within the judged pass. It does not capture variation across decoding runs.

Our [development tests](https://github.com/ArthurCRodrigues/halo/blob/work/competition/data/README.md#scoring-the-development-set)
used three samples per request and Gemma 4 31B to judge cases the automatic checks could not resolve.
We resampled requests to calculate paired intervals. For volunteer data we resampled recordings,
so the interval does not measure uncertainty across new speakers.

We also synthesized the 985 development requests with new Common Voice speakers. On those
recordings, base Gemma scored 38.5% and the submitted model scored 53.1%.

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
with your active Modal profile and `huggingface` secret to build the training dataset
(`r3-v1`) on the `halo-runs-v2` volume. The packing script holds out 100 requests and excludes their second recordings. The [launcher](https://github.com/ArthurCRodrigues/halo/blob/work/competition/tools/modal_self_distill.py)
overrides the [Halo config](https://github.com/ArthurCRodrigues/halo/blob/work/competition/project/configs/e2b-self-distill-audio-only.yaml)
to train the bridge alone. We used seed 42, one epoch, an effective batch size of four and a peak
learning rate of `1e-4` with five warmup steps followed by cosine decay.

```bash
HALO_SELF_DISTILL_GPU='H100!' modal run competition/tools/modal_self_distill.py::train \
  --modules bridge --beta 1 --learning-rate 1e-4 --epochs 1 --steps 0 \
  --dataset /mnt/halo/final/self-distill-round2/r3-v1
```

A rebuild matched all 20 steps of a separate H100 trial exactly. An H200 repeat differed by up to
0.03375 in loss. We have not repeated the full 9,022-step training run.

### Reproduce the date analysis

Run this from the same checkout with PyArrow installed and [AudioFC v1.0](https://huggingface.co/datasets/LiquidAI/audio-fc/blob/960a9181620488a1770e61376643aef218ee9f41/data/v1.0.parquet)
saved as `v1.0.parquet`. It groups the existing judgments without calling the judge again.

```python
import json
import re

from competition.tools.analysis import afc_paired as paired
from competition.tools.analysis.reference_match import RESULTS, load_predictions, load_rows

rows = load_rows("v1.0.parquet")
dates = {
    key: re.findall(r"(\d{4})-\d{2}-\d{2}", str([
        json.loads(step)["expected_function_calls"] for step in row["expected_outputs"]
    ]))
    for key, row in rows.items()
}
dated = {key for key, years in dates.items() if years}
assert {year for years in dates.values() for year in years} == {"2026"}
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

## Related work

Teaching a model's speech side to do what the same model does with text is not new.
[DiVA](https://arxiv.org/abs/2410.02678) (Held et al., 2025) distills a frozen text model's answers to
transcripts into its speech path, [BLSP](https://arxiv.org/abs/2309.00916) (Wang et al., 2023) trains an
adapter so the model behaves the same whatever the input, and
[AudioChatLlama](https://arxiv.org/abs/2311.06753) (Fathullah et al., 2023) trains only the audio encoder on
a frozen model's replies. What we add: a test on tool calls, where one misheard code or one guessed name
breaks the action; a teacher that reads the transcript only when the answer is a tool call, because on
requests with missing details the transcript made the teacher guess (67.8% to 30.0% passed); a frozen language model with
one trained layer, so text behaviour cannot change; and the date effect above.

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
