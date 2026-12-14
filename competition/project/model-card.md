---
license: gemma
base_model: google/gemma-4-E2B-it
pipeline_tag: audio-text-to-text
library_name: transformers
tags:
  - gemma4
  - function-calling
  - tool-use
  - speech
  - halo
  - white-circle-halo-competition
datasets:
  - ArthurCRodrigues/halo-spoken-tool-calls
---

# Gemma 4 E2B, spoken tool calls

Gemma 4 E2B with its audio bridge retrained so that it acts on a spoken request the way it acts on the same
request in writing. Made for White Circle's [Halo Competition](https://whitecircle.com/halo/competition)
(track `ft-gemma`) and trained with [Halo](https://github.com/whitecircle/halo).

## What changed

Only the audio bridge changed: `model.embed_audio`, the projection from the audio encoder into the language
model, 2,359,296 weights. The audio encoder and the language model are base Gemma 4 E2B's, tensor for tensor,
so everything the model does with text and images is unchanged.

Base E2B passes 67.9% of AudioFC's scenarios when it reads the request and 54.2% when it hears it. The bridge
was trained to close that gap by self-distillation in Halo, which runs the model twice on each row. The student
hears a synthetic recording of a request. The teacher, the same model with gradients off, hears it and also reads
its transcript, on rows whose answer is a tool call. The loss is the next-token loss on base E2B's own reading
answer plus the reverse KL divergence from student to teacher (weight 1). No person labelled any answer.

## Results

Judged pass rate, listening, first response. 95% intervals: on AudioFC the paired normal interval over
scenarios; on our own sets a paired bootstrap over requests or recordings.

| Benchmark | Base E2B | This model | Difference |
|---|---:|---:|---:|
| [AudioFC](https://huggingface.co/datasets/LiquidAI/audio-fc), 1,000 scenarios, GPT-5.4 judge | 54.2% | 60.5% | +6.3 (+3.6 to +9.0) |
| Our development set e002, 985 requests, Kokoro voices, 3 samples | 50.2% | 65.5% | +15.3 |
| e002 in Common Voice accents, held-out speakers | 38.5% | 53.1% | +14.6 |
| Real recordings by people, real1-reviewed, 323 requests | 28.3% | 36.3% | +8.0 (+3.9 to +12.2) |

AudioFC was not used to choose this model: a rule written before training chose it on the development set, and
it sat AudioFC once.

## Training

- Base: `google/gemma-4-E2B-it` at revision `3e22461f65e89153144f8adb70e3b8c2cc9845a7`.
- Data: 36,086 spoken examples over 70 tools: 23,393 requests, 12,693 of them voiced a second time. A program
  generated each request from its answer (no language model wrote a request), spoken by Qwen3-TTS-12Hz-1.7B-Base cloning English LibriTTS-R speakers and Common Voice 17 speakers
  of eleven other languages. About a quarter of the clips carry one seeded effect, such as noise, speed, room or
  phone sound; the rest are clean. The answers are base E2B's own, given in writing.
- Settings: Halo self-distillation, learning rate 1e-4, one epoch (9,022 steps), seed 42, one H100 on Modal,
  3.4 hours.

## Limits

- The model learns to hear what base E2B already does when reading, so it is not expected to beat base E2B
  reading (67.9% on AudioFC) overall, and stays below it in every AudioFC category.
- About half of the AudioFC gain is dates: base E2B, listening, writes a 2024 date where the scenario gives 2026
  in 51 scenarios, and this model fixes 35 of them. Without the scenarios where either model gets the year wrong,
  the gain is +3.1 points (+0.4 to +5.8).
- Requests that need a confirmation before acting stay weak. Requests no tool can serve improve on AudioFC, from
  85% to 90%, but fall on our own sets: development 53.5% to 44.7%, volunteers 76.2% to 52.4% on 14 requests.
- The real-voice test set is small: 323 requests read by 17 speakers, mostly Brazilian, on phones.
- English requests only.

## Use

Serve it as you would serve `google/gemma-4-E2B-it`, for example with vLLM and the `gemma4` tool-call parser,
and send audio in the user turn.

## License

Gemma 4 models are provided under the Gemma terms of use; this model follows its base model's license.
