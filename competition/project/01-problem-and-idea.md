# The problem and the idea

Gemma 4 E2B understands a spoken request less well than the same request in writing. This page says what that
costs, why it happens and what we will build. The tests behind each number are on
[How we got here](02-how-we-got-here.md).

## The problem

Give Gemma 4 E2B one request in two forms and it gives two different answers. The example below is scenario
`afc-549` of the AudioFC benchmark, from our own runs.

```mermaid
flowchart LR
    R["Spoken request<br/>'Estimate my cart total<br/>shipping to 1-0-0-1-1 ...'"]
    R --> A["Audio recording"]
    R --> T["Written transcript"]
    A --> L["Gemma 4 E2B<br/>listening"]
    T --> D["Gemma 4 E2B<br/>reading"]
    L --> X["postal_code: 100111<br/>wrong"]
    D --> Y["postal_code: 10011<br/>right"]
```

The recording is clear. An independent speech recognizer transcribes it as "1-0-0-1-1". E2B hears the request,
picks the right tool and still writes one digit too many.

Across the 1,000 scenarios of AudioFC the same model passes 54.2% when it listens and 67.9% when it reads. Both
numbers are from our runs with the benchmark's own code and its GPT-5.4 judge, one run per mode.

![Where Gemma 4 E2B stands on spoken tool calling](figures/scoreboard.svg)

Three facts about the gap shape the project:

- It is in the details. Where E2B calls the right tools in both modes, it reproduces every argument exactly in
  49.9% of scenarios by ear and 63.0% on paper. Phone numbers, codes and emails fall from 68.8% to 52.8%.
- It is not the audio. An independent recognizer heard the correct value in 39 of 42 sampled clips that E2B got
  wrong.
- It is larger in the smaller model. The same comparison on Gemma 4 E4B gives 61.5% by ear and 67.3% on paper.

## Why it happens

Gemma 4's audio input was trained for transcription and translation. The
[Gemma documentation](https://gemma.ai/get-started/capabilities/audio/) says the small models "are trained for
multilingual speech recognition" and for speech translation, and the
[Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770) evaluates audio on two benchmarks only, FLEURS for
transcription and CoVoST for translation. Neither source reports tool calling from audio.

A gap between reading and listening is known for speech models in general.
[Xiang et al.](https://arxiv.org/abs/2510.12116) report "a 25% performance decline on speech inputs" for speech
models against their text base models. [Hsu et al.](https://arxiv.org/abs/2603.01502) measure Qwen2.5-Omni at
72.7 on a reasoning benchmark from text and 59.9 from speech.

Exact values are the known weak point of speech. [Hume AI](https://www.hume.ai/blog/asr-entity-accuracy-benchmark)
tested 45 transcription systems and found that the 37 with a word error rate under 10% still got between 58% and
82% of entities right. [Laskar et al.](https://arxiv.org/abs/2605.15104) converted text tool-calling
benchmarks to speech and conclude that the losses "most often reflect misunderstandings of argument values in the
speech". A tool call is made of exact values, so a model that transcribes well can still call the wrong number.

## Why it matters

E2B and E4B are the Gemma models built for phones and laptops, and speech is the natural way to ask a phone to do
something. An assistant that texts the wrong number or tracks the wrong parcel fails in the way users forgive
least. On AudioFC, E2B currently sits below Liquid AI's audio model of the same size class, which
[Liquid reports at 58.1%](https://huggingface.co/LiquidAI/LFM3-Audio-2B), and well below Gemma 4 E4B at 72.4%.

## The idea

E2B already knows how to answer two thirds of these requests when it sees the words, so the knowledge exists and
only has to reach the listening pathway. We train E2B listening on spoken requests whose right answer is known,
because each request is written from its answer. No person writes a label.

A second, smaller run asks why the training works. It uses the same recordings with the answers E2B gives when it
reads the request. That is the method of [DiVA](https://arxiv.org/abs/2410.02678),
[BLSP](https://arxiv.org/abs/2309.00916), [AudioChatLlama](https://arxiv.org/abs/2311.06753) and
[AzeroS](https://arxiv.org/abs/2601.06086), which train a speech front end on a text model's own answers to
transcripts. Those works attach a new speech encoder to a text-only model. We apply it to a released small model
that already listens, on tool calling, where the loss shows up in exact values and a public benchmark can score
it.

## The proposed solution

Every training example is built backwards from its answer, so the correct tool call is known before any model
sees the request.

```mermaid
flowchart TD
    C["1. Pick a tool call<br/>the known answer"] --> W["2. Write a request that asks for it"]
    W --> S["3. Synthesize the request as speech"]
    S --> A["Run A example<br/>audio and tools in, known answer out"]
    C --> A
    W --> T["4. E2B reads the request as text<br/>and writes its tool call"]
    T --> K{"5. Does its call<br/>match the known answer?"}
    C --> K
    K -- yes --> B["Run B example<br/>audio and tools in, E2B's call out"]
    K -- no --> Q["Set aside<br/>kept for a later comparison"]
    S --> B
    A --> H["6. Student, Gemma 4 E2B listening,<br/>is trained in Halo"]
    B --> H
```

The same recordings feed two training runs that differ only in where the answers come from. Where the right
answer is a question or a refusal, run A's answer is that reply, written from the phrase bank.

| Run | The answers come from | What the run shows |
|---|---|---|
| A, the main run | The known answer the example was built from | How far training on this data moves listening |
| B, a side run on 5,000 examples | Gemma 4 E2B reading the request, kept where it matches the known answer | Where the gain comes from. If B scores close to A, the requests E2B cannot answer even by reading add little, and the gain comes from what the model already knew. |

A third run, with a larger Gemma as the teacher, was dropped on 6 December 2026. With the match filter, its kept
answers would be the known answers. The reasons are on [Decisions](03-decisions.md#how-we-train-and-compare).

The training data uses its own tools, names and voices. None of it comes from AudioFC, which we keep as the
final exam and touch only at milestones.

## What success looks like

| Outcome | AudioFC score of E2B listening | What we could claim |
|---|---|---|
| Today | 54.2% | |
| Clear result | 58% or more | Past the audio model of its size class |
| Target | about 68% | E2B listens as well as it reads |
| Stretch | 72% or more | E2B matches the model twice its size |

A run of AudioFC moves by about 1.6 points from sampling alone, so a gain under 4 or 5 points would not count as
a result.

## What is new and what is not

- Not new: training a speech pathway on a text model's answers. The four papers above did it first.
- Not new: fine-tuning on generated data whose answers are known.
- New: the measurement that a released Gemma model loses 13.7 points between reading and listening on tool
  calling, and that the loss sits in exact values.
- New: applying the method to Gemma 4 E2B inside Halo, which could not train on audio before this competition.
- New, if it works: a small Gemma that acts on speech as well as it acts on text, with scores on a benchmark we
  did not write.
- New, if run B comes close to run A: evidence that the gap sits in hearing, on requests the model can already
  answer by reading.
