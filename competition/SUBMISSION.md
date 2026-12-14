# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-E2B-it
- Best-use tracks: modal, openrouter
- Team lead: @ArthurCRodrigues
- Team: @ArthurCRodrigues, @juliaborbaf, @gnvr29
- Branch of the public fork that holds the final code: work
- Writeup: https://huggingface.co/spaces/ArthurCRodrigues/halo-writeup
- Post on X: https://x.com/artcrodrigues/status/2132281952300376506

## What changed and why

Gemma 4 E2B passes 67.9% of AudioFC's spoken tool-calling scenarios when it reads the request and 54.2% when it
hears it. We retrain only its audio bridge, `model.embed_audio` (2.4 million weights), by self-distillation in
Halo, which runs the model twice on each row. The student hears a synthetic recording; the teacher, the same
model with gradients off, hears it and also reads its transcript, on rows whose answer is a tool call. The loss is
the next-token loss on base E2B's own reading answer plus the reverse KL divergence from student to teacher. The
language model stays frozen, so text-only behaviour is unchanged, and no person labels an answer. The training data is 36,086 spoken examples (23,393 requests generated
by a program over 70 tools, 12,693 of them voiced twice), spoken by Qwen3-TTS cloning LibriTTS-R and Common Voice speakers. All of it lives
under `competition/`: data generation, synthesis, training launchers and the exam.

## Result

AudioFC v1.0, listening, share of the 1,000 scenarios passed, judged by GPT-5.4: base Gemma 4 E2B 0.542, ours
0.605. One judged pass per model, limited mode, sampling at temperature 1 without a decoding seed; training seed
42 on one H100. About half of the gain is dates: listening, base E2B writes 2024 where the scenario gives 2026.
Without the scenarios where either model gets the year wrong, the gain is +3.1 points (+0.4 to +5.8).

| Kind of scenario | Base | Ours |
|---|---:|---:|
| one call, single turn (320 scenarios) | 0.6438 | 0.6781 |
| one call, with history (199 scenarios) | 0.5829 | 0.6332 |
| several calls, single turn (140 scenarios) | 0.5143 | 0.5714 |
| several calls, with history (101 scenarios) | 0.4455 | 0.5446 |
| calls that depend on earlier results (100 scenarios) | 0.43 | 0.49 |
| should ask for missing information (60 scenarios) | 0.3 | 0.55 |
| should ask for confirmation first (40 scenarios) | 0.2 | 0.225 |
| should say no tool applies (40 scenarios) | 0.85 | 0.9 |

## How to reproduce

Training (`run.command`, one H100 on Modal, 3.4 hours):

```bash
modal run competition/tools/modal_self_distill.py::train --modules bridge --beta 1 --learning-rate 1e-4 --epochs 1 --steps 0 --dataset /mnt/halo/final/self-distill-round2/r3-v1
```

It reads the packed dataset `r3-v1`, which `competition/project/13-final-run-checks.md` rebuilds from the published
archives. The exam (`finetune.eval_command`):

```bash
modal run competition/tools/modal_audiofc.py::exam --name submission --checkpoint ArthurCRodrigues/gemma-4-E2B-it-spoken-tool-calls
```

The exam serves on one L40S GPU on Modal, about 45 minutes with the judge. It needs a Modal account and an
OpenRouter key (`OPENROUTER_API_KEY`) in the Modal secret `openrouter`; `--name base` examines base E2B the same way.

## What it builds on

- [whitecircle/halo#345](https://github.com/whitecircle/halo/pull/345) by @isHeSatoshi: audio rows on the raw VLM path for Gemma 4 12B, merged into this branch.

## Limits

It closes 6.3 of the 13.7 points between listening and base E2B reading on AudioFC (67.9%), about half of it from dates. Requests that need confirmation before acting stay weak (22.5%; base reading 27.5%). Only English requests were tested. Our real-voice test set is small: 323 requests from 17 speakers, mostly Brazilian, on phones. Training audio is synthetic.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ArthurCRodrigues, 2026-12-05
- Rules read and accepted by: @gnvr29, 2026-12-07
- Rules read and accepted by: @juliaborbaf, 2026-12-08
