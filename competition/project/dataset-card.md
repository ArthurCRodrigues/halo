---
pretty_name: Spoken tool-calling requests with known answers
language:
- en
task_categories:
- automatic-speech-recognition
- audio-classification
tags:
- tool-calling
- function-calling
- speech
- synthetic
- halo-competition
- white-circle-halo-competition
license: apache-2.0
dataset_info:
- config_name: b002-run-a
  features:
  - name: id
    dtype: string
  - name: category
    dtype: string
  - name: messages
    dtype: string
  - name: tools
    dtype: string
  - name: audios
    list: binary
  splits:
  - name: train
    num_bytes: 1539459794
    num_examples: 4890
  - name: test
    num_bytes: 31899013
    num_examples: 100
  download_size: 1529715353
  dataset_size: 1571358807
- config_name: b002-run-b
  features:
  - name: id
    dtype: string
  - name: category
    dtype: string
  - name: messages
    dtype: string
  - name: tools
    dtype: string
  - name: audios
    list: binary
  splits:
  - name: train
    num_bytes: 1147677932
    num_examples: 3695
  - name: test
    num_bytes: 22120526
    num_examples: 70
  download_size: 1138496451
  dataset_size: 1169798458
configs:
- config_name: b002-run-a
  data_files:
  - split: train
    path: b002-run-a/train-*
  - split: test
    path: b002-run-a/test-*
- config_name: b002-run-b
  data_files:
  - split: train
    path: b002-run-b/train-*
  - split: test
    path: b002-run-b/test-*
---

# Spoken tool-calling requests with known answers

A synthetic English speech dataset for the White Circle [Halo Competition](https://whitecircle.com/halo/competition) Gemma post-training track (`ft-gemma`), used to train [ArthurCRodrigues/gemma-4-E2B-it-spoken-tool-calls](https://huggingface.co/ArthurCRodrigues/gemma-4-E2B-it-spoken-tool-calls) with [Halo](https://github.com/whitecircle/halo). It trains an audio-capable model to interpret spoken requests, select a tool and supply its arguments, or ask for clarification or confirmation. The tool responses in the dataset are simulated.

## Contents and splits

The full v9 Run A source corpus is `b003` through `b009`. These seven batches contain 35,000 training requests and 46,249 original WAVs. A request may have several spoken user turns. The archive also contains 84 replacement WAVs for `b003`; these are alternate takes of existing turns.

| Training batch | Requests | Original WAVs | Speech model |
|---|---:|---:|---|
| b003 | 5,000 | 6,610 | Kokoro-82M |
| b004 | 5,000 | 6,602 | Qwen3-TTS |
| b005 | 5,000 | 6,611 | Qwen3-TTS |
| b006 | 5,000 | 6,594 | Qwen3-TTS |
| b007 | 5,000 | 6,596 | Qwen3-TTS |
| b008 | 5,000 | 6,616 | Qwen3-TTS |
| b009 | 5,000 | 6,620 | Qwen3-TTS |

The version 6 batch `b002` is retained for earlier experiments. The Hub configurations `b002-run-a` and `b002-run-b` contain packed training examples for those experiments, with their own train and test splits and binary audio. The development sets `e001` (500 requests, generator v2) and `e002` (1,000 requests, generator v6) are for evaluation. The project also evaluates on `real1-reviewed`, a separate set of consenting volunteers' recordings. Those voices are outside this synthetic training corpus.

## Trace a request and its audio

| File | What to read |
|---|---|
| `requests/<batch>.jsonl` | One row per request. The `id` gives the batch and row number. `split`, `category` and `context` specify the scenario. `tools` lists offered names, `turns` contains written and spoken forms, and `known_answer` records the expected calls or reply. `hard_values` identifies details such as codes, dates and e-mail addresses. |
| `clips/<batch>/clips.jsonl` | Join `id` to the request row. `turn` is the one-based position among user turns. The manifest gives the WAV path, speaker label, duration and synthesizer. An `augmentation` entry records the effects applied where present. |
| `clips/<batch>/<id>-u<n>.wav` | The audio for that user turn, mono PCM16 at 16 kHz. |
| `clips/<batch>/checks/` | Format and recognizer reports for the archived v9 batches. Earlier batches may have `check.json` and `dropped.jsonl` directly in the clip folder. |
| `clips/b003/remake/` | Alternate WAVs, manifest and report. Match by request ID and turn before applying any replacement. |
| `voices/libritts_r/refs/voices.jsonl` | For a Qwen3 voice label, the LibriTTS-R reference file, reference transcript and source utterance ID. |

For example, `clips/b004/b004-000319-u1.wav` is the first user turn of `b004-000319` in `requests/b004.jsonl`. Read that turn's `spoken` field for the intended speech and the `clips/b004/clips.jsonl` entry for its actual voice and TTS model. The `known_answer` field gives the expected tool call.

## How the data was made

1. **Request text and labels.** The team wrote a tool library and phrase bank. The seeded Python generator chooses a valid answer first, then constructs a scenario and its written and spoken turns from that answer. It invokes no language model to generate the released requests or label them. Tool schemas define types, required fields and constraints. The generator balances eight scenario categories, including single and multiple calls, dependent calls, clarification, confirmation and requests outside the offered tools. It uses distinct tool pools for train, development and fresh evaluation.
2. **Reproducibility.** `b003` through `b009` were generated with version 9, seed equal to the batch number, and `--train 5000`. The competition fork's `competition/data/batches.jsonl` records each generator version, seed, mix and checksums. Use the v9 `competition/data/tools.json` and phrase bank for those rows. The Hub's top-level `tools.json` is the earlier library archived with `b002`. The generator and matching inputs are pinned at [the b003 creation commit](https://github.com/ArthurCRodrigues/halo/tree/52d881c14c3b6981d818571db79a28ca6b5fe271/competition) and [the b004–b009 creation commit](https://github.com/ArthurCRodrigues/halo/tree/498641bd73bb2e185fa9b1608d28b6ee110745eb/competition).
3. **Speech.** The synthesis script takes each user turn's `spoken` text and keeps the same voice for a request's turns. It assigns voices by hash within split-specific pools. `b003` uses Kokoro's built-in English voices. `b004`–`b009` use Qwen3-TTS and 23 voices from a pool of 35 LibriTTS-R `dev-clean` references. The reference selection script and attribution are in [the reference archive](https://huggingface.co/datasets/ArthurCRodrigues/halo-spoken-tool-calls/blob/main/voices/libritts_r/README.md). Synthesis is converted to mono PCM16 at 16 kHz. A seeded portion of the Qwen3 clips has light background noise and room reflections, recorded in the clip manifest.

## The submitted model's training audio: rounds two and three

The submitted model was trained on `r3-v1`: 36,086 rows built from the archives below, packed with
`competition/tools/modal_pack_self_distill.py` in the fork. Each archive holds a batch's clean and augmented
clips, already filtered by the recognizer check and, in round three, by the manual exclusions; the fork's
`competition/project/results/training-tests/round2-inputs-*.json` and `round3-inputs.json` record each archive's
commit and SHA-256.

| Folder | Batches | Voices |
|---|---|---|
| `round2-inputs/` | b003 to b009 | b004 to b007: Qwen3-TTS clones of LibriTTS-R speakers (the v9 clips). b003, b008, b009: Qwen3-TTS-12Hz-1.7B-Base cloning 1,207 Common Voice 17 Portuguese speakers |
| `round3-inputs/` | b004 to b007 | A second voicing: Qwen3-TTS cloning 1,335 Common Voice 17 speakers of es, fr, de, it, ru, zh-CN, ja, ko, hi and ar, none with an English Common Voice clip |

About a quarter of the clips carry one seeded effect (noise, speed, room or phone sound); the rest are clean. The answers the model learned are base
Gemma 4 E2B's own, given the written request (`answers/` and the fork's `competition/data/*-reading-answers.jsonl`).
Qwen3-TTS sometimes spoke the reference speaker's own sentence before the request; 14 voices and 388 requests
found that way are left out of round three (`round3-excluded.json` in the fork).

## Checkpoints

`checkpoints/` holds every model the team trained and scored, each a full Gemma 4 E2B fine-tune or audio-side
retrain, kept so that each result in the fork can be traced to its weights. They are derivatives of Gemma 4 E2B
and follow the Gemma terms of use, not this dataset's license. The submitted model is
`checkpoints/sd2-bridge-beta1-lr0.0001-full-20261211T185105Z-19f597a4-served` at revision `88417fac`, also
published on its own as the model above.

## Checks and limitations

- The request checker compared all 40,500 archived request rows in batches `b001`–`b009` with the tool schemas and the pinned AudioFC reference material and reported zero problems. The overlap checker compared the 40,400 training rows with the 1,000-row `e002` set and found no near duplicates at its threshold. The checks concern the comparisons and thresholds described in the [overlap report](https://github.com/ArthurCRodrigues/halo/blob/fbc921a28d048589f14a96427597ac0ec81d1905/competition/project/results/training-tests/data-overlap-b001-b009-2026-12-08.md).
- Archive checks matched the expected user-turn WAVs to the manifests for `b003`–`b009`. The format checks for `b004`–`b009` recorded zero missing or refused clips. Whisper large-v3-turbo checks the wording and hard values. An e-mail or name flagged by the recognizer can reflect its spelling choice. The reports should be treated as diagnostics alongside the audio.
- A reviewer listened to 20 randomly selected synthetic clips per Qwen3 batch, 120 in total. Two samples had accented but understandable pronunciations of “reais”. Three changed the order of day and month in speech while preserving the date. The review recorded no exclusions in that sample.
- Synthetic voice coverage, delivery and noise differ from real speech. E-mails, codes and names can remain ambiguous, and the voice and domain mix is limited. Use held-out recordings to assess transfer to real speakers.

## Access

Anyone can fetch the full v9 source corpus at a pinned revision with:

```bash
hf download ArthurCRodrigues/halo-spoken-tool-calls --repo-type dataset --revision 668a627dac4f310f965f675969dbfede8be11a6b --include 'requests/b00[3-9].jsonl' --include 'clips/b00[3-9]/**' --local-dir data/hf
```

The packed historical configurations can be loaded with `load_dataset("ArthurCRodrigues/halo-spoken-tool-calls", "b002-run-a")` or `b002-run-b`.

## Licenses and attribution

- Kokoro-82M and Qwen3-TTS model weights are licensed Apache 2.0. [Kokoro model card](https://huggingface.co/hexgrad/Kokoro-82M) · [Qwen3-TTS model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)
- LibriTTS-R references are CC BY 4.0. Credit Yuma Koizumi et al., *LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus* (2023). The reference WAVs are stored as distributed by LibriTTS-R. [LibriTTS-R source and license](https://www.openslr.org/141/)
- Common Voice 17.0 references are CC0-1.0 ([fsicoli/common_voice_17_0](https://huggingface.co/datasets/fsicoli/common_voice_17_0) at `8262c16b`, a copy of Mozilla Common Voice 17.0).
- The requests, answers, tool library and synthetic audio made by the team are released under Apache 2.0. The voices they imitate come from the corpora above under those corpora's licenses.
- `checkpoints/` follows the Gemma terms of use.
