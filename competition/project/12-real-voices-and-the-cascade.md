# Real voices, and the model's own transcript

Two measurements of 8 December 2026 on where listening loses. On the recordings people made of development
requests, untrained E2B passes 29.2% and run A 35.4%. On the synthesized clips of the same requests they pass
51.5% and 66.3%. And untrained E2B reading its own transcript of each clip passes 50.2% of the development set,
the same as when it listens.

## The real voices

By 7 December, 12 people had recorded 240 requests of the [real-voice script](../data/README.md#the-real-voice-script):
84 distinct development requests, several read by more than one person. They are scored as their own set,
`real1` ([real_voice_rows.py](../tools/real_voice_rows.py)), one row per recording, under our harness with three
answers each and seed 0, judged as the development set is. The synthesized column is the same requests in the
exam's Kokoro clips, weighted by how often each was recorded.

| Model | Real voices | Same requests, synthesized | Same requests, reading |
|---|---:|---:|---:|
| Untrained E2B | 29.2% (23.8 to 35.0) | 51.5% | 67.8% |
| Run A | 35.4% (30.1 to 41.1) | 66.3% | 77.2% |
| Gain of run A | +6.3 (1.4 to 11.0) | +14.7 (8.6 to 21.0) | |

Intervals are bootstrap intervals over the 240 recordings. Run A's gain holds on human voices, at less than
half its size on synthesized ones.

The recordings are harder for any listener, not only for Gemma. The recognizer that checks clips (Whisper
large-v3-turbo) writes 87 of 319 recorded turns exactly, against 980 of 1,326 Kokoro turns, and 48 of 55 codes,
against 238 of 242. Per speaker it changes between 2 and 22 characters in 100, against 1.6 for Kokoro. The
recordings were made on phones and laptops in ordinary rooms.

What this cannot tell: 240 recordings from 12 people are a small sample, the speakers are not a sample of
AudioFC's voices, and two speakers recorded fewer than five requests. Every training clip so far comes from one
synthesizer, so the gap is a measure of how far a Kokoro-trained model carries to other voices, and it says
that more voices in training ([More voices, some noise](https://halo.acrodrigues.com)) matter as much as more
requests.

## The cascade

[devset_transcribe.py](../tools/devset_transcribe.py) asked untrained E2B to transcribe each clip of the
development set, with no tools and no instructions beyond the request for a transcript, greedily. The
development set was then written again with each user turn replaced by that transcript
(`e002-heard-e2b.jsonl`), and untrained E2B read it under the usual instructions.

| Untrained E2B | Score |
|---|---:|
| Reading the written request | 73.6% |
| Listening to the clip | 50.2% |
| Reading its own transcript of the clip | 50.2% |

The cascade and listening are equal (paired difference 0.0 points, -2.8 to 3.2), and they fail different
requests: 131 pass in two answers of three or more only through the transcript, 128 only by listening. So for
the untrained model the loss is in what it hears, not in acting on sound instead of text: its own transcript
holds no more than its ears gave it.

What the transcript holds, value by value, where the stored value can be found by string: 240 of 262 digit
strings, 168 of 236 codes, 112 of 194 phone numbers, 30 of 30 spelled names and 17 of 79 e-mail addresses.
Listening and acting, the same model writes 67.7% of digit strings right ([page 09](09-what-runs-a-and-b-get-wrong.md)),
against 92% in its transcript.

## What follows

A listener that writes down what it heard before it acts can be trained with no person's label, since every
training request carries the words that were said. [assemble_rows.py](../tools/assemble_rows.py) `--heard`
builds such rows: each assistant turn that makes calls opens with "Heard: " and each user turn not yet written
down.

Train plain Run A on `b003` first, starting from the same base Gemma and using the tuned `b002` settings
(H100, seed 42, two epochs, learning rate `1e-4`, LoRA rank 16 and a trainable audio projector).
Compare against tuned `b002` Run A on the same `e002` requests with the same prompt and scoring settings.
Report exact email and phone argument accuracy on their respective subsets, task success on requests with
a user turn of at least 40 spoken words, and overall task success. Score both checkpoints on the same
`real1` recordings to check transfer to human speech. Record the training row count and evaluation denominators.

The plain run uses 4,900 training rows and 100 held-out rows. The assembled rows have SHA-256
`6648c21c774424e5482eced80628ab9a3efbd706b85a42d60d85cf585e053c0f`.
The [one-step H100 check](https://modal.com/apps/gnvr29/main/ap-u8mHAzpev1ivJmendYog5P) passed, and the
[two-epoch run](https://modal.com/apps/gnvr29/main/ap-44uePDqrXJw1aUG7HWfzSF) started on 8 December 2026.

The plain run finished at step 2,450. Its merged checkpoint is
`/mnt/halo/models/run-b003-20261208T195644Z-1df9b844-checkpoint-2450-merged-b2052d7c`.
Commit `18951347` records the graded predictions for both evaluations. The `e002` comparison uses
985 eligible requests, three responses per request, base seed 0, the same listening harness and complete
judge verdicts for both models.

| Metric | Tuned Run A on `b002` | Plain Run A on `b003` | Change (percentage points) |
|---|---:|---:|---:|
| Overall task success | 72.69% | 76.45% | +3.76 |
| Exact email when the right tool was selected | 41/220 (18.64%) | 45/213 (21.13%) | +2.49 |
| Exact phone when the right tool was selected | 466/506 (92.09%) | 499/523 (95.41%) | +3.32 |
| Task success with a user turn of at least 40 spoken words | 528/933 (56.59%) | 580/933 (62.17%) | +5.57 |
| Task success on the preliminary `real1` set (240 recordings) | 40.83% | 44.31% | +3.48 |

The long-turn subset has 311 requests, selected by counting whitespace-separated words in each user's
`spoken` text. Email and phone denominators differ because the scorer counts arguments conditional on
the model choosing the right tool. The paired 95% interval for the overall `e002` gain is +1.73 to +5.82
points across requests. This comparison uses one training run per batch.

Run `b003-heard` separately after the plain comparison. Hold the request IDs, clips and training settings
fixed so the comparison can show what changes when the answer includes a transcript before the tool call.
The launcher currently selects held-out IDs using the run name, so align those IDs before comparing the
two variants.

### Results, 8 December

All three runs use run A's tuned recipe: two passes, learning rate 1e-4, rank 16, a trainable audio projector,
seed 42, one H100. They are scored on the same 985 `e002` requests and 240 `real1` recordings, three answers
each, seed 0, with every case judged.

| Training data | e002 | Turn of 40 words or more (311 requests) | E-mails exact | Phones exact | real1 |
|---|---:|---:|---:|---:|---:|
| `b002`, generator version 6 (two-pass run A) | 72.69% | 56.6% | 41 of 220 | 466 of 506 | 40.8% |
| `b003`, generator version 9 | 76.45% | 62.2% | 45 of 213 | 499 of 523 | 44.3% |
| `b003`, writing "Heard:" before each call | 75.06% | 61.3% | 41 of 216 | 488 of 523 | 40.8% |

Paired over requests, `b003` beats `b002` by 3.76 points on `e002` (1.73 to 5.82) and by 3.47 on `real1`
(-0.97 to 7.50). Writing the words first does not help: it is 1.39 points under plain `b003` on `e002` (-3.01
to 0.20) and 3.47 under on `real1` (-7.22 to 0.56).

The two `b003` runs did not train on exactly the same rows. The plain run holds 34 requests that the recognizer
check later dropped, and its dataset was packed before 40 remade clips replaced the first ones. The launcher
also draws the 100 held-out rows by a hash of the run name, so about 100 more rows differ. Those are about 3% of the
rows, small beside a difference that leans the other way on both sets.

The server returns no text before a call (1 answer of 2,549 with calls carries any), so these scores cannot
show whether the model wrote its transcript before calling. E-mail addresses stay near 20% exact in every run.

## Files

| What | Where |
|---|---|
| Scores | `results/devset/e2b-listening-real1-ours-score.json`, `results/devset/run-a-listening-real1-ours-score.json`, `results/devset/e2b-reading-e002-heard-e2b-ours-score.json` |
| Transcripts | `../data/e002-heard-e2b.jsonl` (each turn's `written` is the transcript, `written_before` the request's own text) |
| Commands | `modal run competition/tools/modal_devset.py::transcribe --out <file>`, then `devset_transcribe.py rows`, then `modal_devset.py::predict --mode reading --rows e002-heard-e2b`; `modal_devset.py::predict --mode listening --rows real1 --clips real1` |

## Rescoring the reviewed real voices

The recording review approved 447 clips from 18 speakers. The rebuilt evaluation
contains 323 complete speaker requests (130 distinct prompts) with 430 clips
from 17 speakers. The other 17 approved clips belong to incomplete requests.
The original 240-row results above describe the preliminary set, which included
26 rows affected by clips later rejected. Use the reviewed set for new scores.
Use Arthur's converted folders and their manifests from
`arthurcrodrigues` → `halo-runs` → `/recordings/real1-reviewed/`. Build the
reviewed set under a new name so the original evaluation stays reproducible.

```bash
review_dir="$(mktemp -d)"
mkdir "$review_dir/source"
modal volume get --profile arthurcrodrigues halo-runs \
  /recordings/real1-reviewed "$review_dir/source"
python competition/tools/real_voice_rows.py \
  --clips "$review_dir/source/real1-reviewed" --out-clips "$review_dir/clips" \
  --out-rows competition/data/real1-reviewed.jsonl --expected-rows 323
modal volume put --profile arthurcrodrigues halo-runs \
  "$review_dir/clips" /clips/real1-reviewed
HALO_VOLUME=halo-runs modal run --profile arthurcrodrigues competition/tools/modal_devset.py::predict \
  --mode listening --rows real1-reviewed --clips real1-reviewed \
  --harness ours --samples 3 --base-seed 0
```

For the trained comparison, repeat the prediction command with `--checkpoint`
set to the merged checkpoint in Arthur's volume and `--name` set to a unique
model label. Grade the predictions with `devset_score.py` and resolve any
outstanding judge cases before comparing scores.

On the reviewed set, base Gemma 4 E2B scored **28.28%** (95% interval
23.74% to 33.13% across requests). It produced 969 responses, three per
request at base seed 0, with zero server rejections and no unresolved judge
cases. See the [score file](results/devset/e2b-listening-real1-reviewed-ours-score.json)
and the [Modal run](https://modal.com/apps/arthurcrodrigues/main/ap-PhTsj7gqBvFkl7MJUXxuH8).
The trained checkpoint comparison is tracked in `j4-real`.
