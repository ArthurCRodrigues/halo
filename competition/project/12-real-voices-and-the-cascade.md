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

Run `b003-heard` separately after the plain comparison. Hold the request IDs, clips and training settings
fixed so the comparison can show what changes when the answer includes a transcript before the tool call.
The launcher currently selects held-out IDs using the run name, so align those IDs before comparing the
two variants.

## Files

| What | Where |
|---|---|
| Scores | `results/devset/e2b-listening-real1-ours-score.json`, `results/devset/run-a-listening-real1-ours-score.json`, `results/devset/e2b-reading-e002-heard-e2b-ours-score.json` |
| Transcripts | `../data/e002-heard-e2b.jsonl` (each turn's `written` is the transcript, `written_before` the request's own text) |
| Commands | `modal run competition/tools/modal_devset.py::transcribe --out <file>`, then `devset_transcribe.py rows`, then `modal_devset.py::predict --mode reading --rows e002-heard-e2b`; `modal_devset.py::predict --mode listening --rows real1 --clips real1` |
