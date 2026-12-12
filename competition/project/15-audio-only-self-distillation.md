# Audio-only self-distillation

The second attempt updates only the audio path. Only Gemma 4 E2B's audio encoder
and the layer that feeds it into the language model train. The language model stays frozen, so every answer the
model gives to a written request stays the base model's own. The target is the model's own behaviour when it reads:
the listening model learns to answer as it would if it had read the request.

## Why this design

[The AudioFC exam](14-the-audiofc-exam.md) showed that the gain on e002 transferred poorly to AudioFC. The training generator's style is one possible cause. The new design tests whether changing only the audio path improves listening across datasets.

| What went wrong | What changes |
|---|---|
| Training changed the language model, so the answer style moved toward the generator's | The language model is frozen. Only `model.audio_tower` and `model.embed_audio` train, 307,183,904 parameters, and the launcher verifies the trainable module names and checks three frozen language tensors. |
| The targets were written by the generator | The targets are base E2B's own answers to the written requests (Run B's rows), kept where they match the known answer. |
| The check, `e002`, shared the generator's style | The frozen text path isolates changes to audio processing. Evaluate real voices separately to measure transfer beyond e002. |

## How it trains

Halo's self-distillation trainer runs the same model twice on each training row:

- the student hears the request, as at test time;
- the teacher hears it too and also reads its written transcript, which Halo appends to the last user turn;
- both score the same answer, the model's own reading answer.

The loss is the usual next-token loss on that answer plus `beta` times the reverse KL divergence from the student's
next-token distribution to the teacher's. The divergence is a measure of how far apart the two are at every token
of the answer. The teacher uses the current model in evaluation mode with gradients off, so its audio weights track the student updates. In a multi-turn row, the hint at the last user turn can influence only later tokens. At `beta = 0` the run is plain audio-only SFT on the same rows, the
control.

The launcher is [modal_self_distill.py](../tools/modal_self_distill.py) and the config
[e2b-self-distill-audio-only.yaml](configs/e2b-self-distill-audio-only.yaml). Halo needed no change.

## Tests before training

### Is the teacher good?

Base E2B hearing a request and reading its transcript, in the dev set's hinted mode of
[devset_runner.py](../tools/devset_runner.py), scored on `e002` with the same judge and exclusions as the other
modes:

| `e002`, base E2B | Listening | Reading | Hearing and reading |
|---|---:|---:|---:|
| All requests (985) | 50.2% | 73.6% | 76.2% |
| Single turn, single call | 54.3% | 74.0% | 89.2% |
| Single turn, parallel calls | 40.6% | 78.3% | 77.5% |
| Multi turn, single call | 54.8% | 80.1% | 84.9% |
| Multi turn, parallel calls | 38.6% | 70.9% | 72.0% |
| Sequential dependent calls | 60.3% | 92.3% | 91.0% |
| Clarification required | 67.8% | 83.9% | 30.0% |
| Confirmation required | 0.0% | 0.0% | 0.0% |
| No applicable tool | 53.5% | 39.5% | 41.2% |

The teacher matches or beats reading wherever the answer is a call. Where a detail is missing, it makes one up:
for "get me a data pass" with no size or length, it buys 1 GB for 7 days, where reading alone asks. So the teacher is
used only on rows whose answer is a call. A row whose answer is a question or a refusal carries a blank transcript.
Halo omits the hint for that row. Both branches see the same input, but the trainer does not explicitly mask its divergence to zero. 3,312 of the 3,695 training rows keep the transcript.

### Does it run, and does the teacher reach the audio encoder?

Two 20-step runs from the same seed, at
`beta = 1` and `beta = 0`:

- both leave 272 audio tensors trainable and change 271 of them; three checked language weights stay identical;
- at `beta = 1` the divergence runs from 0.001 to 0.63 beside a next-token loss of 0.15 to 1.6, so it is a real part
  of the loss without dominating it;
- the two runs' next-token losses agree within 0.7% at steps 1 and 2, the noise of bf16 arithmetic, and part
  clearly from step 3 on (0.39 against 0.41, then 0.11 against 0.15), so the divergence changes the audio weights.

### Do the rows touch the exam?

`check_overlap.py` finds no shared tool, name, value or sentence between `b002`'s
training rows and `e002`, and `check_requests.py --audiofc` finds no near-copy of an AudioFC tool or transcript.
The transcript column was checked on all 3,765 rows: each matches the dev set's hinted mode byte for byte, and each
row holds one clip per user turn.

## The pilot

Four runs of two epochs on the 3,695 rows: `beta` 1 and 0, each at learning rates 1e-4 and 3e-5. The rule for
choosing between them was written on the quest map before any result: the learning rate goes to the `beta = 1` run
with the higher judged `e002` listening score, or to the one higher on the real-voice set `real1` when the two are
within a point; the control is the `beta = 0` run at the same rate. Only the chosen model sits AudioFC's judged exam.
AudioFC never chooses between runs.

### Pilot results

Listening, judged with 3 samples per request; `e002` without its 15 reviewed requests:

| Run | `e002` (985) | `real1`, real voices (240) |
|---|---:|---:|
| Base E2B | 50.2% (47.2 to 53.2) | 29.2% (23.8 to 35.0) |
| `beta = 1`, lr 3e-5 | 55.4% (52.5 to 58.3) | 28.5% (23.2 to 34.0) |
| `beta = 0`, lr 3e-5 | 54.1% (51.2 to 57.0) | 25.1% (20.1 to 30.4) |
| `beta = 1`, lr 1e-4 | 44.3% (41.4 to 47.3) | 14.4% (10.6 to 18.8) |
| `beta = 0`, lr 1e-4 | 44.3% (41.5 to 47.2) | 12.6% (9.0 to 16.5) |

The rule picks lr 3e-5. There the teacher adds 1.3 points on `e002` and 3.4 on `real1` over the control; at 1e-4
it adds 0 and 1.8. Each difference is inside the noise of one comparison, but all point the same way.

The free exact check shows where the `e002` gain comes from. With the right tools chosen, the control at 3e-5
hears digit strings right 95.7% of the time against base's 67.8%, codes 91.0% against 76.3%, phone numbers 84.8%
against 67.2%. Calls that break a tool's schema, mostly codes heard wrong, fall from 332 to 83. Two kinds get
worse: emails, 17.5% to 7.8%, and spelled-out names, 85.4% to 71.4%. They are rare in the training rows (111 and
59 of about 3,900 values, against 1,124 codes).

No run beats base on real voices. Every training clip comes from one synthesizer, Kokoro, and so do `e002`'s,
in voices training never used: the audio encoder improves on that synthesizer and does not carry it to people. At
1e-4 it loses more than half of base's real-voice score.

### Training less, the bridge alone or a gentler rate

Two attacks on the real-voice loss, each with the teacher on and off, on the same rows and seed. One trains only
the bridge, `model.embed_audio`, the projection from the audio encoder into the language model: 2.4 million
parameters instead of 307 million, at lr 1e-4. The other trains the whole encoder at lr 1e-5. The selection rule
of the pilot applies unchanged: the `beta = 1` runs are ranked by `e002`, and `real1` decides only within a point.

| Run | `e002` (985) | Paired with base | `real1` (240) | Paired with base |
|---|---:|---:|---:|---:|
| Base E2B | 50.2% (47.2 to 53.2) | | 29.2% (23.8 to 35.0) | |
| Bridge, `beta = 1` | 61.5% (58.7 to 64.4) | +11.3 (+8.9 to +13.8) | 31.1% (25.8 to 36.5) | +1.9 (-2.0 to +5.9) |
| Bridge, `beta = 0` | 58.2% (55.4 to 61.1) | +8.0 (+5.7 to +10.3) | 28.7% (23.8 to 34.0) | -0.4 (-4.5 to +3.7) |
| Encoder lr 1e-5, `beta = 1` | 59.7% (56.8 to 62.6) | +9.5 (+7.0 to +12.0) | 28.1% (22.6 to 33.8) | -1.1 (-5.5 to +3.3) |
| Encoder lr 1e-5, `beta = 0` | 57.4% (54.6 to 60.3) | +7.2 (+4.8 to +9.7) | 28.1% (22.8 to 33.5) | -1.1 (-5.4 to +3.2) |

"Paired" is the mean difference per request against base, with its 95% interval. The rule picks the bridge with
the teacher, by 1.8 points on `e002`. Every tensor of its served model was compared with base's: 1 of 2,011
differs, the bridge, and the configuration is identical.

Training less removes most of the forgetting. On `e002` the bridge alone keeps the gains on digits, codes and
phone numbers, and spelled names (88.5%) and emails (14.5% without the teacher, 17.1% with it) return to base's
level. The teacher adds between 2 and 3 points on `e002` at every setting, the same direction as in the pilot.

On real voices the gain is small, and its interval includes zero. The categories show why it is small. On
`real1` the bridge with the teacher gains on requests that need calls (one call in one turn: 26.6% to 35.6%;
dependent calls: 19.4% to 26.4%) and loses on requests no tool can serve (87.9% to 51.5%) and on clarifications
(85.7% to 73.8%). On `e002` its score on requests no tool can serve, 40.4% without the teacher, falls to the
reading model's own, 39.5%. Base listening declines often because it hears badly, and on those requests declining
is right. Taught to answer as it does when reading, the model loses that accidental gain along with the
mishearing. With the language weights frozen, the reading model is the ceiling, including its weaknesses.

### Where the gap to reading is

Answers on `e002`, 3 per request, for base listening, the bridge without the teacher, and base reading:
1,483, 1,720 and 2,176 pass, so the bridge closes 237 of the 693, about a third. The largest remaining kind is the
right tool with a wrong argument (448, 388, 96). Among the arguments of failed answers, emails lead (165), then
dates (121), phone numbers (60) and spoken words such as titles, pet names and medications (about 130). Emails are
heard right 14% of the time by the bridge against 99% when reading, and they are 3% of b002's values. Batches
b003 to b009 have them at 11%, and spelled names and phone numbers about four times as often: round two trains on
those.

## Round 2

The augmentation runner exports the 3,695 b002 Run B training rows' embedded WAVs by request ID and user turn. It
keeps 75% of clips clean in expectation and samples one of four effects for the rest with seed 42: colored noise
at 28 dB SNR, a 5% speed change by resampling (which also changes pitch), room reflections, or a 300–3,400 Hz
phone bandpass. It stores the manifest and paired previews on `halo-runs-v2`. The test split stays outside the copy.

```bash
modal run --profile gnvr29 competition/tools/modal_augment_clips.py
```


The CPU run wrote `final/b002/run-b-c611e187-augmented-seed42` on `halo-runs-v2` in `gnvr29`:
4,838 clips, including 315 noise, 305 speed, 320 room, 327 phone, and 3,571 unchanged. The `preview/` folder
contains one original and augmented pair per effect. All eight previews decoded as mono PCM at 16 kHz.
The noise preview measured 28 dB SNR, and the speed preview changed from 4.22 s to 4.45 s. A human listening
check is still pending.

Use [the CPU packer](../tools/modal_pack_self_distill.py) to build the larger dataset. The packer loads the
finalized `b003-reading-answers.jsonl` through `b009-reading-answers.jsonl` from `competition/data/` in the
checkout. Put the audio inputs on `halo-runs-v2`, in one folder per batch from `b003` to `b009`.

| Path in each batch | Contents |
|---|---|
| `clips/clips.jsonl` and WAVs | Clean source clips, indexed by request `id` and `turn` (`u1`, `u2`, …) |
| `augmented/clips.jsonl` and WAVs | Matching clip index with an `augmentation` record on each changed WAV. Required with `--augmented`. |

Use the clean synthesis output for `clips/`. The full-v9 Qwen clip upload already contains augmentation and
cannot serve as the clean source. The packer retains accepted reading answers with complete audio, stores
WAVs in `audios`, and reserves 100 matched rows by stable ID hash with clean audio. The saved
`assembly-audit.json` records the input manifest hashes, counts, and held-out IDs.

```bash
modal run --profile gnvr29 competition/tools/modal_pack_self_distill.py::check_answers
modal run --profile gnvr29 competition/tools/modal_pack_self_distill.py::smoke
modal run --profile gnvr29 competition/tools/modal_pack_self_distill.py::prepare \
  --inputs /mnt/halo/final/round2-inputs --version <data-version> --augmented
```

The resulting dataset is `/mnt/halo/final/self-distill-round2/<data-version>`. The b002 smoke reloads the
saved dataset and compares its WAV bytes by ID and turn against the augmented train files and original test
rows. It also compares the reading targets and transcript metadata against the source rows.
The [b002 smoke run](https://modal.com/apps/gnvr29/main/ap-cjy9148APv1k3iZt3NwHik) verified 15
augmented WAVs across 32 training rows and byte-identical audio across all 70 held-out rows.

Check the dataset provenance and render the longest rows before scaling: the 8,192-token bound was based on
b003 estimates, so wider batch coverage and slower clips need a fresh check.

Once the prepared data and recipe are ready, use the same launcher for a 20-step smoke run, then replace
`--steps 20` with `--steps 0` for both epochs. The six-hour pilot timeout was too short for the projected
larger run at the observed throughput. The launcher now allows up to 24 hours per call.

```bash
modal run --profile gnvr29 competition/tools/modal_self_distill.py::train \
  --dataset /mnt/halo/final/self-distill-round2/<data-version> \
  --steps 20 --learning-rate 3e-5 --beta 1 --modules audio
```

Package the saved checkpoint and compare it on e002 and reviewed real1 with base E2B, the pilot and full-v9 Run A.

### Review of the round-two targets

Base E2B read the 35,000 written requests of b003 to b009 once each, and the Gemma 4 31B judge ruled on its
4,941 replies; 25,331 answers matched the known answer. An independent review read 700 of the kept answers,
100 a batch at random, plus 100 kept replies and every call the judge had passed with arguments that differ.
About 3% of kept targets were wrong (21 of 700, 2.0 to 4.5%); the known answers had no error in the 700.

| Problem | Rows | Fix |
|---|---:|---|
| A call the judge passed with an argument the user never gave: a note or label invented or copied from an aside (490), a phone number, reason or date borrowed or made up (38), or a schema default (134) | 662 | A call answer is kept only when its arguments match exactly |
| A call from a response the score never read | 1 | Calls come from the scored responses only |
| A reply that demands a written format or an exact date, mostly asking again for what the user said | 116 | Left out |
| Other replies that ask again for a detail already given | about 5% of the 2,490 kept replies, by the review's sample | Not fixed; about 0.5% of all targets |

The three rules live in [`teacher_answers.py`](../tools/teacher_answers.py), and 24,553 answers remain. The same
rules drop 185 of b002's 3,775 kept answers, which every model on this page trained on: 164 calls with an
argument the judge let through, and 21 replies. Those results stand as measured, on targets about 5% noisier.

Spoken forms read back to every stored value (24,618 values). The right tool's place in the list, the request's
length and its opening words give no useful shortcut. Kept rows are uneven by category: 51 of 1,400
confirmation requests survive, because base E2B fails them when reading, against 1,891 of 2,100 clarifications.

### Round two results

The packer kept 23,493 of the 24,553 reading answers: 23,393 train and 100 held out
(`/mnt/halo/final/self-distill-round2/r2-v1` on `halo-runs-v2`). b004 to b007 use the Qwen3-TTS clones of
LibriTTS-R voices from the full-v9 synthesis. b003, b008 and b009 use new clips: Qwen3-TTS-12Hz-1.7B-Base cloning
1,207 Common Voice 17 Portuguese speakers (13,837 clips, 36.4 hours). A request is left out when Whisper, hearing
the augmented clip, misses one of its codes, digits, phone numbers or spelled names. Emails are exempt: on b004 the
recognizer missed 534 of 826, and eight examples read aloud correctly in the clip while Whisper misspelled the name
or domain.

| Batch | Voices | Kept requests | Matched answers left out by the recognizer |
|---|---|---:|---:|
| b003 | Common Voice pt | 3,227 | 297 |
| b004 | LibriTTS-R | 3,486 | 49 |
| b005 | LibriTTS-R | 3,425 | 54 |
| b006 | LibriTTS-R | 3,469 | 42 |
| b007 | LibriTTS-R | 3,454 | 49 |
| b008 | Common Voice pt | 3,175 | 296 |
| b009 | Common Voice pt | 3,257 | 273 |

On the Portuguese-accented clips the recognizer heard 85.6% of codes, 95.7% of digit strings, 94.9% of phone
numbers and 27.3% of emails. Code misses read like accent confusions ("Y" heard as "E", "Z" as "C", "A L" as "RL"),
so the filter also drops some correct clips; nobody has listened to them.

Training ran one epoch (5,849 steps) for each arm, on one H100: the bridge alone at learning rate 1e-4 (2.6 hours)
and the whole audio side at 1e-5 (2.4 hours). Each passed a 20-step test first. The audits in
`results/training-tests/` show one changed tensor for the bridge and 272 for the audio side, and unchanged language
weights in both.

Judged listening, three samples per request; 95% ranges in brackets.

| Model | e002 | real1 | real1-reviewed |
|---|---:|---:|---:|
| Base E2B | 50.2 (47.2–53.2) | 29.2 (23.8–35.0) | 28.3 (23.7–33.1) |
| Round one, bridge | 61.5 (58.7–64.4) | 31.1 (25.8–36.5) | 33.1 (28.6–37.9) |
| Round two, bridge | 64.4 (61.6–67.1) | 32.5 (27.2–38.1) | 34.5 (29.8–39.2) |
| Round two, audio side | 63.3 (60.5–66.2) | 34.9 (29.4–40.6) | 36.4 (31.8–41.3) |
| full v9 Run A | 79.6 (77.2–82.0) | 43.5 (37.5–49.6) | 45.2 (40.1–50.3) |
| Base E2B reading | 73.6 (70.9–76.3) | | |
| full v9 Run A reading | 92.0 (90.5–93.6) | | |

The pre-registered rule picks the round-two bridge: it leads the audio side by 1.1 points on e002, outside the
one-point band where real1 would decide. The real recordings lean the other way, by 2.4 and 1.9 points, inside
both ranges. Round two beats round one on every set, by 2.9, 1.4 and 1.4 points.

full v9 is far ahead on the real recordings, and most of its lead is in two kinds of request. It asks for
confirmation where the request needs one (real1-reviewed 86%, round-two bridge 0%) and declines when no tool fits
(100% against 36%). Base E2B reading asks for confirmation on 0% of e002's confirmation requests, so a model
trained toward base E2B's own reading answers cannot learn it. On calls alone full v9 also leads on real voices.

Could full v9 be the starting point instead? A new launcher option, `--base`, trains the bridge of another merged model with
that model as its own teacher, so its language model stays as trained. Two 20-step tests stopped the idea. On the
round-two rows full v9 already gives the target answers when it listens (supervised loss about 0.04, against 0.9
for base E2B), because it trained on the same b003 to b009 requests. On b002, which full v9 never saw, its
listening already agrees with its own reading: the teacher term stays mostly under 0.01. The large losses in both
tests come from replies worded as base E2B words them, which would pull full v9 toward base.

### Round two on AudioFC

Only the rule's pick sat the exam, with the settings of [the full v9 exam](14-the-audiofc-exam.md#how-it-was-run):
AudioFC v1.0's Gemma 4 client, `serve.sh`'s settings, the checkpoint served under the base model's name, GPT-5.4
through OpenRouter as judge ($11.20), and one listening pass, graded. The served model differs from base E2B in
`model.embed_audio` alone (2,359,296 parameters, checked tensor by tensor); its reading answers are base E2B's.

| Model | Limited | Continued | Free automatic checks |
|---|---:|---:|---:|
| Base E2B listening | 54.2% | 53.8% | 79.9% (control of 10 Dec) |
| full v9 Run A listening | 54.7% | 54.5% | 82.0% |
| Round-two bridge listening | **61.1%** | **60.9%** | 84.0% |
| Base E2B reading | 67.9% | 67.8% | |

Paired over the 1,000 scenarios against base, the bridge gains 6.9 points (95% +4.2 to +9.6): 128 scenarios pass
only for the bridge and 59 only for base (McNemar p = 5e-7). Against full v9 the gain is 6.4 points (+3.3 to
+9.5). Half the gap between listening and reading closes. Two more listening passes, checked by the free
automatic checks only, pass 84.1% and 84.4% against the graded pass's 84.0%, so the graded pass is the lowest of
three; full v9's was the highest of its three (82.0%, 81.5%, 80.8%).

| Task | Scenarios | Base | Bridge | Change |
|---|---:|---:|---:|---:|
| Clarification required | 60 | 30.0 | 48.3 | +18.3 |
| Multi-turn parallel calls | 101 | 44.5 | 57.4 | +12.9 |
| Multi-turn single call | 199 | 58.3 | 67.3 | +9.1 |
| Sequential calls | 100 | 43.0 | 49.0 | +6.0 |
| Single-turn parallel calls | 140 | 51.4 | 57.1 | +5.7 |
| Single-turn single call | 320 | 64.4 | 69.4 | +5.0 |
| Confirmation required | 40 | 20.0 | 17.5 | -2.5 |
| No applicable tool | 40 | 85.0 | 80.0 | -5.0 |

A large share of the gain is the year. Listening, base E2B fails 51 scenarios because a date lands in the wrong
year, "October 12th" as 2024-10-12 where the scenario's context says 2026. Reading, it fails 25 that way. The
bridge fails 2, and full v9 1. Of the 128 scenarios only the bridge passes, 31 are base failures on the year.
Leaving out the 51 scenarios where either model fails on the year, the bridge still gains 4.0 points (95% +1.5 to
+6.5, bootstrap over scenarios). So about 3 of the 6.9 points come from using the date the context gives while
listening, and about 4 from the rest. Both are what the model should do with a spoken request. The year is not
hearing in the narrow sense, and the claim should say so. Our own harness never shows it: on e002 no model puts a
date in the wrong year (0 of 801 base listening answers with a date, 0 of 887 for the bridge). It appears only
under AudioFC's client and prompt, and training the bridge removed it there although no training row came from
that prompt. Why is not known. The simplest guess, that base E2B's audio embeddings are too large and crowd out the system
turn, finds no support in the weights: the bridge's Frobenius norm goes from 53.5 to 54.2 and its largest singular
value from 6.80 to 6.87, while the change itself is 18% of the weights' norm. Training turned the projection more
than it scaled it.

Sorted by who failed the scenario: the judge, the scorer's call-set check, the schema check, or the scorer's
other checks (mostly an identifier used before the lookup that returns it). Page 14 sorted base and full v9 by a
different rule, so its counts differ from these.

| Failures | Base E2B | full v9 Run A | Round-two bridge |
|---|---:|---:|---:|
| Arguments or wording the judge rejected | 254 | 273 | 229 |
| Wrong set of calls | 146 | 104 | 98 |
| Schema break | 18 | 29 | 21 |
| Other scorer checks | 40 | 47 | 41 |
| All failures | 458 | 453 | 389 |

Of the 128 scenarios only the bridge passes, the judge had rejected base's arguments in 83 and base had made the
wrong set of calls in 38. Words saying an argument "omits", "drops" or "misses" something appear in 58 of base's
failures, 66 of the bridge's and 113 of full v9's. Full v9 learned the generator's way of filling arguments and
lost detail on AudioFC; the bridge leaves the language model as it was, so its arguments are base E2B's, heard
better.

The two tasks that fall are the two the teacher cannot do: base E2B reading asks for confirmation on 0% of e002's
confirmation requests, and only 51 of the 1,400 confirmation requests kept a reading answer before the audio filter.

Files: `results/audiofc/sd2-bridge-b1-listening-*` and `paired-e2b-vs-sd2-bridge-b1-listening.json`; the model
is revision `36cb1770` of the private `ArthurCRodrigues/halo-spoken-tool-calls` repository.

### Round two with the teacher off

The control trains the same bridge on the same 23,393 rows, at the same rate and seed, with the teacher term
switched off (`beta = 0`), so only the supervised term on the reading answers remains. It ran one epoch in 1.6
hours; its audit (`results/training-tests/sd2-bridge-beta0-lr0.0001-full-20261211T042536Z-d251f499.json`) shows
one changed tensor, the bridge, and a final supervised loss of 0.22. It was scored like the others: judged
listening, three samples per request.

| Model | e002 | real1 | real1-reviewed |
|---|---:|---:|---:|
| Base E2B | 50.2 | 29.2 | 28.3 |
| Round two, bridge, teacher off | 61.7 (58.9–64.4) | 33.7 (28.5–39.2) | 34.1 (29.5–38.7) |
| Round two, bridge, teacher on | 64.4 (61.6–67.1) | 32.5 (27.2–38.1) | 34.5 (29.8–39.2) |
| Teacher on minus off, paired | +2.7 (+1.3 to +4.1) | -1.2 (-4.6 to +2.1) | +0.4 (-2.4 to +3.3) |

The teacher adds 2.7 points on e002, and the range excludes zero. Round one measured +3.3 and the pilot +1.3, in
the same direction. On e002 the gain is spread over the request kinds: no applicable tool +8.8, clarification
+5.0, one call over several turns +4.6, dependent calls +3.7.

On real voices the teacher adds nothing that can be measured, and the control alone beats base by 4.6 points on
real1 (0.0 to +9.3) and 5.8 on real1-reviewed (+1.9 to +9.7). Round one's control scored 28.7 on real1, so most
of the gain on people's voices comes from the round-two clips, not the teacher. The teacher's gain stays on the
synthetic voices of e002. The control did not sit AudioFC, so which part of the 6.9-point AudioFC gain the
teacher brings is not measured.

## Round 3

Round two's control showed that the gain on people's voices comes from the round-two clips. Those clips speak in
LibriTTS-R voices for b004 to b007 and in Common Voice Portuguese voices for b003, b008 and b009, and real1's
speakers are mostly Brazilian, so part of round two's real1 gain may come from matching their accent. Round three
tests the number of voices on its own: it keeps every round-two row and adds a second voicing of b004 to b007.

- Voices: Qwen3-TTS copies 1,335 Common Voice 17 speakers of ten languages: es, fr, de, it, ru, zh-CN, ja,
  ko, hi and ar, at most 80 per language and Common Voice split, none with an English clip, so no AudioFC
  speaker. A voice belongs to the train, dev
  or fresh split by a hash of its name, as before.
- Clips: 18,326 user turns of the 14,028 b004 to b007 requests whose reading answer matched, with the same
  augmentation and recognizer filter as round two.
- Training: The bridge alone, teacher on (`beta = 1`), rate 1e-4, one epoch, the same seed, from base E2B,
  on 36,086 rows: round two's 23,393 and 12,693 second voicings. The 100 held-out requests are round two's.
- The rule, written before training: Round three replaces the round-two bridge only if its judged e002
  listening score beats 64.4 by more than one point; within one point, real1 decides. real1-reviewed and an
  accented copy of e002 are reported and decide nothing. Only the chosen model sits AudioFC.

### Making the clips

The first launch ran at about a sixth of round two's speed. Some turns in the new voices never ended: each ran to
Qwen3-TTS's default limit of 2,048 frames, 164 seconds, while the other 23 turns of its batch waited, and was then
tried twice more alone. The synthesizer now stops at 400 frames (32 s; the model writes 12.5 frames a second), past
the 30-second limit, so every clip that could be kept comes out the same. A turn still over 30 s after three
tries is listed and its request left out. 80 of 18,406 turns were.

### Review of the round-three clips

The recognizer's check per language, after augmentation, beside round two's Portuguese voices:

| Voices | Clips | Heard exactly | Characters changed per 100 | Requests with a missed value |
|---|---:|---:|---:|---:|
| Round two, Portuguese | 13,837 | 42.4% | 4.39 | 21.5% |
| fr | 2,424 | 43.1% | 5.91 | 19.5% |
| it | 2,318 | 43.1% | 4.15 | 21.7% |
| de | 2,267 | 53.2% | 3.66 | 19.3% |
| ru | 2,225 | 47.6% | 3.84 | 17.8% |
| ja | 2,221 | 47.2% | 4.71 | 20.2% |
| zh-CN | 2,078 | 50.6% | 5.05 | 16.7% |
| es | 1,905 | 40.9% | 4.39 | 23.6% |
| ar | 1,677 | 48.3% | 5.23 | 17.7% |
| hi | 906 | 46.4% | 6.52 | 17.8% |
| ko | 305 | 43.0% | 4.30 | 26.8% |

No language falls outside round two's range, so none was dropped. The last column counts every missed value,
emails included; the publisher drops a request for a missed value other than an email, 914 in all.

Reading the clips that the recognizer heard worst found a fault the value check does not catch. Qwen3-TTS copies a
voice from a reference clip and its transcript, and sometimes speaks part of that transcript before the request:
one French voice opens its clips with "Dans cette hypothèse, la base U est donc ancestrale, la base T dérivée",
its reference sentence, then says "Search my saved payees". Others say a word or two of it, such as "Medicina"
or "Heinz", or a translation of it. It also sometimes skips the request's first words. The request's answer
stays right, but the clip says more, or less, than the request.

[The leak check](../tools/analysis/clip_leaks.py) lists voices with a word the request never had heard in
several of their requests. Reading each listed voice confirmed 14 leaking voices of 800, and set aside the rest
as accents ("rolls" heard as "rows" in three requests of one Mandarin voice) or spelling. It also finds clips
that start with four or more words that are not the request's opening. The publisher left out 388 requests: the
219 of the 14 voices and the 251 with such a start, some counted in both
(`results/training-tests/round3-excluded.json`). In all, 12,745 of the 14,028 requests were kept.

The same check on round two's Portuguese clips finds the same fault, which the round-two review missed: 9 leaking
voices of 1,207 ("Ramos Marques", "Silva", "eventos esportivos" before the request) and 148 requests with a bad
start, about 1% of round two's rows. Round two's rows stay as trained, so round three differs from round two by
the second voicing only.

### The accented copy of e002

The same ten languages voice e002 again in held-out speakers: 267 voices of the dev split, which no training row
uses. Two turns over 30 s and the eight requests of a Hindi voice that leaked "service commission vacancy" were
made again with another voice; one turn of 1,326 still starts with stray words. The recognizer hears 50.2% of its
turns exactly, against 73.9% for the Kokoro voices of the usual e002, and misses a value in 95 requests against 49.

### Round three results

The bridge trained 9,022 steps in 3.4 hours on one H100, final training loss 0.34 against round two's 0.343; its
audit (`results/training-tests/sd2-bridge-beta1-lr0.0001-full-20261211T185105Z-19f597a4.json`) shows the bridge as
the one changed tensor and the language probes unchanged. It was scored like the others: judged listening, three
samples per request, and on the accented copy of e002 beside base and round two.

| Model | e002 | real1 | real1-reviewed | e002, accented |
|---|---:|---:|---:|---:|
| Base E2B | 50.2 | 29.2 | 28.3 | 38.5 |
| Round two, bridge | 64.4 (61.6–67.1) | 32.5 (27.2–38.1) | 34.5 (29.8–39.2) | 52.5 (49.6–55.4) |
| Round three, bridge | 65.5 (62.6–68.3) | 34.9 (29.3–40.6) | 36.3 (31.5–41.2) | 53.1 (50.1–56.1) |
| Round three minus round two, paired | +1.1 (-0.4 to +2.7) | +2.4 (-1.1 to +5.8) | +1.9 (-1.2 to +4.9) | +0.6 (-1.0 to +2.3) |
| Round three minus base, paired | +15.3 (+12.7 to +17.9) | +5.7 (+1.0 to +10.4) | +8.0 (+3.9 to +12.2) | +14.6 (+11.9 to +17.3) |

By the rule written before training, round three replaces round two: its e002 score beats 64.4 by 1.1 points.
The margin is small, and no paired range excludes zero. All four sets move the same way, and round three is the
first bridge whose real-voice gain over base clears zero on both real1 sets.

Round two's gain over base is the same on the accented copy of e002 as on the usual one: +14.0 (+11.4 to +16.6)
against +14.2. Speakers of ten languages it never heard cost round two no more than they cost base, which leaves
round three's extra voices little to add there, and they add 0.6. Where round three gains, it gains on phone
numbers and spelled names in the accented voices: 91.0% of phones exact against 83.1%, and 75.6% of spelled
names against 68.3%, when the right tool is called.

Files: `results/devset/sd3-bridge-b1-listening-*`; the model is revision `88417fac` of the private
`ArthurCRodrigues/halo-spoken-tool-calls` repository.

### Round three on AudioFC

Round three sat AudioFC as round two did: one judged listening pass over the 1,000 scenarios, GPT-5.4 as judge
($11.78), and two more passes checked only by the benchmark's automatic checks.

| Model | Judged | Paired against base | Paired against round two |
|---|---:|---:|---:|
| Base E2B | 54.2% | | |
| Round two, bridge | 61.1% | +6.9 (+4.2 to +9.6) | |
| Round three, bridge | 60.5% | +6.3 (+3.6 to +9.0) | -0.6 (-3.0 to +1.8), McNemar p = 0.69 |

The two bridges tie on the exam. Of the 1,000 scenarios, round two alone passes 79 and round three alone 73. The
automatic checks agree over the three passes each: round three's let 85.7%, 84.3% and 84.8% of the scenarios
through to the judge, round two's 84.0%, 84.1% and 84.4%, and base's single pass 79.6%. Round three gains on
clarification (+6.7), confirmation (+5.0) and no applicable tool (+10.0) and loses on the multi-turn kinds (-4.0
and -3.0), each on 40 to 199 scenarios.

The rule written before training chose round three on the development set, and AudioFC was not used to choose:
round three is the model the rule names, and its exam score is 60.5%. Twelve thousand more clips in ten more
languages moved the development set by 1.1 points, real voices by about 2, and AudioFC by nothing that can be
measured. Round two's gain over base was already as large on accents it never heard as on its own voices, so the
extra voices had little left to add.

Files: `results/audiofc/sd3-bridge-b1-listening-*`, `paired-e2b-vs-sd3-bridge-b1-listening.json` and
`paired-sd2-bridge-b1-vs-sd3-bridge-b1-listening.json`.

### The audio side, trained after the exam

After the exam, one more run trained the whole audio side, the audio tower and the bridge (307 million weights in
272 tensors), on round three's rows. Learning rate 1e-5, one epoch, the same seed and teacher. The language model
stayed frozen; the run's audit shows all 272 audio tensors changed and the language probes unchanged. Training took
4.15 hours and ended at loss 0.358, against 0.340 for the bridge alone.

The rule was written before training: the audio side replaces the round-three bridge only if its judged e002
listening score beats 65.5 by more than one point; within one point, real1 decides.

| Set | Audio side | Minus round-three bridge | Minus round two | Minus base |
|---|---:|---:|---:|---:|
| e002 | 63.7 | -1.8 (-3.7 to +0.1) | -0.7 (-2.6 to +1.2) | +13.5 (+10.9 to +16.2) |
| real1 | 39.2 | +4.3 (-0.0 to +8.8) | +6.7 (+2.4 to +11.1) | +10.0 (+5.0 to +15.3) |
| real1-reviewed | 40.6 | +4.2 (+0.4 to +8.2) | +6.1 (+2.2 to +10.0) | +12.3 (+7.7 to +16.8) |
| accented e002 | 54.0 | +0.9 (-1.2 to +3.2) | +1.6 (-0.6 to +3.7) | +15.5 (+12.8 to +18.3) |

The rule keeps the round-three bridge: the audio side falls 1.8 points short on e002, outside the band where real1
would decide. AudioFC was not run on the audio side, since the rule names a model already examined.

The two sets disagree. On e002, whose voices are Kokoro's, the audio side loses most on parallel calls (-7.3) and on
requests no tool fits (-7.9). On the real recordings it gains most on the multi-turn kinds (+13.3 and +16.7 on
real1-reviewed, 65 and 26 requests) and loses on requests no tool fits (-21.4, 14 requests). It is the first model
whose lead over both bridges clears zero on a set of real voices. The real sets are small, 240 and 323 requests
read by a few speakers, so this is a lead to test on more people, not a settled result.

Files: `results/training-tests/sd2-audio-beta1-lr1e-05-full-20261212T140115Z-d2a8c4ae.json` and
`results/devset/sd3-audio-b1-listening-*`. Model: revision `78e12714` of the private repository.
