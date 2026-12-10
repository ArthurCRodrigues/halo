# Audio-only self-distillation

The second attempt changes what the model hears and nothing in how it answers. Only Gemma 4 E2B's audio encoder
and the layer that feeds it into the language model train. The language model stays frozen, so every answer the
model gives to a written request stays the base model's own. The target is the model's own behaviour when it reads:
the listening model learns to answer as it would if it had read the request.

## Why this design

[The AudioFC exam](14-the-audiofc-exam.md) showed that full v9 Run A learned the generator's style: its short
values, fixed formats and stock sentences. Its hearing did not change. Each part of the new design closes one way
that can happen:

| What went wrong | What changes |
|---|---|
| Training changed the language model, so the answer style moved toward the generator's | The language model is frozen. Only `model.audio_tower` and `model.embed_audio` train, 307,183,904 parameters, and the launcher checks that no language weight moved. |
| The targets were written by the generator | The targets are base E2B's own answers to the written requests (Run B's rows), kept where they match the known answer. |
| The check, `e002`, shared the generator's style | With the language model frozen, a gain can only come from hearing. The reading score cannot change, so a gain in listening is a gain in hearing. |

## How it trains

Halo's self-distillation trainer runs the same model twice on each training row:

- the student hears the request, as at test time;
- the teacher hears it too and also reads its written transcript, which Halo appends to the last user turn;
- both score the same answer, the model's own reading answer.

The loss is the usual next-token loss on that answer plus `beta` times the reverse KL divergence from the student's
next-token distribution to the teacher's. The divergence is a measure of how far apart the two are at every token
of the answer. The teacher gets no gradient. At `beta = 0` the run is plain audio-only SFT on the same rows, the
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
Halo then gives that row's teacher no hint, the teacher sees what the student sees, and the divergence there is
zero. 3,312 of the 3,695 training rows keep the transcript.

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
