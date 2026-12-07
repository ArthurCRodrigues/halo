# How we got here

We reached the project's direction by asking six questions in order and answering each with a test on Gemma 4.
This page gives each question, the test, the numbers and what the test does not show. All runs are from
5 December 2026. The last section records how the plan for training changed on 6 December, before any
training run.

## The path in one picture

```mermaid
flowchart TD
    Q1["1. Can Halo train Gemma 4 on audio?"]
    Q2["2. Is small Gemma weak at spoken tool calling?"]
    Q3["3. Does it read better than it listens?"]
    Q4["4. Where exactly does listening lose?"]
    Q5["5. Is the audio at fault?"]
    Q6["6. Which model should lead?"]
    D["Direction: train E2B listening<br/>on answers from a model that reads"]
    Q1 -- "Yes, for 12B, E4B and E2B" --> Q2
    Q2 -- "E2B passes 54.2%, E4B 72.4%" --> Q3
    Q3 -- "Judge: 54.2% listening, 67.9% reading" --> Q4
    Q4 -- "On exact values: digits, codes, emails, lists" --> Q5
    Q5 -- "No: the clips are clear" --> Q6
    Q6 -- "E2B: larger gap, lower start" --> D
```

## Can Halo train Gemma 4 on audio

Yes. All three Gemma 4 models that take audio lowered their loss on held-out real speech.

Halo 1.3.0 refused audio in training data when the competition started. Two changes made it possible. Another
participant's pull request, [whitecircle/halo#345](https://github.com/whitecircle/halo/pull/345), adds audio rows
for Gemma 4 12B, and we merged it into this branch and credit it in the manifest. Halo's maintainers fixed the
loading of E2B and E4B on the `competition` branch on 5 December.

The test used 393 English clips of the FLEURS validation set. Each clip is paired with its transcript wrapped in
a fixed JSON shape, so the model has to learn a new output format from speech. The 149 distinct sentences were
split so that no sentence in the 54 held-out clips is heard in the 339 training clips. Each model ran 80 LoRA
steps on the attention projections, batch size 4, learning rate 1e-4, on one H100.

![Held-out loss of the three training tests](figures/training-tests.svg)

| Model | Trainable weights | Held-out loss at step 20 | At step 80 | Training time |
|---|---|---|---|---|
| Gemma 4 12B | 21.3M of 12.0B | 0.236 | 0.198 | 55 s |
| Gemma 4 E4B | 9.1M of 8.0B | 0.337 | 0.252 | 61 s |
| Gemma 4 E2B | 5.4M of 5.1B | 0.531 | 0.278 | 51 s |

E4B and E2B trained with no code change beyond the merge. The pull request was written and tested for the 12B
only.

This test shows that the pipeline works from a recording to a weight update. It does not show an improvement on
any task we care about, because the output format is easy and each model ran once. The loss tables are in
`competition/project/results/training-tests/`, and the launcher is `competition/tools/modal_audio_smoke.py`.

## Is small Gemma weak at spoken tool calling

E2B is. It passes 54.2% of AudioFC, and the larger E4B is published at 72.4%.

[AudioFC v1.0](https://huggingface.co/datasets/LiquidAI/audio-fc) is Liquid AI's benchmark for calling tools from
speech, released on 2 December 2026. It has 1,000 English scenarios over eight task types, with 181 functions
and synthesized speech. A scenario passes only if every expected call and reply is correct. Code checks the tool
names, schemas, identifiers and numbers, and a GPT-5.4 judge decides the rest.

We ran the benchmark's own code without changing its prompts, sampling settings or scorer.

| Setting | Value |
|---|---|
| Benchmark code | `Liquid4All/audio-fc` at commit `14871d4`, dataset revision `960a918` |
| Models | `google/gemma-4-E2B-it` at `3e22461f`, `google/gemma-4-E4B-it` at `ee0ef602`, the revisions the benchmark pins |
| Serving | vLLM 0.27.1 with transformers 5.14.1 on one L40S, one request at a time |
| Sampling | Temperature 1.0, top-p 0.95, top-k 64, thinking off, as the benchmark sets them |
| Tools on offer | 20 per scenario |
| Judge | GPT-5.4 through OpenRouter, scorer version `semantic_v32` |

Our E2B result matches the published one in every task type, which tells us the setup is sound.

| Task type | Scenarios | E2B, our run | E2B, [Liquid's table](https://www.liquid.ai/blog/audio-fc-v1.0) | E4B, Liquid's table |
|---|---|---|---|---|
| All | 1,000 | 54.2% | 55.2% | 72.4% |
| One call, single turn | 320 | 64.4% | 65.0% | 77.8% |
| One call, with history | 199 | 58.3% | 57.8% | 78.9% |
| Several calls, single turn | 140 | 51.4% | 55.7% | 68.6% |
| Several calls, with history | 101 | 44.5% | 44.5% | 71.3% |
| Calls that depend on earlier results | 100 | 43.0% | 46.0% | 56.0% |
| Should ask for missing information | 60 | 30.0% | 28.3% | 65.0% |
| Should ask for confirmation first | 40 | 20.0% | 22.5% | 45.0% |
| Should say no tool applies | 40 | 85.0% | 85.0% | 92.5% |

Liquid's post gives the scores per task type. The totals of 55.2% and 72.4% are those scores weighted by the
number of scenarios, and they equal the totals posted on the two Hugging Face model pages. One run of 1,000
scenarios moves by about 1.6 points from sampling alone.

## Does it read better than it listens

Yes, by 13.7 points for E2B, and in every task type.

AudioFC ships a written transcript for every recording. We ran each model a second time with one change: every
spoken turn was replaced by its transcript. The prompts, tools, sampling and scoring stayed the same. We call the
two runs **listening** and **reading**.

![Share of scenarios passed when listening and when reading, by task type](figures/listening-vs-reading-by-task.svg)

| Task type | Scenarios | Listening | Reading | Gap |
|---|---|---|---|---|
| All | 1,000 | 54.2% | 67.9% | +13.7 |
| One call, single turn | 320 | 64.4% | 74.4% | +10.0 |
| One call, with history | 199 | 58.3% | 66.3% | +8.0 |
| Several calls, single turn | 140 | 51.4% | 66.4% | +15.0 |
| Several calls, with history | 101 | 44.5% | 61.4% | +16.8 |
| Calls that depend on earlier results | 100 | 43.0% | 55.0% | +12.0 |
| Should ask for missing information | 60 | 30.0% | 81.7% | +51.7 |
| Should ask for confirmation first | 40 | 20.0% | 27.5% | +7.5 |
| Should say no tool applies | 40 | 85.0% | 97.5% | +12.5 |

Scenario by scenario, 480 pass in both modes, 199 pass only when reading, 62 pass only when listening and 259
fail in both. A split of 199 to 62 is far outside what sampling produces.

The table uses the benchmark's "limited" scoring, which grades the first response. Its "continued" scoring grades
the whole interaction and gives 53.8% listening and 67.8% reading.

Only the two E2B runs were sent to the judge. Each full grading costs about $11, and E4B's published score
already serves as the reference.

## Where exactly listening loses

On exact values. The model picks the right tools by ear and then writes the details wrong.

The answer took two attempts, and the first one pointed the wrong way.

### First attempt, the benchmark's automatic checks

AudioFC's scorer rejects some answers by code before it asks the judge, for example a call to a tool that was not
expected. Counting only those rejections costs nothing and gives an upper bound on the score.

| Passes the automatic checks | E2B listening | E2B reading | E4B listening | E4B reading |
|---|---|---|---|---|
| All 1,000 scenarios | 79.6% | 78.5% | 86.4% | 78.3% |
| One call, single turn | 92.2% | 83.4% | 91.9% | 80.6% |
| Should ask for missing information | 40.0% | 96.7% | 73.3% | 100.0% |

By this measure listening and reading look equal, and listening even leads on ordinary calls. The reason is a
second difference between the modes: both models act more when they listen and ask more when they read.

| Replies with text and no tool call | Listening | Reading |
|---|---|---|
| E2B | 10.9% of scenarios | 26.0% |
| E4B | 15.2% | 28.3% |

E2B called a tool when listening and asked or declined when reading in 156 scenarios, against 5 the other way.
Reading E2B asks questions it did not need to ask, which the automatic checks count as failures on ordinary
requests. That hid the listening model's real weakness until the arguments were compared.

### Second attempt, the arguments against the reference

The benchmark stores the correct call for each scenario. Our **exact-argument check** compares a predicted call
with it value by value and ignores only capitalization and punctuation. It is stricter than the judge, which
accepts "Hoboken, NJ" for "Hoboken, New Jersey". To keep the act-or-ask difference out, we counted only the
scenarios where the model called every expected tool in both modes.

![Share of reference values reproduced exactly, by kind of value](figures/details-by-kind-of-value.svg)

| Every argument exact | Scenarios | Listening | Reading | Only reading right | Only listening right |
|---|---|---|---|---|---|
| E2B | 627 | 49.9% | 63.0% | 84 | 2 |
| E4B | 620 | 61.5% | 67.3% | 52 | 16 |

For E2B the loss is concentrated in three kinds of value: phone numbers, codes and emails (52.8% against 68.8%),
lists (67.0% against 93.8%) and dates (14.5% against 25.2%). Plain numbers and short names are nearly level.

These are values that reading E2B wrote correctly and listening E2B did not:

| Scenario | Argument | Said | E2B wrote after listening |
|---|---|---|---|
| `afc-549` | `postal_code` | 10011 | 100111 |
| `afc-655` | `carrier` | ups | usps |
| `afc-849` | `coupon_code` | SAVE20 | safe20 |
| `afc-129` | `query` | Tessa Hart | testa hart |
| `afc-311` | `pickup_location` | Chicago O'Hare | Chicago, OH |
| `afc-118` | `coupon_code` | FALL20 | FALL25 |

The last row is a different failure. The speaker mentioned FALL25 in an earlier turn and then asked to apply
FALL20. E2B heard both and chose the wrong one, so some of the loss is in handling corrections and distractors by
ear.

Dates are poor for E2B in both modes, and the largest single cause is the year. The speaker says "October 12th",
the scenario states the current date, and the model has to supply the year. Of 131 date values, listening E2B
wrote the right day with the wrong year 49 times, and reading E2B 27 times. E4B did so 2 and 11 times. The
exact-argument check also fails a date whose time or offset is written differently, which the judge may accept,
so the date row overstates the loss. On E4B dates are better by ear (68.7%) than on paper (55.7%), and we have
not looked into why.

## Is the audio at fault

No. An independent speech recognizer wrote the correct value for 34 of the 45 clips we checked, and for 5 more it
heard the value and wrote it in another form.

AudioFC's speech is synthesized, so a wrong digit could be the synthesizer's mistake. To check, we transcribed
clips with Whisper large-v3-turbo on a CPU. The clips were a random sample of the scenarios where E2B reading
wrote the reference value and E2B listening did not. Dates were left out, because the speaker never says the
year, and so were long texts.

Whisper wrote "1-0-0-1-1" for the clip where E2B wrote 100111, "UPS" where E2B wrote usps and "Chicago O'Hare"
where E2B wrote Chicago, OH.

We read the 11 transcripts that the automatic match rejected:

| What the transcript shows | Clips |
|---|---|
| Whisper heard the value and wrote it in another form, such as "9.30 a.m." for 09:30 or an email address with "at" | 5 |
| The value should not have been in the sample: one the speaker never says aloud, and two long texts | 3 |
| Whisper's own transcript differs from the reference, such as "tie" for Thai | 3 |

So the audio carried the value in at least 39 of the 42 clips where the question applies.

This is a sample checked by a second model, with no human listening. The script is
`competition/tools/analysis/audio_clarity_check.py`, and its output with every transcript is
`competition/project/results/audiofc/audio-clarity-check.json`.

## Which model should lead

E2B. It has the larger gap, the lower starting point and a rival of its own size to pass.

| | E2B | E4B |
|---|---|---|
| AudioFC, listening | 54.2% (our run) | 72.4% (published) |
| Every argument exact, listening against reading | 49.9% against 63.0% | 61.5% against 67.3% |
| Nearest reference to beat | LFM3-Audio-2B at 58.1% | None above it under 11B parameters |
| Parameters, effective and total | 2.3B and 5.1B | 4.5B and 8.0B |

The parameter counts are from the [model card](https://huggingface.co/google/gemma-4-E2B-it) and the LFM3 score
from [its card](https://huggingface.co/LiquidAI/LFM3-Audio-2B). E4B stays available as a second model if time
allows, since the same code trains both.

## Which answers to train on

On 5 December the plan had three runs: A on E2B's reading answers, B on a larger Gemma's, C on the known answers.
On 6 December, before any of them ran, the team made the known answers the main run. No new measurement went
into the change. It rests on three facts already on this page and on the competition's scoring:

- The plan kept a teacher's answer only where it matched the known answer. A filtered teacher's answers are then
  the known answers on fewer examples, so a larger teacher could add cost and nothing else.
- A run on E2B's own answers cannot pass E2B's reading score, 67.9% on AudioFC. The known answers have no such
  ceiling.
- The organizers score the measured gain, on our development set and on fresh items they build, with 35 of 100
  points.

Run A now trains on the known answers. Run B trains on E2B's matching reading answers, on 5,000 examples, as the
test of where the gain comes from. The larger teacher is dropped for now. The decision is on
[Decisions](03-decisions.md#how-we-train-and-compare).

## How well E2B reads our development set

The numbers of this section and the next are from the first development set and the first scorer. They are
kept as measured. [A later section](#the-scoring-was-too-kind-and-everything-was-measured-again) says what was
wrong with them and gives the numbers that replace them.

Measured on 6 December 2026, to give every trained model a line to compare with. Base E2B, at the revision
AudioFC pins, read each of the 500 requests of the development set as text, with its 20 offered tools, served
and sampled as for the AudioFC baseline. Each request was answered 3 times with its own seed, and each answer
was scored against the stored answer for free, by
[devset_score.py](../tools/devset_score.py). The results are in
[results/devset](results/devset/e2b-reading-e001-score.json).

| Group | Requests | Passed | 95% interval |
|---|---|---|---|
| All | 500 | 70.5% | 66.7 to 74.3% |
| One call, single turn | 160 | 66.5% | 59.4 to 73.5% |
| Several calls, single turn | 70 | 67.1% | 56.7 to 76.7% |
| One call, with history | 100 | 72.7% | 64.0 to 80.7% |
| Several calls, with history | 50 | 66.0% | 53.3 to 78.0% |
| Calls that depend on earlier results | 50 | 94.0% | 86.0 to 100% |
| Should ask for missing information | 30 | 85.6% | 73.3 to 95.6% |
| Should ask for confirmation first | 20 | 5.0% | 0 to 15.0% |
| Should say no tool applies | 20 | 100% | 100% |

E2B reading passes about as often here as on AudioFC, where it passes 67.9%. It fails in the same places. Of
1,500 answers, 231 asked a question where they should have called, 74 of them asking for the year. Of 81 wrong
dates, 48 had the wrong year. And in 57 of the 60 answers to confirmation requests it called the tool at once,
though each such tool's description says to ask first. No answer took a decoy, and codes, phone numbers, emails, times
and amounts were exact whenever the right tools were called.

Three requests of the development set have a title that ends like a place, such as "Small Hours in Marlow",
which a careful reader can take as a title and a place. They cost 8 of the 1,500 answers. The set is frozen,
so they stay, and the score lists them.

### Listening, and a check of the set itself

The same evening the same 500 requests were run twice more, with the same prompt, sampling and seeds. Base E2B
listened to the requests' Kokoro clips. Gemma 4 31B read them, to check the set.

| Group | Requests | E2B reading | E2B listening | Gap, reading minus listening |
|---|---|---|---|---|
| All | 500 | 70.5% | 45.7% (41.6 to 50.0%) | 24.8 points (20.1 to 29.4) |
| One call, single turn | 160 | 66.5% | 51.0% | 15.4 |
| Several calls, single turn | 70 | 67.1% | 26.7% | 40.5 |
| One call, with history | 100 | 72.7% | 52.7% | 20.0 |
| Several calls, with history | 50 | 66.0% | 27.3% | 38.7 |
| Calls that depend on earlier results | 50 | 94.0% | 70.0% | 24.0 |
| Should ask for missing information | 30 | 85.6% | 42.2% | 43.3 |
| Should ask for confirmation first | 20 | 5.0% | 0.0% | 5.0 |
| Should say no tool applies | 20 | 100% | 71.7% | 28.3 |

The gap is wider than on AudioFC, 24.8 points against 13.7. Our set holds more hard values per request, and it
is spoken by synthesized voices of one kind. When listening E2B called the right tools, emails were exact
20.6% of the time, phone numbers 66.4%, dates 69.4% and digit strings 73.8%. It took a decoy in 11 of 177
answers, which reading E2B never did. The recognizer check of the same clips lost 27 values, so a few of these
failures may be in the clips and not in the model.

Gemma 4 31B passed 97.1% (95.5 to 98.4%) reading. It got 12 requests wrong in all three samples and 5 in
some. Reading each against its clock and the schemas, the stored answer is right in 14 of the 17. The other 3
are ambiguous: a later turn asks for "a line" or "a book" without pointing back to the one named earlier, the
pattern generator version 3 removed from new batches. The list is in
[e31b-misses.md](results/devset/e31b-misses.md).

## The scoring was too kind, and everything was measured again

On 7 December 2026, before any trained model was scored, reading the scorer against AudioFC's own showed two
places where ours passed what the benchmark fails. The numbers of the two sections above are therefore a
record, and the numbers below replace them.

- **Any text passed where the right answer was a question or a refusal.** A reply that asked for the wrong
  thing counted as right. Base E2B's 85.6% on "should ask for missing information" and 100% on "should say no
  tool applies" came from that.
- **A request that needs a lookup first was given the lookup.** The call and its result were already in the
  conversation, so only the second step was tested. E2B read 94% of those right, against 55% of AudioFC's,
  where the model has to make the lookup itself.

Three more things were found on the way, each in how the training rows or the set were built, and each fixed
before training: the rows gave no date, time zone or currency; they hid the patterns and ranges of the tools'
parameters, which Gemma 4's chat template does not write; and they differed from the prompt the benchmark's
server builds by one token. The row format is on the [data page](../data/README.md#training-rows).

The development set is now `e002.jsonl`, 1,000 requests from the current generator, scored on 985. The runner
plays the interaction, and a judge answers questions of fact about replies and about names spelled as they
sound. [The data page](../data/README.md#scoring-the-development-set) has the method and how the judge was
checked. Base E2B, each request answered 3 times:

| Group | Requests | Reading | Listening |
|---|---|---|---|
| All | 985 | 73.6% (70.9 to 76.3) | 50.2% (47.2 to 53.2) |
| One call, single turn | 319 | 74.0% | 54.3% |
| Several calls, single turn | 138 | 78.3% | 40.6% |
| One call, with history | 196 | 80.1% | 54.8% |
| Several calls, with history | 94 | 70.9% | 38.6% |
| Lookup first, then the call | 100 | 92.3% | 60.3% |
| Should ask for missing information | 60 | 83.9% | 67.8% |
| Should ask for confirmation first | 40 | 0.0% | 0.0% |
| Should say no tool applies | 38 | 39.5% | 53.5% |

Reading passes 23.4 points more often than listening (20.2 to 26.7), about what the first set showed. The
shape of the failures is the first set's too, now measured without the two leaks:

- Reading, E2B asks where it could act: 367 of 2,955 answers, 257 of them a question about a date or a year
  that the clock in its instructions settles. It never asks for a go-ahead: in the 40 requests where the tool
  says to ask first, it calls at once or asks for a detail it already has.
- Listening, the values go: when the right tools were called, an email is exact 17.4% of the time, a digit
  string 67.8%, a phone number 67.2% and a code 76.3%, against 98.6% or more for each when reading. A request
  with "double seven" passes 22.6% of the time listening and 75.0% reading; one with a correction, 27.8% and
  65.3%.
- A request that needs a lookup first passes 92.3% reading and 60.3% listening, with the whole chain scored.
  Our chains are one lookup that the user asks for in so many words, which is easier than AudioFC's.
- "No tool applies" is the one group where listening does better, 53.5% against 39.5%: reading, E2B more often
  takes the request for one of the tools it was offered.

The same answers were also collected under AudioFC's own instructions, with the opening sentence and the
constraint notes of its Gemma 4 client, to see what the wording is worth:

| Group | Requests | Reading, AudioFC's instructions | Listening, AudioFC's instructions |
|---|---|---|---|
| All | 985 | 67.5% (64.6 to 70.2) | 46.9% (44.0 to 49.9) |
| One call, single turn | 319 | 67.4% | 47.4% |
| Several calls, single turn | 138 | 68.8% | 39.9% |
| One call, with history | 196 | 73.5% | 57.0% |
| Several calls, with history | 94 | 59.6% | 32.3% |
| Lookup first, then the call | 100 | 87.0% | 58.7% |
| Should ask for missing information | 60 | 87.8% | 60.0% |
| Should ask for confirmation first | 40 | 0.0% | 0.0% |
| Should say no tool applies | 38 | 39.5% | 50.9% |

Under our instructions base E2B reads 6.2 points better (4.4 to 7.9). So the instructions the training rows
carry do not hold the base model back, and a gain measured under them is not a gain over a handicapped
baseline. Reading under AudioFC's wording, 67.5%, is where AudioFC itself puts it, 67.9%.

Counting every call of the interaction, as AudioFC's "continued" mode does, gives 74.4% reading and 50.5%
listening under our instructions: base E2B rarely calls again after an acknowledgement.

What these numbers do not show: the judge is an open model, and its known misses are listed on the data page;
the clips are one synthesizer's seven voices; and the 15 requests left out were chosen from the stored answers
and the clips, before any score was looked at.

## What the measurements cost

| Item | Cost |
|---|---|
| Judge, E2B listening | $10.69 for 798 distinct questions |
| Judge, E2B reading | $10.50 for 789 distinct questions |
| Judge, trials | about $0.55 |
| GPU, four benchmark runs | E2B about 0.7 s per scenario, E4B about 1.2 s, plus about 5 minutes to start each server |

The judge is asked each distinct question once. The two scoring modes often send the identical question, and the
answers are stored beside each run, so grading a run again costs nothing. We did not meter the GPU spend in
dollars.

Three things cost time and will cost you time if you rebuild the benchmark image:

- vLLM compiles a sampling kernel when it first starts, so the image needs the CUDA 13.0 development base and
  the server's `ninja` on its `PATH`.
- Modal's image builder points package installs at its own mirror, which the benchmark's lock files reject.
  The image clears those settings for the two locked installs.
- A dataset that is read only in part can keep the Python process alive after the work is done. The runner
  ends with a hard exit.

## What is not proven yet

- That training closes any of the gap. No tool-calling training run exists yet.
- That run B, trained on E2B's own reading answers, comes close to run A. No training run exists yet.
- That a larger Gemma would teach better. No 12B or 31B model has been run on these scenarios, and that run is
  dropped for now.
- That any of this holds for human voices. AudioFC is synthesized speech, and so is the training-test data.
- That the results hold across runs. Each number above is one run at the benchmark's random sampling.
- That the merged audio code passes Halo's wider CPU test suite. The 124 tests of the audio and dispatch paths
  pass. A wider sweep stalled on a multi-process test and was not completed.
