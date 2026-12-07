# Execution plan

This is the first plan, written on 5 December 2026 and updated on 6 December, when the known answers became the
main training run ([Decisions](03-decisions.md#how-we-train-and-compare)). The quest map is the current plan
where the two differ. The cutoff is 13 December at 11:59 PM Pacific time, which is
14 December at 8:59 AM CET. The plan was laid out when the cutoff was 10 December, and it still aims at a complete
submission by the evening of the 10th. The three days after that are a reserve. Every figure marked as an
estimate is a guess from the runs on [How we got here](02-how-we-got-here.md) and gets replaced by a measurement
in the first two days.

The competition branch's `README.md` and `AGENTS.md` still give 10 December. The
[competition page](https://whitecircle.com/halo/competition) and the organizers' participant guide give
13 December, and the Terms say the competition page decides.

## The five days

```mermaid
gantt
    dateFormat YYYY-MM-DD
    axisFormat %b %d
    section Data
    Tool library and request generator      :a1, 2026-12-06, 1d
    Development set                          :a2, 2026-12-06, 1d
    Scale to 30,000 or more examples         :a3, 2026-12-07, 2d
    section Speech
    Synthesizer bake-off and first 5,000 clips :b1, 2026-12-06, 1d
    Synthesize the full set                  :b2, 2026-12-07, 2d
    Record the real-speech test set          :b3, 2026-12-08, 1d
    section Training
    Halo config and one-hour trial run       :c1, 2026-12-06, 1d
    Runs A and B on 5,000 examples           :c2, 2026-12-07, 1d
    Run A on the full set                    :c3, 2026-12-08, 2d
    section Evaluation
    Reading line, scoring command            :d1, 2026-12-06, 1d
    Score every run on the development set   :d2, 2026-12-07, 3d
    AudioFC with the judge, final scores     :d3, 2026-12-09, 1d
    section Submission
    Writeup, model and dataset pages         :e1, 2026-12-09, 1d
    Complete submission, still private       :e2, 2026-12-10, 1d
    section Reserve
    Second round, text checks, final writeup :f1, 2026-12-11, 2d
    Make everything public                   :f2, 2026-12-13, 1d
```

| Day | Must be true by the end of the day | If it is not |
|---|---|---|
| 6 December | 5,000 examples exist with recordings. The development set exists. The runs are chosen. One Halo training run on tool-calling data has finished. | Cut the tool library before cutting the checks. |
| 7 December | Run A on 5,000 examples is scored on the development set, and run B beside it. | With a gain under 4 points on the exact-argument check, change the data before scaling it. |
| 8 December | The full set is synthesized. One full run is scored. The real-speech clips are recorded. | Train on what exists. |
| 9 December | Final runs are done with three seeds each on the free checks. AudioFC is judged. The writeup is drafted. | Submit the best finished run. |
| 10 December | A complete submission exists, still private: final code and manifest in the private fork, model and datasets on Hugging Face, writeup drafted. | The reserve days absorb the slip. |
| 11 to 13 December | The reserve is spent in this order: a second round on improved data, the check on text tasks, more seeds, E4B as a second model, the writeup. Everything becomes public on the 13th: the public fork, the model, the datasets and the writeup. | Nothing pushed after 13 December, 11:59 PM Pacific time, counts. |

## Workstreams

The work splits into four streams. With three people, the first two merge.

```mermaid
flowchart LR
    R["1. Requests<br/>tool library, generator,<br/>development set"] --> S["2. Speech<br/>synthesis, real recordings"]
    R --> E["4. Evaluation<br/>reading line, scoring, writeup"]
    S --> T["3. Training<br/>Halo configs and runs"]
    E -- "reading answers for run B" --> T
    T -- "checkpoints" --> E
```

| Stream | Builds | First deliverable | Done when |
|---|---|---|---|
| 1. Requests | A library of tools unlike AudioFC's, a generator that starts from a tool call and writes the request, the switches for a missing detail and for no fitting tool, the development set | 500 requests with known answers, reviewed by a person | 30,000 or more requests pass the format and overlap checks |
| 2. Speech | The synthesizer choice, recordings for every request at 16 kHz mono, the team's own recordings | 50 requests through two or three synthesizers, digits checked by ear | Every request has a clip under 30 seconds, and the real-speech set is recorded |
| 3. Training | A Halo config for E2B on tool-calling audio rows, runs A and B, any Halo fix they need | One run that finishes on 500 examples | Runs A and B have checkpoints on Hugging Face |
| 4. Evaluation | The reading line, E2B's reading answers for run B, one scoring command, regression checks, the writeup | E2B and a 31B Gemma scored reading on the development set | Every run has a development-set score, and the final ones an AudioFC score |

Each stream writes its scripts under `competition/tools/` or the Halo folder they belong to, and pushes daily.

## What each training example must contain

| Part | Requirement |
|---|---|
| Recording | Mono 16-bit WAV at 16 kHz, 30 seconds at most. Halo refuses anything else. |
| Tools | Between 5 and 20 candidate tools, including distractors close to the right one |
| Context | The current date and the user's timezone, as AudioFC scenarios have |
| Known answer | The tool call the request was written from, or the reason no call is right |
| Reading answers | For run B's 5,000 examples: what E2B reading wrote, with a flag for a match |
| Split | Training or development. No tool, name or sentence appears in both. |

## Estimates

None of these is measured for the real task yet. The assumptions are stated so that the first runs can correct
them.

| Quantity | Estimate | Based on |
|---|---|---|
| Tokens per training example | about 2,500 | Twelve tool schemas at 150 to 200 tokens each, plus 25 audio tokens per second of speech |
| One-hour E2B tool-calling audio trial | **14,000 steps in 71m 47s; 957.7 attended tokens/s; $5.13** | Measured 7 December on one Modal H100. Result: `results/training-tests/g1-trial-summary.json`. |
| One pass over 5,000 examples | **At least 3.6 hours and $15.60** under a linear 2,500-token/example projection | The measured 957.7 attended tokens/s replaces the earlier 5,000 to 15,000 assumption. This is a lower-bound projection: the trial repeats a short fixture, and longer contexts can be slower. |
| One full run, 30,000 examples, three passes | **At least 65.2 hours and $280** under the same projection | 225 million attended tokens divided by 957.7 tokens/s, at $4.29 per H100 hour. It is not yet a measurement on the full dataset. |
| One full run of A, and run B on 5,000 examples | **At least $296** under the same projection | Full A lower bound plus one projected 5,000-example pass for B. |
| Speech for 30,000 requests | about 65 hours of audio | 8 seconds per request. Synthesis speed is unknown until the bake-off. |
| E2B reading answers for 5,000 requests | about one GPU hour or less | E2B answered an AudioFC scenario in 0.7 s one at a time, and batching is faster |
| One development-set score | about 10 minutes | 500 scenarios at 0.7 s, plus 5 minutes to start the server |
| One AudioFC run with the judge | about 20 minutes of GPU and $11 of judge fees | Measured on E2B |

## Budget

| Resource | Available | Planned use |
|---|---|---|
| Modal | $200 per person, three people | The organizers' guide says Modal credits can be pooled into one workspace. Pooling avoids three copies of the storage and of the 45 GB Halo image. Without pooling, keep one kind of job per workspace. |
| OpenRouter, for the judge | $28 left on the team lead's key, $15 on each of two other accounts | $11 for a mid-project grading, $22 for two final gradings, $10 in reserve |
| Mistral and other partner credits | Not counted | Writing request text, if the generator needs a larger model |

## What would stop the project

| Risk | The number to watch | What we do |
|---|---|---|
| The teacher's answers are not good enough to learn from | Reading E2B passes 67.9% of AudioFC, so about a third of its answers are wrong | Run A trains on the known answers. Run B keeps an answer only where it matches the known one. |
| Self-teaching tops out below a visible result | Run B's ceiling is the reading score, 67.9% | Run A trains on the known answers and has no such ceiling. A gain past 58.1% is already a result at this size. |
| The student copies the reader's habit of asking | Reading E2B replies without a call in 26.0% of scenarios, listening E2B in 10.9% | Keep a text reply only where the example was built to need one |
| Training on synthesized voices does not carry over | Unknown until run A is scored on AudioFC | More voices, added noise, and the real-speech set as a second check |
| A gain is too small to tell from sampling | One AudioFC run moves by about 1.6 points | Three seeds on the free checks, and no claim under 4 to 5 points |
| Halo's audio path breaks on real tool-calling rows | Only an 80-step test has run | The trial run on 6 December. The fallback is plain supervised training, which the test already exercised. |
| Time | One full loop of data, training and scoring takes most of a day | Scale the data only after the 5,000-example runs show a gain |
| The trained model gets worse on text tasks | The organizers run a fixed set on instruction following, general knowledge, math and tool use, and a large drop disqualifies | Score the base and the trained model on text tasks before submitting. Training the audio side alone leaves text behaviour untouched. |
| Our evaluation cannot be rerun | One run with one seed has 2 hours, grading included, and the organizers build fresh items from our generator | Keep the scoring command to one line with documented arguments, and make the development-set generator part of the evaluation |

## The first 24 hours

1. Pool the team's Modal credits into one workspace, as the organizers' guide allows.
2. Add the teammates as collaborators on the private fork, and log this machine in to Hugging Face.
3. Write 50 requests by hand from 10 invented tools, to agree on what a good example looks like.
4. Run the synthesizer bake-off on those 50.
5. Have E2B and a 31B Gemma read the development requests and score them with the free checks.
6. Train E2B for one hour on whatever examples exist by the evening, to measure tokens per second.
