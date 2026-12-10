# The AudioFC exam

On AudioFC, the full v9 Run A model passes 54.7% of the 1,000 spoken scenarios, against 54.2% for untrained
E2B. The two models are tied: paired over the same scenarios the difference is +0.5 points, with a 95% interval
of -2.7 to +3.7. On our development set the same model gains 29 points. This page says how the exam was run,
what changed in the model's answers, and why the development set did not see it coming.

## How it was run

| Part | Setting |
|---|---|
| Model | `run-full-v9-20261209T173436Z-34f9be35-checkpoint-17450-merged-df481635`, private Hugging Face revision `29c75405`. The SHA-256 of each of its three weight files on the Modal volume equals the one Hugging Face stores. |
| Files beside the weights | Chat template, processor, generation and model configs byte-identical to `google/gemma-4-E2B-it` at `3e22461f`. The tokenizer config adds three bookkeeping keys whose special tokens equal the base's. |
| Benchmark | AudioFC v1.0 at commit `14871d4`, dataset revision `960a9181`: its Gemma 4 client, prompt and sampling settings (temperature 1.0, top-p 0.95, top-k 64, no seed), its 20 offered tools, and `serve.sh`'s vLLM 0.27.1 settings with one request at a time. The checkpoint is served under the base model's name so the client accepts it. |
| Judge | GPT-5.4 through OpenRouter with the benchmark's scorer `semantic_v32`, the same path as the base run of 5 December. 822 distinct questions cost $11.24. The benchmark's own summary accepted the file: no pending judgment and one judge identity. |
| Graded pass | The first listening pass, named as the graded one in the quest's notes before any result existed. |
| Command | `modal run competition/tools/modal_audiofc.py::full --checkpoint <merged folder> --name full-v9-run-a --revision 29c75405... --repeat 3`, then `::local` and `::score --modes listening` with the same `--name`. |

Four checks guard the comparison:

- The setup has not drifted: Base E2B, run again on 10 December in the same image, passes 79.9% of the
  benchmark's free automatic checks against 79.6% on 5 December (limited mode), and asks the judge 802 distinct
  questions against 798.
- One pass moves by about a point: three listening passes of the trained model pass 82.0%, 81.5% and 80.8% of
  the automatic checks. The graded pass is the highest of the three, so the model's mean judged score is, if
  anything, a little under 54.7%.
- No overlap with the benchmark: `check_requests.py --audiofc` on the seven training batches `b003` to `b009`
  finds no tool name or description and no user turn within 80% of AudioFC's.
- The comparison script reproduces known numbers: [afc_paired.py](../tools/analysis/afc_paired.py) gives
  54.2% and 67.9% for the base model's listening and reading runs, with 62 and 199 scenarios passing in only one
  of them, as recorded on 5 December.

## Results

| AudioFC, listening | Base E2B | Full v9 Run A | Change |
|---|---:|---:|---:|
| Limited mode, all scenarios | 54.2% | 54.7% | +0.5 (-2.7 to +3.7) |
| Continued mode, all scenarios | 53.8% | 54.5% | +0.7 (-2.5 to +3.9) |
| Clarification required (60) | 30.0% | 51.7% | +21.7 |
| Confirmation required (40) | 20.0% | 50.0% | +30.0 |
| No applicable tool (40) | 85.0% | 100.0% | +15.0 |
| Single turn, single call (320) | 64.4% | 63.4% | -0.9 |
| Single turn, parallel calls (140) | 51.4% | 46.4% | -5.0 |
| Multi turn, single call (199) | 58.3% | 54.3% | -4.0 |
| Multi turn, parallel calls (101) | 44.5% | 46.5% | +2.0 |
| Sequential dependent calls (100) | 43.0% | 33.0% | -10.0 |

Limited mode for the task rows. Scenario by scenario, 138 pass only for the trained model and 133 only for base
(McNemar's exact test, p = 0.81). Untrained E2B reading the written transcripts passes 67.9%, so the gap between
listening and reading did not close.

## What changed in the answers

The judge writes a reason for every scenario it fails. Sorted by kind:

| Failures | Base E2B | Full v9 Run A |
|---|---:|---:|
| Arguments or wording the judge rejected | 287 | 310 |
| Wrong set of calls: none, an extra one, or another tool | 146 | 104 |
| Call that breaks the tool's schema | 21 | 32 |
| Identifier or number the scorer checks itself | 4 | 7 |
| **All failures** | **458** | **453** |

Among the 133 scenarios that only base passes, 104 fail on arguments (86 rejected by the judge, 13 against the
schema, 5 on identifiers) and 29 on the set of calls. Among the 138 that only the trained model passes, 58 were
fixed by making the right set of calls, or none.

The trained model decides better and fills arguments worse. Words in the judge's reasons show where: a reason
that says an argument "omits", "drops" or "misses" something appears in 56 of base's failures and 101 of the
trained model's. A support ticket leaves out the remedy the user asked for, a playlist description loses the
mood, a place search drops "in Chicago", a subscription list drops the `status="active"` filter. Of the 32
schema breaks, 9 add a field the tool does not have and 8 leave out a required one. Other
kinds barely move: an identifier used before the lookup that returns it, 29 to 34; a relative date such as
"tomorrow" placed on the wrong day, 31 to 36. These counts match words in the judge's reasons and can overlap;
they show the direction, not exact sizes.

## Why the development set did not warn us

`e002` comes from the same generator as the training data. Its tools and names are held out, but its kinds of
value, its tool shapes and its wording are the generator's own, and so the training rewarded skills `e002` tests
and AudioFC barely does. An independent review of the result files, run by a separate agent that was given the
data and not this page's reading, found the same; the counts below were checked again for this page.

- Fixed formats: 17 of the 54 parameters of `e002`'s tools must match a pattern, such as a code's shape; 18
  of AudioFC's 498 do. The review counts 327 of base's 2,955 `e002` answers failing on a pattern and 18 of the
  trained model's, about 10 of its 29 points.
- Short values: no string argument in the 34,900 training rows is longer than five words. AudioFC asks for
  messages, ticket descriptions and agendas of many more, and for lists and nested objects, which the training
  tools almost never have. The trained model's free text runs at 0.71 times the reference length on AudioFC,
  against 0.90 for base (the review's count).
- The generator's own sentences: the training replies come from a short list of stock sentences. The
  trained model answers 21 of AudioFC's 60 clarification scenarios with one of them word for word, such as
  "I'm afraid that's not possible with what I have." for a request that needs `media_seek`; reading the same
  scenarios, it does so 8 times, so a request it hears badly sets it off.
- Hearing did not change: where all of base's and the trained model's listening and reading runs chose the
  right tools (606 scenarios), arguments are right 76.5% of the time listening and 85.0% reading for base, 76.6%
  and 85.5% for the trained model (the review's exact-argument count against the benchmark's reference calls).
  The gap the project set out to close is where it was.

What did transfer is real but narrow: wrong years in dates fall from 71 to 0, because the training rows carry
the date, and the model asks or declines where it should far more often.

The lesson for the next attempt: a model trained on one generator's answers learns that generator's answers.
The fix has to change what the model hears without changing how it answers, and its check has to be one the
generator's style cannot pass by itself.

## Files

| What | Where |
|---|---|
| Predictions, judged scores, summary, automatic checks and provenance of the graded pass | `results/audiofc/full-v9-run-a-listening-*` |
| The reading pass and the two repeat listening passes (not judged) | `results/audiofc/full-v9-run-a-reading-*`, `-listening-r2-*`, `-listening-r3-*` |
| The base control of 10 December | `results/audiofc/e2b-control-2026-12-10-listening-*` |
| The paired comparison with base, per task | `results/audiofc/paired-e2b-vs-full-v9-run-a-listening.json` |
| Every score in one table | `results/scores.tsv` |
