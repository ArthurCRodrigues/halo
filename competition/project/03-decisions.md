# Decisions

These are the choices made from 5 December 2026 on, each with its reason. The numbers behind them are on
[How we got here](02-how-we-got-here.md). Change a decision by changing this page in the same commit as the work
that depends on it.

## What we are building

| Decision | Reason |
|---|---|
| The task is calling tools from spoken requests, entered in the `ft-gemma` track. | A public benchmark scores it, and Gemma 4's audio was never evaluated on it by its authors. |
| The model is Gemma 4 E2B at revision `3e22461f`, the one AudioFC pins. | It has the largest gap between reading and listening, the lowest start and a rival of its own size at 58.1%. The pinned revision keeps before and after comparable. |
| The method is to train E2B listening on spoken requests whose right answer is known, with a side run on the answers E2B writes when it reads. Changed on 6 December 2026. | Reading E2B passes 67.9% where listening E2B passes 54.2%, so the knowledge exists and only has to reach the listening pathway. The known answers are right on every example and are not capped at the reading score. |
| English only. A second language is added only if time remains. | AudioFC is English, and a second language would need its own test set. |

## How the data is built

| Decision | Reason |
|---|---|
| Every training example is built backwards from a tool call chosen first. | The correct answer is then known by construction, so every label can be checked by a program. |
| For run B, E2B reads each request and its answer is kept when it matches the known call. The unmatched answers are stored too. | Run B then learns from the model's own answers, and the stored remainder lets a later run show what the filter was worth. |
| The data shares nothing with AudioFC: our own tool names and schemas, names, values and voices, with a near-duplicate check against AudioFC's transcripts. | The judges check for overlap, and a result on data shaped like the exam would not mean much. |
| The requests lean on what E2B loses by ear: digit strings, codes, emails, spelled names, lists, corrections and distractors. | Those are the values with the widest gap, 52.8% against 68.8% for phone numbers, codes and emails. |
| Every scenario states the current date, and some requests give a date without its year. | Listening E2B wrote the wrong year for 49 of 131 date values. |
| The tool library has 80 tools in 16 domains of five look-alikes: 40 for training, 20 for the development set and 20 held back as fresh. Decided on 6 December 2026. | AudioFC shows 20 tools on every item. With the 6 training tools we started from, a model could learn the list, and choosing among 2 development tools tells little. |
| A development or fresh request offers 20 tools. A training request offers between 5 and 20. | The development set then matches the benchmark's count, and a list that varies keeps the model from learning a fixed set or a position. |
| The wording comes from a hand-written phrase bank that a seeded program puts together. No model writes requests. | It costs nothing, every label is exact, and the organizers make fresh items by changing the seed. The sentences vary less than real speech does, so a paraphrase pass is the fallback if the failures point at wording. |
| The phrase bank grows instead of a model rewording requests. Decided on 6 December 2026. | A larger bank gives most of the variety, keeps every label exact, and stays a program the organizers can run with a new seed. A rewording model could change what a request asks for, and no program can check that. |
| Wording is kept apart by split, as tools and names are. The stock phrases of speech are written once for training, once for the development set and once for fresh items, and a check refuses a phrase worded the same for tools of two splits. Decided on 6 December 2026. | The development set then tests listening and not memory of our phrasing, and the judges' overlap check has nothing to find. |
| Requests carry the habits of speech: hesitations, restarts, asides, a value the user names and does not want, "double three", a code's letters spelled out. Decided on 6 December 2026. | A listening model fails on these. A development set without them could not show that training fixed them. |
| The development set is [e002.jsonl](../data/README.md#the-development-set): 1,000 requests on the 20 dev tools, generated on 7 December 2026 by the generator version that writes the training batch. It replaces `e001.jsonl`, 500 requests from version 2, which stays as a record. A later change to how dev requests are worded needs a new set under a new name and every score measured again. | A score means something only beside earlier scores on the same set. The first set was replaced on the day its scoring was found too kind and every score had to be measured again anyway: the organizers build their fresh test from the current generator, whose requests the first set no longer resembled, and 1,000 requests narrow every interval. Fifteen of its requests are left out of every score: a separate reader of the stored answers found ten open to a second reasonable reading, a recognizer lost a number in the clip of three twice, and two have four spoken turns where the benchmark's server takes three clips. |
| About 15% of examples have a text reply as the right answer: a missing detail, a needed confirmation, or no fitting tool. In run A the reply is written from the phrase bank: the tool's question for the missing detail, its confirmation question, or a refusal. | AudioFC has 140 such scenarios. A model trained only on calls would learn to always call. |
| A tool that must ask before acting says so in its description, in one sentence worded once per split. Decided on 6 December 2026. | The model sees only the schema, so without the sentence 20 development requests had a right answer it could not work out. AudioFC writes the same fact into its descriptions, in its own words. The development requests themselves do not change. |
| The speech is Kokoro-82M, open under Apache 2.0. Its 28 English voices are divided by a hash of the name: 13 speak training requests, 7 the development set, 8 are held back. Decided by Arthur on 6 December 2026. | A recognizer heard about as many codes, numbers and names from it as from Qwen3-TTS, which copies real voices, on the same 259 turns: 198 of 218 against 200 and 202. Qwen3-TTS alone dropped one of two repeated digits in 6 requests, which puts a different number in the clip than in the stored answer. Kokoro runs free on the team lead's desktop at about 22 times real time. Qwen3-TTS stays the candidate for more voices. |
| The generator must not let a model answer without listening. Version 3 moves the unwanted value of a decoy, keeps search pauses to values one reads, points a request back to a detail given earlier and spells every name of a spelled email. Decided on 6 December 2026. | A review of 5,000 training requests found no wrong answer but found the unwanted value last in its turn 508 times in 510. A model could learn to drop the last sentence and score on our development set, where the same holds, without listening better. The details are on [the data page](../data/README.md#the-generator). |
| A request never names two values for one detail without a correction, a detail said ahead never fits two requests of the same turn, and a request has at most three spoken turns, the most clips the benchmark's server takes. Generator versions 7 and 8, decided on 7 December 2026. | A reader of 558 development requests found no wrong answer and 10 open to a second reading, from three rules of the generator. The fresh requests the organizers build come from the generator, so the rules changed there; the training batch and the development set keep their rows, and the 10 are left out of the score. |
| A request's clock is written as AudioFC writes it: the time in UTC with a Z, and the user's timezone beside it. This holds for the development set's scoring and for every training row. Decided on 6 December 2026. | In 149 of the 1,000 development requests the UTC date is another day than the local one (65 of the first set's 500). Local time would make dates easier on our set than on the exam, and dates are where E2B loses most. |
| A training row is the whole conversation with a system message that states the request's time, time zone, locale and currency, and every assistant turn of it is trained. The system message is in our own words, and one module writes it for training and for our evaluation. Decided on 7 December 2026. | A first row builder gave the model no context, so 1,102 dates and every currency argument of the first batch could not be worked out from the input. None of AudioFC's prompt is in a training row; the benchmark's own harness stays as it is when we run the benchmark. |
| Half the training rows whose answer is an action end with the tool's acknowledgement and a short closing sentence. Decided on 7 December 2026. | A harness sends a tool's result back after each call, as AudioFC's does. Without these rows a result is only ever followed by another call. |
| A tool's description ends with the constraints of its parameters that Gemma 4's chat template does not write: patterns, formats, ranges, defaults. One function adds them for training rows and for our evaluation. Decided on 7 December 2026. | Checked on the pinned template with a probe tool: it writes a parameter's type, description and string choices, and drops `pattern`, `format`, `minimum`, `maximum`, `default` and `additionalProperties`. The first rows therefore hid from the model the rules its answers had to follow, while AudioFC's client for Gemma 4 shows them. |
| A training row is checked against the served prompt, token for token, before it is trained on. The row's system message is a text part, as the server sends it. Decided on 7 December 2026. | The first comparison found one token of difference in every row: the template writes a space after a system message given as a text part, which is how vLLM gives it, and none after a plain string. With the text part, the 69 prompts compared are identical: instructions, tool declarations, calls, tool results and the opening of the model's turn. |

## How we train and compare

| Decision | Reason |
|---|---|
| Two runs on identical recordings. Run A trains on the known answers and is the main run. Run B trains on E2B's reading answers that match the known call, on 5,000 examples. The run with a larger Gemma as teacher is dropped for now. Decided on 6 December 2026, proposed by Gabigol, agreed by Arthur. | The organizers score the measured gain on our set and on fresh items. With the match filter, a larger teacher's kept answers would be the known answers, so it would add cost and nothing else. A run on E2B's own answers is capped at its reading score; the known answers are not. Run B keeps the mechanism: if it scores close to A, the gain comes from requests the model could already answer by reading. |
| LoRA on the language model with the audio projector trainable comes first. Training the audio side alone is the follow-up. | The first is the route most likely to work. The second would show that only the hearing changed, and it has never run in Halo. |
| Day-to-day work is scored on a development set we build, the way AudioFC scores its own scenarios: exact checks first, then a judge for replies and for calls that differ only in free wording. The judge is Gemma 4 31B at a pinned revision. It answers questions of fact (does the reply ask for this detail, do these two names sound the same) and a program decides. Its rulings are kept in a file. Decided on 7 December 2026. | The first scorer passed any text where the right answer was a question or a refusal, and it tested only the second step of a request that needs a lookup first. Both made our scores kinder than the exam's. A rule written by us for judging replies would favor a model trained on our reply wording, so a judge reads them. Asked for a verdict, the open judge was wrong on about one reply in four, in a direction that would have flattered a trained model, and it failed nearly every name spelled as it sounds; asked questions, it agreed with a hand reading on every labelled case. An open judge costs GPU minutes and no key, and its kept rulings reproduce a score exactly. The competition rules also disqualify an evaluation tuned on its own test items. |
| The development set is scored under the instructions and tool descriptions the training rows carry. A second run under AudioFC's own wording shows how a model carries over to the exam's harness. Decided on 7 December 2026. | The organizers rerun our evaluation on fresh requests, so it has to give the model what it was trained with. The exam's harness cannot be changed, and a model that only works under our wording would lose there. |
| AudioFC is run only at milestones, and the judge only on those runs. | Each full grading costs about $11, and every look at the exam weakens it as evidence. |
| Before 30,000 requests are made, run A's recipe is trained on 500, 1,000 and 2,000 examples and each checkpoint is scored on the development set. Decided on 6 December 2026. | The line of score against data shows whether more data still pays. Where it goes flat, listening below reading points at hearing, and listening equal to reading at the model's own judgment. |
| A small set of requests recorded by the team is part of the final evaluation. | Every other recording in the project is synthesized. |

## How we work

| Decision | Reason |
|---|---|
| All code, configs and these pages live in the private fork and are pushed often. | The competition's app records each pushed commit, and that record shows who had a method first. |
| Datasets and checkpoints go to private Hugging Face repositories on the team lead's account and become public at submission. | The fork has a 10 MB limit per file. The account was already logged in and tested, so nothing new had to be set up. |
| Each person's Modal credits stay in that person's own workspace. One workspace runs the benchmark, the scoring and the reading runs, one runs training, and one runs speech synthesis; files pass between them through the Hugging Face repositories. | We chose to pool the credits into one workspace, and Modal's redemption form refused a second person's credits there. |
| The team meets once a day, at no fixed hour, and decides there whether the day's gate is passed. | A gate needs all three to agree. Progress and blockers are written on each task as it moves, so the meeting has only the gate to settle. |
| The audio support from [whitecircle/halo#345](https://github.com/whitecircle/halo/pull/345) is credited in the manifest's `builds_on`. | The rules require naming reused work, and we get credit only for what we add. |
| The judge budget is $54: one mid-project grading, two final ones and a reserve, after the two already spent. | A grading costs about $0.014 per distinct judge question. |
| We describe run A as fine-tuning on generated data with known answers, and run B as off-policy distillation from the model's own reading. Neither is called label-free; the accurate claim is that no person writes a label. Changed on 6 December 2026. | Run A's answers are known by construction, and run B's filter uses them too. Run B's teacher answers a fixed set of requests in advance, so it is neither on-policy training nor self-improvement in a loop. |

## What the participant guide settles

The organizers' participant guide, read on 5 December, answers several questions we had planned to ask. The
quotations are from its pages on post-training and its Discord FAQ.

| Question | The guide's answer |
|---|---|
| May the evaluation call a paid judge? | Yes. "We use our own keys for partner services", and OpenRouter is a partner. A submission may "use a frozen external model as a reward or judge". |
| May the evaluation use its own environment? | Yes, within limits. It "can serve from an upstream vLLM image pinned by digest". The guide adds: "A pinned pip install at the start of the command counts as a patched image." |
| How long may the evaluation take? | "2 hours (on vLLM) for one run of your eval on your model with one seed, grading included." The organizers run it on the base model and ours with 3 seeds. |
| May a larger Gemma label our data? | Yes. Other models are allowed in the pipeline "as long as the model you train is the one for your track". |
| May we change Halo for audio? | Yes. Changes are allowed "within reason: custom RL methods, audio support, architecture changes". An organizer confirmed it to the team lead on Discord on 5 December and asked for a "good balance of lines of code/perf". |
| Does Gemma 4 E2B count for the Gemma track? | "Any Gemma 4 variant" counts for `ft-gemma`. |
| How is a post-training entry scored? | Result on our evaluation and on fresh items 35 points, usefulness 20, data and evaluations 20, writeup 25. |
| What else do the organizers run? | Fresh items "from your eval's generator if it has one", a contamination check against our training data, a fixed set of text tasks on the base model and ours, and a retrain of the top 5 from our recipe and seed. |

Three consequences follow. Our development-set generator becomes part of the official evaluation, so its tools
and names must be kept apart from the training data's. The trained model must not get worse on text tasks,
which is one more reason to try training the audio side alone. Every change to Halo's own code has to earn its
lines, so we add to Halo only what a run cannot do without.

## Open questions

| Question | Who or what answers it | When |
|---|---|---|
| How well does E2B read our development set, and which requests does a 31B Gemma, reading, still get wrong? | The reading line: one reading run of each on the development set, scored with the free checks, and every 31B miss read by hand | 6 and 7 December |
| Does training on synthesized speech carry over to AudioFC's voices? | The first run A | 7 December |
| Can Halo train only the audio side of E2B? | A short test after run A | 7 or 8 December |
| Who records the real-speech test set, and how many clips? | The team | 6 December |
| Phone numbers and email addresses in the data are random, on real-looking prefixes and endings, where the first version used reserved ranges such as 555-01xx and `.example`. Is that acceptable in a public dataset? | The team lead. The reserved ranges made requests easier than real ones: see [the data page](../data/README.md#the-generator). | Before the dataset is published |
