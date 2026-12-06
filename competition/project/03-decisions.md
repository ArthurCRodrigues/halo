# Decisions

These are the choices made on 5 December 2026, each with its reason. The numbers behind them are on
[How we got here](02-how-we-got-here.md). Change a decision by changing this page in the same commit as the work
that depends on it.

## What we are building

| Decision | Reason |
|---|---|
| The task is calling tools from spoken requests, entered in the `ft-gemma` track. | A public benchmark scores it, and Gemma 4's audio was never evaluated on it by its authors. |
| The model is Gemma 4 E2B at revision `3e22461f`, the one AudioFC pins. | It has the largest gap between reading and listening, the lowest start and a rival of its own size at 58.1%. The pinned revision keeps before and after comparable. |
| The method is to train E2B listening on answers written by a model that reads. | Reading E2B passes 67.9% where listening E2B passes 54.2%, so the knowledge exists and only has to move. |
| English only. A second language is added only if time remains. | AudioFC is English, and a second language would need its own test set. |

## How the data is built

| Decision | Reason |
|---|---|
| Every training example is built backwards from a tool call chosen first. | The correct answer is then known by construction, so every label can be checked by a program. |
| A teacher reads each request and its answer is kept when it matches the known call. The unmatched answers are stored too. | The student still learns from a reader's answers, which is the claim, and the wrong third of them is filtered out. The stored remainder lets us train once without the filter and report what the filter was worth. |
| The data shares nothing with AudioFC: our own tool names and schemas, names, values and voices, with a near-duplicate check against AudioFC's transcripts. | The judges check for overlap, and a result on data shaped like the exam would not mean much. |
| The requests lean on what E2B loses by ear: digit strings, codes, emails, spelled names, lists, corrections and distractors. | Those are the values with the widest gap, 52.8% against 68.8% for phone numbers, codes and emails. |
| Every scenario states the current date, and some requests give a date without its year. | Listening E2B wrote the wrong year for 49 of 131 date values. |
| The tool library has 80 tools in 16 domains of five look-alikes: 40 for training, 20 for the development set and 20 held back as fresh. Decided on 6 December 2026. | AudioFC shows 20 tools on every item. With the 6 training tools we started from, a model could learn the list, and choosing among 2 development tools tells little. |
| A development or fresh request offers 20 tools. A training request offers between 5 and 20. | The development set then matches the benchmark's count, and a list that varies keeps the model from learning a fixed set or a position. |
| The wording comes from a hand-written phrase bank that a seeded program puts together. No model writes requests. | It costs nothing, every label is exact, and the organizers make fresh items by changing the seed. The sentences vary less than real speech does, so a paraphrase pass is the fallback if the failures point at wording. |
| The phrase bank grows instead of a model rewording requests. Decided on 6 December 2026. | A larger bank gives most of the variety, keeps every label exact, and stays a program the organizers can run with a new seed. A rewording model could change what a request asks for, and no program can check that. |
| Wording is kept apart by split, as tools and names are. The stock phrases of speech are written once for training, once for the development set and once for fresh items, and a check refuses a phrase worded the same for tools of two splits. Decided on 6 December 2026. | The development set then tests listening and not memory of our phrasing, and the judges' overlap check has nothing to find. |
| Requests carry the habits of speech: hesitations, restarts, asides, a value the user names and does not want, "double three", a code's letters spelled out. Decided on 6 December 2026. | A listening model fails on these. A development set without them could not show that training fixed them. |
| The development set is [e001.jsonl](../data/README.md#the-development-set): 500 requests on the 20 dev tools, generated once on 6 December 2026 and frozen. A later change to the generator applies to training and fresh requests only. | A score means something only beside earlier scores on the same set. A set that moves makes them incomparable, and the teacher measurement would have to be paid for again. |
| About 15% of examples have a text reply as the right answer: a missing detail, a needed confirmation, or no fitting tool. | AudioFC has 140 such scenarios. A model trained only on calls would learn to always call. |

## How we train and compare

| Decision | Reason |
|---|---|
| Three runs on identical recordings, in the order A, C, B. | A takes its answers from E2B reading, C from the known calls, B from a larger Gemma reading. A is the main claim, C bounds what the data can teach, B is the stretch and the first to drop. |
| LoRA on the language model with the audio projector trainable comes first. Training the audio side alone is the follow-up. | The first is the route most likely to work. The second would show that only the hearing changed, and it has never run in Halo. |
| Day-to-day work is scored on a development set we build, with the exact-argument check and AudioFC's automatic checks. | Both are free and give the same answer every time. The competition rules also disqualify an evaluation tuned on its own test items. |
| AudioFC is run only at milestones, and the judge only on those runs. | Each full grading costs about $11, and every look at the exam weakens it as evidence. |
| Before 30,000 requests are made, run A's recipe is trained on 500, 1,000 and 2,000 examples and each checkpoint is scored on the development set. Decided on 6 December 2026. | The line of score against data shows whether more data still pays. Where it goes flat, listening below reading points at hearing, and listening equal to reading at the model's own judgment. |
| A small set of requests recorded by the team is part of the final evaluation. | Every other recording in the project is synthesized. |

## How we work

| Decision | Reason |
|---|---|
| All code, configs and these pages live in the private fork and are pushed often. | The competition's app records each pushed commit, and that record shows who had a method first. |
| Datasets and checkpoints go to private Hugging Face repositories on the team lead's account and become public at submission. | The fork has a 10 MB limit per file. The account was already logged in and tested, so nothing new had to be set up. |
| Each person's Modal credits stay in that person's own workspace. One workspace runs the benchmark, the scoring and the teachers, one runs training, and one runs speech synthesis; files pass between them through the Hugging Face repositories. | We chose to pool the credits into one workspace, and Modal's redemption form refused a second person's credits there. |
| The team meets once a day, at no fixed hour, and decides there whether the day's gate is passed. | A gate needs all three to agree. Progress and blockers are written on each task as it moves, so the meeting has only the gate to settle. |
| The audio support from [whitecircle/halo#345](https://github.com/whitecircle/halo/pull/345) is credited in the manifest's `builds_on`. | The rules require naming reused work, and we get credit only for what we add. |
| The judge budget is $54: one mid-project grading, two final ones and a reserve, after the two already spent. | A grading costs about $0.014 per distinct judge question. |
| We describe the method as label-free, off-policy distillation. | The teacher answers a fixed set of requests in advance. It is neither on-policy training nor self-improvement in a loop. |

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
| Is a 12B or 31B Gemma, reading, clearly better than E2B reading? | One reading run per candidate on the development set, scored with the free checks | 6 December |
| Does a larger teacher ask unneeded questions the way reading E2B does? | The same runs | 6 December |
| Which speech synthesizer: open licence, many voices, digits read clearly? | A bake-off on 50 requests | 6 December |
| Does training on synthesized speech carry over to AudioFC's voices? | The first run A | 7 December |
| Can Halo train only the audio side of E2B? | A short test after run A | 7 or 8 December |
| Who records the real-speech test set, and how many clips? | The team | 6 December |
| Phone numbers and email addresses in the data are random, on real-looking prefixes and endings, where the first version used reserved ranges such as 555-01xx and `.example`. Is that acceptable in a public dataset? | The team lead. The reserved ranges made requests easier than real ones: see [the data page](../data/README.md#the-generator). | Before the dataset is published |
