# Teaching small Gemma to listen as well as it reads

This folder explains the project to the people building it. It was written on 5 December 2026, before any
training run. Every number in it comes from a run or a source that the page names.

## The project in five sentences

Gemma 4 E2B is the smallest Gemma that takes speech as input, and it fits on a phone. On AudioFC, a public
benchmark for calling tools from spoken requests, it passes 54.2% of scenarios when it listens to the request and
67.9% when it reads the same words. Most of the 13.7 points are lost on exact details such as digits, codes,
emails and names. We train the listening model on spoken requests whose right answer is known, because each
request is written from its answer, so no person labels anything. The target is to move E2B from 54.2% to its own
reading score of 67.9%, and a side run trained on E2B's own reading answers shows where that gain comes from.

## What to read

| Page | What it answers | Reading time |
|---|---|---|
| [The problem and the idea](01-problem-and-idea.md) | What is wrong with small Gemma, why it matters, what we will build | 5 minutes |
| [How we got here](02-how-we-got-here.md) | Which questions we asked, which tests answered them, with the numbers | 12 minutes |
| [Decisions](03-decisions.md) | What is settled, why, and what is still open | 5 minutes |
| [Execution plan](04-execution-plan.md) | Who builds what, in which order, at what cost, and what would stop us | 8 minutes |
| [Training config explained](05-training-config-explained.md) | What the E2B audio pilot config does and how to check it on CPU | 9 minutes |
| [References](references.md) | Papers, documentation and posts the motivation rests on | Lookup |

Start with the first page. Read the second one before you question a decision, because the answer is probably a
number on it.

## Words used on these pages

| Word | Meaning here |
|---|---|
| Request | What the user says to the assistant, with the list of tools the assistant may use. |
| Tool call | The model's answer when it acts: a function name and its arguments, such as `track_package(carrier="ups")`. |
| Listening | The model receives the request as an audio recording. |
| Reading | The model receives the same request as written text. |
| Scenario | One test case of AudioFC: a request, the tools on offer, and the outcome that counts as correct. |
| Judge | The GPT-5.4 model that AudioFC's scorer asks whether an answer is correct. |
| Exact-argument check | Our free comparison of a tool call with the benchmark's reference call, value by value. It is stricter than the judge. |
| Training example | A request paired with the answer the model should give. |
| Teacher and student | In distillation the teacher writes the answers and the student is trained to reproduce them. Our student is E2B listening. In run B the teacher is E2B reading. |
| Distillation | Training in which the answers come from another model, with no person writing them. |
| LoRA | A way to fine-tune that freezes the model's weights and trains a small set of added ones. The result is still Gemma. |
| Halo | White Circle's open-source training framework. The competition requires it. |

## Where things are

| Path | Content |
|---|---|
| `competition/project/figures/` | The four figures, drawn by `competition/tools/analysis/make_figures.py` |
| `competition/project/results/audiofc/` | Predictions of the four baseline runs, the judged scores of two, and the summaries |
| `competition/project/results/training-tests/` | Loss tables of the three audio training tests |
| `competition/project/configs/` | Halo training recipes for the project |
| `competition/tools/` | The scripts that produced every number: benchmark runner, Modal launchers, analysis |
