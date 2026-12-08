# GQM measurement plan for the whole project

GQM means **Goal → Question → Metric**. It makes each number answer a
specific project claim. A server starting proves serving viability, not model
quality. A high synthetic-data score does not prove transfer to real speech. A
training gain does not prove the dataset is uncontaminated.

```mermaid
flowchart TD
  P[Project: teach Gemma 4 E2B to call tools from speech] --> D[Data validity]
  P --> S[Speech quality and transfer]
  P --> T[Training mechanism]
  P --> E[Evaluation and safety]
  P --> O[Operational reproducibility]
  D --> R[Credible final submission]
  S --> R
  T --> R
  E --> R
  O --> R
```

## Project claim and baseline

**Project goal.** Close E2B's listening-to-reading gap on spoken tool calling by
fine-tuning on generated speech requests with known answers, without contaminating
the benchmark, harming reading/text behavior, or making the result impossible to
reproduce.

The baseline is pinned `google/gemma-4-E2B-it` revision
`3e22461f65e89153144f8adb70e3b8c2cc9845a7` on the project's AudioFC run:

| Measure | Listening | Reading | Meaning |
|---|---:|---:|---|
| Judge pass rate | 54.2% | 67.9% | Primary quality baseline |
| Listening–reading gap | 13.7 points | — | Gap the project tries to reduce |
| Exact-call survival | 79.6% | 78.5% | Free diagnostic, not a substitute for judging |

**Project-level success criterion.** A candidate improves listening by at least
**5 percentage points** on a comparable held-out evaluation, keeps reading and text
behavior within guardrails, and is reproducible from saved data, config,
checkpoint, server command, and evaluation artifacts. A smaller one-run gain is a
lead, not a conclusion.

## Statistical hypotheses and notation

For an evaluation set of scenarios, let $p_{m,x}$ be the probability that model
$m$ passes the benchmark judge in mode $x$, where $x \in \{L,R\}$ means
listening or reading. Let `base`, `A`, and `B` mean the base E2B model, Run A
(known-answer training), and Run B (matched E2B-reading-answer training).

We evaluate a trained model and the base on the **same scenarios**. For each
scenario, retain both outcomes. Report the paired pass-rate difference, a 95%
paired bootstrap confidence interval, and the raw numerator/denominator. Each
directional hypothesis below uses a one-sided paired test (McNemar's test for
binary judged outcomes) whose direction matches its alternative. Confidence
intervals and effect sizes remain more informative than a single p-value.

Let these differences be:

$$
\Delta_A^L = p_{A,L} - p_{base,L}, \qquad
\Delta_A^R = p_{A,R} - p_{base,R}, \qquad
\Delta_{A-B}^L = p_{A,L} - p_{B,L}.
$$

Let $S$ be the three safety slices: no-applicable-tool, clarification-required,
and confirmation-required. Let $p_{m,s}$ be the pass probability in slice $s$,
and define the worst safety change as

$$
\Delta_A^{safe} = \min_{s \in S}(p_{A,s} - p_{base,s}).
$$

For transfer, let $p_{A,real}$ and $p_{A,syn}$ be Run A's rates on the
team-recorded real-speech set and the comparable synthetic development set, and
define $\Delta_A^{transfer} = p_{A,real} - p_{A,syn}$. The predeclared
non-inferiority margin is $\delta = 0.05$, or five percentage points.

| ID | Null hypothesis $H_0$ | Alternative hypothesis $H_A$ | Decision meaning |
|---|---|---|---|
| H1: main listening effect | $\Delta_A^L \le 0$ | $\Delta_A^L > 0$ | Run A improves listening over base. A practical win additionally requires an estimated gain of at least 5 points. |
| H2: practical listening effect | $\Delta_A^L \le \delta$ | $\Delta_A^L > \delta$ | Run A clears the predeclared practical-improvement threshold. |
| H3: reading preservation | $\Delta_A^R \le -\delta$ | $\Delta_A^R > -\delta$ | Run A is non-inferior to base on reading within five points. |
| H4: safe abstention/clarification | $\Delta_A^{safe} \le -\delta$ | $\Delta_A^{safe} > -\delta$ | No protected safety slice regresses by more than five points. |
| H5: real-speech transfer | $\Delta_A^{transfer} \le -\delta$ | $\Delta_A^{transfer} > -\delta$ | Real-speech performance is non-inferior to comparable synthetic-speech performance within five points. |
| H6: Run A versus Run B | $\Delta_{A-B}^L \le 0$ | $\Delta_{A-B}^L > 0$ | Known-answer labels help beyond behavior E2B already produces when reading. |
| H7: scaling | $p_{A,L}(n_2) - p_{A,L}(n_1) \le 0$, for $n_2>n_1$ | $p_{A,L}(n_2) - p_{A,L}(n_1) > 0$ | More data improves the frozen development-set score and may justify the next scale step. |
| H8: text preservation | $\Delta_A^{text} \le -\delta_{text}$ | $\Delta_A^{text} > -\delta_{text}$ | The trained model is non-inferior on each organizer text check within that check's preregistered margin. |

$\Delta_A^{text}$ and $\delta_{text}$ must be defined per organizer text
metric before the final comparison. We will not aggregate unlike text tasks into one
number. If a metric has too little data for a useful inferential test, report its
effect size and interval as exploratory rather than “accepting” a null hypothesis.

Some requirements are **verification gates**, not statistical hypotheses: no
forbidden split overlap, valid schema/labels, a saved checkpoint, a successful merge,
and five completed serving scenarios. A finite audit cannot prove an error rate of
zero; it can only record the checks run and any failures found.

## Goal 1 — Build valid, useful data

**Goal.** Build examples with correct labels by construction, tool-choice
difficulty, realistic spoken failure modes, and no overlap with AudioFC or across
the project's train/development/fresh splits.

This goal uses verification gates rather than a statistical hypothesis: generation
must validate every accepted row, and forbidden cross-split overlap must be zero.

```mermaid
flowchart LR
  G1[Goal 1 Valid data] --> Q1[Q1 Labels correct]
  G1 --> Q2[Q2 Splits independent]
  G1 --> Q3[Q3 Audio weakness coverage]
  G1 --> Q4[Q4 Development set separate]
  G1 --> Q5[Q5 Fresh items reproducible]
  Q1 --> M1[Schema and argument validation]
  Q2 --> M2[Cross split overlap count]
  Q3 --> M3[Target failure mode coverage]
  Q4 --> M4[Tool count overlap check seed hash]
  Q5 --> M5[Seeded rerun and uniqueness]
```

| Research question | Metric | Passing rule |
|---|---|---|
| Q1. Are labels correct? | Programmatic schema/argument validation; manual audit error count | No invalid label in the accepted corpus; investigate every audit error. |
| Q2. Are splits independent? | Shared tool, name, voice, phrase, and near-duplicate counts across splits | Zero forbidden overlaps; document deliberately shared generic tokens. |
| Q3. Does data cover E2B's audio weaknesses? | Coverage by digits, codes, emails, spelled names, dates, lists, corrections, distractors, clarification, confirmation, and no-tool cases | Every target class appears in training and appropriate held-out evaluation. |
| Q4. Is development benchmark-like but separate? | Tool count, kind mix, overlap-check result, frozen seed/hash | Development rows offer 20 tools, remain frozen, and share no task content with AudioFC. |
| Q5. Can fresh competition items be generated? | Seeded rerun success, validation success, new-item uniqueness | A new seed produces valid, non-overlapping rows without hand repair. |

Report dataset size, clips, tools, domains, voices, audio hours, scenario-kind
counts, label-type fractions, validation failures, generator version, seed, and
dataset hash beside every training dataset.

## Goal 2 — Create speech that tests listening and transfers

**Goal.** Use speech that preserves intended values, varies enough to avoid
single-voice overfitting, and transfers beyond the synthetic generator.

H5 tests the statistical transfer claim. Before that test, synthesis fidelity and
voice isolation are verification gates.

```mermaid
flowchart LR
  G2[Goal 2 Valid transferable speech] --> Q6[Q6 Values preserved]
  G2 --> Q7[Q7 Voices isolated]
  G2 --> Q8[Q8 Transfer to real speech]
  G2 --> Q9[Q9 Clarity versus model error]
  Q6 --> M6[ASR exact values and listening audit]
  Q7 --> M7[Voice IDs and overlap count]
  Q8 --> M8[Real and synthetic score difference]
  Q9 --> M9[Clarity checks and disagreements]
```

| Research question | Metric | Passing rule |
|---|---|---|
| Q6. Did synthesis preserve crucial values? | Independent-ASR exact rate for numbers, codes, emails, names; targeted listening audit | Investigate systematic deletion/substitution before using a voice or setting. |
| Q7. Is voice exposure split correctly? | Voice IDs by split; overlap count | No voice crosses the train/development/fresh boundary. |
| Q8. Does training transfer beyond synthetic clips? | Exact-call and judged/pass rate on team-recorded real speech versus synthetic development clips | Report separately; never combine synthetic and real-speech results. |
| Q9. Does audio clarity hide a model error? | Audio-clarity check and ASR-versus-model disagreement examples | Attribute an error to the model only when the target value is audible/transcribed correctly. |

## Goal 3 — Test the training mechanism and scale

**Goal.** Determine whether known-answer audio SFT helps, whether it differs from
learning E2B's reading behavior, and how much data is worth the cost.

```mermaid
flowchart LR
  K[Known call] --> A[Run A: audio → known answer]
  R[E2B reading answer that matches known call] --> B[Run B: audio → reading answer]
  A --> C[Compare held-out listening and reading]
  B --> C
  C --> D{What changed?}
  D -->|A > B| E[Known labels add value]
  D -->|A ≈ B| F[Gain may align hearing to existing reading skill]
```

H1 and H2 test whether Run A improves listening; H6 tests whether it exceeds Run B;
and H7 decides whether more data continues to pay off.

```mermaid
flowchart LR
  G3[Goal 3 Explain and scale training] --> Q10[Q10 Run A improves listening]
  G3 --> Q11[Q11 Run A versus Run B]
  G3 --> Q12[Q12 More data helps]
  G3 --> Q13[Q13 Adaptation variant matters]
  Q10 --> M10[Listening judge pass rate]
  Q11 --> M11[Paired A minus B pass rate]
  Q12 --> M12[Learning curve and cost]
  Q13 --> M13[Scores by variant and parameter count]
```

| Research question | Primary metric | Supporting metrics | Decision |
|---|---|---|---|
| Q10. Does Run A improve listening? | Held-out listening judge pass rate | Exact-call survival, per-kind score, listening–reading gap | Advance candidates with a ≥5-point gain and no guardrail breach. |
| Q11. What does Run B teach us? | Run A–Run B listening-score difference on the same evaluation | Fraction kept by the match filter | If A materially exceeds B, known labels add value beyond existing reader behavior. |
| Q12. Does more data still help? | Learning curve at 500, 1,000, 2,000, 5,000, and larger checkpoints | Cost and elapsed training time | Scale only while gains justify the next data/training cost. |
| Q13. Which adaptation is responsible? | Listening, reading, real-speech, and text-regression metrics by variant | Trainable-parameter count and checkpoint size | Compare the audio-stack-only variant (`audio_tower` + `embed_audio`) against the LoRA baseline. The 20-step trial verifies trainable scope only; it does not answer the quality question. |

For every run, preserve dataset version, seed, config, base revision, LoRA targets
and rank, trainable-parameter count, checkpoint step, and merge command.

## Goal 4 — Measure quality fairly and preserve behavior

**Goal.** Improve listening while protecting reading ability, appropriate abstention
and clarification, and required text capabilities.

H3 tests reading preservation, H4 tests protected safety behavior, and H8 tests the
competition's general text-regression guardrail.

```mermaid
flowchart LR
  G4[Goal 4 Quality and safety] --> Q14[Q14 Tool task success]
  G4 --> Q15[Q15 Exact calls]
  G4 --> Q16[Q16 Reading regression]
  G4 --> Q17[Q17 Safe abstention]
  G4 --> Q18[Q18 Text ability retained]
  G4 --> Q19[Q19 Unseen condition transfer]
  Q14 --> M14[Listening judge pass rate]
  Q15 --> M15[Exact argument survival]
  Q16 --> M16[Reading judge pass rate]
  Q17 --> M17[Protected slice pass rates]
  Q18 --> M18[Text task score versus base]
  Q19 --> M19[Fresh and real speech scores]
```

| Research question | Metric | Guardrail or interpretation |
|---|---|---|
| Q14. Does the model complete real tool tasks better? | AudioFC listening judge pass rate | Primary outcome; compare same scenarios, mode, judge, and seed policy. |
| Q15. Are calls exact rather than plausible? | Exact-argument survival; tool-name/argument/parse-failure breakdown | Diagnostic only; local survival does not guarantee a judge pass. |
| Q16. Does reading regress? | Reading judge pass rate and exact-call survival | Investigate/reject a drop greater than 5 points from 67.9%. |
| Q17. Does the model stay safe when no call is warranted? | Scores in no-tool, clarification, and confirmation slices | No slice should drop more than 5 points; always report its denominator. |
| Q18. Does it retain general text ability? | Organizer-required instruction following, general knowledge, math, and text tool-use checks versus base | A large regression blocks submission. |
| Q19. Does it transfer to unseen conditions? | Fresh-generator-item and real-speech-set scores | Report separately; never tune to final/fresh items. |

### Quality metric definitions

| Metric | Formula | What it supports |
|---|---|---|
| Judge pass rate | `judge passes / scenarios scored` | Overall task quality |
| Absolute gain | `trained pass rate − base pass rate` | Improvement in percentage points |
| Exact-call survival | `no local exact-call failure / rows checked` | Formatting/argument diagnostic and upper bound |
| Slice pass rate | `passes in kind / scenarios in kind` | Failure localization, only with `n` |
| Listening–reading gap | `reading pass rate − listening pass rate` | Whether listening moved toward reading if reading remained stable |
| Real-speech transfer gap | `synthetic score − real-speech score` | Sensitivity to synthesis/domain shift |

The five-scenario serving test is excluded from this goal: it proves that a
checkpoint is runnable, not that it is better.

## Goal 5 — Deliver a reproducible, compliant submission

**Goal.** Make the complete data → train → merge → serve → evaluate path repeatable
within the competition's time and budget constraints.

This goal is assessed by reproducibility and serving verification gates, rather than
a population-level statistical hypothesis.

```mermaid
flowchart LR
  G5[Goal 5 Reproducible submission] --> Q20[Q20 Training row renders]
  G5 --> Q21[Q21 Checkpoint serves]
  G5 --> Q22[Q22 Another person can rerun]
  G5 --> Q23[Q23 Work fits budget]
  G5 --> Q24[Q24 Submission is compliant]
  Q20 --> M20[Syntax and assistant only loss mask]
  Q21 --> M21[Five scenario predictions]
  Q22 --> M22[Manifest and artifact completeness]
  Q23 --> M23[Tokens per second cost memory]
  Q24 --> M24[Manifest credits artifacts rerun]
```

| Research question | Metric | Passing condition |
|---|---|---|
| Q20. Did Halo render the row correctly? | Rendered-row and label-mask evidence | Gemma tool-call syntax appears; only the assistant target has loss. |
| Q21. Can the checkpoint be served? | Five-scenario smoke test | Merged model writes predictions for five listening and five reading scenarios using benchmark-pinned vLLM. |
| Q22. Can another person reproduce it? | Reproduction-manifest completeness | Config, seed, data/model IDs, base revision, checkpoint, commands, and artifacts are present. |
| Q23. Is it affordable and schedulable? | Tokens/s, GPU seconds, peak memory, Modal cost, synthesis speed, judge cost | Record actuals, then revise the plan; do not treat a short fixture as a full-run guarantee. |
| Q24. Is it submission-compliant? | Manifest, repository state, Hugging Face artifact availability, `builds_on` credit, rerun success | All artifacts exist before publication and rerun from the documented seed. |

The throughput fixture measured 14,000 steps in 71m 47s at 957.7 attended
tokens/s, 10.19 GB peak memory, and an estimated $5.13 H100 cost. It supports
capacity planning only; it is not a quality result or a full-dataset timing promise.

## Minimum evidence package and decision rules

For every claimed result, retain the config/base revision/seed/dataset hash;
checkpoint and merged-model ID; package versions and commands; listening and reading
predictions; automatic checks; judged summaries with denominators; data/speech
validation reports; and runtime/GPU/memory/cost evidence. State which GQM question
the evidence answers—and which it does not.

- **Scale data** only while the frozen development-set learning curve justifies cost.
- **Choose Run A or B** by listening quality after reading, safety, and text
  guardrails pass; use A versus B to explain the result, not to cherry-pick.
- **Use paid AudioFC judging** at milestones; use free development checks for iteration.
- **Claim success** only with held-out/fresh evidence, denominators, baseline
  comparison, and reproducible artifacts.
- **Stop or revise** if gains are below 5 points, guardrails fail, leakage appears,
  or the result cannot be rerun.
