# Checks before choosing the final run

## Three seeds on e002 (g4-seeds)

Use the [competition evaluation command](../eval/README.md) for every candidate and
reuse the baseline measured in the same Halo vLLM image. Each seed scores 985
eligible e002 requests with three answers per request. Use seeds 0, 1 and 2.
These seeds change evaluation sampling. The training seed is recorded separately.

| Model | Seed 0 | Seed 1 | Seed 2 | Mean | Range (points) |
|---|---:|---:|---:|---:|---:|
| Base Gemma 4 E2B | 50.05% | 50.59% | 50.29% | 50.31% | 0.54 |
| Full v9 Run A | pending | pending | pending | pending | pending |

After the full checkpoint is on Arthur's `halo-runs` volume, use its merged
folder as the model. Keep the terminal attached so the entry point can save the
score and log for each seed.

```bash
model="/mnt/halo/shared-models/checkpoints/<merged-checkpoint-folder>"
modal run --profile arthurcrodrigues competition/eval/modal_eval_check.py \
  --model "$model" --seeds 0,1,2 --rows e002
```

For each candidate, record its checkpoint revision, the per-seed score files,
the mean, the range (highest minus lowest), and the differences from the base
with the same seed. Before filling the table, check that all three score files
cover the same 985 requests and have zero unresolved judge cases. The team's
quest calls for caution about differences under 4–5 points. Reserve official
AudioFC scoring for Arthur's separate exam task.

## Text regression (g4-text)

Run base and trained Gemma on the same fixed text items with the same prompts,
decoding settings and scoring rules. Record each category separately so an
improvement in one cannot hide a drop in another.

| Category | Metric | Comparator to prepare |
|---|---|---|
| Instruction following | Share satisfying every requested constraint | Prompts with checks for the requested format and content |
| General knowledge | Item accuracy | Fixed questions with declared answers or options |
| Math | Normalized final-answer accuracy | Fixed questions with declared numeric or symbolic answers |
| Tool use | Task success and exact tool arguments | The written turns of the 985 eligible e002 requests |

Use the organizers' suite if they provide its item list. If they have not
provided it, label the local results as development checks and freeze the task
versions and item IDs before the first comparison. An earlier local tool-use
report measured base E2B at 73.64% reading e002 (seed 0, three answers per
request). Use it as a reference and rerun the base in the same serving setup as
the final model for this quest.

## Training recipe draft (g5-recipe)

The [full v9 recipe](08-running-a-and-b.md#run-a-on-the-full-v9-set) uses
[the full config](configs/e2b-tool-calling-audio-full.yaml). The base is
`google/gemma-4-E2B-it` at `3e22461f65e89153144f8adb70e3b8c2cc9845a7`.
The launcher targets one H100 with seed 42, two epochs, learning rate
`1e-4`, LoRA rank 16 on attention projections, and a trainable audio projector.

For the selected model, attach the fork commit, exact dataset and clip
revisions, ordered row checksum and split counts, exact launch command, saved
`config.yaml`, and merged checkpoint revision. Compare a short rerun against
the same initial optimizer steps of the original loss trace, holding the seed,
row order, warmup and hardware fixed. The one-step projector check verifies
initialization and trainable modules. Loss reproduction remains to be measured
after the model is chosen.

## Halo source review (g5-weigh)

The submission base is `b33183ca`. Relative to it, the reviewed snapshot has
456 added and 93 removed lines across 11 files under `halo/`, 36 added and 18
removed lines across 12 training scripts, and 1,134 added and 34 removed lines
across 22 test files. Those changes entered through the project's audio support
merge `b241772b` from White Circle's PR #345 and its audio fixes. The project
recipes and evaluation scripts are under `competition/`. The reviewed
snapshot adds no further edits under `halo/`, `scripts/training/` or
`tests/` after `b241772b`.

Recreate the line inventory and rerun the relevant CPU tests in the Halo image:

```bash
git diff --numstat b33183ca HEAD -- halo scripts/training tests
git diff b33183ca HEAD -- halo scripts/training
git diff --exit-code b241772b HEAD -- halo scripts/training tests

# Inside the Halo training image:
pytest -m cpu tests/cpu/conventions \
  tests/cpu/data/test_vlm_audio_rows.py \
  tests/cpu/data/test_gemma4_unified_audio_collator.py \
  tests/cpu/config/test_sft_modality_dispatch.py
```

After the full run, use its saved config and logs to confirm which audio paths
it exercised before proposing a smaller patch. The CPU suite still needs to
run in a working Halo container.
