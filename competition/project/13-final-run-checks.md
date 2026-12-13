# Checks before choosing the final run

## Three seeds on e002 (g4-seeds)

Use the [competition evaluation command](../eval/README.md) for every candidate and
reuse the baseline measured in the same Halo vLLM image. Each seed scores 985
eligible e002 requests with three answers per request. Use seeds 0, 1 and 2.
These seeds change evaluation sampling. The training seed is recorded separately.

| Model | Seed 0 | Seed 1 | Seed 2 | Mean | Range (points) | Mean gain vs base, matched seed |
|---|---:|---:|---:|---:|---:|---:|
| Base Gemma 4 E2B | 50.05% | 50.59% | 50.29% | 50.31% | 0.54 | — |
| Full v9 Run A | 79.66% | 79.66% | 79.26% | 79.53% | 0.40 | +29.22 pp |

The full v9 checkpoint is `run-full-v9-20261209T173436Z-34f9be35-checkpoint-17450-merged-df481635`, in the private `ArthurCRodrigues/halo-spoken-tool-calls` dataset repository at revision `29c75405f83c02fa95231714121b1c973886e5f0`. Its three score files are in `eval/checks/` with that checkpoint name followed by `-e002-seed0-score.json`, `-e002-seed1-score.json`, and `-e002-seed2-score.json`. Each file scores the same 985 eligible requests and has zero cases waiting for a judge. The six refused answers per seed came from `e002-000815` and `e002-000960`; both requests are explicitly excluded because each has four spoken turns and the benchmark server accepts at most three audio clips. They do not affect the 985-request scores.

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

Run base and trained Gemma against the same frozen
[development suite](../eval/text_regression_cases.json) in the Halo vLLM
image. The suite has 40 prompts with stable IDs, 10 per category. Report the
counts for each category, since a gain in one can hide a drop in another.

| Category | Pass condition |
|---|---|
| Instruction following | Exact requested text or strict JSON equality, with outer whitespace ignored |
| General knowledge | Correct option letter alone |
| Math | Correct integer alone |
| Tool use | Exactly one parsed call with the expected function and typed arguments |

The paired Modal runner serves base E2B and the selected merged checkpoint in
turn on the same L40S, using the same Halo vLLM image and tool-call parser. The
base revision is pinned to `3e22461f65e89153144f8adb70e3b8c2cc9845a7`; use the
full-v9 Run A checkpoint and revision recorded above:

```bash
modal run --profile arthurcrodrigues competition/eval/modal_text_regression.py \
  --checkpoint /mnt/halo/shared-models/checkpoints/run-full-v9-20261209T173436Z-34f9be35-checkpoint-17450-merged-df481635 \
  --revision 29c75405f83c02fa95231714121b1c973886e5f0
```

Keep the terminal attached until it finishes. The runner saves both per-case
reports and vLLM server logs under `eval/checks/`; the trained report also
contains the category-by-category comparison against base. The report stores
case IDs, responses, pass counts, score differences, and the input suite
checksum. The comparison requires the same suite and decoding settings. Each
category has ten small smoke checks and one miss changes its score by ten
points. Examine the failed cases before drawing conclusions. Use the organizers'
fixed text suite separately when its inputs are available.

### Full v9 Run A results (10 Dec 2026)

Both models were served in the same Modal workspace, Halo vLLM image and L40S.
The suite checksum and decoding settings match. Reports are saved as
[`text-regression-base-e2b.json`](../eval/checks/text-regression-base-e2b.json)
and
[`text-regression-full-v9-run-a.json`](../eval/checks/text-regression-full-v9-run-a.json).

| Category | Base E2B | Full v9 Run A | Change |
|---|---:|---:|---:|
| Instruction following | 6/10 (60%) | 5/10 (50%) | -10 pp |
| General knowledge | 10/10 (100%) | 10/10 (100%) | 0 pp |
| Math | 5/10 (50%) | 5/10 (50%) | 0 pp |
| Tool use | 10/10 (100%) | 10/10 (100%) | 0 pp |
| **Overall** | **31/40 (77.5%)** | **30/40 (75%)** | **-2.5 pp** |

The only changed case is `i10`. Base returned `dusk dawn dusk dawn`; Run A
returned `Dusk dawn dusk dawn`. The words and order are correct, but the first
letter's capitalization differs, so the suite's exact-string check marks it as
a miss. The result table therefore shows one mechanical instruction-following
regression; the small suite does not show a broader drop in text skills. Keep
this limitation in mind when interpreting the 10-case category scores.

For a larger tool-use check, repeat the written e002 evaluation under matched
settings. The earlier local base E2B reading score was 73.64% over 985 requests.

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

### The submitted round 3 run

Use source revision `0096d34f` and the pinned `hopper-1.3.0` Halo image. Both
candidates trained from `google/gemma-4-E2B-it` at
`3e22461f65e89153144f8adb70e3b8c2cc9845a7` with seed 42 on one H100 80 GB.
The launcher reads [the Halo YAML](configs/e2b-self-distill-audio-only.yaml)
and records the resolved config in each run audit.

**Rebuild the training rows.** Use the exact published WAV archives to reproduce
the input audio. They contain clean and augmented clips, with the recognizer
filter and the Round 3 [manual exclusions](results/training-tests/round3-excluded.json)
already applied. A separate synthesis would produce a new input corpus. The
private Hugging Face dataset requires access via the `huggingface` Modal secret.
Use a workspace with a version 2 `halo-runs-v2` volume. For a clean rebuild,
the archived batch directories and `r3-v1` destination must be absent.

From the checkout root, fetch each archive at the commit and SHA-256 recorded
in its tracked manifest. Run attached so the commands can report completion.

```bash
export HALO_REPRO_PROFILE=gnvr29
python - <<'PY'
import json
import os
import subprocess
import tempfile
from pathlib import Path

manifests = Path('competition/project/results/training-tests')
files = ('round2-inputs-b003-b008-b009.json', 'round2-inputs-b004-b007.json', 'round3-inputs.json')
with tempfile.TemporaryDirectory() as scratch:
    batch = Path(scratch) / 'batch.json'
    for name in files:
        for record in json.loads((manifests / name).read_text()):
            batch.write_text(json.dumps([record]))
            subprocess.run([
                'modal', 'run', '--profile', os.environ['HALO_REPRO_PROFILE'],
                'competition/tools/modal_round2_inputs.py::fetch',
                '--revision', record['commit'], '--published', str(batch),
            ], env={**os.environ, 'ROUND2_STEP': 'fetch'}, check=True)
PY

modal run --profile "$HALO_REPRO_PROFILE" competition/tools/modal_pack_self_distill.py::prepare \
  --inputs /mnt/halo/final/round2-inputs --second /mnt/halo/final/round3-inputs \
  --version r3-v1 --augmented --held-out 100
```

`r3-v1` should contain 36,086 training rows and 100 held-out rows. The training
split combines 23,393 Round 2 rows and 12,693 second voicings from b004–b007.
The packer keeps the held-out audio clean and excludes second voicings of those
requests from training. Save `assembly-audit.json` to compare batch manifests,
reading-answer hashes and holdout IDs with the original pack.

**Train.** Set `modules=bridge` and `lr=1e-4` for the bridge candidate, or
`modules=audio` and `lr=1e-5` for the audio tower plus bridge. In both runs,
the student gets the audio and the teacher also gets the written hint on tool
call rows. Both start from the same base checkpoint.

```bash
modules=bridge
lr=1e-4
modal run --profile "$HALO_REPRO_PROFILE" competition/tools/modal_self_distill.py::train \
  --modules "$modules" --beta 1 --learning-rate "$lr" --epochs 1 --steps 0 \
  --dataset /mnt/halo/final/self-distill-round2/r3-v1
```

For the bridge reproduction check, pack with `--version r3-v1-repro`, then
run the following command. The H100 selector prevents Modal from assigning
an H200. The 20-step cap matches the reference audit, which used the YAML's
default epoch setting.

```bash
HALO_SELF_DISTILL_GPU='H100!' modal run --profile "$HALO_REPRO_PROFILE" \
  competition/tools/modal_self_distill.py::train \
  --modules bridge --beta 1 --learning-rate 1e-4 --steps 20 \
  --dataset /mnt/halo/final/self-distill-round2/r3-v1-repro
```

Compare all 20 entries with the [original bridge smoke audit](results/training-tests/sd2-bridge-beta1-lr0.0001-20step-20261211T184518Z-ff7c381a.json).
Both smoke runs use a 20-step cosine schedule. Compare the learning rate,
supervised loss and distillation loss by step. The full-run loss values below
are useful context and use a longer schedule.

| Candidate | Original loss at step 10 | Original loss at step 20 | Original audit |
|---|---:|---:|---|
| Bridge | 1.26249 | 1.22235 | [Bridge audit](results/training-tests/sd2-bridge-beta1-lr0.0001-full-20261211T185105Z-19f597a4.json) |
| Audio tower + bridge | 1.26960 | 1.23404 | [Audio side audit](results/training-tests/sd2-audio-beta1-lr1e-05-full-20261212T140115Z-d2a8c4ae.json) |

**Reproduction result (12 Dec).** In `gnvr29`, the four Round 3 archives
matched their published SHA-256 values at their individual revisions. The
[packing run](https://modal.com/apps/gnvr29/main/ap-MI9k7K5xeOKXnteOvk1lvV)
reused the seven existing Round 2 batch inputs and produced 36,086 training
rows and the same 100 held-out IDs as Round 2. It excluded 52 second voicings
of held-out requests from training.

The [exact H100 rerun](https://modal.com/apps/gnvr29/main/ap-70jyoCuLuLBEWmPPm5LEMr)
matched all 20 logged steps of the original H100 smoke run exactly for total
loss, supervised loss, distillation loss, learning rate, gradient norm and
cumulative unmasked output tokens. Step 20 loss was 1.3379936218261719 in
both runs. The resolved configs differed only in dataset and output paths.
The rerun changed one audio tensor and its three frozen language probes
retained their hashes. See the [H100 audit](results/training-tests/sd2-bridge-beta1-lr0.0001-20step-20261212T190724Z-e3c34acf.json).

An earlier `gpu="H100"` request was assigned an H200 by Modal. Its loss
differed by up to 0.03375 per step under the same 20-step learning-rate
schedule. See the [H200 audit](results/training-tests/sd2-bridge-beta1-lr0.0001-20step-20261212T190303Z-023b7e97.json).
The submitted model is the round-three bridge: checkpoint
`sd2-bridge-beta1-lr0.0001-full-20261211T185105Z-19f597a4-served` at revision
`88417fac578e7730222eaf3cb996377ca4daf538` of the data repository, published as
[ArthurCRodrigues/gemma-4-E2B-it-spoken-tool-calls](https://huggingface.co/ArthurCRodrigues/gemma-4-E2B-it-spoken-tool-calls).

## Halo source review (g5-weigh)

Reviewed `e0a567d3` against the submission base `b33183ca`. Every change
outside `competition/` entered through `b241772b`, the import of White Circle's
audio-support PR #345 and its fixes.

| Area | Files | Lines added | Lines removed |
|---|---:|---:|---:|
| `halo/` | 11 | 456 | 93 |
| `scripts/training/` | 12 | 36 | 18 |
| `tests/` | 22 | 1,134 | 34 |
| `agent-docs/` | 6 | 37 | 14 |
| Total | 51 | 1,663 | 159 |

The self-distillation launcher overlays the checkout onto the Hopper image
and runs `scripts/training/distillation/self_distill.py`. The imported audio
path detects audio rows, resolves embedded WAVs, renders the Gemma audio
inputs, and routes the student and teacher batches through the multimodal
processor. The one-GPU recipe does not exercise the import's multi-rank and
other training-method guards. Keep the upstream patch together so the fork
uses the supported audio path without a custom framework variant. The team
adds its recipes and evaluation code under `competition/`.

Recreate the line inventory and rerun the relevant CPU tests in the Halo image:

```bash
git diff --numstat b33183ca e0a567d3 -- . ':!competition'
git diff b33183ca e0a567d3 -- . ':!competition'
git diff --exit-code b241772b e0a567d3 -- . ':!competition'

# Inside the Halo training image:
pytest -m cpu tests/cpu/conventions \
  tests/cpu/data/test_vlm_audio_rows.py \
  tests/cpu/data/test_gemma4_unified_audio_collator.py \
  tests/cpu/config/test_sft_modality_dispatch.py \
  tests/cpu/data/test_distillation_audio_rows.py \
  tests/cpu/data/test_self_distill_collator.py \
  tests/cpu/data/test_self_distill_span_miss.py \
  tests/cpu/models/test_gemma4_unified_audio.py \
  tests/cpu/models/test_muse_glimmer_image_rows.py \
  tests/cpu/models/test_muse_glimmer_support.py \
  tests/cpu/trainers/test_self_distillation_trainer.py \
  tests/cpu/trainers/test_self_distillation_chunked_loss.py
```

The [focused CPU rerun](https://modal.com/apps/gnvr29/main/ap-cQRB03wUuZWAOOhAdecqFR)
in the Hopper 1.3.0 image passed 133 tests, with 29 skipped because optional
tokenizers and processors were absent from its local cache. The teacher-length
test fixture now supplies the empty `audios` lists that the row mapper emits.

The [broader CPU run](https://modal.com/apps/gnvr29/main/ap-6SJD9UyrivqfsQJTDj0lQQ)
ran before the fixture correction and reported 891 passed, 39 skipped, 29 failed,
and 19 errors. Modal's port range blocked several Gloo tests. Its `/proc`
environment also blocked the peak RSS test.

Arthur requested an isolated rerun of the two Muse Glimmer image-sensitivity
cases, three times each, on `b33183ca` and `b70f6f48`, in the same Hopper 1.3.0
image. The base passed 6/6 and the checkout initially failed 6/6 at the
`loss_delta > 0.001` assertion ([run](https://modal.com/apps/gnvr29/main/ap-okUCa64ynyZsApZitm0QWe)).
Batch diagnostics showed identical pixel tensors (same SHA-256, shape and image
grid) and semantically identical labels. The cause was shared test-fixture
vocabulary drift: adding `audio` globally in `tests/common/tiny_processors.py`
changed the tiny Muse model's vocabulary size and seeded initialization, making
the loss-delta threshold fail. Reverting only the image-only loss mask did not
help ([control](https://modal.com/apps/gnvr29/main/ap-2y5iBgMIU2FCXkFrFU8tJE));
using the original image-only words with the current Halo code passed both
checkpointing modes ([control](https://modal.com/apps/gnvr29/main/ap-TNGUO1yyhY82RmfjAIjK7V)).
The fixture now adds `audio` only for Gemma 4. The follow-up focused run,
including both Muse cases and Gemma audio/self-distillation tests, reported
867 passed, 33 skipped, 24 failed and 19 errors across 4,197 subtests
([run](https://modal.com/apps/gnvr29/main/ap-qsoOkLAxeckWC2MX0JIqK7)); no Muse,
Gemma audio or self-distillation tests failed. Remaining failures are in the
broader distributed/convention checks.

To check whether those failures came from the audio import, the same
`tests/cpu/conventions` selection ran on submission base `b33183ca` in the same
Hopper 1.3.0 image and CPU allocation. It reported 723 passed, 4 skipped, 24
failed, 19 errors and 4,176 subtests ([base run](https://modal.com/apps/gnvr29/main/ap-2v8nB66Vepde7UxXUy2vVq)).
All 24 failed test names and all 19 error names matched the current-checkout
run; none was unique to the audio-import checkout. The audio-specific tests and
both Muse image modes passed after the fixture correction. The 51 changed Halo
paths in the source inventory are the upstream audio-support import; this
review found no extra team-specific Halo code to remove.
