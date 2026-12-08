# Climb the data curve

This experiment asks whether giving the successful Run A recipe more of its training examples improves tool-calling
listening. It trains three nested subsets of Run A, then scores each on the same development set. The full Run A
listening score and its reading score were already measured, so those results are reused.

## How the runs are held constant

The source is Run A at dataset revision `c611e187604c7cc8c9dadf81d54fda7fd0977aa5`. Its training split has 4,890
examples and its held-out training test split has 100. A single shuffle with selection seed `20261207` creates a
stable order. The 500-example split is the first 500 rows of that order; the 1,000-example split extends it, and
the 2,000-example split extends that. This makes the samples nested and leaves Run A's test split unchanged. The
Modal preparation step saves the row IDs and checks the sizes, uniqueness, nesting and unchanged test IDs.

Each run trains for one epoch from the same Gemma 4 E2B base revision with the same audio projector and language
LoRA modules as Run A. Training seed is 42; only the number of training examples changes. Final curve runs all
used an H100 in the `gnvr29` Modal workspace. We trained one model at each size, so the score intervals below
describe uncertainty over development requests, not variation between training seeds.

Each checkpoint was evaluated in listening mode on all 985 eligible E002 requests, with our harness, seed 0 and
three samples per request. Unresolved cases were judged with the pinned Gemma 4 31B judge on an H200 in Arthur's
`arthurcrodrigues` workspace. The final scores use saved judge rulings; no cases remain unresolved. At 4,890
training examples, the already completed Run A scores are 69.78% listening and 85.72% reading. The reading score
belongs to the same full Run A checkpoint; it is included for context, not as another training run.

## Results

| Run A training examples | Listening pass rate (95% interval) | Reading pass rate (95% interval) |
|---:|---:|---:|
| 500 | 50.49% (47.82–53.23%) | — |
| 1,000 | 58.48% (55.80–61.12%) | — |
| 2,000 | 64.64% (61.93–67.28%) | — |
| 4,890 | 69.78% (67.14–72.42%) | 85.72% (83.76–87.61%) |

Each listening score uses 985 eligible E002 requests, three samples per request, seed 0 and the same judge rulings.
The intervals are bootstrap intervals over requests. They do not measure variation between training runs because
we trained only one model at each size. The 4,890-example listening and reading scores are existing results from
[`run-a-listening-e002-ours-score.json`](results/devset/run-a-listening-e002-ours-score.json) and
[`run-a-reading-e002-ours-score.json`](results/devset/run-a-reading-e002-ours-score.json). Reading is shown only
for the full Run A checkpoint; it was not retrained for this curve.

![Listening score against the number of Run A training examples](figures/data-curve.svg)

The point estimates rise at every size: 500 to 2,000 examples adds 14.15 percentage points, and the 2,000-example
model is 5.14 points below full Run A listening. This suggests that adding more of the same data still helps over
this range. It does not tell us whether the gain continues at larger sizes. Full Run A reading is 85.72%, leaving a
large listening-versus-reading gap even after using all 4,890 examples; more data alone may not close it.

## Which values improve

The value report checks exact arguments only when the model selected the reference tool. For example, email
accuracy is the share of email values written exactly as stored among calls that included that field. It is not a
request pass rate. The table shows exact values / attempted values:

| Value kind | 500 examples | 1,000 | 2,000 | Full Run A (4,890) |
|---|---:|---:|---:|---:|
| Email | 21/186 (11.3%) | 24/216 (11.1%) | 26/222 (11.7%) | 28/219 (12.8%) |
| Phone | 310/444 (69.8%) | 357/497 (71.8%) | 438/519 (84.4%) | 460/518 (88.8%) |
| Date | 782/949 (82.4%) | 938/1,080 (86.9%) | 986/1,087 (90.7%) | 1,014/1,112 (91.2%) |
| Digits | 553/593 (93.2%) | 624/665 (93.8%) | 692/720 (96.1%) | 703/736 (95.5%) |
| Name | 1,112/1,289 (86.3%) | 1,201/1,400 (85.8%) | 1,269/1,487 (85.3%) | 1,317/1,504 (87.6%) |

Phone and date exactness move toward full Run A as the subset grows. Digits are already handled well. Email exactness
stays near 11–13% and names are roughly flat, so more examples from this same set have not fixed those values. That
points to a possible data or method change for those categories, rather than assuming that scaling this recipe will
solve them. The full per-value and fault breakdown is in
[`failures-e002-data-curve.json`](results/devset/failures-e002-data-curve.json).

The generated score table and report are [`results/data-curve.tsv`](results/data-curve.tsv) and
[`results/data-curve.json`](results/data-curve.json). Individual score files are linked for
[500](results/devset/run-a-curve-500-listening-e002-ours-score.json),
[1,000](results/devset/run-a-curve-1000-listening-e002-ours-score.json), and
[2,000](results/devset/run-a-curve-2000-listening-e002-ours-score.json) examples. Training selection and run
audits are under [`results/training-tests/`](results/training-tests/): the nested-row manifest, the three final
H100 audits, and the earlier 1,000-example H200 audit marked excluded. The merged model folders, private repository
revisions and restored paths are recorded in [`data-curve-models.json`](results/training-tests/data-curve-models.json).
That first 1,000-example run used a different GPU and is not part of the curve; it was replaced with an H100 run so
all final sizes use the selected hardware. The final 1,000-example H100 run resumed from checkpoint 200 after its
Modal client disconnected and completed at checkpoint 250.

## Reproduce

Prepare the nested data, then smoke-test the changed launcher before full training:

```bash
modal run --profile gnvr29 competition/tools/modal_run_ab.py::prepare_curve
modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::train \
  --run curve-500 --gpu H100 --smoke
```

Once the smoke check passes, train each size for one epoch:

```bash
modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::train --run curve-500 --gpu H100 --epochs 1
modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::train --run curve-1000 --gpu H100 --epochs 1
modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::train --run curve-2000 --gpu H100 --epochs 1
```

Merge each adapter, upload the merged checkpoint to the team's private Hugging Face dataset repository, then
restore it to Arthur's `halo-runs` volume using the existing commands in
[`08-running-a-and-b.md`](08-running-a-and-b.md#commands-for-subsequent-runs). Score each restored model with
[`modal_devset.py`](../tools/modal_devset.py) in listening mode, `--rows e002 --harness ours --samples 3
--base-seed 0`. Score the saved predictions with [`devset_score.py`](../tools/devset_score.py), have the pinned
Gemma 4 31B judge rule on the combined unresolved cases in Arthur's H200 workspace, then score all three again
with the completed rulings. Finally run `scores_table.py`, [`devset_failures.py`](../tools/devset_failures.py)
and [`analysis/data_curve.py`](../tools/analysis/data_curve.py) to refresh the score table, value breakdown and
figure.

This learning curve is a decision aid for whether another data increase is worthwhile. It is not a multi-seed
estimate of how training itself varies, and it does not establish that adding data alone caused any difference.
