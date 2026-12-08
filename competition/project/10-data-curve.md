# Climb the data curve

This run asks whether giving the successful Run A recipe more of its training examples improves tool-calling
listening. It trains three smaller versions of Run A, then scores each on the same development set. The full
Run A listening score and the full checkpoint's reading score were already measured, so this task reuses them.

## How the runs are held constant

The source is Run A at dataset revision `c611e187604c7cc8c9dadf81d54fda7fd0977aa5`. Its training split has 4,890
examples and its held-out training test split has 100. A single shuffle with selection seed `20261207` creates a
stable order. The 500-example split is the first 500 rows of that order; the 1,000-example split extends it, and
the 2,000-example split extends that. This makes the three samples nested and leaves Run A's test split unchanged.
The Modal preparation step saves the IDs and checks the sizes, unique IDs, nesting and unchanged test IDs.

Each run trains for one epoch from the same Gemma 4 E2B base revision with the same audio projector and language
LoRA modules as Run A. Training seed is 42; only the number of training examples changes. Training runs on an
H100 in the `gnvr29` Modal workspace. This is one run per data size, so the intervals below describe uncertainty
over development requests, not variation across independent training seeds.

The three curve checkpoints are scored in listening mode on all 985 eligible E002 requests, with our harness,
seed 0 and three samples per request. Unresolved cases are judged with the pinned Gemma 4 31B judge served on an
H200 in Arthur's `arthurcrodrigues` workspace. Exact checks and saved judge rulings are used to reproduce each
score. At 4,890 training examples, the already completed Run A scores are 69.78% listening and 85.72% reading.
The reading score belongs to the same full Run A checkpoint; it is included as a comparison, not a new run.

## Results

The checked-in table and plot are generated from the score JSON files:

- [`results/data-curve.tsv`](results/data-curve.tsv) and [`results/data-curve.json`](results/data-curve.json)
- [`figures/data-curve.svg`](figures/data-curve.svg)
- Per-value analysis: [`results/devset/failures-e002-data-curve.json`](results/devset/failures-e002-data-curve.json)

| Run A training examples | Listening pass rate (95% interval) | Reading pass rate (95% interval) |
|---:|---:|---:|
| 500 | Pending score | — |
| 1,000 | Pending score | — |
| 2,000 | Pending score | — |
| 4,890 | 69.78% (67.14–72.42%) | 85.72% (83.76–87.61%) |

The 4,890-example listening and reading values are existing measurements from
[`run-a-listening-e002-ours-score.json`](results/devset/run-a-listening-e002-ours-score.json) and
[`run-a-reading-e002-ours-score.json`](results/devset/run-a-reading-e002-ours-score.json). The smaller-run rows
will be filled from the scored checkpoints. The per-value report compares what each size gets right when it
calls the right tools, helping distinguish learning more exact values from improving the decision to call.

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
--base-seed 0`. Score the saved predictions with [`devset_score.py`](../tools/devset_score.py), have the local
H200 judge rule on the combined unresolved cases, then score all three again with the completed rulings. Finally
run `scores_table.py`, `devset_failures.py` and this page's figure script to refresh the evidence.

This learning curve is a decision aid for whether another data increase is worthwhile. It is not a multi-seed
estimate of how training itself varies, and it does not establish that adding data alone caused any difference.
