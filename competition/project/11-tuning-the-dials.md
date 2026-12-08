# Tune the dials

This experiment compares three training settings for Run A against the already scored Run A baseline. It changes one
setting at a time: learning rate, LoRA rank, or number of passes. Every run uses the same 4,890 training examples,
the same 100-row held-out training split, base model revision, H100, training seed and development evaluation.

The source is the private Run A dataset at revision
`c611e187604c7cc8c9dadf81d54fda7fd0977aa5`. It has 4,890 training examples (the quest calls this “5,000”) and
100 held-out rows. The base is Gemma 4 E2B at revision `3e22461f65e89153144f8adb70e3b8c2cc9845a7`. Training
uses the audio projector and language-model LoRA on `q_proj`, `k_proj`, `v_proj`, and `o_proj`; the LoRA alpha stays
32 while rank changes. Training seed is 42.

## Compared settings

| Variant | Learning rate | LoRA rank | Passes (epochs) | What changes from baseline |
|---|---:|---:|---:|---|
| Run A baseline | 1e-4 | 16 | 1 | Reference; already trained and scored |
| Half learning rate | 5e-5 | 16 | 1 | Learning rate only |
| Rank 32 | 1e-4 | 32 | 1 | LoRA rank only; alpha remains 32 |
| Two passes | 1e-4 | 16 | 2 | Number of passes only |

The baseline score comes from Run A. The other three variants start independently from the same pinned base model;
they do not continue from one another. The two-pass run uses the same cosine learning-rate schedule across its full
two epochs. One setting per variant makes the effect of each change interpretable, but this small search does not
test interactions between settings.

## Development evaluation

Each merged model is evaluated in listening mode on the same 985 eligible E002 development requests, using our
`ours` harness, three samples per request and evaluation seed 0. We report the judged first-response pass rate with
the same exact checks and pinned Gemma 4 31B judge used for Run A. Bootstrap intervals describe variation across
requests; there is one training seed per setting, so they do not capture run-to-run training variation.

## Results

| Variant | Training settings | Judged listening score | 95% interval | Requests |
|---|---|---:|---:|---:|
| Run A baseline | lr 1e-4, rank 16, 1 pass | 69.78% | 67.14–72.42% | 985 |
| Half learning rate | lr 5e-5, rank 16, 1 pass | 65.6% | 62.9–68.4% | 985 |
| Rank 32 | lr 1e-4, rank 32, 1 pass | 68.2% | 65.5–70.8% | 985 |
| Two passes | lr 1e-4, rank 16, 2 passes | **72.7%** | **70.0–75.3%** | 985 |

Two passes is the best measured setting. The paired report puts it 2.91 percentage points above the one-pass
baseline (95% interval 1.25–4.57 points). Half the learning rate was 4.16 points below baseline (2.64–5.75), and
rank 32 was 1.62 points below (0.14–3.11). The full-run config therefore keeps the baseline learning rate and rank
and sets two epochs. The 80-step pilot remains a separate short validation recipe; the launcher uses
[`configs/e2b-tool-calling-audio-full.yaml`](configs/e2b-tool-calling-audio-full.yaml) for full training. A one-step
H100 smoke check passed with this config; its evidence is
[`results/training-tests/tuning-winner-smoke.json`](results/training-tests/tuning-winner-smoke.json). Training and
evaluation each used one seed, so the intervals measure request-level uncertainty, not run-to-run training variation.

The training audits, checkpoint identities, private Hub revisions and score-file paths are recorded in
[`results/training-tests/tuning-runs.json`](results/training-tests/tuning-runs.json). Full prediction and score
artifacts are in `results/devset/`; the finalized score table is `results/scores.tsv`.

## Reproduction

Training is launched in Gabigol's `gnvr29` Modal workspace on H100. Model checkpoints are merged there, uploaded to
the team's private Hugging Face dataset repository, and restored to Arthur's `arthurcrodrigues` workspace for
development scoring. Do not publish these trial checkpoints as public submission artifacts.

The training audit is in `results/training-tests/tuning-runs.json`. Evaluation predictions and score reports are in
`results/devset/`; the canonical table is `results/scores.tsv`.

This tuning pass selects one practical configuration for the next full runs. It is a small, single-seed comparison,
not a claim that the selected value is universally optimal.
