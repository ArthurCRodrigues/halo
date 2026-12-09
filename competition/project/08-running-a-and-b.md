# Running A and B on Modal

The launcher [modal_run_ab.py](../tools/modal_run_ab.py) runs in Gabigol's
`gnvr29` workspace and stores data and checkpoints on `halo-runs-v2`. It
downloads the two datasets from their pinned private Hugging Face revision.
The Run A projector smoke check passed on H100. A full run requires a successful
one-step check for its selected GPU and launcher version.

## Run A result and scoring handoff

On 7 December Run A completed one epoch (1,223 optimizer steps) on an H100.
The trainable-parameter audit identified the audio projector and 200 LoRA
parameters. Its adapter is on Gabigol's Modal volume `halo-runs-v2`:

`/mnt/halo/checkpoints/run-a-20261207T162425Z-c3cbae3e/checkpoint-1223`

The merged model was uploaded to the private dataset repository
`ArthurCRodrigues/halo-spoken-tool-calls` at revision
`f00bb6899bc914c1008adfeed7b8830d62e9531b`, under
`checkpoints/run-a-20261207T162425Z-c3cbae3e-checkpoint-1223-merged-d226f654`.
It was restored to Julia's Modal workspace `juliaborbafsouza`, volume
`halo-clips`, mounted as `/mnt/halo` inside the Modal container. The model
folder there is:

`/mnt/halo/shared-models/checkpoints/run-a-20261207T162425Z-c3cbae3e-checkpoint-1223-merged-d226f654`

This is a path inside a Modal container, not a folder on a person's computer.
Run A was later restored to Arthur's scoring workspace and evaluated on the development set; its final score is
in the section below.

Run B was interrupted on 7 December at step 904 of 924 after Modal reported a
cancellation signal. Its output directory contains logs and configuration but
no saved checkpoint. The log does not identify why the signal was sent.

A subsequent one-epoch Run B completed all 924 steps on H100 in about 23 minutes
37 seconds. Periodic checkpoints were saved and the projector was trainable.
The final adapter and merged model are on Gabigol's `halo-runs-v2` volume:

- Adapter: `/mnt/halo/checkpoints/run-b-20261207T190020Z-16c22ecf/checkpoint-924`
- Merged: `/mnt/halo/models/run-b-20261207T190020Z-16c22ecf-checkpoint-924-merged-c11ee4ad`

The merged model was uploaded to the private `ArthurCRodrigues/halo-spoken-tool-calls`
dataset repository at revision `c0cb2ca9b024f0f3498b27badbcd680d212d1ef0`
and restored to Julia's workspace `juliaborbafsouza`, volume `halo-clips`, at:

`/mnt/halo/shared-models/checkpoints/run-b-20261207T190020Z-16c22ecf-checkpoint-924-merged-c11ee4ad`

Run B was later restored to Arthur's scoring workspace and evaluated beside Run A; its final score is in the
section below. Its training loss is not a development-set score.

## Development-set scoring results

On 7 December, both merged checkpoints were restored from the private Hub revisions above to Arthur's Modal
workspace `arthurcrodrigues`, volume `halo-runs`. The development clips were already on that volume at
`/mnt/halo/clips/e002-kokoro`. Predictions used the `ours` harness, listening mode, seed 0 and three samples per
request. The evaluation file has 1,000 requests; 15 reviewed rows are excluded, leaving 985 scored requests.

The `judged` first-response score is the headline measure. Exact checks ran first; the remaining cases were
judged by the pinned Gemma 4 31B model served locally on an H200. The combined run added 705 rulings to
`competition/project/results/devset/judge-verdicts.jsonl`. It did not use the OpenRouter judge used by the
separate AudioFC benchmark.

The restore script selects its destination volume with `HALO_VOLUME` and defaults to Julia's `halo-clips`;
these copies used `HALO_VOLUME=halo-runs`.

| Run | Judged first-response score | 95% bootstrap interval | Requests |
|---|---:|---:|---:|
| A, known answers | 69.78% | 67.14–72.42% | 985 |
| B, matched reading answers | 63.42% | 60.61–66.19% | 985 |

On the same requests, A exceeds B by 6.36 percentage points (paired 95% interval: 4.23–8.49 points). This is
one seed and one development-set comparison; it does not by itself establish the cause of the difference.

The compressed predictions and full score reports are
`competition/project/results/devset/run-a-listening-e002-ours-predictions.jsonl.gz`,
`run-a-listening-e002-ours-score.json`, `run-b-listening-e002-ours-predictions.jsonl.gz`, and
`run-b-listening-e002-ours-score.json`. The canonical score table is
`competition/project/results/scores.tsv`.

To reproduce a run's predictions from Arthur's workspace (substitute its merged checkpoint path and name):

```bash
HALO_VOLUME=halo-runs modal run --profile arthurcrodrigues competition/tools/modal_devset.py::predict \
  --checkpoint /mnt/halo/shared-models/checkpoints/<merged-checkpoint-folder> --name run-a \
  --mode listening --clips /mnt/halo/clips/e002-kokoro --rows e002 \
  --harness ours --samples 3 --base-seed 0
```

The prediction, scoring, and judging implementations are in
`competition/tools/modal_devset.py` and `competition/tools/devset_score.py`.

## Commands for subsequent runs

1. From the repository root, prepare the data on the CPU:

   ```bash
   modal run --profile gnvr29 competition/tools/modal_run_ab.py::prepare
   ```

2. Pick `H100`, `H200`, or `B200` and assign it in your terminal:

   ```bash
   GPU=H100
   ```

3. Run the one-step check. It checks that language-model LoRA and the audio
   projector are trainable, that the projector changes during the step, and
   that both are saved in the adapter. A full run requires this check to pass
   for the selected GPU and the current launcher.

   ```bash
   modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::train --run a --gpu "$GPU" --smoke
   ```

4. After the check succeeds, start Run A. The tuning comparison selected two
   epochs; the launcher reads that default from the full-run config. Override
   `--epochs` only when deliberately trying a different duration. The launcher saves training checkpoints every
   100 steps and at each epoch end, keeping the three most recent.

   ```bash
   modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::train --run a --gpu "$GPU"
   ```

   The output prints `checkpoint` under `/mnt/halo/checkpoints/`. A detached
   run's app page shows the same output and the training log. If you disconnect,
   find the app with `modal app list --profile gnvr29`, then follow it with
   `modal app logs --profile gnvr29 -f <app-id>`.

   If interrupted after a checkpoint has been saved, resume with the same run,
   GPU, and epoch count, adding `--resume "<checkpoint-path>"` to the command.
   The original interrupted Run B has no checkpoint and must start again. The
   periodic save and resume paths have not yet been verified with a GPU run.

5. Copy the checkpoint path from the output and merge it:

   ```bash
   modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::merge --checkpoint "<checkpoint-path>"
   ```

   The output prints `MERGED_CHECKPOINT`. This folder is on Gabigol's volume;
   Julia and Arthur cannot read that volume directly. For transfer, upload the
   merged folder to the existing private team dataset repository:

   ```bash
   modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::upload --merged "<merged-checkpoint-path>"
   ```

   The upload prints a repository path and revision. In Julia's workspace, restore
   it to `halo-clips` with:

   ```bash
   modal run --detach --profile juliaborbafsouza competition/tools/modal_restore_checkpoint.py::restore --path "<path-from-upload>" --revision "<revision-from-upload>"
   ```

   Replace both placeholders with the actual values printed by the upload.
   Post the restored folder, workspace, and Hub revision on the Run A quest so
   Arthur can score it. Run A's upload and restore completed successfully.

6. Run B uses the same procedure after Run A; change `--run a` to `--run b`
   and merge and transfer its checkpoint separately. For a comparison isolating
   answer source, account for the fact that Run B contains fewer requests.

The projector recipe, training, merging, and transfer must all pass their checks.
Training alone does not complete either quest: a saved checkpoint must also be
scored on the development set.

## Run A on the full v9 set

The full run uses the version 9 requests in `b003`–`b009` (35,000 rows).
Use the synthetic clips that passed the batch checks. Put the WAVs and combined
`clips.jsonl` in one local directory with the same relative paths as the clip
manifest. Review the clip manifest and complete the synthesis checks before
starting the CPU preparation. The full run uses two epochs, learning rate
`1e-4`, LoRA rank 16, the saved audio projector and seed 42.

The published batches can be prepared on CPU directly in `gnvr29`. This reuses
the existing plain Run A rows and clips from `b003` in the training volume.
The launcher resolves the supplied private Hub revision to its full commit
hash, compares the text of each published batch against the fork, assembles
the six new batches and checks coverage before packing the combined dataset.

```bash
modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::prepare_full --revision 95ca2242
```

Once preparation reports 34,900 training rows and 100 held-out rows, start
the detached H100 workflow:

```bash
modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::run_full
```

The workflow checks one optimizer step before starting both epochs. It then
merges and uploads the checkpoint to the private Hub repository. Verify the
Hub path and revision in `final/full-v9/run-a/full-run-result.json` on
`halo-runs-v2` before closing the quest.

The local upload path is also available. From the repository root, set
`CLIPS` to the local clip directory and run:

```bash
run_dir="$(mktemp -d)"
cat competition/data/b00{3,4,5,6,7,8,9}.jsonl > "$run_dir/requests.jsonl"
python competition/tools/assemble_rows.py \
  --requests "$run_dir/requests.jsonl" --clips "$CLIPS" \
  --audio-root /mnt/halo/final/full-v9/run-a/clips --out "$run_dir/rows.jsonl"
modal run --profile gnvr29 competition/tools/modal_run_ab.py::prepare_batch \
  --run full-v9 --rows "$run_dir/rows.jsonl" --clips "$CLIPS"
modal run --profile gnvr29 competition/tools/modal_run_ab.py::train \
  --run full-v9 --gpu H100 --smoke
modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::train \
  --run full-v9 --gpu H100
```

Preparation checks the request IDs and each row's audio references before
uploading. It reserves 100 requests by a deterministic hash. Expect 34,900
training rows and 100 held-out rows. If a batch permanently drops requests
during clip review, record those exclusions and agree the final dataset scope
before adapting the completeness check. When training ends, merge the saved
adapter, upload the merged checkpoint to the private Hugging Face repository,
and record the path and revision in `g4-runs`.

### b004 synthesis handoff (9 December)

Julia's `halo-clips` volume has the eight augmented shards under
`runs/b004-part01-qwen24-augmented/clips/` through
`runs/b004-part08-qwen24-augmented/clips/`. Their `check.json` reports cover
all 6,602 user turns in the 5,000 requests without duplicate turns, missing
clips or format rejections. The recognizer flagged 607 values across 584
requests, including 534 email values. Treat these as review candidates.
Use the shard manifests for assembly after Julia confirms the reviewed clips
and reports any replacements or excluded requests.
