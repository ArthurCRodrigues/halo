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
Scoring on the development set is still needed to finish the Run A quest.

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

It is ready for development-set scoring. Its training loss is not a development-set score.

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

4. After the check succeeds, start Run A. One epoch is an explicit first-run
   choice, not a measured optimal setting; change `--epochs` if the team sets
   another training duration. The launcher saves training checkpoints every
   100 steps and at each epoch end, keeping the three most recent.

   ```bash
   modal run --detach --profile gnvr29 competition/tools/modal_run_ab.py::train --run a --gpu "$GPU" --epochs 1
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
