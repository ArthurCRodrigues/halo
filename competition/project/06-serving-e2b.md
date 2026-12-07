# Serving the trained E2B model

## What `g1-serve` proves

`g1-serve` is a serving smoke test. It checks that a saved E2B LoRA adapter can be
merged, loaded by the benchmark's pinned vLLM stack, accept audio and tool schemas,
and write predictions the AudioFC runner can read. It does **not** score model
quality or show that fine-tuning improved benchmark performance.

```mermaid
flowchart LR
  A[Existing B002 requests and speech] --> B[Halo DatasetDict]
  B --> C[80-step E2B SFT with LoRA]
  C --> D[Saved adapter]
  D --> E[Merge into pinned E2B base]
  E --> F[vLLM 0.27.1 + Gemma 4 worker]
  F --> G[5 listening scenarios]
  F --> H[5 reading scenarios]
  G --> I[Predictions and server log]
  H --> I
```

## Data and training decisions

No new speech generation was needed. Julia's Modal volume already held 5,000 B002
requests and 6,590 Kokoro clips. The preparation step applied 33 replacement clips
from `b002-remake`, mapped the existing tool IDs to 80 schemas, and packaged the
rows as `messages`, `tools`, and `audios` for Halo.

The prepared dataset is on `halo-clips` at
`/mnt/halo/runs/b002-kokoro/halo-splits`. Its local preparation record is
[`b002-halo-dataset-summary.json`](results/training-tests/b002-halo-dataset-summary.json).

We ran 80 SFT steps with LoRA on one H100 and saved the adapter. This confirms the
real B002 rows pass through Halo training and produce a checkpoint; it is a short
plumbing run, not a quality experiment. The source dataset has no explicit test
split. Halo selected a default 100-row test placeholder, while `eval_strategy` was
`no`, so this run produced no evaluation score. Make a deliberate, non-overlapping
train/test split before any quality comparison.

| Item | Value | Reason |
|---|---|---|
| Base model | `google/gemma-4-E2B-it`, revision `3e22461f65e89153144f8adb70e3b8c2cc9845a7` | The adapter must match its training base and tokenizer. |
| Training method | SFT with LoRA, 80 steps | Save a real adapter from the B002 audio rows without claiming a full quality run. |
| Adapter | `/mnt/halo/checkpoints/g1-b002-adapter-20261207T042528Z-5bf25275/checkpoint-80` | Contains `adapter_model.safetensors` and `adapter_config.json`. |
| Merged model | `/mnt/halo/models/e2b-b002-merged-20261207T044532Z-adaf1079` | vLLM serves a standard merged checkpoint, avoiding runtime LoRA compatibility as a variable. |
| Persistent volume | `halo-clips` | Holds source audio, prepared dataset, adapter, merged model, logs, and predictions together. |

The local evidence records are
[`g1-b002-adapter-summary.json`](results/training-tests/g1-b002-adapter-summary.json)
and [`g1-b002-merge-summary.json`](results/training-tests/g1-b002-merge-summary.json).
The earlier one-hour throughput trial remains a separate run and did not save a
checkpoint.

## Serving decisions

AudioFC's benchmark environment was kept pinned. The Halo rollout image's newer
vLLM was not used.

| Setting | Value | Reason |
|---|---|---|
| vLLM | `vllm[audio]==0.27.1` | Matches the benchmark's `examples/gemma4/serve.sh` path. |
| Transformers | `5.14.1` | The benchmark's paired serving dependency. |
| Model worker | `examples.gemma4.vllm_worker.Gemma4Worker` | Required by Gemma 4 audio serving. |
| Tool parser | `--enable-auto-tool-choice --tool-call-parser gemma4` | Returns Gemma tool calls in the structured format AudioFC expects. |
| Served model name | `google/gemma-4-E2B-it` | Lets the benchmark client select the E2B model while weights load from the merged local path. |
| Media limit | `{"image":16,"audio":3}` | Matches the AudioFC Gemma 4 serving setup. |
| Network binding | `127.0.0.1` | Server and runner share a Modal function; no public endpoint is needed. |
| GPU and concurrency | L40S, `--max-num-seqs 1` | Uses the benchmark's smoke-test shape. |

The task-specific runner is `competition/tools/modal_b002_serve.py`. It serves the
merged checkpoint locally and runs the AudioFC prediction code from the pinned
benchmark commit. It does not depend on the OpenRouter scoring secret.

## Completed five-scenario run

The work was run in four stages on Julia's `halo-clips` Modal volume. These are
the commands from the repository root; each command writes a local JSON summary
under `competition/project/results/training-tests/` as well as storing the
working artifacts on the volume.

| Stage | Command | Verified result |
|---|---|---|
| Prepare data | `modal run --profile juliaborbafsouza competition/tools/modal_prepare_b002.py::prepare` | Converted Julia's existing 5,000 B002 requests and speech clips into Halo `messages`, `tools`, and `audios` rows. Verified the request manifests against the checked-in rows, audio-to-user-turn alignment, and the saved DatasetDict. Applied 33 replacement clips. |
| Train | `modal run --profile juliaborbafsouza competition/tools/modal_train_b002.py::train` | Trained Gemma 4 E2B with SFT and LoRA for 80 steps on an H100 (1,110 seconds). Verified the checkpoint contains `adapter_model.safetensors` and `adapter_config.json`. |
| Merge | `modal run --profile juliaborbafsouza competition/tools/modal_merge_b002.py::merge` | Used Halo's streaming `merge_peft_adapters.py` path to merge the adapter into the exact pinned E2B base revision, retaining the base tensor dtype. Verified all three model shards and the required model, tokenizer, and processor configs. |
| Serve and predict | `modal run --profile juliaborbafsouza competition/tools/modal_b002_serve.py::trial --limit 5` | Started benchmark-compatible vLLM on an L40S and wrote exactly five listening and five reading predictions, plus the server log. |

The preparation, training, and merge evidence is in
[`b002-halo-dataset-summary.json`](results/training-tests/b002-halo-dataset-summary.json),
[`g1-b002-adapter-summary.json`](results/training-tests/g1-b002-adapter-summary.json),
and [`g1-b002-merge-summary.json`](results/training-tests/g1-b002-merge-summary.json).
The Modal entrypoints for these stages are
[`modal_prepare_b002.py`](../tools/modal_prepare_b002.py),
[`modal_train_b002.py`](../tools/modal_train_b002.py),
[`modal_merge_b002.py`](../tools/modal_merge_b002.py), and
[`modal_b002_serve.py`](../tools/modal_b002_serve.py).

Run command:

```bash
modal run --profile juliaborbafsouza competition/tools/modal_b002_serve.py::trial --limit 5
```

The run completed five listening predictions from audio and five reading
predictions from transcripts. The files and server log are on `halo-clips`:

- Listening: `/mnt/halo/audiofc/e2b-b002-g1-serve/20261207T045928Z-99fe8623/listening/predictions.jsonl`
- Reading: `/mnt/halo/audiofc/e2b-b002-g1-serve/20261207T045928Z-99fe8623/reading/predictions.jsonl`
- Server log: `/mnt/halo/audiofc/logs/g1-b002-vllm-20261207T045928Z-99fe8623.log`

The local run record is
[`g1-b002-serve-summary.json`](results/training-tests/g1-b002-serve-summary.json).
It confirms vLLM `0.27.1`, Transformers `5.14.1`, the benchmark commit, and five
predictions in each mode. `quality_scored` is `false`; scoring those predictions is
a separate task.
