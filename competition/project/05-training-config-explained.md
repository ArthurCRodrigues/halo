# How we fine-tune Gemma 4 E2B on spoken requests

## Final B002 training sets

Arthur's final rows on the `halo-clips` Modal volume provide the request context,
audio, tool schemas, and assistant answers. The older 5,000-row dataset used for
the serving smoke does not contain the final corrections and must not be used for
Run A or B. `competition/tools/modal_assemble_final.py` verifies the published
SHA-256 of each source file, embeds the WAV bytes, and saves the datasets at
`/mnt/halo/final/b002/halo-datasets/run-a` and `run-b`.

The split holds out 100 Run A request IDs selected deterministically by SHA-256.
Run B uses the same held-out IDs where present, so a request cannot be in the
training split of one run and the test split of the other. Run A has 4,890 train
and 100 test rows; Run B has 3,695 train and 70 test rows. The practice exam is
separate and is not used for either split.

Both datasets are in the private [team dataset repository](https://huggingface.co/datasets/ArthurCRodrigues/halo-spoken-tool-calls)
as configurations `b002-run-a` and `b002-run-b`, at revision
`c611e187604c7cc8c9dadf81d54fda7fd0977aa5`. A read-back check compared the
first row, including audio, from each uploaded split with the local dataset.

One actual Halo SFT step on a Run A row verified that the assistant's tool call
and closing reply carry loss while the tool-result payload is masked. Gemma's
`<|tool_response>` boundary token itself remains trainable. The recorded evidence
is `/mnt/halo/final/b002/halo-datasets/loss-evidence.json` on `halo-clips`.
This is a loader and masking check, not a measurement of model quality.

The [pilot config](configs/e2b-tool-calling-audio-pilot.yaml) starts from pretrained Gemma 4 E2B and teaches it to respond to spoken requests with the right tool call or text reply. **Supervised fine-tuning (SFT)** defines what answer the model learns from. **LoRA** defines which weights Halo updates while it learns. They work together in the same training run.

Yes, the full run uses LoRA on the language model's `q_proj`, `k_proj`, `v_proj`, and `o_proj` layers. It also trains Gemma's audio projector: the launcher sets `lora_modules_to_save: [embed_audio]`, which makes that module trainable and saves it with the adapter. The other pretrained weights remain frozen. This does not use `unfreeze_layers_patterns`.

The 80-step pilot config is for checking the audio training path. The full-run launcher uses the separate
[tuned full-run config](configs/e2b-tool-calling-audio-full.yaml): 2 epochs, learning rate `1e-4`, and LoRA rank 16.
These are the best settings from the one-change-at-a-time comparison on 4,890 Run A training examples. See
[Tune the dials](11-tuning-the-dials.md) for the full results and limits.

### Testing the audio-only switch

On 8 December, a 20-step H100 run checked whether Halo can train Gemma 4's audio modules without language-model
LoRA. It used the pinned Run A split (4,890 training rows and 100 held-out rows), the same base-model revision and
seed 42 as the full run. The separate [trial launcher](../tools/modal_audio_only.py) starts from the full-run config,
disables PEFT, removes the LoRA settings, and sets
`unfreeze_layers_patterns: [model.audio_tower, model.embed_audio]`.

The run log counted 272 trainable tensors and **307,183,904 trainable parameters**: 304,824,608 in
`model.audio_tower` and 2,359,296 in `model.embed_audio`. No LoRA parameters or other modules were trainable. Both
audio modules changed during training; a checked language-model embedding had the same SHA-256 before and after.
The [audit](results/training-tests/audio-only-switch-20-step.json) records these checks and the loss history.

This fulfills the implementation check: Halo can update the audio tower and projector while freezing the language
model. It does **not** show whether this improves tool-calling quality. The 20-step run did not save a deployable
checkpoint or score predictions on the development set. `train_loss` is training-set loss, not a task-success
score; a full run and matched listening/reading evaluation would be needed for a quality comparison. A previous
80-step projector-only trial is recorded separately in
[`audio-only-switch.json`](results/training-tests/audio-only-switch.json); it did not meet this task's two-module,
20-step requirement.

E2B already handles audio, and in our AudioFC baseline it scored 54.2% on speech and 67.9% on the same requests in text. We chose it to measure how much training on spoken examples can improve tool calls. We pin the same model revision as the baseline so we can compare before and after. See [the baseline measurements](02-how-we-got-here.md) and [project decisions](03-decisions.md).

## From one request to one training row

Suppose the user says "Track package P K seven two." The input to E2B is the recording plus a list of tools it may use. The target answer is a call such as `track_package(tracking_id="PK72")`. We generate the request from a known answer so we can check the exact tool and arguments. Examples also include cases where the correct response is a question, a request for confirmation, or a refusal. Those cases teach the model when to reply in text.

```mermaid
flowchart LR
    A["Choose a known answer"] --> B["Generate the written request"]
    B --> C["Synthesize speech"]
    C --> D["Assemble the Halo row"]
    E["Available tool definitions"] --> D
    F["Assistant target for this run"] --> D
    D --> G["Save the prepared dataset"]
```

| Row field | What it contains |
|---|---|
| `messages` | Conversation turns. Put an audio placeholder in the user turn and the target call or reply in the assistant turn. |
| `tools` | Definitions of the tools E2B may call. Halo renders them into the prompt. |
| `audios` | WAV clips in the same order as the audio placeholders. |

A `DatasetDict` groups tables of rows by split name. The final dataset locations are given above; the pilot config's `/mnt/halo/tool-calling/splits` is a separate older fixture and must be overridden for a final run. Clips must be mono, 16 kHz, 16-bit PCM WAV, and at most 30 seconds each. See [the audio row format](../../agent-docs/data/dataset-formats.md#sft-vlm) and [Gemma's tool-call format](../../agent-docs/models/gemma4.md#tool-call-rows).

## Where the target answers come from

**Run A** is the main experiment. It uses the known answers from the generator. It can teach the listening model the correct response even when the original E2B would get the request wrong in text.

**Run B** asks the same pretrained E2B to answer the written request first. It keeps answers that match the known call and uses them as targets for spoken requests. Using E2B's own reading answers to train it on speech is called **cross-modal self-distillation**. We prepare the targets in advance, so Halo uses ordinary SFT in both runs. The config reads the selected dataset and leaves answer generation and filtering to data preparation.

```mermaid
flowchart LR
    A["Written request"] --> B["E2B answers in reading mode"]
    B --> C{"Matches the known call?"}
    K["Known answer"] --> C
    K --> D["Run A target"]
    C -->|Yes| E["Run B target"]
    C -->|No| F["Exclude from Run B training"]
    D --> G["SFT on spoken requests"]
    E --> H["SFT on matching spoken requests"]
```

Run B tests whether training on requests E2B already handles in text improves its answers to speech. A larger teacher would add cost, and the match filter would still keep calls that agree with the answers we already have. For a comparison that isolates target source, use the same retained requests and recordings in both runs. Comparing the full Run A dataset with Run B also changes which examples the model sees.

## Which examples Halo learns from

A **split** is a named group of examples reserved for a particular job. We keep tools, names and stock wording apart across splits so that a score on the development set tests how the model responds to new examples.

```mermaid
flowchart LR
    A["Project train"] --> B["Saved train split"] --> C["Update selected trainable weights"]
    D["Held-out B002 rows"] --> E["Saved test split"] --> F["Measure loss without updating weights"]
    J["Practice exam"] --> K["Score model predictions"]
    H["Project fresh"] --> I["Generate new evaluation items"]
```

The saved `test` split holds B002 training-domain rows that were set aside before training. Halo can measure loss on those rows without updating weights. The separate practice exam measures model predictions on development requests; it is not in the training DatasetDict. The `fresh` tools are reserved for new evaluation items. AudioFC is a separate benchmark.

## What happens during one training update

1. Halo renders the tools and conversation with Gemma's chat template and pairs each audio placeholder with its clip.
2. E2B uses the audio, tools and conversation as context. For each target token, Halo measures how much probability the model gives the expected next token. That error is the **loss**.
3. `train_on_completions_only: true` counts loss on the assistant completions. The `<|turn>model\n` marker identifies where those turns start. The user audio and tools still shape the answer.
4. Halo calculates how to lower that loss. On one GPU, it processes one row at a time and combines gradients from four batches before each optimizer update. Which weights update depends on the recipe: the pilot updates LoRA, the full run updates LoRA and the projector, and the audio-only trial updates the audio tower and projector.

```mermaid
flowchart LR
    A["Spoken request"] --> B["Audio tower"]
    B --> C["Audio projector"]
    C --> D["E2B language model"]
    T["Tools and conversation context"] --> D
    D --> E["Next-token probabilities"]
    F["Expected assistant tokens"] --> G["SFT loss"]
    E --> G
    G --> H["Accumulate gradients across four batches"]
    H --> I{"Training recipe"}
    I -->|Pilot| J["Update LoRA only"]
    I -->|Full run| K["Update projector + LoRA"]
    I -->|Audio-only test| L["Update audio tower + projector"]
    J --> D
    K --> C
    K --> D
    L --> B
    L --> C
```

**LoRA** adds small trainable matrices to the language model's attention projections. The YAML lists `q_proj`, `k_proj`, `v_proj` and `o_proj` as separate entries. The original weights stay frozen, which reduces the memory needed for training updates. The pilot carries over SDPA, the assistant marker, the LoRA list and `remove_unused_columns: false` from the [80-step audio test](02-how-we-got-here.md#can-halo-train-gemma-4-on-audio). Keeping unused columns lets Halo's batch preparation read the audio clips and tool definitions. The earlier test used transcription, so this run checks whether the recipe works for real tool-call rows.

The audio encoder (`audio_tower`) turns the clip into features. The **audio projector** (`embed_audio`) makes those features usable by the language model. In the pilot YAML, both are frozen; its LoRA adapters learn how the language model responds to audio features. The full-run launcher also trains and saves the projector with `lora_modules_to_save: [embed_audio]`, while the audio tower remains frozen. Halo rejects `unfreeze_layers_patterns` on an adapter run. For the audio-only trial, we disabled adapters and used the two patterns to freeze the language model and train only the audio tower and projector. See [Halo's PEFT reference](../../agent-docs/optimization/peft.md).

In the full-run recipe, the optimizer updates the audio projector and LoRA weights while the language model's base
weights stay frozen. In the audio-only switch trial, it updates the audio tower and projector. The pilot config
trains LoRA without updating either audio module.

## What we measure before scaling

```mermaid
flowchart TD
    A["Parse the YAML on CPU"] --> S["Check rendering and loss in a two-step GPU smoke run"]
    S --> B["Run the GPU pilot on the prepared project dataset"]
    B --> C["Development loss: monitor during training"]
    B --> D["Development tool-call score: compare base and trained E2B"]
    D --> E["AudioFC and team-recorded speech at milestones"]
```

| Check | What it tells us |
|---|---|
| CPU config parse | Halo accepts the config keys, value types and training arguments with CPU overrides. |
| GPU smoke run | Two SFT steps on one Modal H100 completed using a FLEURS speech clip and a tool-call target. The rendered row and decoded log used Gemma's tool-call syntax. The collator put the tool call in the loss and confined the loss to the assistant tool-call span. |
| GPU pilot | The prepared project rows exercise a broader range of audio clips, tools and responses and show whether those rows and batches fit. |
| Development loss | How much probability the model gives the expected assistant tokens. Halo checks this every 20 updates. |
| Development task score | Whether the model generates the correct tool and arguments, or the right kind of text reply. Compare base and trained E2B on the same scenarios. |
| Milestone evaluation | AudioFC and the team-recorded speech set check how well the change carries over to other tools and voices. |

The smoke run checked one fixture row. Tool-call accuracy on the project data still needs measurement. See the [saved smoke evidence](results/training-tests/g1-golem-decoded-row.txt) and [Modal runner](../tools/modal_golem.py).

The plan calls for scoring Run A at 500, 1,000 and 2,000 training examples before scaling. The fixed development set shows whether adding training data improves tool-call results. See [how we train and compare](03-decisions.md#how-we-train-and-compare).

## Fields in the config

The tables give every YAML key and list value in the pilot file. Halo and Transformers supply defaults for fields the file leaves out, such as the optimizer, random seed and epoch count. The `max_steps` field sets this pilot's training length.

### Model and data

| Field | Value | Meaning |
|---|---|---|
| `model_name_or_path` | `google/gemma-4-E2B-it` | The pretrained Gemma 4 E2B checkpoint that Halo fine-tunes. |
| `model_revision` | `3e22461f` | Pins the checkpoint to the revision selected for the project, so a later change to the Hub's default revision does not silently change the starting model. |
| `attn_implementation` | `sdpa` | Selects scaled dot-product attention for the text model. Gemma 4's audio tower uses its own eager attention implementation. |
| `dataset` | `/mnt/halo/tool-calling/splits` | The saved `DatasetDict` on the Modal volume. This YAML has one data source, written as a list because Halo accepts multiple sources. |
| `conversation_field` | `messages` | Names the column containing the turns that Halo renders as a conversation. |
| `tools_field` | `tools` | Names the column containing tool definitions. Halo passes these definitions to Gemma's chat template with the conversation. |

### Input, labels and sequence size

| Field | Value | Meaning |
|---|---|---|
| `train_on_completions_only` | `true` | Calculates training loss on assistant completions instead of the user's prompt. |
| `assistant_message_template` | `"<|turn>model\n"` | Tells Halo which Gemma token sequence starts an assistant turn. The newline is part of the marker. Halo uses it to find which tokens to train on. |
| `pad_token` | `<pad>` | Names the token Halo uses to pad shorter examples in a batch. |
| `max_length` | `8192` | Sets the maximum rendered length for a row. The audio collator raises an error on an over-length row; it does not cut off audio features. |

### Updates and LoRA

| Field | Value | Meaning |
|---|---|---|
| `per_device_train_batch_size` | `1` | Loads one training example at a time on each GPU. |
| `per_device_eval_batch_size` | `1` | Loads one development example at a time on each GPU while measuring evaluation loss. |
| `gradient_accumulation_steps` | `4` | Accumulates gradients over four training batches before one optimizer update. On one GPU the effective batch is four examples. |
| `max_steps` | `80` | Stops after 80 optimizer updates. This makes the file a short pilot recipe. |
| `learning_rate` | `1.0e-4` | Sets the starting scale of the LoRA weight updates. This value matches the earlier 80-step audio test. |
| `lr_scheduler_type` | `cosine` | Lowers the learning rate along a cosine schedule during the run. |
| `warmup_steps` | `5` | Ramps the learning rate up during the first five optimizer updates. |
| `use_peft` | `true` | Enables PEFT, the adapter-training interface used here for LoRA. Base weights stay frozen except modules explicitly saved for training, such as the audio projector in the full-run launcher. |
| `lora_r` | `16` | Sets the rank, or capacity, of each LoRA adapter. A higher rank adds more trainable adapter weights; the tuning comparison tests rank 32 against this baseline. |
| `lora_alpha` | `32` | Sets the LoRA update scaling. It stays fixed at 32 when rank changes, so the rank comparison changes only `lora_r`. |
| `lora_target_modules` | `q_proj`, `k_proj`, `v_proj`, `o_proj` | Lists the attention projections that receive LoRA adapters. `q_proj` creates queries, `k_proj` creates keys, `v_proj` creates values, and `o_proj` combines attention outputs. The earlier [80-step audio test](02-how-we-got-here.md#can-halo-train-gemma-4-on-audio) trained 5.4 million adapter weights on E2B with these targets. |

### Evaluation, saving and logging

| Field | Value | Meaning |
|---|---|---|
| `eval_strategy` | `steps` | Runs evaluation at step intervals during training. |
| `eval_steps` | `20` | Evaluates the `test` split every 20 optimizer updates. This reports model loss, not tool-call accuracy. |
| `save_strategy` | `"no"` | Disables scheduled step checkpoints. Keep this for the short pilot; choose a save schedule for a longer run. |
| `logging_steps` | `5` | Writes training logs every five optimizer updates. |
| `logging_first_step` | `true` | Writes a log at the first optimizer update instead of waiting for step five. |
| `output_dir` | `/mnt/halo/checkpoints/e2b-tool-calling-audio-pilot` | Stores run output on the Modal volume, outside the Git checkout. |
| `report_to` | `none` | Disables metric uploads to external experiment-tracking services. |
| `dataloader_num_workers` | `2` | Uses two worker processes to load and prepare batches while training runs. |
| `remove_unused_columns` | `false` | Keeps data columns such as `audios` and `tools` even when they are not direct model inputs. The VLM collator needs them to build each batch. |

## Checking the config on CPU

The project targets an H100, so use the Hopper image. Check whether it is already installed:

```bash
whitehalo images --arch hopper
```

If its trainer image is missing, pull it before the check:

```bash
whitehalo setup --arch hopper
```

From the repository root, run Halo's config parser with no GPU assigned:

```bash
whitehalo shell --arch hopper --gpus cpu -- env CUDA_VISIBLE_DEVICES= python -c "
from trl import SFTConfig
from halo.configs.parser import HaloArgumentParser
from halo.configs.sft import SFTScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.parallelism_arguments import ParallelismArguments

parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
values = parser.load_values([
    'competition/project/configs/e2b-tool-calling-audio-pilot.yaml',
    '--use_cpu=true',
    '--bf16=false',
])
parser.parse_dict(values)
print('CPU config parse passed')
"
```

`--gpus cpu` starts the shell without assigning a GPU. `CUDA_VISIBLE_DEVICES=` hides any GPU from the parser process. The parser overrides `use_cpu` and `bf16` for this check only: Halo defaults `bf16` to true, which requires a GPU. The saved training config stays unchanged. A successful parse confirms that Halo accepts the YAML keys, value types and SFT argument validation. It does not load Gemma, check the dataset or audio files, measure memory use, or train the model. A later GPU pilot will check those parts.

## What the pilot still needs to establish

The earlier transcription test used a 2,048-token limit and batch size four. Tool definitions make prompts longer, so the pilot allows 8,192 tokens and processes one row at a time per GPU. Halo raises an error if a rendered audio row exceeds the limit. The GPU pilot on the prepared project dataset will establish whether those examples fit the length limit and whether the batches fit in GPU memory.
