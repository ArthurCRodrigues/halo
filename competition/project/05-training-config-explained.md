# What the E2B audio training config does

The [pilot YAML](configs/e2b-tool-calling-audio-pilot.yaml) tells Halo to fine-tune Gemma 4 E2B on conversations where a user speaks a request and the assistant should answer with the right tool call or reply. It is a recipe for training. It does not create the conversations, record or synthesize speech, ask a teacher model for answers, or score the AudioFC benchmark.

## What supervised fine-tuning means

In supervised fine-tuning, each training example pairs an input with a target answer. Halo reads the example, compares the model's answer with the target, and updates the model to make that answer more likely. Here, the input includes spoken audio and the available tool definitions. The target is an assistant response, such as a call with its arguments.

The project prepares two targets. Run A uses the known correct calls, with the reply written out where the right answer is a question or a refusal. Run B uses the answers E2B gave when it read the request, kept where they match the known call. The YAML does not choose or call a teacher. It trains on whichever prepared dataset its `dataset` path names.

## What each row needs

The config expects a saved Hugging Face `DatasetDict` at `/mnt/halo/tool-calling/splits`. It must have `train` and `test` splits, with the development examples stored as `test`. Each row must provide:

- `messages`, the conversation history. The user turn must contain an audio placeholder, and assistant turns must hold the target response.
- `tools`, the definitions the model may call. Halo passes this column to Gemma's chat template.
- `audios`, the WAV clip or clips paired with the audio placeholders in order.

The audio contract is mono, 16 kHz, 16-bit PCM WAV, up to 30 seconds per clip. See the [audio row format](../../agent-docs/data/dataset-formats.md#sft-vlm) for the accepted structure. The dataset is stored outside the repository on the Modal volume, so the configured path must exist there before training starts.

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

The dataset must contain `train` and `test` splits. The `test` split holds development examples for loss evaluation. Each row also needs an `audios` column; Halo detects that column and selects its audio-capable SFT path. Gemma's tool-call formatting is described in the [Gemma 4 tool-call notes](../../agent-docs/models/gemma4.md#tool-call-rows).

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
| `use_peft` | `true` | Enables PEFT, the adapter-training interface used here for LoRA. The original model weights stay frozen. |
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

The audio test used a 2,048-token limit and batch size four on short transcription examples. Tool definitions make the prompts longer, so this config starts at 8,192 tokens with batch size one. That setting has not been measured. Halo's audio collator raises an error when a row exceeds `max_length`; it does not truncate the audio row. The first tool-calling run must confirm that the rows fit and that the batch fits on the chosen GPU.

`eval_strategy: steps` measures loss on the `test` split every 20 steps. It does not measure tool-call accuracy. A separate evaluation must score the trained checkpoint on the development scenarios. `save_strategy: "no"` disables scheduled step checkpoints, which is appropriate only for this short pilot. `report_to: none` keeps the run from sending metrics to an external tracking service.

The output directory is on the Modal volume, outside the Git checkout. The config is ready to describe a pilot once the prepared dataset exists at the stated path; it has not been run on tool-calling rows.
