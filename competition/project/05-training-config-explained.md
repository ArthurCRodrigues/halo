# What the E2B audio training config does

The [pilot YAML](configs/e2b-tool-calling-audio-pilot.yaml) tells Halo to fine-tune Gemma 4 E2B on conversations where a user speaks a request and the assistant should answer with the right tool call or reply. It is a recipe for training. It does not create the conversations, record or synthesize speech, ask a teacher model for answers, or score the AudioFC benchmark.

## What supervised fine-tuning means

In supervised fine-tuning, each training example pairs an input with a target answer. Halo reads the example, compares the model's answer with the target, and updates the model to make that answer more likely. Here, the input includes spoken audio and the available tool definitions. The target is an assistant response, such as a call with its arguments.

The project plans to prepare different targets for runs A, C and B. Run A uses answers from E2B reading; run C uses the known correct calls; run B uses answers from a larger Gemma teacher. The YAML does not choose or call the teacher. It trains on whichever prepared dataset its `dataset` path names.

## What each row needs

The config expects a saved Hugging Face `DatasetDict` at `/mnt/halo/tool-calling/splits`. It must have `train` and `test` splits, with the development examples stored as `test`. Each row must provide:

- `messages`, the conversation history. The user turn must contain an audio placeholder, and assistant turns must hold the target response.
- `tools`, the definitions the model may call. Halo passes this column to Gemma's chat template.
- `audios`, the WAV clip or clips paired with the audio placeholders in order.

The audio contract is mono, 16 kHz, 16-bit PCM WAV, up to 30 seconds per clip. See the [audio row format](../../agent-docs/data/dataset-formats.md#sft-vlm) for the accepted structure. The dataset is stored outside the repository on the Modal volume, so the configured path must exist there before training starts.

## How the main settings work

`model_name_or_path` selects Gemma 4 E2B, and `model_revision` pins the checkpoint revision used by the project. `attn_implementation: sdpa` selects scaled dot-product attention for the model's text layers. Gemma's audio tower uses its own eager attention implementation.

`train_on_completions_only: true` limits the training loss to assistant completions. `assistant_message_template` tells Halo where an assistant turn begins in Gemma's rendered conversation, so Halo can mask the user prompt and other context. Gemma's tool-call formatting is described in the [Gemma 4 tool-call notes](../../agent-docs/models/gemma4.md#tool-call-rows).

`use_peft: true` enables LoRA, a method that freezes the original model weights and trains small adapter weights. The YAML list names the attention projections to adapt: query, key, value and output. The earlier [80-step audio test](02-how-we-got-here.md#can-halo-train-gemma-4-on-audio) trained 5.4 million adapter weights on E2B with these targets.

`per_device_train_batch_size: 1` loads one example at a time on each GPU. `gradient_accumulation_steps: 4` combines four such batches before one optimizer update. The effective batch is four examples per GPU. `max_steps: 80` makes this a short pilot. The learning rate sets the size of each update; the cosine schedule lowers it over the run, and the five warmup steps ramp it up at the start.

## What the pilot still needs to establish

The audio test used a 2,048-token limit and batch size four on short transcription examples. Tool definitions make the prompts longer, so this config starts at 8,192 tokens with batch size one. That setting has not been measured. Halo's audio collator raises an error when a row exceeds `max_length`; it does not truncate the audio row. The first tool-calling run must confirm that the rows fit and that the batch fits on the chosen GPU.

`eval_strategy: steps` measures loss on the `test` split every 20 steps. It does not measure tool-call accuracy. A separate evaluation must score the trained checkpoint on the development scenarios. `save_strategy: "no"` disables scheduled step checkpoints, which is appropriate only for this short pilot. `report_to: none` keeps the run from sending metrics to an external tracking service.

The output directory is on the Modal volume, outside the Git checkout. The config is ready to describe a pilot once the prepared dataset exists at the stated path; it has not been run on tool-calling rows.
