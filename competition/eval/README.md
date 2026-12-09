# The evaluation

One command scores a model on spoken tool calling. The organizers run it on the base model and on ours, with
three seeds each.

```bash
bash competition/eval/run_eval.sh <model> <seed> [e002 | fresh:<item seed>:<count>]
```

| Argument | Meaning |
|---|---|
| `<model>` | A Hugging Face model id or a folder. `google/gemma-4-E2B-it` is the base model, served at revision `3e22461f`, the one every score of ours used. A merged checkpoint of ours is served as it is. |
| `<seed>` | Sets every sampling seed of the run. |
| `e002` | The development set: 1,000 spoken requests on 20 tools, 985 of them scored ([data README](../data/README.md#the-development-set)). The default. |
| `fresh:<item seed>:<count>` | New requests on the 20 fresh tools, made on the spot with their clips ([fresh test items](../data/README.md#fresh-test-items)). |

Each request is answered three times, at temperature 1.0 with the sampling settings of AudioFC's client for
Gemma 4, under the instructions of [request_prompt.py](../tools/request_prompt.py). The score is the share of
answers that pass, with a 95% interval over requests, overall and for each of AudioFC's eight categories. The
score file lands in `$EVAL_WORK/runs/<rows>-seed<seed>/score.json`, beside every answer.

## What the command does

1. Installs AudioFC's own Gemma 4 client at commit `14871d48`, in its locked environment, and `uv` if missing.
2. Downloads the clips of `e002` from the Hugging Face dataset, or makes the fresh items and their clips.
3. Starts vLLM, unless `VLLM_SERVER_URL` names a running server.
4. Collects three answers per request ([devset_runner.py](../tools/devset_runner.py)), then scores them by rule
   ([devset_score.py](../tools/devset_score.py)).
5. Sends what rule cannot settle to the judge, then scores again. The judge is Gemma 4 31B, asked plain
   questions at temperature 0 ([devset_judge.py](../tools/devset_judge.py)): whether a reply asks for the
   missing detail, asks for a go-ahead or declines, and whether a name was heard as another spelling. Rulings
   already made for the same answer are reused from `../project/results/devset/judge-verdicts.jsonl`.

## Settings

| Variable | Use |
|---|---|
| `VLLM_SERVER_URL` | A vLLM server to use in place of starting one. It must serve the model under the name `google/gemma-4-E2B-it`, with the launch line below. |
| `OPENROUTER_API_KEY` | The judge, `google/gemma-4-31b-it` through OpenRouter. |
| `JUDGE_SERVER_URL` | A vLLM server of `google/gemma-4-31B-it` to use as the judge in place of OpenRouter. |
| `HF_TOKEN` | Needed only while the dataset of clips is private. |
| `EVAL_WORK` | Where downloads, the server log and results go. Default `/tmp/halo-eval`. |
| `EVAL_LIMIT` | Score only the first N requests: a trial. |
| `EVAL_REVISION` | Serve another revision of the model. |

The vLLM launch line, from the Halo vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`:

```bash
vllm serve <model> --served-model-name google/gemma-4-E2B-it --dtype bfloat16 --max-model-len 32768 \
    --max-num-seqs 16 --limit-mm-per-prompt '{"image":16,"audio":3}' --enable-auto-tool-choice \
    --tool-call-parser gemma4
```

For the base model, add `--revision 3e22461f65e89153144f8adb70e3b8c2cc9845a7 --tokenizer-revision
3e22461f65e89153144f8adb70e3b8c2cc9845a7`.

## Checked

[modal_eval_check.py](modal_eval_check.py) runs the command as the organizers will: in the Halo vLLM image, on
one GPU, with the vLLM that image holds, timed. Its logs and scores are in `checks/`.

On 8 December 2026 it ran base E2B on `e002` with three seeds, each in its own container on one L40S:

| Seed | Score | 95% interval | Cases sent to the judge | Wall time, server start included |
|---:|---:|---:|---:|---:|
| 0 | 50.05% | 47.11 to 53.16 | 161 | 525 s |
| 1 | 50.59% | 47.61 to 53.67 | 170 | 583 s |
| 2 | 50.29% | 47.31 to 53.33 | 155 | 603 s |

The same model scored 50.19% on the earlier path, vLLM 0.27.1 from AudioFC's own environment with the judge
served on an H200. The Halo vLLM image serves Gemma 4 E2B's audio as it is, with no patch. Of each run's 9 to
10 minutes, about 3.5 are the server's start and about 4.5 the answers. The judge's new rulings in these runs
came from OpenRouter's copy of Gemma 4 31B, where the rulings file held only the pinned copy's.
