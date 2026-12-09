#!/usr/bin/env bash
# Score a model on spoken tool calling: the development set e002, or fresh items made on the spot.
#
#     bash competition/eval/run_eval.sh <model> <seed> [e002 | fresh:<item seed>:<count>]
#
# <model> is a Hugging Face model id or a folder: google/gemma-4-E2B-it for the base model, or a merged
# checkpoint of ours. <seed> sets every sampling seed of the run. Each request is answered 3 times, at
# temperature 1.0 with AudioFC's settings for Gemma 4, and the score is the share of answers that pass.
#
# The server: with VLLM_SERVER_URL set, the command uses that vLLM server, which must serve the model under
# the name google/gemma-4-E2B-it (launch line: competition/eval/README.md). Without it, the command starts the
# server itself with the same line, from the `vllm` on PATH (the Halo vLLM image).
#
# The judge: most answers are scored by rule. A reply that asks or declines, and a name heard as another
# spelling, go to Gemma 4 31B, asked plain questions at temperature 0; rulings already made for the same
# answer are reused from competition/project/results/devset/judge-verdicts.jsonl. New ones go to OpenRouter
# with OPENROUTER_API_KEY, or to JUDGE_SERVER_URL when set (a vLLM server of google/gemma-4-31B-it).
#
# The base model is served at the revision every score of ours used, 3e22461f; EVAL_REVISION sets another.
#
# Other settings: EVAL_WORK (default /tmp/halo-eval) for downloads and results, EVAL_LIMIT to score only the
# first N requests (a trial), HF_TOKEN while the clips' dataset is private.
set -euo pipefail

model=$1 seed=$2 rows_spec=${3:-e002}
repo=$(cd "$(dirname "$0")/../.." && pwd)
competition=$repo/competition
tools=$competition/tools
data=$competition/data
work=${EVAL_WORK:-/tmp/halo-eval}
limit=${EVAL_LIMIT:-0}
served=google/gemma-4-E2B-it
revision=${EVAL_REVISION:-}
[ "$model" = "$served" ] && revision=${revision:-3e22461f65e89153144f8adb70e3b8c2cc9845a7}
bench_commit=14871d48c967ee2adff5ffff497bb8bb1329aa25
clips_repo=ArthurCRodrigues/halo-spoken-tool-calls
mkdir -p "$work"
started=$(date +%s)
say() { echo "[eval $(( $(date +%s) - started ))s] $*"; }

command -v uv >/dev/null || python3 -m pip install -q 'uv==0.11.15'
export UV_LINK_MODE=copy
plain_uv() { env -u UV_INDEX_URL -u UV_DEFAULT_INDEX -u UV_INDEX -u UV_EXTRA_INDEX_URL -u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL uv "$@"; }

# AudioFC's own client for Gemma 4, at the commit our harness was built on, in its locked environment.
bench=$work/audio-fc-$bench_commit
if [ ! -x "$bench/examples/gemma4/.venv/bin/python" ]; then
    say "installing AudioFC's Gemma 4 client at ${bench_commit:0:7}"
    rm -rf "$bench" && mkdir -p "$bench"
    curl -fsSL "https://github.com/Liquid4All/audio-fc/archive/$bench_commit.tar.gz" | tar -xz -C "$bench" --strip-components=1
    (cd "$bench" && plain_uv sync --locked --project examples/gemma4 -q)
fi
client=$bench/examples/gemma4/.venv/bin/python

# The requests and their clips.
case $rows_spec in
    e002)
        rows=$data/e002.jsonl exclude=(--exclude "$data/e002-excluded.json") name=e002
        clips=$work/clips/e002
        if [ ! -f "$clips/clips.jsonl" ]; then
            say "downloading the clips of e002"
            uv run --python 3.12 --no-project -q --with 'huggingface_hub==1.2.1' python -c "
from huggingface_hub import snapshot_download
snapshot_download('$clips_repo', repo_type='dataset', allow_patterns=['clips/e002/*'], local_dir='$work')"
        fi ;;
    fresh:*:*)
        IFS=: read -r _ item_seed count <<<"$rows_spec"
        name=fresh-$item_seed-$count exclude=()
        bash "$competition/eval/fresh_items.sh" "$item_seed" "$count" "$work/$name"
        rows=$work/$name/rows.jsonl clips=$work/$name/clips ;;
    *) echo "rows: e002 or fresh:<item seed>:<count>" >&2; exit 2 ;;
esac

# The server, unless one was given.
if [ -z "${VLLM_SERVER_URL:-}" ]; then
    say "starting vLLM for $model"
    vllm serve "$model" ${revision:+--revision "$revision" --tokenizer-revision "$revision"} \
        --served-model-name "$served" --host 127.0.0.1 --port 8000 --dtype bfloat16 \
        --max-model-len 32768 --max-num-seqs 16 --limit-mm-per-prompt '{"image":16,"audio":3}' \
        --enable-auto-tool-choice --tool-call-parser gemma4 >"$work/server.log" 2>&1 &
    server_pid=$!
    trap 'kill $server_pid 2>/dev/null || true' EXIT
    export VLLM_SERVER_URL=http://127.0.0.1:8000
    until curl -sf "$VLLM_SERVER_URL/v1/models" >/dev/null; do
        kill -0 $server_pid 2>/dev/null || { tail -40 "$work/server.log"; echo "vLLM exited before serving" >&2; exit 1; }
        sleep 5
    done
    say "vLLM ready"
fi

# Answers: 3 per request, each with its own seed drawn from <seed>.
out=$work/runs/$name-seed$seed
mkdir -p "$out"
say "answering $name with seed $seed"
(cd "$bench" && PYTHONPATH="$bench:$tools" "$client" "$tools/devset_runner.py" predict --rows "$rows" \
    --tools "$data/tools.json" --clips "$clips" --base-seed "$seed" --samples 3 --concurrency 16 \
    --limit "$limit" --out-dir "$out")
predictions=$(ls -t "$out"/predictions-*.jsonl | head -1)

# Scoring: by rule, then the judge for what rule cannot settle, then by rule again with its rulings.
verdicts=$out/judge-verdicts.jsonl
[ -f "$verdicts" ] || cp "$competition/project/results/devset/judge-verdicts.jsonl" "$verdicts"
score() {
    uv run --python 3.12 --no-project -q --with 'jsonschema==4.25.1' "$tools/devset_score.py" --rows "$rows" \
        --tools "$data/tools.json" "${exclude[@]}" --predictions "$predictions" --verdicts "$verdicts" \
        --cases-out "$out/cases.jsonl" --out "$out/score.json" --limit "$limit" >/dev/null
}
score
if [ -s "$out/cases.jsonl" ]; then
    say "$(wc -l <"$out/cases.jsonl") cases go to the judge"
    if [ -n "${JUDGE_SERVER_URL:-}" ]; then
        judge=(--base-url "${JUDGE_SERVER_URL%/}/v1" --model google/gemma-4-31B-it)
    else
        judge=(--base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY --model google/gemma-4-31b-it --plain-body)
    fi
    PYTHONPATH="$tools" "$client" "$tools/devset_judge.py" --cases "$out/cases.jsonl" --out "$verdicts" \
        "${judge[@]}" --concurrency 8
    score
fi

"$client" - "$out/score.json" "$model" "$seed" "$name" <<'PY'
import json, sys
report, model, seed, name = json.load(open(sys.argv[1])), *sys.argv[2:]
scores = report["scores"]["judged"]
waiting = report["answers_waiting_for_the_judge"]
print(f"\n{model} on {name}, seed {seed}: {100 * scores['all']['pass_rate']:.2f}% of "
      f"{scores['all']['requests']} requests (95% interval {100 * scores['all']['ci95'][0]:.2f} to "
      f"{100 * scores['all']['ci95'][1]:.2f}){'' if not waiting else f', {waiting} answers still unjudged'}")
for group, s in scores.items():
    if group != "all":
        print(f"  {group:28} {s['requests']:4}  {100 * s['pass_rate']:6.2f}%")
PY
say "done: $out/score.json"
