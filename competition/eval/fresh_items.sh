#!/usr/bin/env bash
# Fresh test items: requests nobody has seen, on the tools of the "fresh" split, with their clips.
#
#     bash competition/eval/fresh_items.sh <seed> <count> <out folder>
#
# Writes <out>/rows.jsonl and <out>/clips/ (one WAV per spoken turn, with clips.jsonl). The tools, the
# names, the stock wording and the voices of the fresh split appear in no training or development request.
# The command checks every row, checks that the rows share no tool, name, value or sentence with any
# training batch in competition/data, and checks that every clip is one Halo and the eval accept. A seed
# gives the same rows and the same clips on every machine. Needs uv (installed if missing) and a network.
set -euo pipefail

seed=$1 count=$2 out=$3
competition=$(cd "$(dirname "$0")/.." && pwd)
tools=$competition/tools
data=$competition/data
batch=$(printf 'f%03d' $((seed % 1000)))
command -v uv >/dev/null || python -m pip install -q 'uv==0.11.15'
device=cpu
command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 && device=cuda
mkdir -p "$out"
rm -f "$out/rows.jsonl"

uv run --python 3.12 --no-project "$tools/generate_requests.py" --data "$data" \
    --batch "$batch" --seed "$seed" --fresh "$count" --out "$out/rows.jsonl" >/dev/null
uv run --python 3.12 --no-project --with 'jsonschema==4.25.1' --with 'pyarrow==21.0.0' \
    "$tools/check_requests.py" --tools "$data/tools.json" --requests "$out/rows.jsonl" | tail -1
uv run --python 3.12 --no-project "$tools/check_overlap.py" --tools "$data/tools.json" \
    --train "$data"/b[0-9][0-9][0-9].jsonl --exam "$out/rows.jsonl" | tail -1
uv run --python 3.12 --no-project --with 'kokoro==0.9.4' --with 'misaki[en]==0.9.4' \
    --with 'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl' \
    "$tools/synthesize_clips.py" "$out/rows.jsonl" --synthesizer kokoro --out "$out/clips" --device "$device" \
    --seed "$seed" 2>/dev/null | tail -1
uv run --python 3.12 --no-project --with 'soundfile==0.13.1' --with 'numpy==2.3.3' \
    "$tools/check_clips.py" "$out/clips" --requests "$out/rows.jsonl" --no-listen | grep -E '"clips"|"seconds"|missing|refused' | tr -d '\n '
echo
echo "fresh items ready: $out/rows.jsonl and $out/clips ($count requests, seed $seed)"
