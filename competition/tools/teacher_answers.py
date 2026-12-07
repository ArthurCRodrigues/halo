"""One line per request of a training batch: what the reading model answered, and whether it matches the known answer.

    uv run --no-project --with jsonschema python competition/tools/devset_score.py --rows competition/data/b002.jsonl \
        --tools competition/data/tools.json --predictions <predictions> --out <score.json>
    python competition/tools/teacher_answers.py <predictions> <score.json> --out competition/data/b002-reading-answers.jsonl

The predictions come from modal_devset.py with one sample per request, and the score from devset_score.py, whose
strict verdict decides `matches_known`. Run B trains on the matching answers; the rest stay, so that a later run can
show what the filter was worth.
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions")
    parser.add_argument("score")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    answers = [json.loads(line) for line in Path(args.predictions).read_text().splitlines() if line.strip()]
    if any(answer["sample"] != 0 for answer in answers):
        raise SystemExit("one answer per request is expected: run modal_devset.py with --samples 1")
    verdicts = {verdict["id"]: verdict for verdict in json.loads(Path(args.score).read_text())["verdicts"]}
    if set(verdicts) != {answer["id"] for answer in answers}:
        raise SystemExit("the score and the predictions cover different requests")
    lines = []
    for answer in sorted(answers, key=lambda a: a["id"]):
        verdict = verdicts[answer["id"]]
        calls = [{"name": call["name"], "arguments": call["arguments"]} for call in answer["calls"]]
        line = {
            "id": answer["id"],
            "teacher": answer["generation_meta"]["model"],
            "answer": {"tool_calls": calls} if calls else {"text": answer["response_text"]},
            "matches_known": verdict["strict"] == 1.0,
            "fault": verdict["faults"][0],
            "seed": answer["seed"],
        }
        lines.append(json.dumps(line, ensure_ascii=False) + "\n")
    Path(args.out).write_text("".join(lines))
    matched = sum(json.loads(line)["matches_known"] for line in lines)
    print(f"{len(lines)} answers, {matched} match the known answer ({100 * matched / len(lines):.1f}%)")  # noqa: T201


if __name__ == "__main__":
    main()
