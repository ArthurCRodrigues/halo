"""One line per request of a training batch: what the reading model answered, and whether it matches the known answer.

    uv run --no-project --with jsonschema python competition/tools/devset_score.py --rows competition/data/b002.jsonl \
        --tools competition/data/tools.json --predictions <predictions> --verdicts <verdicts> --out <score.json>
    uv run --no-project --with jsonschema python competition/tools/teacher_answers.py <predictions> <score.json> \
        --rows competition/data/b002.jsonl --tools competition/data/tools.json --out competition/data/b002-reading-answers.jsonl

The predictions come from modal_devset.py with one sample per request, and the score from devset_score.py, whose
``judged`` verdict decides ``matches_known``: for a reply that is a judge's ruling, so the score has to be final.
The answer is the model's calls without the lookups the request stores, which a training row already holds, or
its reply where it made no call. Run B trains on the matching answers; the rest stay, so that a later run can show
what the filter was worth.
"""

import argparse
import json
from pathlib import Path

from devset_score import Tools, bare, stored_chain


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions")
    parser.add_argument("score")
    parser.add_argument("--rows", required=True)
    parser.add_argument("--tools", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    answers = [json.loads(line) for line in Path(args.predictions).read_text().splitlines() if line.strip()]
    if any(answer["sample"] != 0 for answer in answers):
        raise SystemExit("one answer per request is expected: run modal_devset.py with --samples 1")
    score = json.loads(Path(args.score).read_text())
    if score["answers_waiting_for_the_judge"]:
        raise SystemExit(
            f"{score['answers_waiting_for_the_judge']} answers still wait for the judge: rule on them first"
        )
    verdicts = {verdict["id"]: verdict for verdict in score["verdicts"]}
    if set(verdicts) != {answer["id"] for answer in answers}:
        raise SystemExit("the score and the predictions cover different requests")
    rows = {row["id"]: row for row in map(json.loads, Path(args.rows).read_text().splitlines()) if row}
    tools = Tools(Path(args.tools))
    lines = []
    for answer in sorted(answers, key=lambda a: a["id"]):
        verdict = verdicts[answer["id"]]
        looked_up = {tools.key(lookup) for lookup, _ in stored_chain(rows[answer["id"]])}
        made = [bare(call) for event in answer["events"] for call in event.get("calls") or []]
        calls = [call for call in made if call["name"] not in tools.functions or tools.key(call) not in looked_up]
        line = {
            "id": answer["id"],
            "teacher": answer["generation_meta"]["model"],
            "harness": answer["harness"],
            "answer": {"tool_calls": calls} if made else {"text": answer["response_text"]},
            "matches_known": verdict["judged"] == 1.0,
            "fault": verdict["faults"][0],
            "seed": answer["seed"],
        }
        lines.append(json.dumps(line, ensure_ascii=False) + "\n")
    Path(args.out).write_text("".join(lines))
    matched = sum(json.loads(line)["matches_known"] for line in lines)
    print(f"{len(lines)} answers, {matched} match the known answer ({100 * matched / len(lines):.1f}%)")  # noqa: T201


if __name__ == "__main__":
    main()
