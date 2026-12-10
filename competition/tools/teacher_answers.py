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

Three rules keep the judge's leniency out of the targets. A call answer matches only when its arguments match
exactly: the judge passes an added optional argument, such as a note or a label the user never gave, which a
listening model would learn to invent. The calls are taken from the responses the score read, the first alone
where the request stores no lookup. A reply that demands a written format or an exact date is left out: these
mostly ask again for what the user said.
"""

import argparse
import json
import re
from pathlib import Path

from devset_score import Tools, bare, read_lines, stored_chain

FORMAT_REQUEST = re.compile(r"exact date|YYYY|HH:MM|MM/DD|DD/MM|in the format", re.IGNORECASE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions")
    parser.add_argument("score")
    parser.add_argument("--rows", required=True)
    parser.add_argument("--tools", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    answers = [json.loads(line) for line in read_lines(Path(args.predictions))]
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
        chain = stored_chain(rows[answer["id"]])
        looked_up = {tools.key(lookup) for lookup, _ in chain}
        scored = answer["events"] if chain else answer["events"][:1]
        made = [bare(call) for event in scored for call in event.get("calls") or []]
        calls = [call for call in made if call["name"] not in tools.functions or tools.key(call) not in looked_up]
        fault = verdict["faults"][0]
        if verdict["judged"] == 1.0 and made and verdict["local"] != 1.0:
            fault = "a call the judge passed with arguments that differ"
        elif verdict["judged"] == 1.0 and not made and FORMAT_REQUEST.search(answer["response_text"]):
            fault = "a reply that demands a written format or an exact date"
        line = {
            "id": answer["id"],
            "teacher": answer["generation_meta"]["model"],
            "harness": answer["harness"],
            "answer": {"tool_calls": calls} if made else {"text": answer["response_text"]},
            "matches_known": verdict["judged"] == 1.0 and not fault,
            "fault": fault,
            "seed": answer["seed"],
        }
        lines.append(json.dumps(line, ensure_ascii=False) + "\n")
    Path(args.out).write_text("".join(lines))
    matched = sum(json.loads(line)["matches_known"] for line in lines)
    print(f"{len(lines)} answers, {matched} match the known answer ({100 * matched / len(lines):.1f}%)")  # noqa: T201


if __name__ == "__main__":
    main()
