"""Write scores.tsv from the score files, so that no number of the writeup is typed by hand.

    python competition/tools/scores_table.py

One line per run, way of asking, measure and group of requests. A run is named as its result files are: ``e2b``
is the base model. The development-set lines come from ``results/devset/<run>-<mode>-e002-<harness>-score.json``
(devset_score.py), with a bootstrap 95% interval over requests. The same scorer supplies the
real-voice results (real1 as recorded, and real1-reviewed) and the accented copy of e002 for listening runs. The AudioFC lines come from
``results/audiofc/<run>-<mode>-judged-summary.json``, the benchmark's own scorer and judge.
"""

import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "project" / "results"
DEVSET = "e002"
GROUPS = (
    "all",
    "single_turn_single_call",
    "single_turn_parallel_calls",
    "multi_turn_single_call",
    "multi_turn_parallel_calls",
    "sequential_dependent_calls",
    "clarification_required",
    "confirmation_required",
    "no_applicable_tool",
)
HARNESSES = {"ours": "our instructions", "audiofc": "AudioFC's instructions"}
COLUMNS = ("run", "mode", "measure", "group", "requests", "score", "low", "high", "seed", "samples", "source")


def devset_lines():
    for subset, label, pattern in (
        (DEVSET, f"development set {DEVSET}", "*"),
        ("real1-reviewed", "reviewed real voices real1-reviewed", "*-listening"),
        ("real1", "real voices real1, as recorded", "*-listening"),
        (f"{DEVSET}-e002-cvmulti", f"development set {DEVSET} in Common Voice accents", "*-listening"),
    ):
        yield from score_file_lines(subset, label, pattern)


def score_file_lines(subset, label, pattern):
    paths = [path for harness in HARNESSES for path in (RESULTS / "devset").glob(f"{pattern}-{subset}-{harness}-score.json")]
    for path in sorted(paths):
        stem, harness = path.name.removesuffix("-score.json").rsplit("-", 1)
        run, mode = stem.removesuffix(f"-{subset}").rsplit("-", 1)
        report = json.loads(path.read_text())
        if report["answers_waiting_for_the_judge"]:
            raise SystemExit(f"{path.name}: answers still wait for the judge")
        for scores, name in (
            (report["scores"]["judged"], "first response"),
            (report["scores"]["continued"], "all calls"),
        ):
            for group in GROUPS:
                cell = scores[group]
                yield {
                    "run": run,
                    "mode": mode,
                    "measure": f"{label}, {HARNESSES[harness]}, {name}",
                    "group": group,
                    "requests": cell["requests"],
                    "score": f"{cell['pass_rate']:.4f}",
                    "low": f"{cell['ci95'][0]:.4f}",
                    "high": f"{cell['ci95'][1]:.4f}",
                    "seed": report["base_seed"],
                    "samples": report["samples_per_request"],
                    "source": f"devset/{path.name}",
                }


def audiofc_lines():
    for path in sorted((RESULTS / "audiofc").glob("*-judged-summary.json")):
        run, mode = path.name.removesuffix("-judged-summary.json").rsplit("-", 1)
        for name, scores in json.loads(path.read_text()).items():
            for group in GROUPS:
                cell = scores[group]
                yield {
                    "run": run,
                    "mode": mode,
                    "measure": f"AudioFC, {name}",
                    "group": group,
                    "requests": cell["n"],
                    "score": f"{cell['pass_rate']:.4f}",
                    "low": "",
                    "high": "",
                    "seed": "",
                    "samples": 1,
                    "source": f"audiofc/{path.name}",
                }


def main():
    lines = [*devset_lines(), *audiofc_lines()]
    out = RESULTS / "scores.tsv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
    print(f"{len(lines)} lines in {out}")  # noqa: T201


if __name__ == "__main__":
    main()
