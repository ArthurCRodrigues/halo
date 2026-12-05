"""How often does a run reproduce every reference argument exactly, when it listens and when it reads?

Counted only where the model called every expected tool in both modes, so the difference between acting and
asking cannot tilt the comparison. Writes ``exact-arguments.json`` beside the predictions.

    uv run --no-project --with pyarrow python competition/tools/analysis/exact_arguments.py <audiofc v1.0.parquet>
"""

import argparse
import collections
import json

from reference_match import (
    MODES,
    RESULTS,
    VALUE_KINDS,
    kind_of_value,
    load_predictions,
    load_rows,
    matches,
    pair_calls,
    reference_calls,
)


def compare(model: str, rows: dict) -> dict:
    predictions = {mode: load_predictions(model, mode) for mode in MODES}
    by_kind = {mode: collections.defaultdict(lambda: [0, 0]) for mode in MODES}
    outcome = collections.Counter()
    misheard = []
    for identifier, row in rows.items():
        expected = reference_calls(row)
        paired = {mode: pair_calls(predictions[mode][identifier]["calls"], expected) for mode in MODES}
        if not expected or any(calls is None for calls in paired.values()):
            continue
        exact = dict.fromkeys(MODES, True)
        for index, want in enumerate(expected):
            for key, value in want["arguments"].items():
                hit = {mode: matches(paired[mode][index], key, value) for mode in MODES}
                for mode in MODES:
                    tally = by_kind[mode][kind_of_value(value)]
                    tally[0] += hit[mode]
                    tally[1] += 1
                    exact[mode] &= hit[mode]
                heard = paired["listening"][index]["arguments"].get(key)
                if hit["reading"] and not hit["listening"] and isinstance(value, str) and heard is not None:
                    misheard.append({"id": identifier, "argument": key, "said": value, "heard_as": heard})
        outcome[(exact["listening"], exact["reading"])] += 1

    scenarios = sum(outcome.values())
    return {
        "scenarios": scenarios,
        "all_arguments_exact": {
            "listening": round((outcome[(True, True)] + outcome[(True, False)]) / scenarios, 4),
            "reading": round((outcome[(True, True)] + outcome[(False, True)]) / scenarios, 4),
            "only_reading_exact": outcome[(False, True)],
            "only_listening_exact": outcome[(True, False)],
            "both_exact": outcome[(True, True)],
            "neither_exact": outcome[(False, False)],
        },
        "by_kind_of_value": {
            kind: {
                "values": by_kind["listening"][kind][1],
                **{mode: round(by_kind[mode][kind][0] / by_kind[mode][kind][1], 4) for mode in MODES},
            }
            for kind in VALUE_KINDS
            if by_kind["listening"][kind][1]
        },
        "misheard_text_values": misheard,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parquet", help="AudioFC data/v1.0.parquet at the benchmark's pinned revision")
    rows = load_rows(parser.parse_args().parquet)
    report = {model: compare(model, rows) for model in ("e2b", "e4b")}
    (RESULTS / "exact-arguments.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for model, result in report.items():
        summary = result["all_arguments_exact"]
        print(  # noqa: T201
            f"{model}: {result['scenarios']} scenarios, all arguments exact: listening {summary['listening']:.1%}, "
            f"reading {summary['reading']:.1%} (only reading {summary['only_reading_exact']}, "
            f"only listening {summary['only_listening_exact']})"
        )


if __name__ == "__main__":
    main()
