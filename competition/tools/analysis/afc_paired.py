"""Compare two judged AudioFC runs scenario by scenario: pass rates, the paired difference and its 95% interval.

    python3 competition/tools/analysis/afc_paired.py <a/scores.jsonl> <b/scores.jsonl> [--json out.json]

Both files come from the benchmark's own scorer. Each scenario is scored in two modes, "limited" and "continued";
each mode is compared on the scenarios both runs scored. A scenario still waiting for the judge counts in neither
pass nor fail, and its count is printed, since the benchmark's own summary refuses a file that has one.
The interval is the paired normal interval on the per-scenario difference; the p-value is McNemar's exact test on
the scenarios where only one run passes.
"""

import argparse
import collections
import json
import math
from pathlib import Path


def load(path: Path) -> dict:
    """{mode: {scenario id: (status, task)}}, refusing a duplicate as the benchmark's summary does."""
    table: dict = collections.defaultdict(dict)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record["id"] in table[record["mode"]]:
            raise ValueError(f"{path}: duplicate score for {record['id']} in {record['mode']}")
        table[record["mode"]][record["id"]] = (record["score"]["status"], record["score"]["task"])
    return table


def mcnemar(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial p-value on the discordant scenarios."""
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(a: dict, b: dict) -> dict:
    """Pass rates of both runs and b minus a, over the scenarios both runs scored as pass or fail."""
    ids = sorted(i for i in a.keys() & b.keys() if a[i][0] in {"pass", "fail"} and b[i][0] in {"pass", "fail"})
    n = len(ids)
    pass_a = sum(a[i][0] == "pass" for i in ids)
    pass_b = sum(b[i][0] == "pass" for i in ids)
    only_a = sum(a[i][0] == "pass" and b[i][0] != "pass" for i in ids)
    only_b = sum(b[i][0] == "pass" and a[i][0] != "pass" for i in ids)
    diffs = [(b[i][0] == "pass") - (a[i][0] == "pass") for i in ids]
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
    half = 1.96 * sd / math.sqrt(n) if n else 0.0
    return {
        "n": n,
        "a_pass_rate": round(100 * pass_a / n, 2),
        "b_pass_rate": round(100 * pass_b / n, 2),
        "difference_points": round(100 * mean, 2),
        "interval_95": [round(100 * (mean - half), 2), round(100 * (mean + half), 2)],
        "only_a_passes": only_a,
        "only_b_passes": only_b,
        "mcnemar_p": mcnemar(only_a, only_b),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    runs = load(args.a), load(args.b)
    report = {}
    for mode in ("limited", "continued"):
        a, b = runs[0][mode], runs[1][mode]
        waiting = {name: sum(s not in {"pass", "fail"} for s, _ in run.values()) for name, run in (("a", a), ("b", b))}
        tasks = sorted({task for _, task in a.values()})
        report[mode] = {
            "all": compare(a, b),
            "not_final": waiting,
            "per_task": {
                task: compare(
                    {i: v for i, v in a.items() if v[1] == task}, {i: v for i, v in b.items() if v[1] == task}
                )
                for task in tasks
            },
        }
        row = report[mode]["all"]
        print(  # noqa: T201
            f"{mode:9}  n={row['n']}  a {row['a_pass_rate']:.1f}%  b {row['b_pass_rate']:.1f}%  "
            f"b-a {row['difference_points']:+.1f} pts (95% {row['interval_95'][0]:+.1f} to {row['interval_95'][1]:+.1f})  "
            f"only a {row['only_a_passes']}, only b {row['only_b_passes']}, McNemar p={row['mcnemar_p']:.2g}  "
            f"not final: {waiting}"
        )
        for task, t in report[mode]["per_task"].items():
            print(  # noqa: T201
                f"    {task:28} n={t['n']:4}  a {t['a_pass_rate']:5.1f}%  b {t['b_pass_rate']:5.1f}%  {t['difference_points']:+6.1f}"
            )  # noqa: T201, E501
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
