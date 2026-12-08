"""Build a small table and figure for the Run A training-data curve.

    uv run --no-project --with matplotlib python competition/tools/analysis/data_curve.py
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2] / "project"
RESULTS = PROJECT / "results"
DEVSET = RESULTS / "devset"
FIGURES = PROJECT / "figures"
SIZES = (500, 1000, 2000, 4890)
ORANGE, BLUE, INK, GREY, GRID = "#f47230", "#257de0", "#191919", "#666666", "#e7e7e7"


def read_score(path: Path) -> dict:
    report = json.loads(path.read_text())
    if report["answers_waiting_for_the_judge"]:
        raise SystemExit(f"{path.name}: score is missing judge rulings")
    if report["requests"] != 985 or report["base_seed"] != 0 or report["samples_per_request"] != 3:
        raise SystemExit(f"{path.name}: expected 985 requests, seed 0 and three samples")
    return report["scores"]["judged"]["all"]


def main() -> None:
    rows = []
    listening = []
    for size in SIZES:
        run = "run-a" if size == 4890 else f"run-a-curve-{size}"
        path = DEVSET / f"{run}-listening-e002-ours-score.json"
        score = read_score(path)
        listening.append((size, score))
        rows.append({
            "training_examples": size,
            "mode": "listening",
            "score": score["pass_rate"],
            "ci95_low": score["ci95"][0],
            "ci95_high": score["ci95"][1],
            "requests": score["requests"],
            "seed": 0,
            "samples": 3,
            "source": f"devset/{path.name}",
        })

    reading_path = DEVSET / "run-a-reading-e002-ours-score.json"
    reading = read_score(reading_path)
    rows.append({
        "training_examples": 4890,
        "mode": "reading",
        "score": reading["pass_rate"],
        "ci95_low": reading["ci95"][0],
        "ci95_high": reading["ci95"][1],
        "requests": reading["requests"],
        "seed": 0,
        "samples": 3,
        "source": f"devset/{reading_path.name}",
    })

    table = RESULTS / "data-curve.tsv"
    columns = ("training_examples", "mode", "score", "ci95_low", "ci95_high", "requests", "seed", "samples", "source")
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "dataset_revision": "c611e187604c7cc8c9dadf81d54fda7fd0977aa5",
        "training_selection_seed": 20261207,
        "training_seed": 42,
        "training_examples": list(SIZES),
        "evaluation": {"rows": "e002", "requests": 985, "samples": 3, "seed": 0, "harness": "ours"},
        "scores": rows,
    }
    (RESULTS / "data-curve.json").write_text(json.dumps(report, indent=2) + "\n")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "svg.fonttype": "path",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GREY,
        "axes.labelcolor": GREY,
        "xtick.color": GREY,
        "ytick.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    figure, axis = plt.subplots(figsize=(9.2, 5.1))
    figure.subplots_adjust(left=0.13, right=0.96, top=0.79, bottom=0.17)
    figure.text(0.02, 0.95, "Run A gains as training examples increase", fontsize=15, weight="bold", color=INK)
    figure.text(
        0.02,
        0.885,
        "Gemma 4 E2B on E002; judged first-response pass rate, 95% bootstrap intervals",
        fontsize=10.5,
        color=GREY,
    )

    x = [size for size, _score in listening]
    y = [score["pass_rate"] * 100 for _size, score in listening]
    low = [score["ci95"][0] * 100 for _size, score in listening]
    high = [score["ci95"][1] * 100 for _size, score in listening]
    axis.plot(x, y, color=ORANGE, linewidth=2.2, zorder=1)
    axis.errorbar(x, y, yerr=[[value - bottom for value, bottom in zip(y, low, strict=True)],
                              [top - value for value, top in zip(y, high, strict=True)]],
                  fmt="o", markersize=8, color=ORANGE, ecolor=ORANGE, capsize=4, linewidth=1.5, zorder=2,
                  label="Listening")
    read_y = reading["pass_rate"] * 100
    axis.errorbar([4890], [read_y],
                  yerr=[[read_y - reading["ci95"][0] * 100], [reading["ci95"][1] * 100 - read_y]],
                  fmt="D", markersize=8, color=BLUE, ecolor=BLUE, capsize=4, linewidth=1.5, zorder=3,
                  label="Reading (same full Run A checkpoint)")
    axis.text(4890, read_y + 1.6, f"{read_y:.1f}%", color=BLUE, ha="right", va="bottom", weight="bold")
    axis.set_xlim(0, 5200)
    axis.set_ylim(40, 100)
    axis.set_xticks([500, 1000, 2000, 4890], labels=["500", "1,000", "2,000", "4,890"])
    axis.set_yticks(range(40, 101, 10), labels=[f"{value}%" for value in range(40, 101, 10)])
    axis.set_xlabel("Run A training examples (one epoch)")
    axis.set_ylabel("E002 requests passed")
    axis.grid(axis="y", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    axis.spines["bottom"].set_color(GREY)
    axis.legend(frameon=False, loc="lower right")
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "data-curve.svg", facecolor="white")
    plt.close(figure)
    print(f"Wrote {table}, {RESULTS / 'data-curve.json'} and {FIGURES / 'data-curve.svg'}")  # noqa: T201


if __name__ == "__main__":
    main()
