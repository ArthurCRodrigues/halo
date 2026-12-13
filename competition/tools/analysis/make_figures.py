"""Draw the project's figures from the result files, as SVG for the pages under ``competition/project``.

uv run --no-project --with matplotlib --with pyarrow python competition/tools/analysis/make_figures.py
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2] / "project"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"

# One colour per condition in every figure; values and labels stay in the text inks.
LISTENING, READING, CONTEXT = "#f47230", "#257de0", "#c2c2c2"
MODEL_COLOURS = {"gemma-4-12B-it": "#257de0", "gemma-4-E4B-it": "#f47230", "gemma-4-E2B-it": "#00b894"}
INK, SECONDARY, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"

TASKS = (
    ("all", "All 1,000 scenarios"),
    ("single_turn_single_call", "One call, single turn (320)"),
    ("multi_turn_single_call", "One call, with history (199)"),
    ("single_turn_parallel_calls", "Several calls, single turn (140)"),
    ("multi_turn_parallel_calls", "Several calls, with history (101)"),
    ("sequential_dependent_calls", "Calls that depend on earlier results (100)"),
    ("clarification_required", "Should ask for missing information (60)"),
    ("confirmation_required", "Should ask for confirmation first (40)"),
    ("no_applicable_tool", "Should say no tool applies (40)"),
)

KIND_LABELS = {
    "short text (names, places, choices)": "Short text: names, places, choices",
    "text with digits or @ (phone numbers, codes, emails)": "Phone numbers, codes, emails",
    "number": "Plain numbers",
    "list or object": "Lists",
    "longer text (messages, notes)": "Longer text: messages, notes",
    "date or time": "Dates and times",
    "true/false": "True or false",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "svg.fonttype": "path",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": CONTEXT,
        "axes.labelcolor": SECONDARY,
        "xtick.color": SECONDARY,
        "ytick.color": INK,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
    }
)


def titled(figure, title: str, subtitle: str) -> None:
    height = figure.get_figheight()
    figure.text(0.02, 1 - 0.20 / height, title, fontsize=14, fontweight="bold", color=INK, va="top")
    figure.text(0.02, 1 - 0.56 / height, subtitle, fontsize=10.5, color=SECONDARY, va="top")


def percent_axis(axis, upper: float = 100) -> None:
    axis.set_xlim(0, upper)
    axis.set_xticks(range(0, int(upper) + 1, 20))
    axis.set_xticklabels([f"{tick}%" for tick in range(0, int(upper) + 1, 20)])
    axis.grid(axis="x", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)


def save(figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.svg", facecolor=SURFACE)
    plt.close(figure)


def dumbbell(rows: list, title: str, subtitle: str, name: str, upper: float = 100) -> None:
    """One row per item: an orange dot where the model listens, a blue dot where it reads the same words."""
    figure, axis = plt.subplots(figsize=(9.6, 0.52 * len(rows) + 1.9))
    figure.subplots_adjust(left=0.40, right=0.96, top=0.80, bottom=0.14)
    titled(figure, title, subtitle)
    for position, (_label, listening, reading) in enumerate(rows):
        y = len(rows) - 1 - position
        axis.plot([listening, reading], [y, y], color=CONTEXT, linewidth=2, zorder=1, solid_capstyle="round")
        axis.scatter([listening], [y], s=90, color=LISTENING, zorder=2, edgecolors=SURFACE, linewidths=2)
        axis.scatter([reading], [y], s=90, color=READING, zorder=2, edgecolors=SURFACE, linewidths=2)
        left, right = (listening, reading) if listening <= reading else (reading, listening)
        axis.text(left - 2.2, y, f"{left:.1f}", ha="right", va="center", fontsize=10, color=INK)
        axis.text(right + 2.2, y, f"{right:.1f}", ha="left", va="center", fontsize=10, color=INK)
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([label for label, _, _ in reversed(rows)])
    axis.set_ylim(-0.7, len(rows) - 0.3)
    percent_axis(axis, upper)
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            color="none",
            markerfacecolor=LISTENING,
            markeredgecolor="none",
            markersize=9,
            label="Listening (audio)",
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            color="none",
            markerfacecolor=READING,
            markeredgecolor="none",
            markersize=9,
            label="Reading (transcript)",
        ),
    ]
    axis.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02 - 1.1 / len(rows)), ncol=2, frameon=False
    )
    save(figure, name)


def by_task() -> None:
    judged = {
        mode: json.loads((RESULTS / "audiofc" / f"e2b-{mode}-judged-summary.json").read_text())["limited"]
        for mode in ("listening", "reading")
    }
    rows = [
        (label, judged["listening"][key]["pass_rate"] * 100, judged["reading"][key]["pass_rate"] * 100)
        for key, label in TASKS
    ]
    dumbbell(
        rows,
        "Gemma 4 E2B passes more scenarios when it reads than when it listens",
        "AudioFC v1.0, share of scenarios passed, GPT-5.4 judge, 20 candidate tools, one run per mode",
        "listening-vs-reading-by-task",
    )


def by_kind_of_value() -> None:
    report = json.loads((RESULTS / "audiofc" / "exact-arguments.json").read_text())["e2b"]
    rows = [
        (
            "Every argument of the scenario",
            report["all_arguments_exact"]["listening"] * 100,
            report["all_arguments_exact"]["reading"] * 100,
        )
    ]
    rows += [
        (KIND_LABELS[kind], value["listening"] * 100, value["reading"] * 100)
        for kind, value in report["by_kind_of_value"].items()
    ]
    dumbbell(
        rows,
        "The details Gemma 4 E2B loses by ear",
        f"Share of reference values reproduced exactly, over the {report['scenarios']} scenarios where both modes called the right tools",
        "details-by-kind-of-value",
    )


def scoreboard() -> None:
    judged = {
        mode: json.loads((RESULTS / "audiofc" / f"e2b-{mode}-judged-summary.json").read_text())["limited"]["all"][
            "pass_rate"
        ]
        * 100
        for mode in ("listening", "reading")
    }
    bars = [
        ("Gemma 4 E2B, listening\nmeasured here", judged["listening"], LISTENING),
        ("LFM3-Audio-2B, listening\nreported by Liquid AI", 58.1, CONTEXT),
        ("Gemma 4 E2B, reading\nmeasured here", judged["reading"], READING),
        ("Gemma 4 E4B, listening\nfrom Liquid AI's table", 72.4, CONTEXT),
    ]
    figure, axis = plt.subplots(figsize=(9.6, 4.3))
    figure.subplots_adjust(left=0.30, right=0.94, top=0.78, bottom=0.12)
    titled(
        figure,
        "Where Gemma 4 E2B stands on spoken tool calling",
        "AudioFC v1.0, share of scenarios passed. The gap between the first and third bar is what the project targets.",
    )
    height = 0.56
    for position, (_, value, colour) in enumerate(bars):
        y = len(bars) - 1 - position
        axis.barh(y, value, height=height, color=colour, linewidth=0)
        axis.text(value + 1.2, y, f"{value:.1f}%", va="center", fontsize=11, color=INK, fontweight="bold")
    axis.set_yticks(range(len(bars)))
    axis.set_yticklabels([label for label, _, _ in reversed(bars)])
    axis.set_ylim(-0.6, len(bars) - 0.4)
    percent_axis(axis)
    save(figure, "scoreboard")


def training_tests() -> None:
    figure, axis = plt.subplots(figsize=(9.6, 4.6))
    figure.subplots_adjust(left=0.08, right=0.80, top=0.78, bottom=0.14)
    titled(
        figure,
        "All three audio-capable Gemma 4 models learn from real speech in Halo",
        "Loss on 54 held-out FLEURS clips during an 80-step LoRA test on one H100 (339 training clips, one run each)",
    )
    ends = []
    for model, colour in MODEL_COLOURS.items():
        with open(RESULTS / "training-tests" / f"{model}.tsv") as handle:
            held_out = [
                float(row["loss"]) for row in csv.DictReader(handle, delimiter="\t") if row["split"] == "held_out"
            ]
        steps = [20 * (index + 1) for index in range(len(held_out))]
        axis.plot(
            steps,
            held_out,
            color=colour,
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
        )
        ends.append((held_out[-1], model.removeprefix("gemma-4-").removesuffix("-it")))
    # Direct labels at the line ends, spread just enough that two close lines stay readable.
    position = None
    for value, name in sorted(ends):
        position = value if position is None else max(value, position + 0.034)
        axis.text(82.5, position, f"{name}  {value:.3f}", va="center", fontsize=10.5, color=INK)
    axis.set_xticks([20, 40, 60, 80])
    axis.set_xlim(15, 85)
    axis.set_ylim(0, 0.6)
    axis.set_xlabel("Training step")
    axis.set_ylabel("Held-out loss")
    axis.grid(axis="y", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    axis.spines["bottom"].set_color(CONTEXT)
    save(figure, "training-tests")


def submission_by_task() -> None:
    """Base E2B listening and reading, and the submitted model listening, per kind of AudioFC scenario."""
    judged = {
        name: json.loads((RESULTS / "audiofc" / f"{name}-judged-summary.json").read_text())["limited"]
        for name in ("e2b-listening", "e2b-reading", "sd3-bridge-b1-listening")
    }
    figure, axis = plt.subplots(figsize=(9.6, 0.52 * len(TASKS) + 1.9))
    figure.subplots_adjust(left=0.40, right=0.96, top=0.80, bottom=0.14)
    titled(
        figure,
        "Retraining the audio bridge closes 46% of the listening gap",
        "AudioFC v1.0, share of scenarios passed, GPT-5.4 judge, one judged run per model",
    )
    points = (
        ("e2b-listening", SECONDARY, "Base E2B listening"),
        ("sd3-bridge-b1-listening", LISTENING, "Our model listening"),
        ("e2b-reading", READING, "Base E2B reading"),
    )
    for position, (key, _label) in enumerate(TASKS):
        y = len(TASKS) - 1 - position
        values = [judged[name][key]["pass_rate"] * 100 for name, _, _ in points]
        axis.plot([min(values), max(values)], [y, y], color=CONTEXT, linewidth=2, zorder=1, solid_capstyle="round")
        for value, (_, colour, _) in zip(values, points, strict=True):
            axis.scatter([value], [y], s=90, color=colour, zorder=2, edgecolors=SURFACE, linewidths=2)
        axis.text(max(values) + 2.2, y, f"{values[1]:.1f}", ha="left", va="center", fontsize=10, color=LISTENING)
    axis.set_yticks(range(len(TASKS)))
    axis.set_yticklabels([label for _, label in reversed(TASKS)])
    axis.set_ylim(-0.7, len(TASKS) - 0.3)
    percent_axis(axis)
    handles = [
        plt.Line2D(
            [], [], marker="o", color="none", markerfacecolor=colour, markeredgecolor="none", markersize=9, label=label
        )
        for _, colour, label in points
    ]
    axis.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02 - 1.1 / len(TASKS)), ncol=3, frameon=False
    )
    save(figure, "submission-by-task")


if __name__ == "__main__":
    scoreboard()
    by_task()
    by_kind_of_value()
    training_tests()
    submission_by_task()
