"""Compare a model's tool calls with AudioFC's reference calls, value by value.

Stricter than the benchmark's judge, which accepts harmless variants, and free: no judge call is made. The same
yardstick applies to every run, so listening against reading and before against after stay comparable.
"""

import json
import re
from pathlib import Path

import pyarrow.parquet as pq

RESULTS = Path(__file__).resolve().parents[2] / "project" / "results" / "audiofc"
MODES = ("listening", "reading")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}.*")
VALUE_KINDS = (
    "short text (names, places, choices)",
    "text with digits or @ (phone numbers, codes, emails)",
    "number",
    "list or object",
    "longer text (messages, notes)",
    "date or time",
    "true/false",
)


def normalize(value):
    """The value with case, punctuation and number formatting removed, so only a different value compares unequal."""
    if isinstance(value, str):
        return re.sub(r"[^a-z0-9@+]+", " ", value.casefold()).strip()
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        return sorted(json.dumps(normalize(item), sort_keys=True) for item in value)
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items()}
    return value


def kind_of_value(value) -> str:
    if isinstance(value, bool):
        return "true/false"
    if isinstance(value, (int, float)):
        return "number"
    if not isinstance(value, str):
        return "list or object"
    if DATE.fullmatch(value):
        return "date or time"
    if re.search(r"\d", value) or "@" in value:
        return "text with digits or @ (phone numbers, codes, emails)"
    if len(value.split()) >= 4:
        return "longer text (messages, notes)"
    return "short text (names, places, choices)"


def load_predictions(model: str, mode: str) -> dict:
    with open(RESULTS / f"{model}-{mode}-predictions.jsonl") as handle:
        return {record["id"]: record for record in map(json.loads, handle)}


def load_rows(parquet: str, extra_columns: tuple = ()) -> dict:
    columns = ["id", "task", "expected_outputs", *extra_columns]
    return {row["id"]: row for row in pq.read_table(parquet, columns=columns).to_pylist()}


def reference_calls(row: dict) -> list:
    """The calls AudioFC expects after the first checkpoint, or none where the right reply is text or the scenario
    chains calls on earlier results, which a value-by-value comparison cannot follow."""
    first = row["expected_outputs"][0]
    first = json.loads(first) if isinstance(first, str) else first
    if first["decision"] != "tool_call" or row["task"] == "sequential_dependent_calls":
        return []
    return first.get("expected_function_calls") or []


def pair_calls(predicted: list, expected: list) -> list | None:
    """One predicted call per expected call, matched by tool name in order, or ``None`` if a tool is missing."""
    pool, paired = list(predicted), []
    for want in expected:
        hit = next((call for call in pool if call["name"] == want["name"]), None)
        if hit is None:
            return None
        pool.remove(hit)
        paired.append(hit)
    return paired


def matches(call: dict, key: str, value) -> bool:
    return key in call["arguments"] and normalize(call["arguments"][key]) == normalize(value)
