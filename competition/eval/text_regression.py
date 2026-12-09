"""Score a frozen text development suite through a running Gemma chat server."""

import argparse
import hashlib
import json
import urllib.request
from collections import Counter
from pathlib import Path

SUITE = Path(__file__).with_name("text_regression_cases.json")
SETTINGS = {"temperature": 0, "seed": 0, "max_tokens": 128}


def strict_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return result


def same_json(text, expected):
    try:
        actual = json.loads(text, object_pairs_hook=strict_object)
    except (TypeError, ValueError):
        return False
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def passes(case, message):
    expected = case["expected"]
    calls = message.get("tool_calls") or []
    if case["category"] == "tools":
        if len(calls) != 1 or calls[0].get("type") != "function":
            return False
        function = calls[0].get("function") or {}
        return function.get("name") == expected["name"] and same_json(
            function.get("arguments"), expected["arguments"]
        )
    if calls:
        return False
    answer = (message.get("content") or "").strip()
    if isinstance(expected, str):
        return answer == expected
    return same_json(answer, expected)


def request_message(endpoint, model, case, tools):
    body = {"model": model, "messages": [{"role": "user", "content": case["prompt"]}], **SETTINGS}
    if case["category"] == "tools":
        body.update(tools=tools, tool_choice="auto")
    request = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["choices"][0]["message"]


def compare(report, base):
    for key in ("suite_sha256", "settings"):
        if report[key] != base[key]:
            raise ValueError(f"Baseline uses a different {key}")
    current = {case["id"]: case for case in report["cases"]}
    previous = {case["id"]: case for case in base["cases"]}
    if current.keys() != previous.keys():
        raise ValueError("Baseline did not score the same case IDs")
    return {
        category: {
            "delta_points": round(100 * (score["accuracy"] - base["scores"][category]["accuracy"]), 2),
            "regressions": [key for key, case in current.items()
                            if case["category"] == category and previous[key]["passed"] and not case["passed"]],
            "improvements": [key for key, case in current.items()
                             if case["category"] == category and case["passed"] and not previous[key]["passed"]],
        }
        for category, score in report["scores"].items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="google/gemma-4-E2B-it", help="model name exposed by vLLM")
    parser.add_argument("--label", required=True, help="checkpoint name or revision to record with the score")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare-to", type=Path)
    args = parser.parse_args()
    suite_bytes = SUITE.read_bytes()
    suite = json.loads(suite_bytes)
    cases = []
    for case in suite["cases"]:
        try:
            message = request_message(args.base_url, args.model, case, suite["tools"])
        except (OSError, ValueError, KeyError, IndexError) as exc:
            raise SystemExit(f"{case['id']}: evaluation request failed: {exc}") from exc
        cases.append({"id": case["id"], "category": case["category"], "passed": passes(case, message),
                      "content": message.get("content"), "tool_calls": message.get("tool_calls")})
    totals = Counter(case["category"] for case in cases)
    correct = Counter(case["category"] for case in cases if case["passed"])
    scores = {name: {"passed": correct[name], "items": n, "accuracy": correct[name] / n}
              for name, n in totals.items()}
    report = {"model": args.model, "label": args.label, "suite": suite["version"],
              "suite_sha256": hashlib.sha256(suite_bytes).hexdigest(), "settings": SETTINGS,
              "scores": scores, "cases": cases}
    if args.compare_to:
        report["comparison"] = compare(report, json.loads(args.compare_to.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("label", "scores", "comparison") if k in report}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
