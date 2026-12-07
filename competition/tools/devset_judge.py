"""Rule on the answers devset_score.py leaves to a judge, by AudioFC's own judging rules.

The rules are ``audio_fc.scoring.JUDGE_PROMPT`` at the benchmark's pinned commit, imported here and never copied.
A case is what ``devset_score.judge_case`` builds, in the fields of AudioFC's own judge input. AudioFC's judge is
GPT-5.4; ours is an open model behind an OpenAI-compatible endpoint, Gemma 4 31B at a pinned revision, asked at
temperature 0 with a fixed seed, so that anyone can rule on new answers without a paid key. Each ruling is
appended as it arrives with the judge's name and the hash of the rules. An answer the judge words unreadably is
kept as ``uncertain``, which scores as not passed.

    python devset_judge.py --cases <cases.jsonl> --out <verdicts.jsonl> --model google/gemma-4-31B-it
"""

import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path

from audio_fc.scoring import JUDGE_PROMPT
from openai import AsyncOpenAI

VERDICTS = ("correct", "incorrect", "uncertain")
ANSWER_FORM = (
    '\nAnswer with one JSON object and nothing else: {"reason": "<at most 60 words>", "verdict": "correct" or'
    ' "incorrect" or "uncertain"}'
)
SETTINGS = {
    "temperature": 0.0,
    "max_tokens": 400,
    "seed": 0,
    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
}


def parse_ruling(text: str) -> tuple[str, str]:
    """(verdict, reason) from the judge's words; ``uncertain`` when no verdict can be read from them."""
    found = re.search(r"\{.*\}", text, flags=re.DOTALL)
    try:
        ruling = json.loads(found.group(0)) if found else {}
    except ValueError:
        ruling = {}
    if isinstance(ruling, dict) and ruling.get("verdict") in VERDICTS and str(ruling.get("reason", "")).strip():
        return ruling["verdict"], str(ruling["reason"]).strip()
    return "uncertain", "unreadable ruling: " + text.strip()[:300]


async def rule(case: dict, client: AsyncOpenAI, model: str) -> dict:
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT + ANSWER_FORM},
            {"role": "user", "content": json.dumps(case["case"], ensure_ascii=False)},
        ],
        **SETTINGS,
    )
    verdict, reason = parse_ruling(response.choices[0].message.content or "")
    return {
        "key": case["key"],
        "id": case["id"],
        "verdict": verdict,
        "reason": reason,
        "judge_model": response.model,
        "judge_prompt_sha256": hashlib.sha256((JUDGE_PROMPT + ANSWER_FORM).encode()).hexdigest(),
        "judge_settings": {key: value for key, value in SETTINGS.items() if key != "extra_body"},
    }


async def run(cases: list, out: Path, base_url: str, model: str, concurrency: int) -> None:
    gate = asyncio.Semaphore(concurrency)
    async with AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=600) as client:
        with out.open("a") as handle:

            async def one(case: dict) -> None:
                async with gate:
                    ruling = await rule(case, client, model)
                handle.write(json.dumps(ruling, ensure_ascii=False) + "\n")
                handle.flush()

            async with asyncio.TaskGroup() as tasks:
                for case in cases:
                    tasks.create_task(one(case))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, required=True, help="devset_score.py --cases-out")
    parser.add_argument("--out", type=Path, required=True, help="rulings are appended here")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()
    ruled = {json.loads(line)["key"] for line in args.out.read_text().splitlines()} if args.out.exists() else set()
    cases = [case for case in map(json.loads, args.cases.read_text().splitlines()) if case["key"] not in ruled]
    asyncio.run(run(cases, args.out, args.base_url, args.model, args.concurrency))
    lines = [json.loads(line) for line in args.out.read_text().splitlines()]
    counts = {verdict: sum(line["verdict"] == verdict for line in lines) for verdict in VERDICTS}
    print(f"{len(cases)} cases ruled now, {len(lines)} rulings in {args.out.name}: {counts}")  # noqa: T201


if __name__ == "__main__":
    main()
