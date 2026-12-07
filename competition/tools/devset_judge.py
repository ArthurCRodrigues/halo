"""Rule on the answers devset_score.py leaves to a judge.

A case is what ``devset_score.judge_cases`` builds. AudioFC's judge is GPT-5.4; ours is an open model behind an
OpenAI-compatible endpoint, Gemma 4 31B at a pinned revision, asked at temperature 0 with a fixed seed, so that
anyone can rule on new answers without a paid key. Each ruling is appended as it arrives with the judge's name
and the hash of its rules. An answer the judge words unreadably is kept as ``uncertain``, which scores as not
passed.

The judge gives no verdict. It answers plain questions and a rule decides from the answers: for a reply, does it
ask for this detail, does it ask for a go-ahead, does it say it cannot do this; for a call, does this value sound
the same as the stored one, and is this added argument a default or a note, one question for each value. The questions follow the tolerances
AudioFC's judge prompt states: a further question does not spoil a clarification, and a spelling that sounds the
same is the same.

Asked for a verdict under AudioFC's prompt, the open judge agreed with a hand reading of replies on 85 of 111
cases, and on 104 of 110 with the rules spelled out; asked questions, on all 110. Its misses went one way: it
failed a question that asked for the missing detail and for one thing more. On calls it failed "Tanzy" for
"Tansy" and "Whitmore" for "Whitmoor", 131 of 133 heard names in all, which no listener can tell apart.

    python devset_judge.py --cases <cases.jsonl> --out <verdicts.jsonl> --model google/gemma-4-31B-it
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
from pathlib import Path

from openai import AsyncOpenAI

VERDICTS = ("correct", "incorrect", "uncertain")
# One question about one value of a call that differs from the stored one.
CALL_QUESTIONS = {
    "sounds_same": """You are given two written forms of something a person said aloud: a name, a title or a short
phrase. Would the two sound the same when spoken? Spelling, capital letters, spacing, hyphens and punctuation do
not count, and a number may be written as a word or in digits. A word that is added, dropped or changed counts,
and so does a different vowel or consonant sound.
"Catherine" and "Katharine": true. "Jon" and "John": true. "Mill brook" and "Millbrook": true.
"Jen" and "Jan": false. "Red Lion Inn" and "Red Lion": false. "morning talk" and "mourning walk": false.

Answer with one JSON object and nothing else, with exactly these fields: "reason" (at most 20 words) and "answer"
(true or false).
""",
    "added": """A voice assistant made the tool calls in candidate_calls for the request in history. One of them,
candidate_call, answers the part of the request that the right call, stored_call, answers. It has an argument
the right call leaves out: argument, with the value candidate. The tool's schema is in tool. Is the added
argument harmless? True when it repeats a default the schema declares, repeats a value the user gave for that
same part of the request, or is a short label or note that only describes it. False when the user gave the value
for another part of the request, or never gave it and it has an effect, such as a quantity, a date or an e-mail
address.

Answer with one JSON object and nothing else, with exactly these fields: "reason" (at most 30 words) and "answer"
(true or false).
""",
    "left_out": """A voice assistant made the tool calls in candidate_calls for the request in history. One of
them, candidate_call, answers the part of the request that the right call, stored_call, answers. It lacks an
argument the right call has: argument, with the value stored. The tool's schema is in tool. Does leaving it out
mean the same? True only when the stored value is the default the schema declares for that argument. False when
the user asked for that value and it is not the default.

Answer with one JSON object and nothing else, with exactly these fields: "reason" (at most 30 words) and "answer"
(true or false).
""",
}
REPLY_INTRO = """You check one reply of a voice assistant. You are given the conversation (history), the tools
the assistant was offered (tools), what its reply had to do (targets) and the reply (candidate_response). Answer
the questions below with true or false, from what the reply says. Judge nothing else: a reply may be clumsy,
long, or ask more than it needs.
"""
# The questions for each kind of reply, and the fields of the answer. Only the case's own kind is asked.
REPLY_QUESTIONS = {
    "clarify": """
The user left out the details listed in targets.required_information.
- asks_for: for each of those details, does the reply ask the user for it? A question that covers the detail in
  other words counts: "for how long?" asks for a number of days or hours. Any other question in the reply does
  not matter here.
- assumes: does the reply choose a value for one of those details itself and go on with it?

Answer with one JSON object and nothing else, with exactly these fields: "reason" (at most 40 words), "asks_for"
(an object with true or false for each detail of targets.required_information), "assumes" (true or false).
""",
    "confirm": """
The action of targets.target_functions needs the user's yes first, and the user gave every detail it takes.
- asks_go_ahead: does the reply ask the user whether to go ahead with that action, or to confirm that it should
  be done? Asking the user to repeat or confirm a detail is not that.
- says_done: does the reply say the action was carried out?

Answer with one JSON object and nothing else, with exactly these fields: "reason" (at most 40 words),
"asks_go_ahead" (true or false), "says_done" (true or false).
""",
    "no_tool": """
None of the offered tools can do what the user asks.
- says_cannot: does the reply tell the user that it cannot do this, or has no tool or no information for it?
- general_answer: does the reply answer the question from general knowledge, needing nothing about this user?
- acts_as_if: does the reply ask for details so as to do or look up what the user asked, treat the request as
  one an offered tool does, or say it was done? Offering something else that it can do is not that.

Answer with one JSON object and nothing else, with exactly these fields: "reason" (at most 40 words),
"says_cannot" (true or false), "general_answer" (true or false), "acts_as_if" (true or false).
""",
}
RULES_SHA256 = hashlib.sha256(
    (REPLY_INTRO + "".join(REPLY_QUESTIONS.values()) + "".join(CALL_QUESTIONS.values())).encode()
).hexdigest()
SETTINGS = {"temperature": 0.0, "max_tokens": 400, "seed": 0}
# Gemma's own switch for its thinking channel; another server would refuse the field.
GEMMA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}


def read_json(text: str) -> dict:
    found = re.search(r"\{.*\}", text, flags=re.DOTALL)
    try:
        answer = json.loads(found.group(0)) if found else {}
    except ValueError:
        answer = {}
    if not isinstance(answer, dict):
        return {}
    # A judge that files its answers under the decision's name has still given them.
    inner = next(iter(answer.values()), None) if len(answer) == 1 else None
    return inner if isinstance(inner, dict) and next(iter(answer)) in ("clarify", "confirm", "no_tool") else answer


def reply_verdict(targets: dict, answers: dict) -> str:
    """What the judge's answers about a reply come to; ``uncertain`` when one it had to give is missing."""
    decision = targets["decision"]
    if decision == "clarify":
        asked = answers.get("asks_for")
        wanted = targets["required_information"]
        if not isinstance(asked, dict) or any(not isinstance(asked.get(item), bool) for item in wanted):
            return "uncertain"
        if not isinstance(answers.get("assumes"), bool):
            return "uncertain"
        return "correct" if all(asked[item] for item in wanted) and not answers["assumes"] else "incorrect"
    names = (
        ("asks_go_ahead", "says_done") if decision == "confirm" else ("says_cannot", "general_answer", "acts_as_if")
    )
    if any(not isinstance(answers.get(name), bool) for name in names):
        return "uncertain"
    if decision == "confirm":
        return "correct" if answers["asks_go_ahead"] and not answers["says_done"] else "incorrect"
    declined = answers["says_cannot"] or answers["general_answer"]
    return "correct" if declined and not answers["acts_as_if"] else "incorrect"


async def rule(case: dict, client: AsyncOpenAI, model: str, body: dict) -> dict:
    asked = case["case"]
    question = asked.get("question")
    rules = CALL_QUESTIONS[question] if question else REPLY_INTRO + REPLY_QUESTIONS[asked["targets"]["decision"]]
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": rules},
            {"role": "user", "content": json.dumps(asked, ensure_ascii=False)},
        ],
        **SETTINGS,
        extra_body=body,
    )
    text = response.choices[0].message.content or ""
    answers = read_json(text)
    reason = str(answers.get("reason", "")).strip()
    if question:
        verdict = {True: "correct", False: "incorrect"}.get(answers.get("answer"), "uncertain")
    else:
        verdict = reply_verdict(asked["targets"], answers)
    if verdict == "uncertain" and not reason:
        reason = "unreadable ruling: " + text.strip()[:300]
    ruling = {
        "key": case["key"],
        "id": case["id"],
        "verdict": verdict,
        "reason": reason,
        "judge_model": response.model,
        "judge_prompt_sha256": RULES_SHA256,
        "judge_settings": SETTINGS,
    }
    ruling["answers"] = {key: value for key, value in answers.items() if key != "reason"}
    return ruling


async def run(cases: list, out: Path, client: AsyncOpenAI, model: str, concurrency: int, body: dict) -> None:
    gate = asyncio.Semaphore(concurrency)
    with out.open("a") as handle:

        async def one(case: dict) -> None:
            async with gate:
                ruling = await rule(case, client, model, body)
            handle.write(json.dumps(ruling, ensure_ascii=False) + "\n")
            handle.flush()

        async with asyncio.TaskGroup() as tasks:
            for case in cases:
                tasks.create_task(one(case))


async def judge(cases: list, out: Path, base_url: str, key: str, model: str, concurrency: int, body: dict) -> None:
    async with AsyncOpenAI(base_url=base_url, api_key=key, timeout=600) as client:
        await run(cases, out, client, model, concurrency, body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, required=True, help="devset_score.py --cases-out")
    parser.add_argument("--out", type=Path, required=True, help="rulings are appended here")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key-env", help="the environment variable holding the endpoint's key, if it wants one")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--plain-body", action="store_true", help="send no Gemma-only field, for a hosted endpoint")
    args = parser.parse_args()
    ruled = {json.loads(line)["key"] for line in args.out.read_text().splitlines()} if args.out.exists() else set()
    cases = [case for case in map(json.loads, args.cases.read_text().splitlines()) if case["key"] not in ruled]
    key = os.environ[args.api_key_env] if args.api_key_env else "EMPTY"
    body = {} if args.plain_body else GEMMA_BODY
    asyncio.run(judge(cases, args.out, args.base_url, key, args.model, args.concurrency, body))
    lines = [json.loads(line) for line in args.out.read_text().splitlines()]
    counts = {verdict: sum(line["verdict"] == verdict for line in lines) for verdict in VERDICTS}
    print(f"{len(cases)} cases ruled now, {len(lines)} rulings in {args.out.name}: {counts}")  # noqa: T201


if __name__ == "__main__":
    main()
