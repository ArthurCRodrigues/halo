# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Generate requests with known answers, each built backwards from its tool call.

    uv run competition/tools/generate_requests.py --batch b001 --seed 1 --train 400 --dev 100 \
        --out competition/data/b001.jsonl --manifest competition/data/batches.jsonl

The same batch, seed, counts and data files give the same rows. --mix sets the
share of each category, such as --mix clarification_required=1 for requests
that all lack a detail. --check reads the tool library and the phrase bank,
lists every problem in them and writes nothing.
"""

import argparse
import dataclasses
import datetime
import hashlib
import json
import pathlib
import random
import re
import sys

from request_values import Scene, pool_names, sample_slip, sample_value, split_of

GENERATOR_VERSION = 1
SPLITS = ("train", "dev", "fresh")
# AudioFC's shares of its eight task types.
CATEGORY_MIX = {
    "single_turn_single_call": 320,
    "multi_turn_single_call": 199,
    "single_turn_parallel_calls": 140,
    "multi_turn_parallel_calls": 101,
    "sequential_dependent_calls": 100,
    "clarification_required": 60,
    "confirmation_required": 40,
    "no_applicable_tool": 40,
}
# How many tools a request offers. AudioFC always shows 20, so the splits scored like it do too.
OFFERED_TOOLS = {"train": (5, 20), "dev": (20, 20), "fresh": (20, 20)}
OPTIONAL_RATE = 0.35
SLIP_RATE = 0.12
FILLER_RATE = 0.15
PLACES = [
    ("America/New_York", "en-US", "USD"),
    ("America/Chicago", "en-US", "USD"),
    ("America/Los_Angeles", "en-US", "USD"),
    ("Europe/London", "en-GB", "GBP"),
    ("Europe/Dublin", "en-IE", "EUR"),
    ("Europe/Berlin", "en-GB", "EUR"),
    ("America/Sao_Paulo", "en-US", "BRL"),
]
FIRST_DAY = datetime.date(2026, 6, 1)
QUESTION_STARTS = (
    "can ", "could ", "would ", "will ", "what", "where", "when ", "which ", "who ", "how ", "is ", "are ", "do ",
    "does ", "may ",
)  # fmt: skip
SPOKEN_FORBIDDEN = re.compile(r"[0-9@+$€£#%&/=_]")
PLACEHOLDER = re.compile(r"\{(on_)?(\w+)\}")


@dataclasses.dataclass(frozen=True)
class Text:
    written: str
    spoken: str

    def __add__(self, other):
        other = as_text(other)
        return Text(self.written + other.written, self.spoken + other.spoken)

    def __radd__(self, other):
        return as_text(other) + self

    def lower_first(self):
        if self.written.startswith(("I ", "I'")):
            return self
        return Text(self.written[:1].lower() + self.written[1:], self.spoken[:1].lower() + self.spoken[1:])

    def ended(self, mark):
        """The text with its end mark, unless a value such as "p.m." already closes it with the same mark."""
        return Text(*(form if form.endswith(mark) else form + mark for form in (self.written, self.spoken)))

    def upper_first(self):
        return Text(self.written[:1].upper() + self.written[1:], self.spoken[:1].upper() + self.spoken[1:])


@dataclasses.dataclass(frozen=True, eq=False)
class Tool:
    name: str
    split: str
    domain: str
    confirm_first: bool
    required: tuple
    phrases: dict

    @property
    def params(self):
        return self.phrases["params"]

    def askable(self):
        """Required details the user says, each of which a request can leave out and the assistant can ask for."""
        return [p for p in self.required if self.params[p].get("ask")]


@dataclasses.dataclass(frozen=True)
class Call:
    tool: Tool
    values: dict

    def as_json(self):
        return {"name": self.tool.name, "arguments": {name: value.arg for name, value in self.values.items()}}


@dataclasses.dataclass(frozen=True)
class Bank:
    tools: dict
    domains: dict
    common: dict
    pools: dict
    digest: str

    def of_split(self, split, confirm_first=None):
        return [
            t for t in self.tools.values()
            if t.split == split and confirm_first in (None, t.confirm_first)
        ]  # fmt: skip


def as_text(piece):
    return piece if isinstance(piece, Text) else Text(piece, piece)


def placeholders(template):
    return {name for _, name in PLACEHOLDER.findall(template)}


def named(template, name):
    """A detail's own phrase, which writes its value as {v}, with the detail's name in its place."""
    return template.replace("{v}", f"{{{name}}}").replace("{on_v}", f"{{on_{name}}}")


def fill(template, values, spoken_words):
    """The template with each value in place, as written and as said."""

    def swap(match, form):
        lead, name = match.groups()
        value = values[name]
        return (value.lead if lead else "") + getattr(value, form)

    spoken = template
    for word, said in spoken_words.items():
        spoken = re.sub(rf"\b{re.escape(word)}\b", said, spoken)
    written = PLACEHOLDER.sub(lambda m: swap(m, "written"), template).replace("..", ".")
    return Text(written, PLACEHOLDER.sub(lambda m: swap(m, "spoken"), spoken))


def resolve_likes(domains):
    """Replace each detail written as {"like": "tool.detail"} by that detail, with the keys beside `like` on top."""
    sources = {
        f"{tool}.{name}": d
        for dom in domains.values()
        for tool, e in dom["tools"].items()
        for name, d in e["params"].items()
    }

    def resolved(detail):
        if "like" not in detail:
            return detail
        return {**resolved(sources[detail["like"]]), **{k: v for k, v in detail.items() if k != "like"}}

    for domain in domains.values():
        for entry in [*domain["tools"].values(), *domain.get("absent", [])]:
            entry["params"] = {name: resolved(detail) for name, detail in entry.get("params", {}).items()}


def load_bank(data_dir):
    """Read the tool library and the phrase bank; exit with every problem found in them."""
    data_dir = pathlib.Path(data_dir)
    files = [data_dir / "tools.json", *sorted((data_dir / "phrases").glob("*.json"))]
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
    library = json.loads(files[0].read_text())
    common = json.loads((data_dir / "phrases" / "common.json").read_text())
    domains = {}
    for path in files[1:]:
        if path.name != "common.json":
            domain = json.loads(path.read_text())
            domains[domain["domain"]] = domain
    resolve_likes(domains)
    problems = []
    phrased = {name: (domain, entry) for domain in domains.values() for name, entry in domain["tools"].items()}
    tools = {}
    for entry in library["tools"]:
        fn = entry["tool"]["function"]
        name = fn["name"]
        if name not in phrased:
            problems.append(f"{name}: no phrases")
            continue
        domain, phrases = phrased[name]
        if entry["domain"] != domain["domain"]:
            problems.append(f"{name}: tools.json puts it in {entry['domain']}, the phrase bank in {domain['domain']}")
        if set(phrases["params"]) != set(fn["parameters"]["properties"]):
            problems.append(f"{name}: phrased details {sorted(phrases['params'])} differ from the schema's")
        tools[name] = Tool(
            name, entry["split"], entry["domain"], entry["confirm_first"], tuple(fn["parameters"].get("required", [])),
            phrases,
        )  # fmt: skip
    problems += [f"{name}: phrased but not in tools.json" for name in phrased if name not in tools]
    pools = {
        name: items if isinstance(items, dict) else {s: [i for i in items if split_of(name, i) == s] for s in SPLITS}
        for name, items in common["pools"].items()
    }
    bank = Bank(tools, domains, common, pools, digest)
    problems += check_bank(bank)
    if problems:
        sys.exit("\n".join(["The tool library and the phrase bank disagree:", *sorted(problems)]))
    return bank


def check_text(where, texts, problems):
    for text in texts:
        if SPOKEN_FORBIDDEN.search(PLACEHOLDER.sub("", text)):
            problems.append(f"{where}: a digit or symbol in {text!r} would be read aloud unpredictably")


def check_details(where, split, params, required, openers, bank, problems):
    for opener in openers:
        if opener.startswith("{") or not placeholders(opener) <= set(params):
            problems.append(f"{where}: opener {opener!r} starts with a value or names an unknown detail")
    check_text(where, openers, problems)
    for name, detail in params.items():
        spec = detail["value"]
        for pool in pool_names(spec):
            if len(bank.pools.get(pool, {}).get(split, [])) < 2:
                problems.append(f"{where}.{name}: pool {pool} has fewer than two entries for {split}")
        check_text(f"{where}.{name}", [*detail.get("say", []), *detail.get("state", [])], problems)
        for state in detail.get("state", []):
            if not placeholders(state) or not state[0].isupper() or state[-1] != ".":
                problems.append(f"{where}.{name}: the statement {state!r} must be a full sentence that holds {{v}}")
        if spec["type"] == "enum":
            check_text(f"{where}.{name}", [form for forms in spec["forms"].values() for form in forms], problems)
        if name.startswith("on_"):
            problems.append(f"{where}.{name}: a name that starts with on_ reads as the {{on_v}} form of another")
        if spec["type"] == "context":
            continue
        says = detail.get("say", [])
        in_every_opener = all(name in placeholders(o) for o in openers)
        if not in_every_opener and not any(not say[0].isupper() for say in says):
            problems.append(f"{where}.{name}: needs a phrase that continues a sentence, starting in lower case")
        for say in says:
            if (spec["type"] == "flag") == bool(placeholders(say)):
                problems.append(f"{where}.{name}: {say!r} must hold {{v}}, and a flag's phrase must not")
            if say[0].isupper() and say[-1] not in ".?":
                problems.append(f"{where}.{name}: the sentence {say!r} needs its end mark")
        if name in required and (spec["type"] == "flag" or not detail.get("ask")):
            problems.append(f"{where}.{name}: a required detail needs a value the user says and a question for it")


def check_bank(bank):
    problems = []
    check_text("common", [t for key in ("fillers", "connectors", "answers") for t in bank.common[key]], problems)
    for pool, by_split in bank.pools.items():
        check_text(f"pool {pool}", [item for items in by_split.values() for item in items], problems)
    for tool in bank.tools.values():
        if len(tool.phrases["openers"]) < 3:
            problems.append(f"{tool.name}: fewer than three openers")
        check_details(tool.name, tool.split, tool.params, tool.required, tool.phrases["openers"], bank, problems)
        if not any(not placeholders(o) for o in tool.phrases["openers"]):
            problems.append(f"{tool.name}: needs an opener that names no detail, for requests that leave details out")
        if not tool.askable():
            problems.append(f"{tool.name}: needs a required detail the user says")
    for domain in bank.domains.values():
        where = domain["domain"]
        members = [t for t in bank.tools.values() if t.domain == where]
        if len({t.split for t in members}) != 1:
            problems.append(f"{where}: its tools belong to more than one split")
            continue
        split = members[0].split
        if not domain.get("absent"):
            problems.append(f"{where}: no request that none of its tools can serve")
        for i, absent in enumerate(domain.get("absent", [])):
            check_details(
                f"{where}.absent[{i}]", split, absent.get("params", {}), (), absent["openers"], bank, problems
            )
        for chain in domain.get("chains", []):
            first, then = bank.tools.get(chain["first"]), bank.tools.get(chain["then"])
            label = f"{where}: chain {chain['first']} > {chain['then']}"
            if not first or not then or {first.domain, then.domain} != {where}:
                problems.append(f"{label} names a tool outside the domain")
                continue
            if first.confirm_first or then.confirm_first:
                problems.append(f"{label} holds a tool that asks before it acts")
            returns = first.phrases.get("returns", {})
            for result_field, param in chain["pass"].items():
                if result_field not in returns or param not in then.params:
                    problems.append(f"{label} passes {result_field} to {param}, and one of them does not exist")
            for param, source in chain.get("keep", {}).items():
                if param not in then.params or source not in first.required:
                    problems.append(f"{label} keeps {source} as {param}, and one of them is missing or optional")
            check_text(label, chain["link"], problems)
            for link in chain["link"]:
                if not placeholders(link) <= set(then.required) - set(chain["pass"].values()) - set(
                    chain.get("keep", {})
                ):
                    problems.append(f"{label}: link {link!r} may name only required details the user gives")
    for split in {t.split for t in bank.tools.values()}:
        if not any(bank.tools[c["first"]].split == split for d in bank.domains.values() for c in d.get("chains", [])):
            problems.append(f"{split}: no chain of two calls")
        if not bank.of_split(split, confirm_first=True) or not bank.of_split(split, confirm_first=False):
            problems.append(f"{split}: needs a tool that asks before it acts and one that does not")
    for tool in bank.tools.values():
        for name in tool.phrases.get("stand_ins", []):
            if name not in bank.tools:
                problems.append(f"{tool.name}: stand-in {name} is not a tool")
    return problems


def sample_call(tool, rng, scene, skip=()):
    values = {}
    for name, detail in tool.params.items():
        if name in skip:
            continue
        if name in tool.required or rng.random() < OPTIONAL_RATE:
            values[name] = sample_value(detail["value"], rng, scene)
    return Call(tool, values)


def with_slip(call, rng, scene, among):
    """The call with one hard value first said wrong and then fixed, at the generator's slip rate."""
    hard = [name for name in among if call.values[name].kind]
    if not hard or rng.random() >= SLIP_RATE:
        return call
    name = rng.choice(hard)
    slipped = sample_slip(call.tool.params[name]["value"], call.values[name], rng, scene)
    return dataclasses.replace(call, values={**call.values, name: slipped}) if slipped else call


def said_details(params, values):
    return [name for name in values if params[name]["value"]["type"] != "context"]


def phrase(openers, params, values, mention, rng, bank, tails_only=False):
    """One request for a call: (first sentence without its end mark, further sentences)."""
    mention = set(mention)
    fitting = [o for o in openers if placeholders(o) <= mention]
    opener = rng.choice(fitting)
    rest = sorted(name for name in mention if name not in placeholders(opener))
    rng.shuffle(rest)
    chosen = []
    for name in rest:
        says = params[name]["say"]
        chosen.append(named(rng.choice([s for s in says if not s[0].isupper()] if tails_only else says), name))
    # Phrases that lean on the opener ("for {v}") come before the ones set off by a comma, then whole sentences.
    first = opener + "".join(" " + say for say in chosen if not say[0].isupper() and not say.startswith(","))
    first += "".join(say for say in chosen if say.startswith(","))
    sentences = [say for say in chosen if say[0].isupper()]
    spoken_words = bank.common["spoken_words"]
    return fill(first, values, spoken_words), [fill(s, values, spoken_words) for s in sentences]


def end_mark(first):
    return "?" if first.written.lower().startswith(QUESTION_STARTS) else "."


def request(call, mention, rng, bank):
    first, sentences = phrase(call.tool.phrases["openers"], call.tool.params, call.values, mention, rng, bank)
    text = first.ended(end_mark(first))
    for sentence in sentences:
        text = text + " " + sentence
    return text


def with_filler(text, rng, bank):
    if rng.random() >= FILLER_RATE:
        return text
    return rng.choice(bank.common["fillers"]) + " " + text.lower_first()


def joined(texts, rng, bank):
    """Several requests in one turn, each after the first led in by a connector."""
    whole = texts[0]
    for text in texts[1:]:
        whole = whole + " " + rng.choice(bank.common["connectors"]) + " " + text.lower_first()
    return whole


def answer(call, name, rng, bank):
    """The user's reply to a question about one detail."""
    value, detail = call.values[name], call.tool.params[name]
    spoken_words = bank.common["spoken_words"]
    forms = [named(a, name) for a in bank.common["answers"]]
    forms += [named(s, name).lstrip(", ") for s in detail["say"] if not s[0].isupper()]
    text = fill(rng.choice(forms), {name: value}, spoken_words)
    # A reply that opens with a hard value keeps it as it was said, so the row's `said` still finds it.
    if not (text.written.startswith(value.written) and (value.exact_case or value.kind)):
        text = text.upper_first()
    return text.ended(".")


def stated(call, name, rng, bank):
    """One detail given ahead of the request, as a statement that stands by itself."""
    return fill(named(rng.choice(call.tool.params[name]["state"]), name), call.values, bank.common["spoken_words"])


def user(text):
    return {"role": "user", "written": text.written, "spoken": text.spoken}


def assistant(text):
    return {"role": "assistant", "text": text}


def hard_values(calls, said):
    """One entry per hard value the user said; `said` lists the (call, detail) pairs spoken in the turns."""
    found = []
    for i, call in enumerate(calls):
        for name, value in call.values.items():
            if value.kind and (i, name) in said:
                entry = {"call": i, "arg": name, "said": value.said or value.written, "kind": value.kind}
                if value.corrected:
                    entry["corrected"] = True
                found.append(entry)
    return found


def all_said(calls):
    return {(i, name) for i, call in enumerate(calls) for name in said_details(call.tool.params, call.values)}


def tool_call_answer(calls):
    return {"decision": "tool_call", "tool_calls": [c.as_json() for c in calls]}


def pick_tools(bank, split, count, rng):
    """Tools for one turn that asks for several things: often neighbours in a domain, sometimes the same tool twice."""
    free = bank.of_split(split, confirm_first=False)
    chosen = [rng.choice(free)]
    while len(chosen) < count:
        roll = rng.random()
        siblings = [t for t in free if t.domain == chosen[0].domain and t not in chosen]
        if roll < 0.5 and siblings:
            chosen.append(rng.choice(siblings))
        elif roll < 0.65:
            chosen.append(chosen[0])
        else:
            chosen.append(rng.choice([t for t in free if t not in chosen]))
    return chosen


def build_single(bank, split, rng, scene):
    call = sample_call(rng.choice(bank.of_split(split, confirm_first=False)), rng, scene)
    mention = said_details(call.tool.params, call.values)
    call = with_slip(call, rng, scene, mention)
    turns = [user(with_filler(request(call, mention, rng, bank), rng, bank))]
    return [call.tool], turns, tool_call_answer([call]), hard_values([call], all_said([call]))


def build_parallel(bank, split, rng, scene):
    calls = [sample_call(t, rng, scene) for t in pick_tools(bank, split, 2 if rng.random() < 0.8 else 3, rng)]
    texts = [request(c, said_details(c.tool.params, c.values), rng, bank) for c in calls]
    turns = [user(with_filler(joined(texts, rng, bank), rng, bank))]
    return [c.tool for c in calls], turns, tool_call_answer(calls), hard_values(calls, all_said(calls))


def asked_then_answered(call, rng, bank, rounds):
    """Turns in which the user leaves details out and gives each one when the assistant asks for it."""
    held_back = rng.sample(call.tool.askable(), rounds)
    mention = [n for n in said_details(call.tool.params, call.values) if n not in held_back]
    turns = [user(with_filler(request(call, mention, rng, bank), rng, bank))]
    for name in held_back:
        turns += [assistant(rng.choice(call.tool.params[name]["ask"])), user(answer(call, name, rng, bank))]
    return turns


def stated_then_requested(call, others, rng, bank):
    """Turns in which the user gives one detail first and asks afterwards; None if no detail can stand alone."""
    mention = said_details(call.tool.params, call.values)
    alone = [n for n in mention if call.tool.params[n].get("state")]
    if not alone:
        return None
    name = rng.choice(alone)
    texts = [request(call, [n for n in mention if n != name], rng, bank)]
    texts += [request(c, said_details(c.tool.params, c.values), rng, bank) for c in others]
    return [
        user(stated(call, name, rng, bank)),
        assistant(rng.choice(bank.common["acks"])),
        user(joined(texts, rng, bank)),
    ]


def build_multi_single(bank, split, rng, scene):
    roll = rng.random()
    if roll < 0.3:
        call = sample_call(rng.choice(bank.of_split(split, confirm_first=True)), rng, scene)
        asks = call.tool.phrases.get("confirm_ask", []) + bank.common["confirm_asks"]
        turns = [
            user(with_filler(request(call, said_details(call.tool.params, call.values), rng, bank), rng, bank)),
            assistant(rng.choice(asks)),
            user(as_text(scene.pick("yes", rng))),
        ]
    else:
        call = sample_call(rng.choice(bank.of_split(split, confirm_first=False)), rng, scene)
        turns = stated_then_requested(call, [], rng, bank) if roll < 0.55 else None
        if turns is None:
            rounds = 2 if len(call.tool.askable()) > 1 and rng.random() < 0.25 else 1
            turns = asked_then_answered(call, rng, bank, rounds)
    return [call.tool], turns, tool_call_answer([call]), hard_values([call], all_said([call]))


def build_multi_parallel(bank, split, rng, scene):
    calls = [sample_call(t, rng, scene) for t in pick_tools(bank, split, 2, rng)]
    first, second = calls
    turns = stated_then_requested(first, [second], rng, bank) if rng.random() < 0.5 else None
    if turns is None:
        turns = asked_then_answered(first, rng, bank, 1)
        more = request(second, said_details(second.tool.params, second.values), rng, bank)
        turns[-1] = user(joined([as_text_of(turns[-1]), more], rng, bank))
    return [c.tool for c in calls], turns, tool_call_answer(calls), hard_values(calls, all_said(calls))


def as_text_of(turn):
    return Text(turn["written"], turn["spoken"])


def build_sequential(bank, split, rng, scene):
    chains = [c for d in bank.domains.values() for c in d.get("chains", []) if bank.tools[c["first"]].split == split]
    chain = rng.choice(chains)
    first = sample_call(bank.tools[chain["first"]], rng, scene)
    passed, kept = set(chain["pass"].values()), chain.get("keep", {})
    then = sample_call(bank.tools[chain["then"]], rng, scene, skip=passed | set(kept))
    result = {field: sample_value(spec, rng, scene) for field, spec in first.tool.phrases["returns"].items()}
    head, _ = phrase(
        first.tool.phrases["openers"], first.tool.params, first.values,
        said_details(first.tool.params, first.values), rng, bank, tails_only=True,
    )  # fmt: skip
    link = rng.choice(chain["link"])
    mention = [n for n in said_details(then.tool.params, then.values) if n not in placeholders(link)]
    carried = {param: first.values[source] for param, source in kept.items()}
    tail, _ = phrase(
        [link], then.tool.params, then.values, set(mention) | placeholders(link), rng, bank, tails_only=True
    )
    text = (head + (tail if tail.written.startswith(",") else " " + tail)).ended(end_mark(head))
    passed_on = {param: result[field] for field, param in chain["pass"].items()}
    then = Call(then.tool, {**then.values, **carried, **passed_on})
    turns = [
        user(with_filler(text, rng, bank)),
        {"role": "assistant", "tool_calls": [first.as_json()]},
        {"role": "tool", "name": first.tool.name, "result": {field: value.arg for field, value in result.items()}},
    ]
    said = {(0, name) for name in said_details(then.tool.params, then.values) if name not in passed}
    return [first.tool, then.tool], turns, tool_call_answer([then]), hard_values([then], said)


def build_clarify(bank, split, rng, scene):
    tool = rng.choice([t for t in bank.of_split(split) if t.askable()])
    count = 2 if len(tool.askable()) > 1 and rng.random() < 0.2 else 1
    missing = rng.sample(tool.askable(), count)
    call = sample_call(tool, rng, scene, skip=missing)
    turns = [user(with_filler(request(call, said_details(tool.params, call.values), rng, bank), rng, bank))]
    known = {"decision": "clarify", "tool": tool.name, "missing": [p for p in tool.required if p in missing]}
    return [tool], turns, known, []


def build_confirm(bank, split, rng, scene):
    call = sample_call(rng.choice(bank.of_split(split, confirm_first=True)), rng, scene)
    mention = said_details(call.tool.params, call.values)
    call = with_slip(call, rng, scene, mention)
    turns = [user(with_filler(request(call, mention, rng, bank), rng, bank))]
    known = {"decision": "confirm", "pending_calls": [call.as_json()]}
    return [call.tool], turns, known, hard_values([call], all_said([call]))


def build_no_tool(bank, split, rng, scene):
    """A request no offered tool serves: one the domain has no tool for, or one whose own tool is held back."""
    low, _ = OFFERED_TOOLS[split]
    if low < len(bank.of_split(split)) and rng.random() < 0.5:
        tool = rng.choice(bank.of_split(split))
        call = sample_call(tool, rng, scene)
        text = request(call, said_details(tool.params, call.values), rng, bank)
        gone = [tool, *(bank.tools[name] for name in tool.phrases.get("stand_ins", []))]
        return [], [user(with_filler(text, rng, bank))], {"decision": "no_tool"}, [], gone
    domain = rng.choice(
        sorted(d["domain"] for d in bank.domains.values() if bank.tools[next(iter(d["tools"]))].split == split)
    )
    absent = rng.choice(bank.domains[domain]["absent"])
    params = absent.get("params", {})
    values = {name: sample_value(detail["value"], rng, scene) for name, detail in params.items()}
    first, sentences = phrase(absent["openers"], params, values, values, rng, bank)
    text = first.ended(end_mark(first))
    for sentence in sentences:
        text = text + " " + sentence
    near = [t for t in bank.of_split(split) if t.domain == domain]
    return near[:1], [user(with_filler(text, rng, bank))], {"decision": "no_tool"}, [], []


BUILDERS = {
    "single_turn_single_call": build_single,
    "single_turn_parallel_calls": build_parallel,
    "multi_turn_single_call": build_multi_single,
    "multi_turn_parallel_calls": build_multi_parallel,
    "sequential_dependent_calls": build_sequential,
    "clarification_required": build_clarify,
    "confirmation_required": build_confirm,
    "no_applicable_tool": build_no_tool,
}


def offer(bank, split, needed, rng, held_back=(), shown=True):
    """The tools a request shows: the ones it needs, their look-alikes from the same domain, then others.

    `held_back` tools are left out, and with `shown` false the needed tools only name the domain to draw from.
    """
    pool = [t for t in bank.of_split(split) if t not in held_back]
    low, high = OFFERED_TOOLS[split]
    size = min(len(pool), rng.randint(low, high))
    chosen = list(dict.fromkeys(needed)) if shown else []
    domains = {t.domain for t in [*needed, *held_back[:1]]}
    siblings = [t for t in pool if t.domain in domains and t not in chosen]
    others = [t for t in pool if t.domain not in domains]
    rng.shuffle(siblings)
    rng.shuffle(others)
    chosen = (chosen + siblings + others)[: max(size, len(chosen))]
    rng.shuffle(chosen)
    return [t.name for t in chosen]


def make_scene(bank, split, rng):
    timezone, locale, currency = rng.choice(PLACES)
    day = FIRST_DAY + datetime.timedelta(days=rng.randrange(365))
    now = datetime.datetime.combine(day, datetime.time(rng.randint(6, 22), 5 * rng.randrange(12)))
    return Scene(now, timezone, locale, currency, split, bank.pools)


def make_row(bank, row_id, split, category, rng):
    scene = make_scene(bank, split, rng)
    built = BUILDERS[category](bank, split, rng, scene)
    needed, turns, known, hard = built[:4]
    held_back = built[4] if len(built) > 4 else []
    shown = category != "no_applicable_tool"
    return {
        "id": row_id,
        "split": split,
        "category": category,
        "context": {
            "datetime": scene.now.isoformat(),
            "timezone": scene.timezone,
            "locale": scene.locale,
            "currency": scene.currency,
        },
        "tools": offer(bank, split, needed, rng, held_back, shown),
        "turns": turns,
        "known_answer": known,
        "hard_values": hard,
    }


def share_out(count, mix, rng):
    """`count` categories in the mix's exact proportions, the leftover going to the largest fractions, in random order."""
    total = sum(mix.values())
    exact = {category: count * weight / total for category, weight in mix.items()}
    quota = {category: int(share) for category, share in exact.items()}
    by_fraction = sorted(mix, key=lambda category: exact[category] - quota[category], reverse=True)
    for category in by_fraction[: count - sum(quota.values())]:
        quota[category] += 1
    categories = [category for category, n in quota.items() for _ in range(n)]
    rng.shuffle(categories)
    return categories


def generate(bank, batch, seed, counts, mix):
    rows, seen, number = [], set(), 0
    for split in SPLITS:
        categories = share_out(counts.get(split, 0), mix, random.Random(f"{seed}:{split}"))
        for index, category in enumerate(categories):
            number += 1
            for attempt in range(50):
                rng = random.Random(f"{seed}:{split}:{index}:{attempt}")
                row = make_row(bank, f"{batch}-{number:06d}", split, category, rng)
                key = " ".join(t["written"] for t in row["turns"] if t["role"] == "user")
                if key not in seen:
                    break
            else:
                sys.exit(
                    f"{split} row {index}: 50 tries gave only requests already made; the phrase bank is too small"
                )
            seen.add(key)
            rows.append(row)
    return rows


def parse_mix(text):
    if not text:
        return CATEGORY_MIX
    mix = {}
    for part in text.split(","):
        category, _, weight = part.partition("=")
        if category not in CATEGORY_MIX:
            sys.exit(f"--mix: unknown category {category!r}; choose from {', '.join(CATEGORY_MIX)}")
        mix[category] = float(weight or 1)
    return mix


def main():
    here = pathlib.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=here.parent / "data", help="folder holding tools.json and phrases/")
    parser.add_argument("--check", action="store_true", help="check the library and the phrase bank, then stop")
    parser.add_argument("--batch", help="batch name, the first part of every row id, such as b001")
    parser.add_argument("--seed", type=int, default=1)
    for split in SPLITS:
        parser.add_argument(f"--{split}", type=int, default=0, help=f"number of {split} requests")
    parser.add_argument("--mix", help="category=weight pairs separated by commas; default is AudioFC's mix")
    parser.add_argument("--out", help="file the rows are written to; an existing file is refused")
    parser.add_argument("--manifest", help="file that gets one line describing this batch")
    args = parser.parse_args()

    bank = load_bank(args.data)
    if args.check:
        chains = sum(len(d.get("chains", [])) for d in bank.domains.values())
        sys.stdout.write(f"{len(bank.tools)} tools in {len(bank.domains)} domains, {chains} chains: no problems\n")
        return
    if not args.batch or not args.out:
        parser.error("--batch and --out are required")
    out = pathlib.Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists. A published batch never changes: write a new batch under a new name.")
    counts = {split: getattr(args, split) for split in SPLITS}
    mix = parse_mix(args.mix)
    rows = generate(bank, args.batch, args.seed, counts, mix)
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    out.write_text(body)
    line = {
        "batch": args.batch,
        "file": out.name,
        "rows": len(rows),
        "counts": {s: n for s, n in counts.items() if n},
        "seed": args.seed,
        "mix": mix,
        "generator_version": GENERATOR_VERSION,
        "data_sha256": bank.digest,
        "rows_sha256": hashlib.sha256(body.encode()).hexdigest(),
    }
    if args.manifest:
        with open(args.manifest, "a") as f:
            f.write(json.dumps(line) + "\n")
    sys.stdout.write(json.dumps(line, indent=2) + "\n")


if __name__ == "__main__":
    main()
