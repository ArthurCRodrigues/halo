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
import difflib
import hashlib
import json
import pathlib
import random
import re
import sys

from request_values import Scene, example_values, pool_names, sample_slip, sample_value, split_of

GENERATOR_VERSION = 9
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
# A clip may last 30 seconds. A slow voice says about two words a second, so a turn holds this many words at most.
MAX_TURN_WORDS = 60
# AudioFC's server takes at most three clips in one prompt, so a request has at most three spoken turns.
MAX_USER_TURNS = 3
# How often a row is worded again before its tools are drawn again, and how many draws of tools it gets.
TRIES_PER_TOOLS = 25
DRAWS_OF_TOOLS = 8
FILLER_RATE = 0.2
LEAD_IN_RATE = 0.08
HESITATION_RATE = 0.15
RESTART_RATE = 0.07
ASIDE_RATE = 0.2
DECOY_RATE = 0.2
# How often a decoy uses a stock frame of the split instead of its detail's own sentence, and how often a sentence
# follows a decoy that would otherwise end the turn. Without them the unwanted value was the last sentence of its
# turn 508 times in 510, opening with "Not" 434 times: a model could learn to drop the last sentence without listening.
DECOY_FRAME_RATE = 0.35
CLOSER_RATE = 0.5
# How often a request after a detail given in an earlier turn points back to it, so that it cannot read as a request
# that leaves the detail out.
REFER_BACK_RATE = 0.75
# How often the detail given in an earlier turn belongs to another domain, and the request after it gives all its own
# details. Without these rows every stated detail was used, so a model could learn to copy it without listening.
UNRELATED_FACT_RATE = 0.25
# A pause that searches for a value ("now where did I put it") fits only a value one reads or remembers.
LOOKUP_KINDS = {"code", "digits", "phone", "email"}
LOOKUP_RATE = 0.4
# What a training request gets more of than a development or fresh one, which are drawn as before. Each rate
# answers a failure of the first trained model: it asked for one missing detail where two were missing, and its
# score fell with the length of the request.
TRAIN_ASIDE_RATE = 0.35
TRAIN_TWO_REQUESTS_RATE = 0.65
TRAIN_MISSING_DETAILS = (0.5, 0.38, 0.12)
TRAIN_REPLY_LEAD_RATE = 0.35
# Where a split's requests say for themselves which tools ask before they act: how often a tool the request does
# not call is told to, how often the tool of a request that lacks a detail is, and where the sentence stands.
OTHER_TOOL_ASKS_RATE = 0.15
MISSING_DETAIL_ASKS_RATE = 0.3
RULE_PLACES = ("start", "middle", "end", "end")
READING_TOOLS = ("find_", "get_", "check_")
# Wording every domain shares, written once per split so that no piece of it is in two splits.
WORDING_POOLS = (
    "fillers", "lead_ins", "connectors", "answers", "acks", "confirm_asks", "yes", "corrections", "hesitations",
    "lookups", "restarts", "asides", "spelling_words", "decoy_frames", "refer_backs", "refusals", "joined_names",
)  # fmt: skip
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
    "can ", "could ", "would ", "will ", "what", "where", "when ", "which ", "who ", "how ", "is ", "are ",
    "do you ", "do i ", "does ", "may ",
)  # fmt: skip
# An opener that starts like this states a need. A second request cannot follow it with "and".
STATEMENT_STARTS = ("i ", "i'", "my ", "we ", "we'", "there", "the ", "one ", "a ", "an ")
SPOKEN_FORBIDDEN = re.compile(r"[0-9@+$€£#%&/=_]")
PLACEHOLDER = re.compile(r"\{(on_)?(\w+)\}")
DOUBLED = re.compile(r"\b(double|triple) (oh|zero|one|two|three|four|five|six|seven|eight|nine)\b")
SPELLED_OUT = re.compile(r"\b[A-Z] as in ")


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
        if self.written.startswith(("I ", "I'", "I,")):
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
    order: tuple
    """The schema's parameters in its own order, which a call's arguments follow."""
    description: str = ""
    examples: frozenset = frozenset()
    """The values the tool's description shows as examples, which a training answer never holds."""

    @property
    def reads(self):
        """Whether the tool only looks something up, so that no description tells it to ask first."""
        return bool(self.phrases.get("returns")) or self.name.startswith(READING_TOOLS)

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
        arguments = {name: self.values[name].arg for name in self.tool.order if name in self.values}
        return {"name": self.tool.name, "arguments": arguments}


@dataclasses.dataclass(frozen=True)
class Bank:
    tools: dict
    domains: dict
    common: dict
    pools: dict
    digest: str
    rules: dict = dataclasses.field(default_factory=dict)
    """The library's `confirm_rules`: the sentence each split's descriptions end with, and for a split whose
    requests say for themselves which tools ask first, the sentences they draw from."""

    def of_split(self, split, confirm_first=None):
        return [
            t for t in self.tools.values()
            if t.split == split and confirm_first in (None, t.confirm_first)
        ]  # fmt: skip

    def per_request(self, split):
        """Whether a request of the split says in its own descriptions which tools ask before they act."""
        return split in self.rules.get("per_request", {})

    def acting(self, split):
        """The tools a request can call outright."""
        return self.of_split(split) if self.per_request(split) else self.of_split(split, confirm_first=False)

    def asking(self, split):
        """The tools a request can be made to ask before: any that acts where the request says so itself."""
        if self.per_request(split):
            return [t for t in self.of_split(split) if not t.reads]
        return self.of_split(split, confirm_first=True)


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
            phrases, tuple(fn["parameters"]["properties"]), fn["description"], frozenset(example_values(fn)),
        )  # fmt: skip
    problems += [f"{name}: phrased but not in tools.json" for name in phrased if name not in tools]
    pools = {
        name: items if isinstance(items, dict) else {s: [i for i in items if split_of(name, i) == s] for s in SPLITS}
        for name, items in {**common["pools"], **common["wording"]}.items()
    }
    bank = Bank(tools, domains, common, pools, digest, library.get("confirm_rules", {}))
    problems += check_bank(bank)
    if problems:
        sys.exit("\n".join(["The tool library and the phrase bank disagree:", *sorted(problems)]))
    return bank


def check_text(where, texts, problems):
    for text in texts:
        if SPOKEN_FORBIDDEN.search(PLACEHOLDER.sub("", text)):
            problems.append(f"{where}: a digit or symbol in {text!r} would be read aloud unpredictably")


def is_sentence(text):
    return text[0].isupper() and text[-1] in ".?"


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
        if "with" in detail and detail["with"] not in required:
            problems.append(f"{where}.{name}: goes with {detail['with']}, which is not a required detail of the tool")
        check_text(f"{where}.{name}", detail.get("decoy", []), problems)
        for decoy in detail.get("decoy", []):
            if "w" not in placeholders(decoy) or not is_sentence(decoy):
                problems.append(f"{where}.{name}: {decoy!r} must be a full sentence that holds the wrong value {{w}}")


def check_pools(bank, problems):
    """Every pool reads aloud predictably, and no entry of any pool belongs to two splits."""
    owner = {}
    for pool, by_split in bank.pools.items():
        check_text(f"pool {pool}", [item for items in by_split.values() for item in items], problems)
        for split, items in by_split.items():
            for item in items:
                key = " ".join(re.findall(r"[a-z']+", PLACEHOLDER.sub("", item).lower()))
                if key and owner.setdefault(key, (split, pool))[0] != split:
                    problems.append(f"pool {pool}: {item!r} is in {split} and in {owner[key][0]} ({owner[key][1]})")
    for pool in WORDING_POOLS:
        by_split = bank.pools.get(pool, {})
        for split in SPLITS:
            if len(by_split.get(split, [])) < 3:
                problems.append(f"wording {pool}: fewer than three entries for {split}")
    for split in SPLITS:
        said = {word[0].upper() for word in bank.pools.get("spelling_words", {}).get(split, [])}
        if said != set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
            problems.append(f"wording spelling_words: {split} needs exactly one word for every letter")
    for pool in ("answers",):
        for items in bank.pools.get(pool, {}).values():
            problems += [
                f"wording {pool}: {item!r} must hold {{v}}" for item in items if "v" not in placeholders(item)
            ]
    for pool in ("lead_ins", "asides", "acks", "confirm_asks", "yes", "refer_backs", "refusals"):
        for items in bank.pools.get(pool, {}).values():
            problems += [
                f"wording {pool}: {item!r} must be a full sentence" for item in items if not is_sentence(item)
            ]
    for items in bank.pools.get("decoy_frames", {}).values():
        problems += [
            f"wording decoy_frames: {item!r} must be a full sentence that holds the wrong value {{w}}"
            for item in items
            if placeholders(item) != {"w"} or not is_sentence(item) or item.startswith("{")
        ]


def check_split_wording(bank, problems):
    """No phrase is worded the same for tools of two splits, unless it is too short to be anyone's own.

    Short means: fewer than four words when it holds no value ("Which day?"), one word beside the value when it
    is a sentence ("It's {v}."), and two when it is part of one (", {v} items").
    """
    worded = []
    for tool in bank.tools.values():
        texts = [*tool.phrases["openers"], *tool.phrases.get("asides", []), *tool.phrases.get("confirm_ask", [])]
        for detail in tool.params.values():
            texts += [text for key in ("say", "state", "ask", "decoy") for text in detail.get(key, [])]
            texts += [form for forms in detail["value"].get("forms", {}).values() for form in forms]
        worded += [(tool.split, tool.name, text) for text in texts]
    for domain in bank.domains.values():
        split = bank.tools[next(iter(domain["tools"]))].split
        texts = [text for chain in domain.get("chains", []) for text in chain["link"]]
        texts += [text for absent in domain.get("absent", []) for text in absent["openers"]]
        worded += [(split, domain["domain"], text) for text in texts]
    uses = {}
    for split, where, text in worded:
        literal = len(re.findall(r"[a-z']+", PLACEHOLDER.sub(" ", text).lower()))
        own = literal >= (4 if not placeholders(text) else 2 if is_sentence(text) else 3)
        key = " ".join(re.findall(r"[a-z']+|\{\}", PLACEHOLDER.sub("{}", text).lower()))
        uses.setdefault(key, []).append((split, where, text, own))
    for found in uses.values():
        # A phrase that is short as part of a sentence still counts when another split says it as a whole one.
        if len({split for split, _, _, _ in found}) > 1 and any(own for _, _, _, own in found):
            places = ", ".join(f"{where} ({split})" for split, where, _, _ in found)
            problems.append(f"{found[0][2]!r} is worded the same in two splits: {places}")


def check_bank(bank):
    problems = []
    check_pools(bank, problems)
    check_split_wording(bank, problems)
    for tool in bank.tools.values():
        if len(tool.phrases["openers"]) < 3:
            problems.append(f"{tool.name}: fewer than three openers")
        check_details(tool.name, tool.split, tool.params, tool.required, tool.phrases["openers"], bank, problems)
        if not any(not placeholders(o) for o in tool.phrases["openers"]):
            problems.append(f"{tool.name}: needs an opener that names no detail, for requests that leave details out")
        if not tool.askable():
            problems.append(f"{tool.name}: needs a required detail the user says")
        asides = tool.phrases.get("asides", [])
        check_text(tool.name, [*asides, *tool.phrases.get("confirm_ask", [])], problems)
        for aside in asides:
            if placeholders(aside) or not is_sentence(aside):
                problems.append(f"{tool.name}: the aside {aside!r} must be a full sentence that names no detail")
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
    check_rules(bank, problems)
    return problems


def check_rules(bank, problems):
    """The sentences that tell a tool to ask first: one per split in the library, and none close to another split's."""
    library = bank.rules.get("library", {})
    for tool in bank.tools.values():
        if tool.description.endswith(library.get(tool.split, "\n")) != tool.confirm_first:
            problems.append(f"{tool.name}: its description and its confirm_first flag disagree")
    for split, sentences in bank.rules.get("per_request", {}).items():
        if len(set(sentences)) != len(sentences) or len(sentences) < 3:
            problems.append(f"confirm_rules: {split} needs three or more sentences, each once")
        for sentence in sentences:
            if not is_sentence(sentence):
                problems.append(f"confirm_rules: {sentence!r} must be a full sentence")
            for other, theirs in library.items():
                close = difflib.SequenceMatcher(None, sentence.lower(), theirs.lower()).ratio()
                if other != split and close >= 0.75:
                    problems.append(f"confirm_rules: {sentence!r} of {split} is close to the sentence of {other}")


def sample_call(tool, rng, scene, skip=()):
    values = {}
    for name, detail in tool.params.items():
        if name in skip:
            continue
        if name in tool.required or rng.random() < detail.get("rate", OPTIONAL_RATE):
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


def restarted(opener, rng, scene):
    """The opener begun twice, "Place a, sorry, place a hold on", at the restart rate."""
    words = PLACEHOLDER.split(opener, maxsplit=1)[0].split()
    if not words or rng.random() >= RESTART_RATE:
        return opener
    scene.wording.append("restart")
    begun = " ".join(words[: rng.randint(1, min(3, len(words)))]).rstrip(",")
    again = opener if opener.startswith(("I ", "I'")) else opener[:1].lower() + opener[1:]
    return f"{begun}, {scene.pick('restarts', rng)} {again}"


def pause_before(value, rng, scene):
    """A hesitation to say before the value; one that searches for it only before a value one reads or remembers.

    "The account is, now where did I put it, 1034" is said; "ring at, now where did I put it, 2:13" is not.
    """
    if value.kind in LOOKUP_KINDS and rng.random() < LOOKUP_RATE:
        return scene.pick("lookups", rng)
    return scene.pick("hesitations", rng)


def hesitant(templates, values, rng, scene):
    """The sentences with a pause such as ", um," set before a value one has to recall, at the hesitation rate.

    A number, a code, a date or a name is recalled; "dog" or "in the morning" is not.
    """
    spots = [
        (i, m.start(), m.group(2))
        for i, template in enumerate(templates)
        for m in PLACEHOLDER.finditer(template)
        if values[m.group(2)].kind or values[m.group(2)].exact_case
    ]
    if not spots or rng.random() >= HESITATION_RATE:
        return templates
    scene.wording.append("hesitation")
    i, at, name = rng.choice(spots)
    before = templates[i][:at].rstrip().rstrip(",")
    paused = f"{before}, {pause_before(values[name], rng, scene)}, {templates[i][at:]}"
    return [paused if j == i else template for j, template in enumerate(templates)]


def spelled_after(value):
    """Whether the value brings its own spelling, as in "Okafor, O-K-A-F-O-R", so that it has to end its clause."""
    return value.said is not None and value.written != value.said


def ends_with_value(template):
    return template.rstrip(".?").endswith("}")


def phrase(openers, params, values, mention, rng, bank, scene, goes_on=False, short=False):
    """One request for a call: (first sentence without its end mark, further sentences, whether it is a question).

    With `goes_on` the first sentence is all there is and more words follow it, so it is a command where the
    tool has one, it is not begun twice, and every detail leans on it. With `short` every detail leans on it too.
    """
    mention = set(mention)
    fitting = [o for o in openers if placeholders(o) <= mention]
    if goes_on:
        fitting = [o for o in fitting if not o.lower().startswith((*QUESTION_STARTS, *STATEMENT_STARTS))] or fitting
    fitting = [o for o in fitting if not any(spelled_after(values[n]) for n in placeholders(o))] or fitting
    opener = rng.choice(fitting)
    question = opener.endswith("?") or opener.lower().startswith(QUESTION_STARTS)
    rest = sorted(name for name in mention if name not in placeholders(opener))
    rng.shuffle(rest)
    chosen = []
    for name in rest:
        says = [s for s in params[name]["say"] if not s[0].isupper()] if goes_on or short else params[name]["say"]
        if spelled_after(values[name]):
            says = [s for s in says if ends_with_value(s)] or says
        chosen.append(named(rng.choice(says), name))
    # Phrases that lean on the opener ("for {v}") come before the ones set off by a comma, then whole sentences.
    first = opener.rstrip("?") if goes_on else restarted(opener.rstrip("?"), rng, scene)
    first += "".join(" " + say for say in chosen if not say[0].isupper() and not say.startswith(","))
    first += "".join(say for say in chosen if say.startswith(","))
    first, *sentences = hesitant([first, *(say for say in chosen if say[0].isupper())], values, rng, scene)
    spoken_words = bank.common["spoken_words"]
    return fill(first, values, spoken_words), [fill(s, values, spoken_words) for s in sentences], question


def aside(tool, rng, bank, scene):
    """A sentence that gives no detail, from the tool's own or from the split's, at the aside rate; else None."""
    if rng.random() >= (TRAIN_ASIDE_RATE if scene.train else ASIDE_RATE):
        return None
    own = tool.phrases.get("asides", []) if tool else []
    text = rng.choice(own) if own and rng.random() < 0.7 else scene.pick("asides", rng)
    if text in scene.asides:
        return None
    scene.asides.add(text)
    scene.wording.append("aside")
    return fill(text, {}, bank.common["spoken_words"])


def decoy(call, mention, rng, bank, scene):
    """A sentence that names a value the user does not want for one detail, at the decoy rate; else None."""
    able = [n for n in sorted(mention) if call.tool.params[n].get("decoy") and not call.values[n].corrected]
    if not able or rng.random() >= DECOY_RATE:
        return None
    name = rng.choice(able)
    detail, wanted = call.tool.params[name], call.values[name]
    for _ in range(20):
        wrong = sample_value(detail["value"], rng, scene)
        # A value that brings its spelling is the one the user wants heard right, so the unwanted one is said plain.
        # "Not the 8th" beside a wanted 8th of another month would refuse the day the user asked for.
        same_day = wanted.kind == "date" and wrong.arg[8:] == wanted.arg[8:]
        if wrong.arg != wanted.arg and wrong.written != wanted.written and not spelled_after(wrong) and not same_day:
            break
    else:
        return None
    scene.wording.append("decoy")
    scene.decoys.append({"tool": call.tool.name, "arg": name, "said": wrong.said or wrong.written, "value": wrong.arg})
    # A stock frame suits a number, a code, a date or a name; "Don't use electricity" does not suit a kind of bill,
    # and "Leave out 10 reais" after an amount can be heard as a sum to take off.
    if (wrong.kind not in (None, "amount") or wrong.exact_case) and rng.random() < DECOY_FRAME_RATE:
        template = scene.pick("decoy_frames", rng)
    else:
        template = named(rng.choice(detail["decoy"]), name)
    return fill(template, {**call.values, "w": wrong}, bank.common["spoken_words"])


def closer(rng, bank, scene):
    """A sentence of the split's asides, said after everything asked; None if the request said them all."""
    unsaid = [text for text in scene.pools["asides"][scene.split] if text not in scene.asides]
    if not unsaid:
        return None
    text = rng.choice(unsaid)
    scene.asides.add(text)
    scene.wording.append("aside")
    return fill(text, {}, bank.common["spoken_words"])


def request(call, mention, rng, bank, scene, alone=False):
    """One call asked for in words.

    `alone` says the conversation asks for nothing else. Then a decoy can follow. Otherwise the request is kept
    short, with no aside and each detail leaning on the first sentence: two requests in one breath are terse,
    and a turn has to fit in a clip.
    """
    first, sentences, question = phrase(
        call.tool.phrases["openers"], call.tool.params, call.values, mention, rng, bank, scene, short=not alone
    )
    extra = aside(call.tool, rng, bank, scene) if alone else None
    if extra:
        sentences.insert(rng.randint(0, len(sentences)), extra)
    wrong = decoy(call, mention, rng, bank, scene) if alone else None
    if wrong:
        # The unwanted value goes anywhere after the request, and often something follows it.
        at = rng.randint(0, len(sentences))
        sentences.insert(at, wrong)
        last = closer(rng, bank, scene) if at == len(sentences) - 1 and rng.random() < CLOSER_RATE else None
        if last:
            sentences.append(last)
    text = first.ended("?" if question else ".")
    for sentence in sentences:
        text = text + " " + sentence
    return text


def opened(text, rng, scene):
    """The turn as it starts: sometimes after a filler word, sometimes after a sentence that leads in."""
    roll = rng.random()
    if roll < FILLER_RATE:
        scene.wording.append("filler")
        return scene.pick("fillers", rng) + " " + text.lower_first()
    if roll < FILLER_RATE + LEAD_IN_RATE:
        scene.wording.append("lead_in")
        return scene.pick("lead_ins", rng) + " " + text
    return text


def joined(texts, rng, scene):
    """Several requests in one turn, each after the first led in by a connector."""
    whole = texts[0]
    for text in texts[1:]:
        whole = whole + " " + scene.pick("connectors", rng) + " " + text.lower_first()
    return whole


def answer(call, name, rng, bank, scene):
    """The user's reply to a question about one detail: the bare value, a stock form or one of the detail's own.

    A detail marked `own_answers` reads wrong in the stock forms, as "It should be I lost the phone" would.
    """
    value, detail = call.values[name], call.tool.params[name]
    roll = rng.random()
    if roll < 0.3:
        form = "{v}"
    elif roll < 0.6 and not detail.get("own_answers"):
        form = scene.pick("answers", rng)
    else:
        form = rng.choice([s for s in detail["say"] if not s[0].isupper()]).lstrip(", ")
    text = fill(named(form, name), {name: value}, bank.common["spoken_words"])
    # A reply that opens with a hard value keeps it as it was said, so the row's `said` still finds it.
    keeps_case = text.written.startswith(value.written) and (value.exact_case or bool(value.kind))
    if rng.random() < HESITATION_RATE:
        scene.wording.append("hesitation")
        pause = as_text(pause_before(value, rng, scene)).upper_first()
        return (pause + ", " + (text if keeps_case else text.lower_first())).ended(".")
    return (text if keeps_case else text.upper_first()).ended(".")


def stated(call, name, rng, bank):
    """One detail given ahead of the request, as a statement that stands by itself."""
    states = call.tool.params[name]["state"]
    if spelled_after(call.values[name]):
        states = [s for s in states if ends_with_value(s)] or states
    return fill(named(rng.choice(states), name), call.values, bank.common["spoken_words"])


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


def ask_first(tool, rng, scene, bank):
    """Have the request's description of the tool tell it to ask before it acts, where requests say so themselves."""
    if bank.per_request(scene.split):
        scene.asks_first[tool.name] = (rng.choice(bank.rules["per_request"][scene.split]), rng.choice(RULE_PLACES))


def described(tool, scene, bank):
    """The tool's description as this request shows it: with the sentence that tells it to ask first, or without."""
    base = tool.description.removesuffix(bank.rules["library"][tool.split]).rstrip()
    if tool.name not in scene.asks_first:
        return base
    rule, place = scene.asks_first[tool.name]
    first, _, rest = base.partition(". ")
    if place == "middle" and rest:
        return f"{first}. {rule} {rest}"
    # A description of one sentence has no middle: the sentence opens it, as it does most often on AudioFC's tools.
    if place in ("start", "middle"):
        return f"{rule} {base}"
    return f"{base} {rule}"


def pick_tools(bank, split, count, rng):
    """Tools for one turn that asks for several things: often neighbours in a domain, sometimes the same tool twice."""
    free = bank.acting(split)
    chosen = [rng.choice(free)]
    while len(chosen) < count:
        roll = rng.random()
        siblings = [t for t in free if t.domain == chosen[0].domain and t not in chosen]
        if roll < 0.5 and siblings:
            chosen.append(rng.choice(siblings))
        elif roll < 0.65 and not chosen[0].phrases.get("once"):
            chosen.append(chosen[0])
        else:
            chosen.append(rng.choice([t for t in free if t not in chosen]))
    return chosen


def clashes(call, earlier):
    """Whether the call repeats a name another call of the turn holds, or a required value of the same tool.

    "Find the payee Landlord, and rename payee PY-60620 to Landlord" leaves it open which is which, and two
    reminders for the same bill read as a correction.
    """

    def free(c, name):
        return c.tool.params[name]["value"]["type"] != "context" and not c.tool.params[name].get("one_per_user")

    def is_name(value):
        return value.exact_case and value.kind in (None, "spelled_name")

    taken = {v.arg for c in earlier for n, v in c.values.items() if free(c, n) and is_name(v)}
    if any(free(call, n) and is_name(v) and v.arg in taken for n, v in call.values.items()):
        return True
    same = [c for c in earlier if c.tool is call.tool]
    return any(
        n in c.values and n in call.values and c.values[n].arg == call.values[n].arg
        for c in same
        for n in call.tool.required
        if free(call, n)
    )


def distinct_calls(tools, rng, scene):
    """One call per tool, each drawn again while it clashes with an earlier one."""
    calls = []
    for tool in tools:
        for _ in range(20):
            call = sample_call(tool, rng, scene)
            if not clashes(call, calls):
                break
        calls.append(call)
    return calls


def as_one_user(calls):
    """The calls of one conversation, with a detail that is the user's own, such as a library card, drawn once.

    Two requests that each gave their own card number would leave it open which card the user holds.
    """
    own = {}
    for call in calls:
        for name in call.values:
            # The mark is true, or a name that several details share: the user's own email under each tool's name for it.
            if mark := call.tool.params[name].get("one_per_user"):
                call.values[name] = own.setdefault(name if mark is True else mark, call.values[name])
    return calls


def with_companions(tool, held_back):
    """The details with those that only make sense beside one of them: a time of day is left out with its day.

    "Book a repair first thing in the morning" with no day said would read as tomorrow.
    """
    return held_back + [n for n in tool.askable() if n not in held_back and tool.params[n].get("with") in held_back]


def build_single(bank, split, rng, scene, picker):
    call = sample_call(picker.choice(bank.acting(split)), rng, scene)
    mention = said_details(call.tool.params, call.values)
    call = with_slip(call, rng, scene, mention)
    turns = [user(opened(request(call, mention, rng, bank, scene, alone=True), rng, scene))]
    return [call.tool], turns, tool_call_answer([call]), hard_values([call], all_said([call]))


def build_parallel(bank, split, rng, scene, picker):
    count = 2 if picker.random() < (TRAIN_TWO_REQUESTS_RATE if split == "train" else 0.8) else 3
    calls = as_one_user(distinct_calls(pick_tools(bank, split, count, picker), rng, scene))
    texts = [request(c, said_details(c.tool.params, c.values), rng, bank, scene) for c in calls]
    turns = [user(opened(joined(texts, rng, scene), rng, scene))]
    return [c.tool for c in calls], turns, tool_call_answer(calls), hard_values(calls, all_said(calls))


def asked_then_answered(call, rng, bank, scene, rounds, alone):
    """Turns in which the user leaves details out and gives each one when the assistant asks for it."""
    held_back = with_companions(call.tool, rng.sample(call.tool.askable(), rounds))
    mention = [n for n in said_details(call.tool.params, call.values) if n not in held_back]
    turns = [user(opened(request(call, mention, rng, bank, scene, alone), rng, scene))]
    for name in held_back:
        turns += [assistant(rng.choice(call.tool.params[name]["ask"])), user(answer(call, name, rng, bank, scene))]
    return turns


def contact_kinds(detail):
    """Which of a phone number and an email address the detail can hold."""
    spec = detail["value"]
    return {option["type"] for option in spec.get("of", [spec])} & {"phone", "email"}


def unrelated_fact(calls, bank, rng, scene):
    """A detail the request after it does not use, said as a fact; None if there is none.

    Half come from the domain of the request, so that a fact cannot be told unrelated by its subject alone. None
    is about a detail a requested tool has. Left empty by the request, a careful listener would fill the detail
    with the fact. Given by the request, the user would have named two values for it and corrected neither.
    """
    domains = {c.tool.domain for c in calls}
    requested = {name for c in calls for name in c.tool.params}
    # In training a fact is never a phone number or an email address when a requested tool takes one: "I've just
    # changed my number to A" before "ring me on B" names two numbers as the user's own, whatever the details are called.
    taken = (
        {kind for c in calls for detail in c.tool.params.values() for kind in contact_kinds(detail)}
        if scene.train
        else set()
    )
    near = rng.random() < 0.5
    options = [
        (tool, name)
        for tool in bank.of_split(calls[0].tool.split)
        if (tool.domain in domains) == near
        for name, detail in tool.params.items()
        if detail.get("state") and name not in requested and not contact_kinds(detail) & taken
    ]
    if not options:
        return None
    tool, name = rng.choice(options)
    fact = sample_call(tool, rng, scene)
    if name not in fact.values:
        fact = Call(tool, {**fact.values, name: sample_value(tool.params[name]["value"], rng, scene)})
    return stated(fact, name, rng, bank)


def stated_then_requested(call, others, rng, bank, scene, stated_last=False):
    """Turns in which the user gives one detail first and asks afterwards; None if no detail can stand alone.

    At the unrelated-fact rate the first turn is about something else, and the request gives all its details.
    With `stated_last` the request that uses the detail comes after the others, without a pointer, which would
    then point at the wrong request. The detail is never one another requested tool has too: said ahead, it
    could then belong to either request.
    """
    mention = said_details(call.tool.params, call.values)
    shared = {name for other in others for name in other.tool.params}
    alone = [n for n in mention if call.tool.params[n].get("state") and n not in shared]
    if not alone:
        return None
    fact = unrelated_fact([call, *others], bank, rng, scene) if rng.random() < UNRELATED_FACT_RATE else None
    if fact:
        texts = [request(call, mention, rng, bank, scene, alone=not others)]
    else:
        name = rng.choice(alone)
        fact = stated(call, name, rng, bank)
        texts = [request(call, [n for n in mention if n != name], rng, bank, scene, alone=not others)]
        if not stated_last and rng.random() < REFER_BACK_RATE:
            scene.wording.append("refer_back")
            # The pointer opens the turn: put after the request, "that" would point at its last value.
            texts[0] = fill(scene.pick("refer_backs", rng), {}, bank.common["spoken_words"]) + " " + texts[0]
    rest = [request(c, said_details(c.tool.params, c.values), rng, bank, scene) for c in others]
    texts = [*rest, *texts] if stated_last else [*texts, *rest]
    return [user(fact), assistant(scene.pick("acks", rng)), user(joined(texts, rng, scene))]


def build_multi_single(bank, split, rng, scene, picker):
    roll = rng.random()
    if roll < 0.3:
        call = sample_call(picker.choice(bank.asking(split)), rng, scene)
        ask_first(call.tool, rng, scene, bank)
        asks = call.tool.phrases.get("confirm_ask", []) + scene.pools["confirm_asks"][split]
        mention = said_details(call.tool.params, call.values)
        turns = [
            user(opened(request(call, mention, rng, bank, scene, alone=True), rng, scene)),
            assistant(rng.choice(asks)),
            user(as_text(scene.pick("yes", rng))),
        ]
    else:
        call = sample_call(picker.choice(bank.acting(split)), rng, scene)
        turns = stated_then_requested(call, [], rng, bank, scene) if roll < 0.55 else None
        if turns is None:
            rounds = 2 if len(call.tool.askable()) > 1 and rng.random() < 0.25 else 1
            turns = asked_then_answered(call, rng, bank, scene, rounds, alone=True)
    return [call.tool], turns, tool_call_answer([call]), hard_values([call], all_said([call]))


def build_multi_parallel(bank, split, rng, scene, picker):
    calls = as_one_user(distinct_calls(pick_tools(bank, split, 2, picker), rng, scene))
    first, second = calls
    turns = None
    if rng.random() < 0.5:
        # The request that uses the detail given first is not always the first one asked.
        last = rng.random() < 0.5
        turns = stated_then_requested(first, [second], rng, bank, scene, stated_last=last)
        if turns and last:
            calls = [second, first]
    if turns is None:
        turns = asked_then_answered(first, rng, bank, scene, 1, alone=False)
        more = request(second, said_details(second.tool.params, second.values), rng, bank, scene)
        turns[-1] = user(joined([as_text_of(turns[-1]), more], rng, scene))
    return [c.tool for c in calls], turns, tool_call_answer(calls), hard_values(calls, all_said(calls))


def as_text_of(turn):
    return Text(turn["written"], turn["spoken"])


def build_sequential(bank, split, rng, scene, picker):
    chains = [c for d in bank.domains.values() for c in d.get("chains", []) if bank.tools[c["first"]].split == split]
    chain = picker.choice(chains)
    first = sample_call(bank.tools[chain["first"]], rng, scene)
    passed, kept = set(chain["pass"].values()), chain.get("keep", {})
    then = sample_call(bank.tools[chain["then"]], rng, scene, skip=passed | set(kept))
    result = {field: sample_value(spec, rng, scene) for field, spec in first.tool.phrases["returns"].items()}
    head, _, question = phrase(
        first.tool.phrases["openers"], first.tool.params, first.values,
        said_details(first.tool.params, first.values), rng, bank, scene, goes_on=True,
    )  # fmt: skip
    link = rng.choice(chain["link"])
    mention = [n for n in said_details(then.tool.params, then.values) if n not in placeholders(link)]
    carried = {param: first.values[source] for param, source in kept.items()}
    tail, _, _ = phrase(
        [link], then.tool.params, then.values, set(mention) | placeholders(link), rng, bank, scene, goes_on=True
    )
    text = (head + (tail if tail.written.startswith(",") else " " + tail)).ended("?" if question else ".")
    passed_on = {param: result[field] for field, param in chain["pass"].items()}
    then = Call(then.tool, {**then.values, **carried, **passed_on})
    turns = [
        user(opened(text, rng, scene)),
        {"role": "assistant", "tool_calls": [first.as_json()]},
        {"role": "tool", "name": first.tool.name, "result": {field: value.arg for field, value in result.items()}},
    ]
    said = {(0, name) for name in said_details(then.tool.params, then.values) if name not in passed}
    return [first.tool, then.tool], turns, tool_call_answer([then]), hard_values([then], said)


def build_clarify(bank, split, rng, scene, picker):
    tool = picker.choice([t for t in bank.of_split(split) if t.askable()])
    if scene.train:
        count = min(len(tool.askable()), rng.choices((1, 2, 3), TRAIN_MISSING_DETAILS)[0])
        # A missing detail comes before a go-ahead: the tool is sometimes one the description tells to ask first.
        if not tool.reads and rng.random() < MISSING_DETAIL_ASKS_RATE:
            ask_first(tool, rng, scene, bank)
    else:
        count = 2 if len(tool.askable()) > 1 and rng.random() < 0.2 else 1
    missing = with_companions(tool, rng.sample(tool.askable(), count))
    call = sample_call(tool, rng, scene, skip=missing)
    mention = said_details(tool.params, call.values)
    turns = [user(opened(request(call, mention, rng, bank, scene, alone=True), rng, scene))]
    asked = [p for p in tool.required if p in missing]
    reply = " ".join(rng.choice(tool.params[p]["ask"]) for p in asked)
    if scene.train and rng.random() < TRAIN_REPLY_LEAD_RATE:
        reply = scene.pick("several_leads" if len(asked) > 1 else "ask_leads", rng) + " " + reply
    known = {"decision": "clarify", "tool": tool.name, "missing": asked, "reply": reply}
    return [tool], turns, known, []


def build_confirm(bank, split, rng, scene, picker):
    call = sample_call(picker.choice(bank.asking(split)), rng, scene)
    ask_first(call.tool, rng, scene, bank)
    mention = said_details(call.tool.params, call.values)
    call = with_slip(call, rng, scene, mention)
    turns = [user(opened(request(call, mention, rng, bank, scene, alone=True), rng, scene))]
    asks = call.tool.phrases.get("confirm_ask", []) + scene.pools["confirm_asks"][split]
    known = {"decision": "confirm", "pending_calls": [call.as_json()], "reply": rng.choice(asks)}
    return [call.tool], turns, known, hard_values([call], all_said([call]))


def build_no_tool(bank, split, rng, scene, picker):
    """A request no offered tool serves: one the domain has no tool for, or one whose own tool is held back."""
    low, _ = OFFERED_TOOLS[split]
    if low < len(bank.of_split(split)) and rng.random() < 0.5:
        tool = picker.choice(bank.of_split(split))
        call = sample_call(tool, rng, scene)
        text = request(call, said_details(tool.params, call.values), rng, bank, scene)
        gone = [tool, *(bank.tools[name] for name in tool.phrases.get("stand_ins", []))]
        known = {"decision": "no_tool", "reply": scene.pick("refusals", rng)}
        return [], [user(opened(text, rng, scene))], known, [], gone
    domain = picker.choice(
        sorted(d["domain"] for d in bank.domains.values() if bank.tools[next(iter(d["tools"]))].split == split)
    )
    absent = picker.choice(bank.domains[domain]["absent"])
    params = absent.get("params", {})
    values = {name: sample_value(detail["value"], rng, scene) for name, detail in params.items()}
    first, sentences, question = phrase(absent["openers"], params, values, values, rng, bank, scene)
    extra = aside(None, rng, bank, scene)
    text = first.ended("?" if question else ".")
    for sentence in [*sentences, *([extra] if extra else [])]:
        text = text + " " + sentence
    near = [t for t in bank.of_split(split) if t.domain == domain]
    known = {"decision": "no_tool", "reply": scene.pick("refusals", rng)}
    return near[:1], [user(opened(text, rng, scene))], known, [], []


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


def offer(bank, split, needed, rng, scene, held_back=(), shown=True, called=()):
    """The tools a request shows: the ones it needs, their look-alikes from the same domain, then others.

    `held_back` tools are left out, and with `shown` false the needed tools only name the domain to draw from.
    Where requests say for themselves which tools ask first, some of the tools the request does not call are
    told to, so that the sentence is on show without being the answer.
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
    if bank.per_request(split):
        for tool in chosen:
            idle = tool.name not in scene.asks_first and tool.name not in called
            if idle and not tool.reads and rng.random() < OTHER_TOOL_ASKS_RATE:
                ask_first(tool, rng, scene, bank)
    return [t.name for t in chosen]


def called_outright(turns, known, scene):
    """The tools the request calls without a go-ahead, in its turns or in its answer."""
    calls = [call for turn in turns for call in turn.get("tool_calls", [])] + known.get("tool_calls", [])
    return {call["name"] for call in calls} - set(scene.asks_first)


def make_scene(bank, split, rng):
    timezone, locale, currency = rng.choice(PLACES)
    day = FIRST_DAY + datetime.timedelta(days=rng.randrange(365))
    now = datetime.datetime.combine(day, datetime.time(rng.randint(6, 22), 5 * rng.randrange(12)))
    return Scene(now, timezone, locale, currency, split, bank.pools)


def make_row(bank, row_id, split, category, rng, picker):
    scene = make_scene(bank, split, rng)
    built = BUILDERS[category](bank, split, rng, scene, picker)
    needed, turns, known, hard = built[:4]
    held_back = built[4] if len(built) > 4 else []
    shown = category != "no_applicable_tool"
    offered = offer(bank, split, needed, rng, scene, held_back, shown, called_outright(turns, known, scene))
    said = " ".join(t["spoken"] for t in turns if t["role"] == "user")
    wording = set(scene.wording)
    wording |= {"correction"} if any(h.get("corrected") for h in hard) else set()
    wording |= {"doubled_digits"} if DOUBLED.search(said) else set()
    wording |= {"spelled_out"} if SPELLED_OUT.search(said) else set()
    row = {
        "id": row_id,
        "split": split,
        "category": category,
        "context": {
            "datetime": scene.now.isoformat(),
            "timezone": scene.timezone,
            "locale": scene.locale,
            "currency": scene.currency,
        },
        "tools": offered,
        "turns": turns,
        "known_answer": known,
        "hard_values": hard,
        "wording": sorted(wording),
        "decoys": scene.decoys,
    }
    if bank.per_request(split):
        shown_as = {name: described(bank.tools[name], scene, bank) for name in offered}
        row["confirm_first"] = sorted(name for name in offered if name in scene.asks_first)
        row["descriptions"] = {name: text for name, text in shown_as.items() if text != bank.tools[name].description}
    return row


def copies_example(row, bank):
    """Whether an answer holds the very value its tool's description shows as an example.

    A model that copied the example in place of listening would then be right. Training rows are drawn again;
    development and fresh rows are left as they were drawn, so that this version changes none of them.
    """
    known = row["known_answer"]
    calls = [*known.get("tool_calls", []), *known.get("pending_calls", [])]
    return any(
        str(value) in bank.tools[call["name"]].examples for call in calls for value in call["arguments"].values()
    )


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
            for attempt in range(DRAWS_OF_TOOLS * TRIES_PER_TOOLS):
                rng = random.Random(f"{seed}:{split}:{index}:{attempt}")
                # The tools a row asks for stay the same over its first tries. A turn too long to say is then
                # worded again, where a new draw of tools would leave the long requests out of the data.
                picker = random.Random(f"{seed}:{split}:{index}:tools:{attempt // TRIES_PER_TOOLS}")
                row = make_row(bank, f"{batch}-{number:06d}", split, category, rng, picker)
                said = [t for t in row["turns"] if t["role"] == "user"]
                key = " ".join(t["written"] for t in said)
                longest = max(len(t["spoken"].split()) for t in said)
                fits = longest <= MAX_TURN_WORDS and len(said) <= MAX_USER_TURNS
                if key not in seen and fits and not (split == "train" and copies_example(row, bank)):
                    break
            else:
                sys.exit(
                    f"{split} row {index}: every try gave a request already made, too long to say or of too many turns"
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
