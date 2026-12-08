"""The system message a request is given, in training rows and in our evaluation.

One module writes it for both, so a model is scored under the instructions it was trained under. The words are
ours: none of AudioFC's prompt is in a training row. A request's `context` holds the user's local time; the
message gives it as the instant in UTC with the time zone beside it, as a server knows it, so the day of
"tomorrow" has to be worked out in the user's zone.

Form 0 is the one the evaluation uses. Training draws the others for a share of its rows, by the row's id, so
that the model does not depend on one wording.

Gemma 4's chat template writes a tool's parameters without their patterns, formats, ranges and defaults.
offered_tools() states them at the end of each tool's description, in training and in our evaluation alike.

A training request can describe a tool in its own words: shown_tools() gives each offered tool the description
the request holds for it, which is where the request says whether the tool asks the user before it acts.
"""

import hashlib
import json
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

INSTRUCTIONS = (
    "You are the voice assistant on the user's phone. The user speaks, and you act by calling the tools you are"
    " given.\n"
    "- Call a tool when the user asks for what it does and has given every detail it requires. Several requests"
    " in one turn can need several calls.\n"
    "- If a required detail is missing, ask for it. Never guess a value or make one up.\n"
    "- If a tool's description says to ask the user first, ask for a yes before you call it. Call it once the"
    " user has agreed.\n"
    "- If none of the tools does what the user asks, say so in a sentence, and call nothing.\n"
    "- If a call needs a value that another tool looks up, make the lookup first and use what it returns.\n"
    "- Take dates and times from the current time and the user's time zone below. A date without a year is the"
    " next one to come, unless the user speaks of something that already happened.\n"
    "- Write each value as it was said: every digit of a number, every letter of a code.\n"
    "- When a tool has returned its result and nothing more was asked, answer in a short sentence. Do not"
    " repeat a call."
)
REWORDED = (
    "This is a phone assistant that works by voice. Listen to the user and use the supplied tools.\n"
    "Rules: act only through the tools; make one call for each thing asked, once all of its required details"
    " are known; ask the user when a required detail has not been given, and do not invent values; before a"
    " tool whose description asks for the user's agreement, get a yes first; when no tool fits the request,"
    " tell the user and make no call; when one call depends on a lookup, do the lookup first; read dates"
    " against the clock and time zone given here, taking a date with no year as the next such date unless it"
    " is about the past; keep numbers, codes and names exactly as spoken; after a tool's result, reply briefly"
    " and do not call it again."
)
SHORT = (
    "Voice assistant. Use the tools. Ask when a required detail is missing, or when a tool's description says"
    " to ask first. Say so when no tool fits."
)
# Each form's share of the training rows, in tenths. Form 0 is the evaluation's.
SHARES = (0, 0, 0, 0, 0, 0, 1, 1, 2, 3)
# The schema keywords the template writes into a tool's declaration; it leaves every other one out.
DECLARED = frozenset({"type", "description", "required", "nullable", "enum", "properties", "items"})
# What opens the constraints in a description, by form. Form 3 gives none, as a bare template would.
CONSTRAINT_OPENERS = ("Parameter constraints: ", "Constraints (JSON Schema): ", "Parameter constraints: ", None)


def utc_instant(context):
    local = datetime.fromisoformat(context["datetime"]).replace(tzinfo=ZoneInfo(context["timezone"]))
    return local.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def system_message(context, form=0):
    """The system message for a request's `context`, in one of four forms."""
    now, zone = utc_instant(context), context["timezone"]
    lines = (
        f"Current time: {now} (UTC)\nUser's time zone: {zone}\nLocale: {context['locale']}\n"
        f"Currency: {context['currency']}"
    )
    if form == 0:
        return f"{INSTRUCTIONS}\n\n{lines}"
    if form == 1:
        facts = {"now_utc": now, "time_zone": zone, "locale": context["locale"], "currency": context["currency"]}
        return f"{REWORDED}\n\nContext: {json.dumps(facts)}"
    if form == 2:
        local = datetime.fromisoformat(context["datetime"])
        said = f"{local:%A}, {local.day} {local:%B %Y}, {local:%H:%M}"
        return f"{SHORT}\nIt is {said} in {zone}. Currency: {context['currency']}."
    if form == 3:
        return lines
    raise ValueError(f"unknown form {form}")


def training_form(row_id):
    """The form a training row gets, fixed by its id: form 0 for six rows in ten."""
    return SHARES[int(hashlib.sha256(f"prompt:{row_id}".encode()).hexdigest(), 16) % len(SHARES)]


def undeclared(schema):
    """The constraints of a parameter schema that the template leaves out of the tool's declaration."""
    hints = {key: value for key, value in schema.items() if key not in DECLARED}
    if "enum" in schema and schema.get("type") != "string":
        hints["enum"] = schema["enum"]
    for name, child in schema.get("properties", {}).items():
        if inner := undeclared(child):
            hints.setdefault("properties", {})[name] = inner
    items = schema.get("items")
    if isinstance(items, dict) and (inner := undeclared(items).get("properties")):
        hints["items"] = {"properties": inner}
    return hints


def shown_tools(row, schemas):
    """The tools a request offers, each with the request's own description of it where the request holds one."""
    own = row.get("descriptions", {})
    return [
        {**schemas[name], "function": {**schemas[name]["function"], "description": own[name]}}
        if name in own
        else schemas[name]
        for name in row["tools"]
    ]


def offered_tools(tools, form=0):
    """The tools as the model is given them: each description ends with the constraints the template drops."""
    opener = CONSTRAINT_OPENERS[form]
    if opener is None:
        return tools
    offered = []
    for tool in tools:
        function = dict(tool["function"])
        if hints := undeclared(function["parameters"]):
            function["description"] = f"{function['description']}\n{opener}{json.dumps(hints)}"
        offered.append({**tool, "function": function})
    return offered
