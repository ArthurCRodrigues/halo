"""Values a generated request carries.

Each sampler draws one value and returns the argument the tool call holds, the
text a transcript shows and the words said aloud, so the three always agree.
"""

import dataclasses
import datetime
import hashlib
import re

ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
).split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINAL_WORDS = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
MONTHS = "January February March April May June July August September October November December".split()
WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
WEEKDAY_CODES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
# No I or O: beside "one" and "oh" a listener cannot tell them from digits.
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
# Letters and numbers that sound alike, drawn more often than chance because they are what a listener gets wrong.
CONFUSABLE_LETTERS = "BDEGPTVCZMNFS"
CONFUSABLE_NUMBERS = [13, 30, 14, 40, 15, 50, 16, 60, 17, 70, 18, 80, 19, 90]
CURRENCIES = {
    "USD": ("$", "dollars", "cents"),
    "GBP": ("£", "pounds", "pence"),
    "EUR": ("€", "euros", "cents"),
    "BRL": ("R$", "reais", "centavos"),
}
# Country code, fixed leading digits, count of random digits, and how the national number is grouped when said.
PHONE_PLANS = {
    "America/New_York": ("1", "21255501", 2, (3, 3, 4)),
    "America/Chicago": ("1", "31255501", 2, (3, 3, 4)),
    "America/Los_Angeles": ("1", "41555501", 2, (3, 3, 4)),
    "Europe/London": ("44", "7700900", 3, (4, 3, 3)),
    "Europe/Dublin": ("353", "85", 7, (2, 3, 4)),
    "Europe/Berlin": ("49", "151", 8, (3, 4, 4)),
    "America/Sao_Paulo": ("55", "119", 8, (2, 5, 4)),
}
SPLIT_SHARES = (("train", 6), ("dev", 8), ("fresh", 10))
# Each number with the one it is misheard as: thirteen and thirty, fourteen and forty.
SOUND_ALIKE = {
    n: m for a, b in zip(CONFUSABLE_NUMBERS[::2], CONFUSABLE_NUMBERS[1::2], strict=True) for n, m in ((a, b), (b, a))
}
CORRECTIONS = [", no wait, ", ", sorry, ", ", actually ", ", no, scratch that, ", ", I mean "]


@dataclasses.dataclass(frozen=True)
class Value:
    arg: object
    written: str
    spoken: str
    kind: str | None = None
    lead: str = ""
    """The preposition a date takes when it stands alone: "on " before "Friday", nothing before "tomorrow"."""
    said: str | None = None
    """The part of `written` that is the value itself, when `written` adds a spelling after it."""
    exact_case: bool = False
    corrected: bool = False


@dataclasses.dataclass(frozen=True)
class Scene:
    """Where and when a request is made, and which names its split may use."""

    now: datetime.datetime
    timezone: str
    locale: str
    currency: str
    split: str
    pools: dict

    @property
    def british(self):
        return self.locale != "en-US"

    def pick(self, pool, rng):
        return rng.choice(self.pools[pool][self.split])


def split_of(pool, item):
    """The one split a pool item belongs to, fixed by its text so that adding items moves none."""
    bucket = int(hashlib.sha256(f"{pool}:{item}".encode()).hexdigest(), 16) % 10
    return next(split for split, upper in SPLIT_SHARES if bucket < upper)


def cardinal(n, british=False):
    if n < 20:
        return ONES[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        return TENS[tens - 2] + (f"-{ONES[unit]}" if unit else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        joiner = " and " if british else " "
        return f"{ONES[hundreds]} hundred" + (joiner + cardinal(rest) if rest else "")
    thousands, rest = divmod(n, 1000)
    joiner = " and " if british and rest < 100 else " "
    return f"{cardinal(thousands, british)} thousand" + (joiner + cardinal(rest, british) if rest else "")


def ordinal(n):
    head, sep, last = cardinal(n).rpartition("-")
    if last in ORDINAL_WORDS:
        last = ORDINAL_WORDS[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return head + sep + last


def ordinal_digits(n):
    suffix = "th" if 10 < n % 100 < 14 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def say_characters(text, zero):
    """Letters and digits one by one; anything else, such as the hyphen of a code, is not said."""
    words = []
    for ch in text:
        if ch.isdigit():
            words.append(zero if ch == "0" else ONES[int(ch)])
        elif ch.isalpha():
            words.append(ch.upper())
    return " ".join(words)


def say_pairs(digits, zero):
    """Digits two at a time, "1234" as "twelve thirty-four"; a pair that starts with zero is said digit by digit."""
    pairs = [digits[i : i + 2] for i in range(0, len(digits), 2)]
    return " ".join(say_characters(p, zero) if p[0] == "0" or len(p) == 1 else cardinal(int(p)) for p in pairs)


def zero_word(rng):
    return "oh" if rng.random() < 0.7 else "zero"


def swap_neighbours(text, rng):
    """The same characters with two unlike neighbouring digits swapped, as in a misread number."""
    spots = [i for i in range(len(text) - 1) if text[i].isdigit() and text[i + 1].isdigit() and text[i] != text[i + 1]]
    if not spots:
        return None
    i = rng.choice(spots)
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]


def sample_code(spec, rng, scene, near=None):
    if near is not None:
        text = swap_neighbours(near.arg, rng)
        if text is None:
            return None
    else:
        letters = CONFUSABLE_LETTERS if rng.random() < 0.5 else LETTERS
        text = "".join(
            rng.choice("0123456789") if ch == "#" else rng.choice(letters) if ch == "@" else ch
            for ch in spec["format"]
        )
    return Value(text, text, say_characters(text, zero_word(rng)), "code", exact_case=True)


def sample_digits(spec, rng, scene, near=None):
    if near is not None:
        digits = swap_neighbours(str(near.arg), rng)
        if digits is None:
            return None
    else:
        length = spec["length"] if isinstance(spec["length"], int) else rng.randint(*spec["length"])
        digits = rng.choice("123456789") + "".join(rng.choice("0123456789") for _ in range(length - 1))
    zero = zero_word(rng)
    group = spec.get("group")
    if group and rng.random() < 0.6:
        chunks = [digits[i : i + group] for i in range(0, len(digits), group)]
        written, spoken = " ".join(chunks), ", ".join(say_characters(c, zero) for c in chunks)
    elif len(digits) % 2 == 0 and len(digits) <= 8 and rng.random() < 0.3:
        written, spoken = digits, say_pairs(digits, zero)
    else:
        written, spoken = digits, say_characters(digits, zero)
    arg = int(digits) if spec.get("as") == "integer" else digits
    return Value(arg, written, spoken, "digits", exact_case=True)


def sample_passphrase(spec, rng, scene, near=None):
    text = scene.pick(spec["pool"], rng) + "".join(rng.choice("0123456789") for _ in range(rng.randint(2, 4)))
    word = text.rstrip("0123456789")
    spoken = f"{word} {say_characters(text[len(word) :], zero_word(rng))}"
    return Value(text, text, spoken, "code", exact_case=True)


def sample_amount(spec, rng, scene, near=None):
    if near is not None:
        units, cents = int(near.arg), round(near.arg * 100) % 100
        low, high = spec.get("min", 1), spec.get("max", units + 10)
        options = [
            n for n in (SOUND_ALIKE.get(units), units - 10, units - 1, units + 1, units + 10) if n and low <= n <= high
        ]
        units = rng.choice(spec["choices"] if "choices" in spec else options or [units + 1])
    elif "choices" in spec:
        units, cents = rng.choice(spec["choices"]), 0
    else:
        low, high = spec.get("min", 5), spec.get("max", 400)
        fitting = [n for n in CONFUSABLE_NUMBERS if low <= n <= high]
        units = rng.choice(fitting) if fitting and rng.random() < 0.25 else rng.randint(low, high)
        cents = 0
        if rng.random() >= spec.get("whole", 0.5):
            cents = rng.choice(CONFUSABLE_NUMBERS) if rng.random() < 0.3 else rng.randint(5, 99)
    symbol, major, minor = CURRENCIES[scene.currency]
    figure = f"{units}.{cents:02d}" if cents else str(units)
    said_units = f"{cardinal(units, scene.british)} {major}"
    full = f"{said_units} and {cardinal(cents)} {minor}" if cents else said_units
    styles = [(f"{symbol}{figure}", full), (f"{figure} {major}", full)]
    if cents >= 10:
        styles.append((f"{symbol}{figure}", f"{said_units} {cardinal(cents)}"))
        if units < 100 and not spec.get("name_currency"):
            styles.append((f"{symbol}{figure}", f"{cardinal(units)} {cardinal(cents)}"))
    written, spoken = rng.choice(styles)
    arg = round(units + cents / 100, 2) if cents else units
    return Value(arg, written, spoken, "amount")


def day_period(hour):
    if hour < 12:
        return "in the morning"
    if hour < 18:
        return "in the afternoon"
    return "in the evening" if hour < 21 else "at night"


def sample_time(spec, rng, scene, near=None):
    first, last = spec.get("hours", (0, 23))
    hour = rng.randint(first, last)
    roll = rng.random()
    if near is not None:
        hour, minute = (int(part) for part in near.arg.split(":"))
        if minute in SOUND_ALIKE and SOUND_ALIKE[minute] < 60:
            minute = SOUND_ALIKE[minute]
        elif rng.random() < 0.5:
            minute = (minute + rng.choice([5, 10, 30])) % 60
        else:
            hour = min(last, max(first, hour + rng.choice([-1, 1])))
    elif roll < 0.25:
        minute = 0
    elif roll < 0.6:
        minute = 5 * rng.randrange(12)
    elif roll < 0.8:
        minute = rng.choice([m for m in CONFUSABLE_NUMBERS if m < 60])
    else:
        minute = rng.randrange(60)
    arg = f"{hour:02d}:{minute:02d}"
    h12 = hour % 12 or 12
    figure = f"{h12}:{minute:02d}" if minute else str(h12)
    said_minute = "" if not minute else f" oh {ONES[minute]}" if minute < 10 else f" {cardinal(minute)}"
    said = cardinal(h12) + said_minute
    meridiem = ("a.m.", "a m") if hour < 12 else ("p.m.", "p m")
    styles = [(f"{figure} {meridiem[0]}", f"{said} {meridiem[1]}")]
    if minute == 0 and hour in (0, 12):
        styles.append(("midnight", "midnight") if hour == 0 else ("noon", "noon"))
    if hour and hour != 12:
        period = day_period(hour)
        styles.append((f"{figure} {period}", f"{said} {period}"))
        if minute == 0:
            styles.append((f"{h12} o'clock {period}", f"{cardinal(h12)} o'clock {period}"))
        if minute in (15, 30, 45):
            words = {15: "quarter past", 30: "half past", 45: "quarter to"}[minute]
            shown = cardinal((hour + 1) % 12 or 12) if minute == 45 else cardinal(h12)
            styles.append((f"{words} {shown} {period}",) * 2)
        if scene.british and hour >= 13 and minute >= 10:
            styles.append((arg, f"{cardinal(hour)} {cardinal(minute)}"))
    written, spoken = rng.choice(styles)
    return Value(arg, written, spoken, "time")


def sample_date(spec, rng, scene, near=None):
    low, high = spec.get("days", (0, 45))
    today = scene.now.date()
    if near is not None:
        was = (datetime.date.fromisoformat(near.arg) - today).days
        offset = min(high, max(low, was + rng.choice([-7, -1, 1, 7])))
    elif rng.random() < 0.4:
        offset = rng.randint(low, min(high, low + 7))
    else:
        offset = rng.randint(low, high)
    day = today + datetime.timedelta(days=offset)
    month = MONTHS[day.month - 1]
    if scene.british:
        absolute = (f"the {ordinal_digits(day.day)} of {month}", f"the {ordinal(day.day)} of {month}", "on ")
    else:
        absolute = (f"{month} {ordinal_digits(day.day)}", f"{month} {ordinal(day.day)}", "on ")
    styles = [absolute]
    relative = {0: "today", 1: "tomorrow", -1: "yesterday"}.get(offset)
    if relative:
        styles += [(relative, relative, "")] * 3
    elif 2 <= offset <= 6:
        weekday = WEEKDAYS[day.weekday()]
        styles += [(weekday, weekday, "on "), (f"this {weekday}", f"this {weekday}", "")]
    if offset >= 2 and day.month == today.month:
        styles.append((f"the {ordinal_digits(day.day)}", f"the {ordinal(day.day)}", "on "))
    written, spoken, lead = rng.choice(styles)
    return Value(day.isoformat(), written, spoken, "date", lead=lead)


def sample_phone(spec, rng, scene, near=None):
    code, fixed, free, groups = PHONE_PLANS[scene.timezone]
    national = fixed + "".join(rng.choice("0123456789") for _ in range(free))
    chunks, start = [], 0
    for size in groups:
        chunks.append(national[start : start + size])
        start += size
    zero = zero_word(rng)
    spoken = ", ".join(say_characters(c, zero) for c in [code, *chunks])
    return Value(f"+{code}{national}", f"+{code} {' '.join(chunks)}", f"plus {spoken}", "phone", exact_case=True)


def sample_email(spec, rng, scene, near=None):
    first, last = scene.pick("first_names", rng).lower(), scene.pick("surnames", rng).lower()
    domain = scene.pick("email_domains", rng)
    local, said_local = rng.choice(
        [
            (f"{first}.{last}", f"{first} dot {last}"),
            (f"{first[0]}.{last}", f"{first[0].upper()} dot {last}"),
            (f"{first}{last}", f"{first} {last}"),
        ]
    )
    if rng.random() < 0.2:
        digits = "".join(rng.choice("0123456789") for _ in range(2))
        local, said_local = local + digits, f"{said_local} {say_characters(digits, zero_word(rng))}"
    email = f"{local}@{domain}"
    written, spoken = email, f"{said_local} at {domain.replace('.', ' dot ')}"
    if rng.random() < 0.25:
        written, spoken = f"{written}, {'-'.join(last.upper())}", f"{spoken}, {' '.join(last.upper())}"
    return Value(email, written, spoken, "email", said=email, exact_case=True)


def sample_pool(spec, rng, scene, near=None):
    item = scene.pick(spec["pool"], rng)
    if rng.random() < spec.get("spelled", 0):
        letters = [ch.upper() for ch in item if ch.isalpha()]
        return Value(
            item, f"{item}, {'-'.join(letters)}", f"{item}, {' '.join(letters)}", "spelled_name", said=item,
            exact_case=True,
        )  # fmt: skip
    return Value(item, item, item, exact_case=True)


def sample_enum(spec, rng, scene, near=None):
    arg = rng.choice(sorted(spec["forms"]))
    phrase = rng.choice(spec["forms"][arg])
    return Value(arg, phrase, phrase)


def sample_int(spec, rng, scene, near=None):
    n = rng.choice(spec["choices"]) if "choices" in spec else rng.randint(spec["min"], spec["max"])
    if spec.get("ordinal"):
        return Value(n, ordinal_digits(n), ordinal(n))
    return Value(n, str(n), cardinal(n, scene.british))


def sample_flag(spec, rng, scene, near=None):
    return Value(spec.get("arg", True), "", "")


def sample_days(spec, rng, scene, near=None):
    roll = rng.random()
    if roll < 0.3:
        return Value(WEEKDAY_CODES[:5], "on weekdays", "on weekdays")
    if roll < 0.4:
        return Value(WEEKDAY_CODES[5:], "on weekends", "on weekends")
    if roll < 0.5:
        return Value(list(WEEKDAY_CODES), "every day", "every day")
    chosen = sorted(rng.sample(range(7), rng.randint(1, 3)))
    names = [WEEKDAYS[i] for i in chosen]
    phrase = "every " + (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1])
    return Value([WEEKDAY_CODES[i] for i in chosen], phrase, phrase)


def sample_context(spec, rng, scene, near=None):
    return Value(getattr(scene, spec["field"]), "", "")


def sample_choice(spec, rng, scene, near=None):
    return sample_value(rng.choice(spec["of"]), rng, scene)


SAMPLERS = {
    "amount": sample_amount,
    "choice": sample_choice,
    "code": sample_code,
    "context": sample_context,
    "date": sample_date,
    "days": sample_days,
    "digits": sample_digits,
    "email": sample_email,
    "enum": sample_enum,
    "flag": sample_flag,
    "int": sample_int,
    "passphrase": sample_passphrase,
    "phone": sample_phone,
    "pool": sample_pool,
    "time": sample_time,
}


def sample_value(spec, rng, scene):
    return SAMPLERS[spec["type"]](spec, rng, scene)


def sample_slip(spec, value, rng, scene):
    """The value as a user who first says it wrong and then fixes it, or None when no near miss exists."""
    if value.kind not in ("code", "digits", "amount", "time", "date") or spec["type"] not in SAMPLERS:
        return None
    for _ in range(20):
        wrong = SAMPLERS[spec["type"]](spec, rng, scene, near=value)
        if wrong is None:
            return None
        if wrong.arg != value.arg and wrong.written != value.written:
            fix = rng.choice(CORRECTIONS)
            return dataclasses.replace(
                value,
                written=wrong.written + fix + value.written,
                spoken=wrong.spoken + fix + value.spoken,
                lead=wrong.lead,
                said=value.said or value.written,
                corrected=True,
            )
    return None


def pool_names(spec):
    """Every pool a value spec draws from."""
    if spec["type"] == "choice":
        return [name for option in spec["of"] for name in pool_names(option)]
    if spec["type"] == "email":
        return ["first_names", "surnames", "email_domains"]
    return [spec["pool"]] if "pool" in spec else []


def spoken_stream(text):
    """Every word of a spoken turn run together, number words as digits, to test that a value was said."""
    stream = []
    for word in re.findall(r"[A-Za-z']+(?:-[A-Za-z']+)*", text.lower()):
        tens, _, unit = word.partition("-")
        if tens in TENS and unit in ONES[1:10]:
            stream.append(f"{TENS.index(tens) + 2}{ONES.index(unit)}")
            continue
        for part in word.split("-"):
            if part in ("oh", "zero"):
                stream.append("0")
            elif part in ONES:
                stream.append(str(ONES.index(part)))
            elif part in TENS:
                stream.append(f"{TENS.index(part) + 2}0")
            elif part not in ("dot", "at"):
                stream.append(part.upper())
    return "".join(stream)
