"""Values a generated request carries.

Each sampler draws one value and returns the argument the tool call holds, the
text a transcript shows and the words said aloud, so the three always agree.
"""

import dataclasses
import datetime
import hashlib
import itertools
import json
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
# Country code, leading digits to choose from, count of random digits, and how the national number is grouped
# when said. The first random digit is 2 or more, as in a real number. The ranges are wide so that a number
# seen in training gives no part of a development number away. The numbers are random and belong to nobody we
# know of.
PHONE_PLANS = {
    "America/New_York": ("1", ("212", "646", "718", "917", "347", "516"), 7, (3, 3, 4)),
    "America/Chicago": ("1", ("312", "773", "872", "630", "847", "708"), 7, (3, 3, 4)),
    "America/Los_Angeles": ("1", ("213", "310", "323", "415", "818", "626"), 7, (3, 3, 4)),
    "Europe/London": ("44", ("74", "75", "77", "78", "79"), 8, (4, 3, 3)),
    "Europe/Dublin": ("353", ("83", "85", "86", "87", "89"), 7, (2, 3, 4)),
    "Europe/Berlin": ("49", ("151", "152", "157", "160", "162", "170", "171", "172", "175", "176"), 8, (3, 4, 4)),
    "America/Sao_Paulo": ("55", ("119", "219", "319", "419", "519", "619", "719", "819"), 8, (2, 5, 4)),
}
SPLIT_SHARES = (("train", 6), ("dev", 8), ("fresh", 10))
# Each number with the one it is misheard as: thirteen and thirty, fourteen and forty.
SOUND_ALIKE = {
    n: m for a, b in zip(CONFUSABLE_NUMBERS[::2], CONFUSABLE_NUMBERS[1::2], strict=True) for n, m in ((a, b), (b, a))
}
# How often a speaker says "double three" for 33, by whether the locale is British, and spells a code's letters out.
DOUBLES_RATE = {False: 0.1, True: 0.3}
SPELL_OUT_RATE = 0.2
EMAIL_SPELLED_RATE = 0.4
# What a training request gets more of than a development or fresh one. A model trained on 5,000 requests still
# wrote one spelled address in five and dropped a repeated digit; the training lists of names were 8 to 71 long.
# How often an email is spelled out, and how a name's spelling is led in ("that's O-K-A-F-O-R").
TRAIN_EMAIL_SPELLED_RATE = 0.7
SPELLING_LEADS = ("", "", "", "that's ", "spelled ", "that is ", "which is spelled ")
# How often a name, an email domain or another pool entry comes from the pool's longer list, which training alone has,
# and how often a name that is spelled out is one that sounds like another name spelled differently.
LONGER_LIST_RATE = 0.85
TWIN_RATE = 0.4
# How often a number or a phone number holds two or three digits alike in a row, and a date falls on a day said by
# its weekday name.
REPEATED_DIGIT_RATE = 0.3
WEEKDAY_RATE = 0.2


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
    wording: list = dataclasses.field(default_factory=list)
    """The spoken habits the request used, such as "hesitation"; the row lists them."""
    decoys: list = dataclasses.field(default_factory=list)
    """Each value the user named and did not want; the row lists them."""
    asides: set = dataclasses.field(default_factory=set)
    """The asides already said, so that a request for two things does not say one twice."""
    asks_first: dict = dataclasses.field(default_factory=dict)
    """The tools this request's descriptions tell to ask before they act: each with its sentence and its place."""

    @property
    def british(self):
        return self.locale != "en-US"

    @property
    def train(self):
        """Whether the request is a training one, which gets more of what a listener finds hard."""
        return self.split == "train"

    @property
    def spelling(self):
        """The word this split says after each letter: "M as in Mike"."""
        return {word[0].upper(): word for word in self.pools["spelling_words"][self.split]}

    def pick(self, pool, rng):
        return rng.choice(self.pools[pool][self.split])

    def pick_wide(self, pool, rng, spelled=False):
        """An entry of the pool, most often from its longer list `more_<pool>` where the split has one.

        A name that is spelled out is, a share of the time, one of `twin_<pool>`: names that sound like another
        name spelled differently, such as Stephen and Steven. Only the letters tell those apart, so they are
        never said without them.
        """
        twins = self.pools.get(f"twin_{pool}", {}).get(self.split)
        if spelled and twins and rng.random() < TWIN_RATE:
            return rng.choice(twins)
        longer = self.pools.get(f"more_{pool}", {}).get(self.split)
        if longer and rng.random() < LONGER_LIST_RATE:
            return rng.choice(longer)
        return self.pick(pool, rng)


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


@dataclasses.dataclass(frozen=True)
class Diction:
    """How one speaker says characters: the word for zero, "double three" for 33, "M as in Mike" for M."""

    zero: str
    doubles: bool = False
    spelling: dict | None = None


def sample_diction(rng, scene, letters=False):
    zero = "oh" if rng.random() < 0.7 else "zero"
    doubles = rng.random() < DOUBLES_RATE[scene.british]
    spelled = letters and rng.random() < SPELL_OUT_RATE
    return Diction(zero, doubles, scene.spelling if spelled else None)


def say_characters(text, diction):
    """Letters and digits one by one; anything else, such as the hyphen of a code, is not said."""
    words = []
    for ch, run in itertools.groupby(text):
        count = len(list(run))
        if ch.isdigit():
            word = diction.zero if ch == "0" else ONES[int(ch)]
            if not diction.doubles:
                words += [word] * count
            elif count == 3:
                words.append(f"triple {word}")
            else:
                words += [f"double {word}"] * (count // 2) + [word] * (count % 2)
        elif ch.isalpha() and diction.spelling:
            words += [f"{ch.upper()} as in {diction.spelling[ch.upper()]},"] * count
        elif ch.isalpha():
            words += [ch.upper()] * count
    return " ".join(words).rstrip(",")


def write_spelled(text, spelling):
    """A code as a transcript shows it when its letters were spelled out: "M as in Mike, Q as in Queen, 309914"."""
    parts = []
    for is_digit, run in itertools.groupby((ch for ch in text if ch.isalnum()), key=str.isdigit):
        chars = "".join(run).upper()
        parts += [chars] if is_digit else [f"{ch} as in {spelling[ch]}," for ch in chars]
    return " ".join(parts).rstrip(",")


def say_pairs(digits, diction):
    """Digits two at a time, "1234" as "twelve thirty-four"; a pair that starts with zero is said digit by digit."""
    pairs = [digits[i : i + 2] for i in range(0, len(digits), 2)]
    return " ".join(say_characters(p, diction) if p[0] == "0" or len(p) == 1 else cardinal(int(p)) for p in pairs)


def with_run(digits, rng, keep=0):
    """The digits with two or three alike in a row set in after the first `keep`: a listener drops or adds one."""
    run = 3 if rng.random() < 0.25 else 2
    if len(digits) - keep < run:
        return digits
    at = rng.randint(keep, len(digits) - run)
    return digits[:at] + digits[at] * run + digits[at + run :]


def spell(name, rng, scene, led_in=True):
    """A name's letters as a transcript shows them and as they are said: "O-K-A-F-O-R", "O K A F O R".

    In training some speakers say "double L", and some lead the letters in with "that's" or "spelled", which
    `led_in` allows: the second name of an address follows the first without it.
    """
    letters = [ch.upper() for ch in name if ch.isalpha()]
    said = letters
    lead = rng.choice(SPELLING_LEADS) if scene.train and led_in else ""
    if scene.train and rng.random() < DOUBLES_RATE[scene.british]:
        said = []
        for letter, run in itertools.groupby(letters):
            count = len(list(run))
            said += [f"double {letter}"] * (count // 2) + [letter] * (count % 2)
    return lead + "-".join(letters), lead + " ".join(said)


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
    diction = sample_diction(rng, scene, letters=True)
    written = write_spelled(text, diction.spelling) if diction.spelling else text
    return Value(text, written, say_characters(text, diction), "code", exact_case=True)


def sample_digits(spec, rng, scene, near=None):
    if near is not None:
        digits = swap_neighbours(str(near.arg), rng)
        if digits is None:
            return None
    else:
        length = spec["length"] if isinstance(spec["length"], int) else rng.randint(*spec["length"])
        digits = rng.choice("123456789") + "".join(rng.choice("0123456789") for _ in range(length - 1))
        if scene.train and rng.random() < REPEATED_DIGIT_RATE:
            digits = with_run(digits, rng, keep=1)
    diction = sample_diction(rng, scene)
    group = spec.get("group")
    if group and rng.random() < 0.6:
        chunks = [digits[i : i + group] for i in range(0, len(digits), group)]
        written, spoken = " ".join(chunks), ", ".join(say_characters(c, diction) for c in chunks)
    elif len(digits) % 2 == 0 and len(digits) <= 8 and rng.random() < 0.3:
        written, spoken = digits, say_pairs(digits, diction)
    else:
        written, spoken = digits, say_characters(digits, diction)
    arg = int(digits) if spec.get("as") == "integer" else digits
    return Value(arg, written, spoken, "digits", exact_case=True)


def sample_passphrase(spec, rng, scene, near=None):
    text = scene.pick(spec["pool"], rng) + "".join(rng.choice("0123456789") for _ in range(rng.randint(2, 4)))
    word = text.rstrip("0123456789")
    spoken = f"{word} {say_characters(text[len(word) :], sample_diction(rng, scene))}"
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
        # "Nineteen ninety-four" with no currency word could as well be 1994, so the major unit is always said.
        styles.append((f"{symbol}{figure}", f"{said_units} {cardinal(cents)}"))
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
    elif scene.train and low <= 6 and high >= 2 and rng.random() < WEEKDAY_RATE:
        offset = rng.randint(max(low, 2), min(high, 6))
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
        styles += [(weekday, weekday, "on "), (f"this {weekday}", f"this {weekday}", "")] * (2 if scene.train else 1)
    if offset >= 2 and day.month == today.month:
        styles.append((f"the {ordinal_digits(day.day)}", f"the {ordinal(day.day)}", "on "))
    written, spoken, lead = rng.choice(styles)
    return Value(day.isoformat(), written, spoken, "date", lead=lead)


def sample_phone(spec, rng, scene, near=None):
    code, leads, free, groups = PHONE_PLANS[scene.timezone]
    lead = rng.choice(leads)
    line = rng.choice("23456789") + "".join(rng.choice("0123456789") for _ in range(free - 1))
    if scene.train and rng.random() < REPEATED_DIGIT_RATE:
        line = with_run(line, rng)
    national = lead + line
    chunks, start = [], 0
    for size in groups:
        chunks.append(national[start : start + size])
        start += size
    diction = sample_diction(rng, scene)
    spoken = ", ".join(say_characters(c, diction) for c in [code, *chunks])
    return Value(f"+{code}{national}", f"+{code} {' '.join(chunks)}", f"plus {spoken}", "phone", exact_case=True)


def sample_email(spec, rng, scene, near=None):
    # Training decides first whether the address is spelled out, since only a spelled name can be a twin.
    spelled = scene.train and rng.random() < TRAIN_EMAIL_SPELLED_RATE
    first = scene.pick_wide("first_names", rng, spelled).lower()
    last = scene.pick_wide("surnames", rng, spelled).lower()
    domain = scene.pick_wide("email_domains", rng)
    # The part before the at sign, how it is said, and the names it holds in the order they are said.
    forms = [
        (f"{first}.{last}", f"{first} dot {last}", (first, last)),
        (f"{first[0]}.{last}", f"{first[0].upper()} dot {last}", (last,)),
        (f"{first}{last}", f"{first} {last}", (first, last)),
    ]
    if scene.train:
        dash = rng.choice(("hyphen", "dash"))
        forms = [
            *forms[:1] * 3,
            *forms[1:] * 2,
            (f"{first}_{last}", f"{first} underscore {last}", (first, last)),
            (f"{first}-{last}", f"{first} {dash} {last}", (first, last)),
            (f"{last}.{first}", f"{last} dot {first}", (last, first)),
        ]
    local, said_local, names = rng.choice(forms)
    joined = local == f"{first}{last}"
    if rng.random() < 0.2:
        digits = "".join(rng.choice("0123456789") for _ in range(2))
        local, said_local = local + digits, f"{said_local} {say_characters(digits, sample_diction(rng, scene))}"
    email = f"{local}@{domain}"
    # "uk" is said letter by letter; a synthesizer reading "dot uk" may say it as one word.
    said_domain = " dot ".join("U K" if part == "uk" else part for part in domain.split("."))
    written, spoken = email, f"{said_local} at {said_domain}"
    if joined:
        # Said aloud, "lena okafor" could be lena.okafor as well, so the speaker says how it is written.
        how = scene.pick("joined_names", rng)
        written, spoken = f"{written}, {how}", f"{spoken}, {how}"
    if spelled if scene.train else rng.random() < EMAIL_SPELLED_RATE:
        # Every name the address holds is spelled, or the address still cannot be known: Sofia or Sophia.
        for name in names:
            shown, said = spell(name, rng, scene, led_in=name is names[0])
            written, spoken = f"{written}, {shown}", f"{spoken}, {said}"
    return Value(email, written, spoken, "email", said=email, exact_case=True)


def sample_pool(spec, rng, scene, near=None):
    if scene.train and spec.get("spelled"):
        spelled = rng.random() < spec["spelled"]
        item = scene.pick_wide(spec["pool"], rng, spelled)
    else:
        item = scene.pick_wide(spec["pool"], rng)
        spelled = rng.random() < spec.get("spelled", 0)
    if spelled:
        shown, said = spell(item, rng, scene)
        return Value(item, f"{item}, {shown}", f"{item}, {said}", "spelled_name", said=item, exact_case=True)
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


def same_weekday(one, other):
    """Whether two ISO dates fall on the same day of the week."""
    return datetime.date.fromisoformat(one[:10]).weekday() == datetime.date.fromisoformat(other[:10]).weekday()


def sample_slip(spec, value, rng, scene):
    """The value as a user who first says it wrong and then fixes it, or None when no near miss exists."""
    if value.kind not in ("code", "digits", "amount", "time", "date") or spec["type"] not in SAMPLERS:
        return None
    for _ in range(20):
        wrong = SAMPLERS[spec["type"]](spec, rng, scene, near=value)
        if wrong is None:
            return None
        # "the 1st of June, no wait, the 31st" leaves the month of the 31st open, so both dates share a month.
        if value.kind == "date" and wrong.arg[:7] != value.arg[:7]:
            continue
        # "the 24th, or rather Wednesday" corrects nothing when the 24th is a Wednesday.
        if value.kind == "date" and same_weekday(wrong.arg, value.arg):
            continue
        if wrong.arg != value.arg and wrong.written != value.written:
            fix = f", {scene.pick('corrections', rng)} "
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


def example_values(function):
    """The values a tool's description and schema show as examples: the K204 of "such as K204"."""
    return {
        found.rstrip(".") for found in re.findall(r'such as ([^\s",;)\\]+)', json.dumps(function, ensure_ascii=False))
    }


def read_word(word):
    """One spoken word as the characters it stands for: a number word as its digits, any other word in capitals."""
    tens, _, unit = word.partition("-")
    if tens in TENS and unit in ONES[1:10]:
        return f"{TENS.index(tens) + 2}{ONES.index(unit)}"
    read = []
    for part in word.split("-"):
        if part in ("oh", "zero"):
            read.append("0")
        elif part in ONES:
            read.append(str(ONES.index(part)))
        elif part in TENS:
            read.append(f"{TENS.index(part) + 2}0")
        elif part not in ("dot", "at", "underscore", "hyphen", "dash"):
            read.append(part.upper())
    return "".join(read)


def spoken_stream(text):
    """Every word of a spoken turn run together, number words as digits, to test that a value was said.

    "double three" reads as 33, and the word that spells a letter out, "Mike" in "M as in Mike", is left out.
    """
    words = re.findall(r"[A-Za-z']+(?:-[A-Za-z']+)*", text.lower())
    stream, repeat, skip = [], 1, 0
    for i, word in enumerate(words):
        if skip:
            skip -= 1
        elif words[i : i + 2] == ["as", "in"]:
            skip = 2
        elif word in ("double", "triple"):
            repeat = 2 if word == "double" else 3
        else:
            stream.append(read_word(word) * repeat)
            repeat = 1
    return "".join(stream)
