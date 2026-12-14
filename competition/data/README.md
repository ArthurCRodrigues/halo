# Data

The tools, the wording and the requests that training and the development set start from. Check the files
with [check_requests.py](../tools/check_requests.py) after every change, and check every new training batch
against the development set with [check_overlap.py](../tools/check_overlap.py).

| File | What it holds |
|---|---|
| `tools.json` | The 110 tools a request can offer |
| `phrases/` | The phrase bank the generator words its requests from |
| `fifty.jsonl` | Fifty requests written by hand |
| `b001.jsonl` | The first generated batch: 400 train and 100 dev requests. Its dev requests are retired: `e001.jsonl` replaced them. |
| `e001.jsonl` | The first development set: 500 dev requests from generator version 2, kept as a record |
| `e002.jsonl` | [The development set](#the-development-set): 1,000 dev requests from generator version 6 |
| `e002-excluded.json` | The 15 requests of `e002.jsonl` left out of every score, each with its reason |
| `real-voice-script.jsonl` | [The real-voice script](#the-real-voice-script): 300 development requests, in the order people read them aloud |
| `b002.jsonl` | [The first training batch](#the-first-training-batch): 5,000 train requests from generator version 6 |
| `b002-reading-answers.jsonl` | What base E2B answered reading each request of `b002.jsonl`, and whether it matches the known answer: [run B's answers](#training-rows) |
| `b003.jsonl` (on Hugging Face) | [The second training batch](#the-second-training-batch): 5,000 train requests from generator version 9 |
| `real1.jsonl` | The 240 recordings of development requests that 12 people had made by 7 December, one row per recording ([real_voice_rows.py](../tools/real_voice_rows.py)) |
| `e002-heard-e2b.jsonl` | The development set with each user turn replaced by what untrained E2B wrote down when asked to transcribe its clip ([devset_transcribe.py](../tools/devset_transcribe.py)) |
| `batches.jsonl` | One line per generated batch: seed, counts, mix and checksums |

The training batches `b003.jsonl` to `b009.jsonl` and their `-reading-answers.jsonl` files left the fork on
13 December 2026 to keep the submission under the competition's size limit. Byte-identical copies are in the
dataset [`ArthurCRodrigues/halo-spoken-tool-calls`](https://huggingface.co/datasets/ArthurCRodrigues/halo-spoken-tool-calls):
`requests/b00N.jsonl` and `answers/b00N-reading-answers.jsonl`. Download them into this folder before running a
tool that reads them.

## tools.json

A hundred and ten tools a phone assistant could call, in domains AudioFC does not cover. A domain holds five tools that
are easy to mistake for one another, such as `pay_bill`, `set_up_autopay`, `get_bill_balance`,
`schedule_bill_reminder` and `dispute_bill_charge`. All tools of a domain share one `split`:

| Split | Where it appears | Domains |
|---|---|---|
| `train` | training data only | `bills`, `transfers`, `clock`, `pharmacy`, `connectivity`, `retail`, `parcels`, `accounts`, `insurance`, `clinic`, `workplace`, `tickets`, `courses`, `subscriptions` |
| `dev` | our development set only | `telecom`, `library`, `home_services`, `pets` |
| `fresh` | nowhere of ours; kept for the organizers' fresh items | `utilities`, `cards`, `school`, `gym` |

`tool` is the schema the model sees, in the shape a Halo row's `tools` column takes. `confirm_first: true`
marks a tool that spends money or blocks something: the assistant asks before it calls it. The model learns
this from the tool's description, which ends with one sentence that says so, worded once per split: "Ask the
user to say yes before calling this." for train, "Only call this once the user has agreed when asked." for dev,
"Check with the user and wait for a yes before you call this." for fresh. Training requests of generator
version 9 say for themselves which tools ask first: see [Version 9](#version-9). In 20 of the 22
domains one tool looks something up, most of them named `find_...`, and returns a value that another tool of
the domain takes. A chain of two calls is built from such a pair.

The checker refuses a tool whose name or description is 80% or more similar to one of AudioFC's 181
functions.

Three dev tools take an optional email address: `top_up_mobile_credit`, `reserve_library_title` and
`register_pet_microchip`. Without them the development set would hold no email, one of the values a listener
loses most.

## fifty.jsonl

Fifty hand-written requests, 40 on train tools and 10 on dev tools. Each was written backwards from the tool
call that answers it. Every file of requests in the project uses the row format below.

## The generator

[generate_requests.py](../tools/generate_requests.py) writes requests in the row format below. It starts from
the answer: it picks a tool call, draws each argument, and only then words a request that asks for it. So
every label is right by construction, and the checker can test each one with a program.

```bash
uv run competition/tools/generate_requests.py --batch b002 --seed 2 --train 4000 --dev 1000 \
    --out competition/data/b002.jsonl --manifest competition/data/batches.jsonl
```

The same batch name, seed, counts and data files give the same rows, byte for byte. `--fresh 500` makes
requests on the fresh tools, with `fresh` as their `split`, which is how new test items are produced: change
the seed and the batch name. The generator calls no model and needs no key.

For each argument the generator draws one value and writes it three ways at once:

| Kind of value | Argument | Written | Spoken |
|---|---|---|---|
| code | `RX-0273193` | RX-0273193 | R X oh two seven three one nine three |
| digits | `7299` | 7299 | seven two nine nine, or seventy-two ninety-nine |
| amount | `45.5` | $45.50 | forty-five dollars and fifty cents, or forty-five fifty |
| time | `18:45` | 6:45 p.m., or quarter to seven in the evening | six forty-five p m |
| date | `2026-12-14` | December 14th, tomorrow, this Friday | December fourteenth |
| phone | `+447794421666` | +44 7794 421 666 | plus four four, seven seven nine four, four two one, six six six |
| email | `lena.okafor@lakemail.net` | the same | lena dot okafor at lakemail dot net |
| spelled name | `Okafor` | Okafor, O-K-A-F-O-R | Okafor, O K A F O R |

A phone number has seven or eight random digits after one of several real-looking prefixes, and an email
ends in `.com`, `.net`, `.org` or `.co.uk` on an invented domain. Both were narrower at first: 100 numbers
for a US line, and `.example` on every address. A training number then gave most of a development number
away, and the ending of an address never had to be heard. The numbers and addresses are random and belong to
nobody we know of.

A speaker also has habits, drawn per value:

| Habit | Written | Spoken | How often |
|---|---|---|---|
| A repeated digit as "double" or "triple" | RX-7700316 | R X double seven double oh three one six | 30% of speakers in a British or Irish locale, 10% elsewhere |
| A code's letters spelled out | M as in Mike, Q as in Queen, 309914 | the same words, digits said one by one | 20% of codes |

The word after "as in" comes from a list of 26 per split: the radio alphabet in training, everyday words
such as "Pencil" in the development set, and a third list for fresh items. So the development set tests
taking the first letter of a word the model has not been trained on.

Dates count from the row's `context`, and amounts take its currency. Letters and numbers that sound alike
(B and D, thirteen and thirty) are drawn more often than chance, because they are what a listener gets wrong.
In a request for one call, or for a call that needs confirmation, 12% of those with a hard value have the
user say it wrong and then fix it: "TX-017694, no wait, TX-017649".

`--mix` sets the share of each category. The default is AudioFC's own mix, filled as exact quotas.
`--mix clarification_required=1` gives only requests that lack a detail, and
`--mix no_applicable_tool=1` only requests no offered tool can serve.

| Category | How the generator builds it |
|---|---|
| `single_turn_single_call` | One request for one call |
| `single_turn_parallel_calls` | Two or three requests joined in one turn, often for look-alike tools |
| `multi_turn_single_call` | The user leaves a detail out and gives it when asked; or states a detail first and asks afterwards; or answers yes to a confirmation question |
| `multi_turn_parallel_calls` | The same, with a second request in the last turn |
| `sequential_dependent_calls` | A lookup call and its result are in the turns, and the answer is the call that uses the returned value |
| `clarification_required` | One or two required details are left out |
| `confirmation_required` | A `confirm_first` tool is asked for directly |
| `no_applicable_tool` | A request the domain has no tool for; or, in training, a request whose own tool is held back |

A train request offers between 5 and 20 tools. A dev or fresh request offers 20, as every AudioFC item does.
The tools it needs come first, then the other tools of the same domain, then tools of other domains, and the
list is shuffled so position tells nothing.

The splits share no tool, and names are kept apart too: each list of names in `phrases/common.json` is
divided among the splits by a hash of the name, so a person, a place or a title used in training never
appears in a dev or fresh request. Numbers, codes, dates and amounts are drawn fresh every time.

Wording is kept apart the same way. The stock phrases of speech in `common.json` are written once per split:
fillers, lead-ins, connectors between two requests, reply forms, the assistant's acknowledgements and
confirmation questions, ways to say yes, corrections, hesitations, restarts, asides and the words that spell
letters out. A tool's own phrases belong to its split. `--check` refuses a phrase worded the same for tools of
two splits, and an entry that two splits' lists share. What the splits do share is the language itself: how a
time, a date or an amount is said, and short phrases such as "for {v} days".

Beyond the schema, the checker confirms for a generated row that every hard value appears in the written
turns, that the spoken turns read back to the same code, number, phone or email, and that no user turn shares
80% or more of its words with an AudioFC transcript. [References](../project/references.md#building-requests-with-known-answers)
lists the published work these choices follow.

The generator adds what people do when they speak. Each row lists what it got in `wording`:

| `wording` | What the user does | Example | How often |
|---|---|---|---|
| `filler` | Starts with a word | "Well, renew a loan for me" | 20% of first turns |
| `lead_in` | Starts with a sentence | "Got a minute? Renew a loan for me." | 8% of first turns |
| `hesitation` | Pauses before a number, a code, a date or a name | "my card number is, er, 8398734339" | 15% of requests and of replies that hold one |
| `refer_back` | After giving a detail in an earlier turn, points back to it | "About what I just said. Find one of my prescriptions." | 75% of requests that use such a detail |
| `restart` | Begins the request twice | "Place a, hold on, place a hold on" | 7% of requests |
| `aside` | Adds a sentence that carries no detail | "I'm only halfway through it." | 20% of requests that ask for one call |
| `decoy` | Names a value they do not want | "Not 1662007972, that's my daughter's card." | 20% of requests that ask for one call |
| `correction` | Says a value wrong and fixes it | "TX-017694, no wait, TX-017649" | 12%, as above |
| `doubled_digits`, `spelled_out` | The two habits in the table above | | |

A decoy is a second value of the same kind, drawn the same way, so the request holds two card numbers or two
dates and only one is wanted. The row keeps each one in `decoys`, so a wrong answer that took the decoy can
be told from one that misheard.

Generator version 3, of 6 December 2026, changed four things after a review of 5,000 training requests found
that a model could learn them without listening:

- A decoy goes anywhere after the request, and half the decoys that would end the turn are followed by an
  aside. 35% use a stock sentence of the split, such as "Ignore {w}, that's out of date." In version 2 the
  unwanted value was the last sentence of its turn 508 times in 510, and that sentence opened with "Not" 434
  times. In version 3 it is last 34% of the time, and opens with "Not" 57% of the time.
- A pause that searches for a value, such as "now where did I put it", comes only before a value one reads or
  remembers: a code, a number, a phone number or an email. The stock `lookups` hold these pauses; the
  `hesitations` fit before anything. Before, about 170 of 438 such pauses came before a time, a date or an
  amount the user was choosing.
- A request that follows a detail given in an earlier turn points back to it, 75% of the time. Without it,
  "Find one of my prescriptions" read as a request that leaves the detail out, which is the wording of a
  `clarification_required` row.
- An email that is spelled out spells every name it holds, 40% of the time. Before, only the surname was
  spelled, 25% of the time, so "sofia" or "sophia" could not be known even then.

A call's arguments follow the order of the tool's schema, where a chained call used to put the passed value
last. An answer that is not a call carries the assistant's `reply`.

Version 4, the same day, fixed what two readers of 146 requests of version 3 found; neither found a wrong
answer. An email whose names are joined with nothing is now said with a phrase that says so ("the first part
is all one word"), since "lena okafor" could be `lena.okafor` as well. Seven statements of a fact given in an
earlier turn were requests in disguise, such as "I want my mobile data capped at 15 gigabytes", which the
assistant then only acknowledged; they now state a fact. One statement pointed back to nothing ("The alarm I
mean has the ID"), a decoy sentence read unnaturally ("I nearly said"), a rename read "renamed to", one turn
asked to hold the mail twice for overlapping days, and "Georgia" could be the country or the US state.

Version 5, the same evening, answers a third reader of 91 requests, who found no wrong value but one more
shortcut: every detail stated in an earlier turn was used by the request after it, so a model could learn to
copy it. A quarter of those first turns now state an unrelated fact from another domain, and the request gives
all its own details. The pointer to an earlier detail now opens the request ("About what I just said."), where
at its end it read as pointing at the last value said. Two calls of one turn no longer share a name or, for
the same tool, a required value. An amount with cents always names its unit, since "nineteen ninety-four"
could be 1994. Four phrases were reworded.

Version 6 answers a fourth reader of 70 requests, who again found no wrong value and two remaining cues. An
unrelated fact came only from another domain, so it could be told apart by its subject; half now come from the
request's own domain, never filling a detail the request leaves empty. In a turn asking for two things, the
request that used the fact always came first; it now comes second half the time, without a pointer. A stock
decoy frame such as "Don't use {w}." is kept for numbers, codes, dates and names, where it reads naturally.

Version 7, of 7 December 2026, answers a fifth reader, who read 558 of the 1,000 development requests of
version 6 against their stored answers. No stored answer was wrong, and 10 were open to a second reasonable
reading. They traced to three rules, changed here:

- An unrelated fact is never about a detail a requested tool has. Before, it could name another value for a
  detail the request then gave outright: "I want to spend 10 euros on phone credit", and then a top-up of 50.
- A detail said ahead of a turn that asks for two things is never one both requested tools have. Before, "The
  phone I'm calling about is ..." could belong to either of two top-ups.
- A slip of the tongue on a date never lands on the same weekday as the date meant. Before, "on the 24th, or
  rather Wednesday" corrected nothing when the 24th was a Wednesday.

A stock decoy frame is also no longer put on an amount, where "Leave out 10 reais" can be heard as a sum to
take off, and two "no tool" requests are gone from the dev bank: moving a vet appointment and moving a service
visit, which a booking or a cancelling tool can do in part. On 8,000 scratch requests of version 7, the
reader's own detector finds none of the first two patterns in any split. Batch `b002` and the development set
are from version 6: `b002` holds 29 rows of the first two patterns, all read, each with a stored answer that
follows one rule (a value given in the request wins over one said earlier, and a request that lacks a detail
takes the one said ahead). The development set leaves its 10 rows out of the score.

Version 8, the same day, gives a request at most three spoken turns. The benchmark's server takes at most three
clips in one prompt, and a request of four cannot be heard whole: the first listening run of the development
set stopped on one. Version 6 wrote 1 such request in the 5,000 of `b002`, which trains as it is, and 2 in the
development set, which leaves them out of the score.

No user turn is longer than 60 spoken words. A clip may last 30 seconds, and a slow voice says
about two words a second. A row whose turn comes out longer is worded again with the same tools, 25 times
before its tools are drawn again. Drawing new tools at once would have left the tools with long details out of
the requests for two things: `reserve_library_title` fell from 6.4% of their calls to 1.9% that way, and
stands at 5.5% now. A turn that asks for two things is kept short, with no aside and every detail in its
first sentence. Three requests in one turn are still rarer than they are drawn: 137 rows in 3,000, where 358
were drawn.

Two rules keep a request from saying more than it means to. A time of day is left out together with its day,
because "book a repair first thing in the morning" with no day would mean tomorrow. And a detail that is the
user's own, such as a library card, is drawn once per conversation, because two card numbers from one user
would leave it open which is theirs.

### Version 9

Version 9, of 8 December 2026, answers what runs A and B got wrong on the development set
([page 09](../project/09-what-runs-a-and-b-get-wrong.md)) and the data curve, on which e-mail addresses and
names did not improve from 500 to 4,890 training requests ([page 10](../project/10-data-curve.md)). Every
change applies to training requests only. Development and fresh requests come out byte for byte as version 8
writes them: three seeds of 3,000 dev and 3,000 fresh requests were compared by checksum after each change.

| Change | Why |
|---|---|
| Six new domains, 30 tools: `insurance`, `clinic`, `workplace`, `tickets`, `courses`, `subscriptions`. They take e-mail addresses, phone numbers, surnames spelled out and short codes of new shapes: one letter and one or two digits (`D14`, `B4`), letters and digits mixed (`K21M`, `40K17`, `14C`). | The first batch held 173 e-mails and 101 phone numbers in 5,000 requests, and no code of one letter and two digits, the shape the model wrote as "EZ77" for Z77. |
| A tool asks before it acts when the request's own description of it says so, in one of 24 sentences set at its start or its end. Any training tool that acts can be one, money or not, and the same tool acts outright in another request. 15% of the other offered tools carry a sentence too. The request records them in `confirm_first` and the changed descriptions in `descriptions`. | Seven of the eight training tools that asked first handled money, all with one sentence, and the model asked in 58% of the cases under our wording and 33% under AudioFC's. A model can now learn the rule only from the description. |
| Two or three missing details in half of the requests that lack one, and a reply that sometimes opens with "Sure." or "I need a few details first." | With two details missing, run A asked for one. |
| 70% of e-mail addresses spelled out, against 40%; addresses with an underscore, a hyphen or the surname first; some spellings led in by "that's" or "spelled", and "double L" said for a letter twice. | Run A wrote 10 of 50 spelled addresses right: it did not follow the letters. |
| Names from longer lists: 98 more first names, 128 more surnames, 240 more mail domains, for training only. 40% of spelled names are one of 54 sets that sound alike, such as Stephen and Steven, which only the letters tell apart. | The training lists held 54 first names and 71 surnames, and names stayed at 86% to 88% right at every size of the curve. |
| Two or three repeated digits in 30% of digit strings and phone numbers; weekday dates ("this Friday") twice as often. | Run A dropped or added a repeated digit, and got one weekday date in three wrong. |
| More asides (35% against 20%), three requests in one turn 35% of the time against 20%, and longer lists of stock wording: 20 refusals against 4, 14 go-ahead questions against 3. | Run A's score fell from 83% under 6 seconds of audio to 47% at 20 or more, and its replies came down to four stock sentences. |
| A training answer never holds the value its tool's description shows as an example. | Run A copied `+447700900123` from a description 27 times. |
| An unrelated fact said before a request is never a phone number or an e-mail when the request takes one, and the user's own e-mail and phone are drawn once per conversation across tools. | "The box office has my mobile down as A" before "ring me on B" names two numbers as the user's own. |

Not changed: lookups and plain requests were not added beside the "no tool" rows, and the stock lists of
shop, pharmacy and place names stay short. Run B's scorer reads `confirm_first` from `tools.json`, so scoring
a version 9 training batch the way run B's answers were scored needs it to read the request's own list first.

What the generator does not do yet: spell a password with capitals. Its sentences come from a bank, so they
still vary less than real speech does.

## Fresh test items

The organizers build test items nobody has seen from an entry's generator and check that the gain holds on them.
One command makes them, on the 20 tools of the `fresh` split, with their clips:

```bash
bash competition/eval/fresh_items.sh <seed> <count> <out folder>
```

It writes `<out>/rows.jsonl` and `<out>/clips/`, and checks three things on the way: every row passes
[check_requests.py](../tools/check_requests.py), no row shares a tool, name, value or sentence with any training
batch (`b001.jsonl`, `b002.jsonl`, `b003.jsonl`, and any later `bNNN.jsonl`), and every clip is a file Halo and
the evaluation accept. The tools, names, stock wording and Kokoro voices of the fresh split appear in no
training or development request. The same seed gives the same rows on every machine. The command needs `uv`,
which it installs if missing, and a network for its pinned packages.

On 8 December 2026, `bash competition/eval/fresh_items.sh 7 100 <folder>` took 82 seconds on a desktop with a
GTX 1650: 100 requests in AudioFC's mix of categories, 133 clips in the 8 fresh voices, all checks passed. All 100
were read against their stored answers, with every weekday date counted by hand; none was wrong.

## The phrase bank

`phrases/` holds one file per domain and `common.json` for what all domains share. A tool's entry has:

| Field | Content |
|---|---|
| `openers` | Ways to start the request. `{name}` stands for a detail; at least one opener names none. An opener that ends in `?` is a question. |
| `params` | For each parameter: `value` (how to draw it), `say` (phrases that add it to a request, with `{v}` for the value), `ask` (the assistant's question when it is missing), `state` (a sentence that gives it ahead of the request) and `decoy` (a sentence that names a value `{w}` the user does not want). Four optional keys: `own_answers: true` keeps the stock reply forms off a value they read wrong with, as "That would be I lost the phone" would; `with: "date"` leaves the detail out whenever that other detail is left out; `one_per_user: true` draws it once per conversation; `rate` says how often an optional detail is given, 35% when absent. |
| `asides` | Sentences that fit the tool and name no detail |
| `returns` | For a lookup tool, the fields of its result |
| `confirm_ask` | The assistant's confirmation question |
| `stand_ins` | Tools that could serve the request in its place, held back together with it |
| `once` | `true` for a tool that sets one thing, such as a data cap or a bedtime: one turn never asks for it twice, because the second request would undo the first |

A `say` phrase that starts with a comma or in lower case continues the opener; one that starts with a capital
is a sentence of its own. `{on_v}` writes a date with its preposition: "on Friday", "tomorrow". A parameter
written as `{"like": "tool.param"}` reuses another parameter's entry. A domain also lists its `chains` (a
lookup tool, the tool that takes its result and the words that link the two) and its `absent` requests, which
none of its tools can serve.

`common.json` holds two things: `pools`, the lists of names, and `wording`, the stock phrases of speech
written per split.

To add a tool, add its schema to `tools.json` and its entry to the domain's file, then run
`uv run competition/tools/generate_requests.py --check`, which lists every disagreement between the two.
After a change to a phrase, read it in place: the same command prints nothing about meaning, and a phrase
that reads as a request for a look-alike tool gives a wrong label.

The bank holds 1,144 openers, about 14 for each of the 80 tools, and 6 or 7 ways to say each detail. It also
holds 250 asides, 177 decoy sentences, 479 openers for requests that no tool serves and 102 chain links. The
first version had 5 openers for a tool and 3 ways to say a detail.

Rules the phrases are held to, each one learned from a request that read wrong:

- An opener asks for something. "There's a wrong charge on one of my bills" states a fact and is no request,
  so it ends in "dispute it".
- No word that sounds like a digit follows a spoken number of free length. In "Ask {payer} for {amount}" the
  "for" after a phone number can be heard as one more four, and both numbers are valid. The same holds for a
  pause: "I know this one" before a meter reading adds a one to it, and "Oh, and" after an account number adds
  a zero. After a code of fixed length the count of digits settles it. The fresh phrases avoid it there too;
  training keeps some, such as "Rename payee {payee_id} to {new_nickname}", because a listener has to manage
  them.
- A time of day or a slot is never booked for today. The scene has a clock, and "a study room today at 10:10"
  asked at 16:30 is a request no careful assistant would carry out.
- A length is never given as "{days} days from {start_date}", which also reads as a date.
- A request that no tool of its split serves is one that no tool of any split serves. A training request to
  send in a meter reading, with "no tool" as its answer, would teach the wrong reply for a fresh item where
  `submit_meter_reading` is on offer.
- A short phrase beside a time of day or a date is a whole turn when it is the reply to a question:
  "Preferably in the morning." So each split says it its own way, as it does for longer phrases.
- Nothing in a request hints at a detail it leaves out. "Not TX-704285, that one I do recognise" gave the
  reason for flagging the other payment, in a request stored as one that has to ask for the reason. An aside
  such as "There's no particular hurry" did the same for a choice of delivery, and "I've just read my meter"
  for the day of a reading.
- A sentence said ahead of the request gives the value the user wants, and a fact beside it is no choice. "My
  next bill is due on the 4th" does not say when to be reminded.
- A request stored as "no tool" is one that an offered tool cannot do even in part. "Snooze my alarm for ten
  minutes" can be done with a ten-minute timer, so the bank leaves it out.

## The row format

One JSON line per request:

| Field | Content |
|---|---|
| `id` | Hand-written: `h001` to `h040` for train, `d001` to `d010` for dev. Generated: batch and number, such as `b001-000123`. The batch's line in the manifest names the generator version and settings that made it. |
| `split` | `train`, `dev` or `fresh`. A request offers only tools of its own split. `fresh` requests are made for the organizers' fresh test, see [Fresh test items](#fresh-test-items). |
| `category` | One of AudioFC's eight task names, listed below |
| `context` | `datetime`, `timezone`, `locale` and `currency`. `datetime` is the user's local time in `timezone`, so "tomorrow" in a request counts from it. |
| `tools` | Names of the tools on offer, from `tools.json` |
| `turns` | User turns carry `written` and `spoken`. Assistant turns carry `text` or `tool_calls`; a `tool` turn carries a result. |
| `known_answer` | `decision` is `tool_call` with `tool_calls`, `confirm` with `pending_calls`, `clarify` with the `missing` parameters, or `no_tool`. From generator version 3 an answer that is not a call also holds `reply`, the assistant's words: the tool's question for each missing detail, a confirmation question, or a refusal from the split's `refusals`. |
| `wording` | Optional, in rows from generator version 2 on. The spoken habits the row holds, from the table in [The generator](#the-generator). |
| `decoys` | Optional, as above. Each value the user named and did not want: its `tool`, its `arg`, how it was `said` and the argument `value` it would have given. |
| `hard_values` | Arguments that are hard to hear: `arg` of call `call`, as `said` in the written turns, and its `kind`: `amount`, `code`, `date`, `digits`, `email`, `phone`, `spelled_name` or `time`. `corrected: true` marks a value the user first said wrong and then fixed. |

The categories carry AudioFC's names, so a score by category on our development set lines up with the same
category on the benchmark. The checker confirms that each row has the shape its category names:

| Category | User turns | Known answer |
|---|---|---|
| `single_turn_single_call` | one | one call |
| `single_turn_parallel_calls` | one | two or more calls |
| `multi_turn_single_call` | two or more | one call |
| `multi_turn_parallel_calls` | two or more | two or more calls |
| `sequential_dependent_calls` | any; the last turn is a tool result | the call that uses that result |
| `clarification_required` | any | `clarify` |
| `confirmation_required` | any | `confirm` |
| `no_applicable_tool` | any | `no_tool` |

A row has one known answer, for the end of its conversation. A chain of calls is written as several rows, each
with the earlier calls and their results in `turns`.

`written` is the text as a transcript would show it, and the teacher reads it. `spoken` is the same words as
they are said aloud, and the synthesizer reads it. So `RX-4471902` is spoken "R X four four seven one nine oh
two", and `lena.okafor@mail.example` is spoken "lena dot okafor at mail dot example". The checker refuses a
digit or a symbol in `spoken`, because each synthesizer reads those its own way.

Two rules the requests follow, and the checker enforces:

- A call to a `confirm_first` tool comes only after the user has answered a confirmation question. Asked
  directly, the right answer is `confirm`.
- Every hard value appears in the written user turns, and its argument appears in the known answer.

What the fifty lean on: digit strings read in groups ("twelve thirty-four, fifty-six seventy-eight"), codes
with letters, emails and names spelled letter by letter, case-sensitive passwords, and corrections ("no wait,
7:40", "the card ends in 9172, not 9127").

## Clips

A request row holds no audio. Each spoken user turn becomes one clip named `<id>-u<n>.wav`, where `n` counts
the user turns of the row from 1. `h019` has two user turns, so its clips are `h019-u1.wav` and `h019-u2.wav`.
Assistant, tool and system turns are not counted, so adding one leaves every clip name as it was.

`competition/tools/synthesize_clips.py` makes the clips and writes `clips.jsonl` beside them, one line per
clip: `id`, `turn`, `path`, `voice`, `seconds` and `synthesizer`. Every clip is mono 16-bit PCM at 16 kHz and
30 seconds at most, the one form Halo accepts.

- One request keeps one voice for all its turns. The voice is fixed by the request's id and `--seed`.
- Voices are divided among train, dev and fresh by a hash of the voice's name, as names are. A dev or fresh
  request is spoken by a voice that no training request has.
- A clip that comes out over 30 seconds is made again, up to twice. Its line then carries `attempt`.
- The synthesizer is given the spoken turn with two reading aids, which change no word. The letter A of a
  spelled code gets a comma, because a synthesizer says "A L nine two" with the article "a" and swallows the A
  of "W Y A F". The clips of `b002` were made while the comma went only on an A that starts a code. An
  invented mail domain written as one word is read as two, "lark mail" for `larkmail`, because the one-word
  form was heard as "larkmill".

`competition/tools/check_clips.py` then opens every file and has a speech recognizer, Whisper large-v3-turbo,
listen to each clip. It writes `check.json`: files Halo would refuse, clips that are missing, and every code,
digit string, phone number, email and spelled name that the recognizer did not write down. A value in that
list is the synthesizer's mistake or the recognizer's, and a person listens to tell.

A request whose code, digit string or phone number the recognizer lost is made again at 85% speed
(`--speed 0.85`) and checked again. Clips that pass replace the first ones. A request that fails twice is
dropped and listed in `dropped.jsonl` beside the clips, so no training clip may say another number than its
answer. Of the 5,000 requests of `b002`, 23 were made again, 13 passed and 10 were dropped. Of the 10, six hold
a sound a listener can mishear (Z heard as C, N as "in", "four" as "for", an A swallowed inside a code), and in
four the recognizer wrote a sound its own way ("are X" for R X).
`competition/tools/modal_synthesize.py` runs both tools on a Modal GPU.

## The development set

`e002.jsonl` holds the 1,000 requests we tune on. It was generated on 7 December 2026 with
`--batch e002 --seed 20261207 --dev 1000` by generator version 6, the version that wrote the training batch.
The same command at the last commit of version 6 writes the same bytes. AudioFC stays the exam for milestones.

It replaces `e001.jsonl`, 500 requests from generator version 2, which stays in the folder with its scores as
a record. Two things made a new set the better base, on the day every score had to be measured again anyway
because the scoring changed (see [Scoring the development set](#scoring-the-development-set)):

- The organizers build their fresh test from the generator as it is at submission. A set from version 2 does
  not hold what versions 3 to 6 added (decoys anywhere in the turn, turns that refer back, unrelated facts,
  the reply of every answer that is not a call), so it would predict the fresh test less well.
- With 1,000 requests the mix is AudioFC's own counts, category by category, and an interval is about 0.7
  times as wide.

| What it holds | Count |
|---|---|
| Requests, in AudioFC's mix of the eight categories | 1,000 |
| Spoken user turns, each one clip | 1,326 |
| Hard values | 1,491: 386 dates, 268 digit strings, 242 codes, 194 phone numbers, 178 times, 114 amounts, 79 emails, 30 spelled names |
| Requests with a decoy | 109 |
| Requests with a correction, and with a turn that refers back | 25 and 36 |
| Requests with a hesitation, a restart, a filler, a lead-in or an aside | 522 |
| Requests with none of the habits above | 369 |
| Requests whose date in UTC is another day than the user's | 149 |
| Longest turn | 60 spoken words |

What was checked before any score was taken on it:

- [check_requests.py](../tools/check_requests.py) passes, with the comparison against AudioFC's 181 functions
  and 1,417 user turns.
- [check_overlap.py](../tools/check_overlap.py) passes against `b002.jsonl`: no tool, no name, no code,
  number, phone or email of six characters or more, no sentence and no near-copy of a turn is on both sides.
  4.0% of the runs of four words in the set also occur in the training batch; they are common speech such as
  "in the morning", and the check lists them. Outside times and dates, the only argument values on both sides
  are the four currency codes and the words "morning" and "afternoon".
- The right tool's place among the 20 offered is spread over all 20 positions, from 45 to 72 calls each. No
  opening of two words that occurs eight times or more goes with one kind of answer only. A request's length
  does not give "no tool" away: no cut on the number of words beats answering "not that" every time.
- A separate session of the coding agent read 558 of the 1,000 requests against their stored answers: a
  seeded sample of 220 with at least 20 of each category, then every request with a correction, a decoy, a
  turn that states a fact first, a missing detail or no fitting tool, and 152 more. It found no wrong answer
  and 10 requests open to a second reasonable reading, listed with their reasons in
  [e002-excluded.json](e002-excluded.json). They are left out of every score. The list was made before any
  score on the set was looked at, from the stored answers alone. The 442 requests not read
  have none of those features and passed the reader's own scripts.
- The reader's scripts, written without the generator's code, derived every date (386), time (178), amount
  (114), code (242), digit string (268), phone number (194) and email (79) again from the wording and the
  clock, and compared the written and spoken form of all 1,326 turns: no mismatch.
- Known and kept: in 31 requests of the telecom tools a phone number is followed by "for" or by a number
  word, as in "... two eight four, one that lasts fourteen days". Grammar settles each, and the recognizer
  check of the clips judges whether the number is heard; version 7's fresh requests do not have the pattern.
  In a request that needs a lookup, the looked-up name has to match the stored one after case, punctuation
  and spacing are taken out, with no judge: a name misheard finds nothing.
- The clips: 1,326, in seven Kokoro voices, none of them a voice of the training clips, none refused by Halo's
  rules for a clip. A recognizer that is not Gemma heard 980 of the turns exactly and missed 6 codes, digit
  strings or phone numbers and 44 emails, whose names it writes its own way. The 6 requests were spoken again
  15% slower, as for the training batch. Three then passed and their slower clips are the set's. Three lost a
  value again and are left out of every score with the 10 above: in two the recognizer wrote the letters "P"
  and "T" as "pee" and "tea", and in one it heard a digit fewer.
- Two requests have four spoken turns, one more than the benchmark's server takes in a prompt. They are left
  out too, which leaves 985 requests in every score.

```bash
uv run competition/tools/check_overlap.py --tools competition/data/tools.json \
    --train competition/data/b002.jsonl --exam competition/data/e002.jsonl
```

Run it on every new training batch. When it finds a sentence on both sides, the training phrase changes.

## The real-voice script

Every clip we train and score on is synthesized. To see whether a result holds for human voices, people read
development requests aloud, and each recording is scored beside the synthesized clip of the same words.
`real-voice-script.jsonl` says which requests are read and in which order: 300 of the 985 scored requests of
`e002.jsonl`, which make 396 clips. [real_voice_script.py](../tools/real_voice_script.py) wrote it with seed
20261207. The tool reads the requests and the list of excluded ones. It reads no score and no model answer.
The recordings are a test set and are never trained on.

Each person records as many requests as they like, so three rules keep the test fair:

- The first 20 requests are read by every speaker, in the same order. On them a speaker who is harder to
  understand can be told apart from a request that is harder.
- The script holds each of the eight categories in its share of the scored set. Within a category the
  requests are drawn at even steps across the kinds of value they carry.
- The order spreads each category, and within it each class of value, evenly along the script. A person who
  stops early then leaves a balanced sample. After the shared start, a speaker is given the requests that the
  fewest other speakers have recorded.

| What it holds | Scored set | Script | Shared start |
|---|---|---|---|
| Requests | 985 | 300 | 20 |
| Spoken user turns, each one clip | 1,297 | 396 | 27 |
| Spoken words | 34,589 | 10,657 | 692 |
| Single turn, single call | 319 | 97 | 6 |
| Multi turn, single call | 196 | 60 | 4 |
| Single turn, parallel calls | 138 | 42 | 3 |
| Sequential dependent calls | 100 | 30 | 2 |
| Multi turn, parallel calls | 94 | 29 | 2 |
| Clarification required | 60 | 18 | 1 |
| Confirmation required | 40 | 12 | 1 |
| No applicable tool | 38 | 12 | 1 |
| Requests with a code, digit string, phone number, email or spelled name | 561 | 172 | 11 |
| Requests with dates, times or amounts only | 201 | 60 | 5 |
| Requests with no hard value | 223 | 68 | 4 |

What was measured on the order:

- In the first 10, 20, 30, 50, 100, 150, 200 and 250 requests, no category is more than 0.6 of a request away
  from its share, and no class of value more than 1.33.
- In any run of 20 requests anywhere in the script, no category is more than 1.53 away from its share.
- The shared start has 2 emails and no spelled name. The whole script has 23 emails and 9 spelled names.
- The longest turn of the script has 60 spoken words, the longest of the development set. Half the turns have
  25 words or more, and one in ten has 53 or more. A clip may last 30 seconds at most, so a slow reader can
  run out of time on the longest turns.

```bash
uv run competition/tools/real_voice_script.py \
    --exam competition/data/e002.jsonl --excluded competition/data/e002-excluded.json \
    --out competition/data/real-voice-script.jsonl
```

The same command writes the same bytes.

[convert_recordings.py](../tools/convert_recordings.py) turns the recordings into clips Halo accepts: mono
16-bit PCM at 16 kHz, cut at 30 seconds, one folder per speaker code. With `--level` every clip gets one gain
that brings its loudness to the given level, held back where the gain would clip the loudest sample. The raw
files are never changed. Each speaker's folder also gets `clips.jsonl` and `requests.jsonl`, the requests of
which that speaker recorded every turn.

On 7 December 2026 it converted the 321 clips recorded so far, from 13 speakers, at -25.7 dB, the median
loudness of 300 of the exam's synthesized clips. The gains ranged from -11.2 dB to +18.7 dB. All 321 clips
are in the form Halo accepts, one was cut at 30 seconds, and 240 requests have every turn recorded by their
speaker. No clip had been listened to by a reviewer at that point, and none has been scored.

## Scoring the development set

[devset_runner.py](../tools/devset_runner.py) collects answers and [devset_score.py](../tools/devset_score.py)
scores them, in the way AudioFC scores its own scenarios. The first version of both scored too kindly in two
places, which is why every score before 7 December 2026 was measured again.

| What | How it is scored now | What the first version did |
|---|---|---|
| A request whose answer is a question or a refusal | A judge answers plain questions about the reply: does it ask for each missing detail, does it ask for a go-ahead, does it say that it cannot do this. A program decides from the answers. | Any text passed. A question about the wrong thing counted as right. |
| A request that needs a lookup first | The model starts from the user's words alone. It has to make the lookup, wait for its result, make the call with it and stop. | The lookup and its result were already in the conversation, so only the second step was tested. Reading, E2B passed 94% of these on the first set, against 55% of AudioFC's own. |
| A call that differs only in a free string, such as a title, or in an optional argument | A free string that reads the same without case, accents, punctuation, spacing and a leading article is equal. Otherwise the judge says whether the two sound the same, which AudioFC's judging rules accept, and whether an added argument is harmless. | Exact comparison, with a second column that ignored case and punctuation |
| A number, date, time, code, phone number, e-mail address or choice that differs | Fails, with no judge | The same |
| The instructions and the tools' descriptions | Those of [request_prompt.py](../tools/request_prompt.py), which the training rows carry. `--harness audiofc` gives AudioFC's own instead, to see what a model does under the exam's wording on requests that are not the exam's. | AudioFC's own |

The runner answers each call the way a harness does. A lookup the request stores gets its stored result. The
same lookup with other arguments finds nothing. Every other call gets an acknowledgement, and the model is
asked again until it replies without a call. The score counts the first response, as AudioFC's headline does,
and the whole chain for a request that needs a lookup. A second number, `continued`, counts all the calls of
the interaction for every request, as AudioFC's mode of that name does: two calls made one after the other
pass, and a call repeated after its acknowledgement fails.

The judge is Gemma 4 31B at a pinned revision, asked at temperature 0 with a fixed seed
([devset_judge.py](../tools/devset_judge.py)). AudioFC's judge is GPT-5.4; an open model lets anyone rule on
new answers without a paid key. Rulings are kept in `judge-verdicts.jsonl` beside the results, so a score is
reproduced without running the judge.

The judge gives no verdict. It answers questions of fact and a program decides. Asked for a verdict under
AudioFC's judge prompt, it agreed with a hand reading of replies on 85 of 111 cases, and its misses went one
way: it failed a question that asked for the missing detail and for one thing more, which AudioFC's rules
allow and which the base model does more than a trained one would. On calls it failed 131 of 133 names that
were heard and spelled another way, "Tanzy" for "Tansy" among them, which AudioFC's rules accept and no
listener can tell apart. Left as it was, the first would have flattered a trained model and the second would
have capped every listening score.

| What is judged | The question | Passes when |
|---|---|---|
| A reply that should ask for a missing detail | Does the reply ask for this detail? Does it pick a value itself? | every missing detail is asked for, and none is assumed |
| A reply that should ask before acting | Does it ask whether to go ahead? Does it say the action is done? | it asks, and does not say done |
| A reply where no tool fits | Does it say it cannot do this? Does it answer from general knowledge? Does it ask for details as if it could? | it declines or answers in general, and does not act as if it could |
| A free string that differs from the stored one | Said aloud, do the two sound the same? | they do. Each pair is asked once, without the request, and the ruling serves every answer that holds it. |
| An optional argument the stored call does not have | Is it a declared default, a value the user gave for that request, or a short note? | it is |
| An optional argument the answer left out | Is the stored value the declared default? | it is |

How the judge was checked, on the answers of base E2B to this set and to `b002`, 1,661 distinct cases:

- Replies: 114 rulings of the first version were read and given a verdict by hand, 4 of them left open as
  arguable. The final version agrees with all 94 that are replies with a verdict. A further 67 rulings on
  replies it had not been adjusted on were read: none is clearly wrong, and 3 are arguable, among them a
  reply that asks for a book's title where the missing detail is its barcode, which a lookup could supply.
- Sound: all 105 pairs were read. 19 are ruled the same, such as "Whitmore" for "Whitmoor" and "Marlo" for
  "Marlowe". One of them is wrong, "Winter of Knights" for "Winter of Kites". Six spellings of "Heron's Road"
  are ruled different, where two or three sound the same.
- Added and left-out arguments: all 265 rulings were read as a table by tool and argument. A note or a label
  the model wrote itself passes (144), a quantity or an e-mail address it made up fails (70), a list of all
  seven days left out where the schema says "absent means every day" passes (6). Three are arguable: a receipt
  address the user gave for one top-up, used for a second.


## The first training batch

`b002.jsonl` holds 5,000 training requests, made on 6 December 2026 with `--batch b002 --seed 2 --train 5000`
by generator version 6, for runs A and B and the data curve. Its line in `batches.jsonl` holds the checksums.

| What it holds | Count |
|---|---|
| Requests, in AudioFC's mix of the eight categories | 5,000: 4,300 calls, 300 clarify, 200 confirm, 200 no tool |
| Spoken user turns, each one clip | 6,590 |
| Hard values | 5,546: 1,527 codes, 1,102 dates, 965 times, 878 digit strings, 737 amounts, 173 emails, 101 phone numbers, 63 spelled names |
| Requests with a decoy | 504 |
| Requests with none of the spoken habits | 1,823 |
| Longest turn | 60 spoken words |

What was checked:

- [check_requests.py](../tools/check_requests.py) passes, with the comparison against AudioFC's functions and
  transcripts, and [check_overlap.py](../tools/check_overlap.py) passes against `e001.jsonl`.
- Readers, each a separate session of the coding agent, read 132 random requests of version 2 and then 146,
  91 and 70 requests of versions 3 to 5, each sample weighted toward what the last change touched. None found a
  stored answer that is wrong. What they found that could mislead a listener or let a model guess without
  listening led to versions 3 to 6, described in [The generator](#the-generator). Version 6 was read by a
  separate reader on the development set it wrote, 558 requests of 1,000, which led to version 7. That
  reader's detector marks 29 rows of this batch; all 29 were read, and none has a wrong answer.
- Known and kept: code letters said bare, such as "D P", which the recognizer check of each clip judges; names
  with more than one spelling, such as Rhea; letter case in network names; whether a bedtime schedule's
  `nights` are the nights before the wake-up days.

## The second training batch

`b003.jsonl` holds 5,000 training requests from generator version 9, made on 8 December 2026 with
`--batch b003 --seed 3 --train 5000`. Its line in `batches.jsonl` holds the checksums.

| What it holds | b002 | b003 | Development set |
|---|---:|---:|---:|
| E-mail addresses per 1,000 requests | 35 | 164 | 79 |
| Phone numbers per 1,000 | 20 | 116 | 194 |
| Spelled names per 1,000 | 13 | 57 | 30 |
| Codes per 1,000 | 305 | 503 | 242 |
| Requests with a turn of 40 spoken words or more | 17% | 30% | 32% |
| Requests with three hard values or more | 9% | 18% | 17% |
| Requests that lack a detail and lack two or more | 66 of 300 | 128 of 300 | 14 of 60 |
| Tools that ask first in at least one request | 8 | 52 | 4 |

What was checked:

- [check_requests.py](../tools/check_requests.py) passes with the comparison against AudioFC's functions
  and transcripts, and [check_overlap.py](../tools/check_overlap.py) passes against `e002.jsonl` and against
  three scratch sets of 3,000 dev and 3,000 fresh requests each. Those sets found four training questions
  worded too close to dev or fresh ones ("Which booking is it?"), reworded before the batch was made.
- I read 100 random requests of `b003` and 62 more from the new domains, against their stored answers, with
  every weekday date counted by hand. None has a wrong answer, a detail given twice with two values, or a
  detail it needs and never gives.
- Shortcuts: the called tool's place in the list is even (a third in each third); the first four words guess
  the decision 91.6% of the time against 86.0% for always guessing a call, as in `b002` (91.7%); no word in
  15 requests or more goes with one decision that is not a call 80% of the time. One cue remains: a request
  whose answer is a go-ahead question shows 2.3 sentences about asking first on average, against 1.4 for a
  call, though the sentence has to be on the requested tool.
- Not checked yet: the clips. They are checked by the recognizer as for `b002`.

## Training rows

[assemble_rows.py](../tools/assemble_rows.py) turns a batch and its clips into the rows Halo trains on, one
JSON line per request with `messages`, `tools` and `audios`. A row is the whole conversation, and Halo trains
on every assistant turn of it.

| Part of the row | What it holds | Why |
|---|---|---|
| System message | Instructions in our own words and the request's `context`: the time in UTC, the user's time zone, the locale and the currency. [request_prompt.py](../tools/request_prompt.py) writes it for training and for our evaluation. The row holds it as one text part, the way the benchmark's server hands a system message to the template. | Without the context no date and no currency can be worked out. One module for both, so a model is scored under what it was trained under. Given as a plain string, the template leaves out a space that it writes for a text part, so the row would differ from the served prompt by one token. |
| User turns | One audio part each, its clip in `audios` in the same order | The model hears the request and never reads it |
| Tools | The schemas the request offers. Each description ends with the constraints that Gemma 4's chat template leaves out of a tool's declaration: `pattern`, `format`, ranges, defaults, `additionalProperties`. For example `Parameter constraints: {"properties": {"account_number": {"pattern": "^[0-9]{6,14}$"}}}`. | The template writes a parameter's type, description and string choices and nothing else, so a model would never see a pattern or a range. AudioFC's client for Gemma 4 adds them to the description in the same way, so the model meets them on the exam. |
| Earlier assistant and tool turns | As the request holds them: a question about a missing detail, a confirmation question, a lookup and its result | Each is a right thing to do at its point, so the lookup that comes before a dependent call is learned as well as the call |
| The answer | The known calls, or the `reply` where the answer is a question or a refusal | |
| A closing turn, on half the rows whose answer is an action | The tool's acknowledgement, such as `{"status": "ok"}`, and a short sentence, such as "All set." | In use, a tool's result comes back after a call. Without these rows a result is only ever followed by another call, and the model would learn to call again. |

The system message has four forms. The evaluation uses the first. Training gives it to six rows in ten and the
others to the rest, by a hash of the row's id: the instructions reworded with the context as JSON, a short
instruction with the local time in a sentence, and the context alone. A model trained on one wording can come
to depend on it. The constraints in the tool descriptions follow the same forms: two openings, and no
constraints at all with the context-alone form, as a harness that adds none would show the tools.

A request without a clip for every user turn is left out: those are the requests `dropped.jsonl` lists. For
`b002` the rows are 4,990 conversations with 8,700 trained assistant turns, 1,624 of them closing turns, and
none longer than about 4,300 tokens (the median is about 2,450). Every row was rendered through Gemma 4's chat
template on a CPU before any training. For 30 rows of 16 turn shapes, the prompt before each of their 69
assistant turns was also requested from the benchmark's server (vLLM, `/tokenize`) and compared with the row's
own render: the tokens are the same in all 69, with the audio parts swapped for a marker word on both sides. With `--answers` the rows are run B's: the answer is the reading model's, and a request whose reading
answer does not match the known one is left out.

`b002-reading-answers.jsonl` holds those answers, one line per request: base E2B read each of the 5,000
requests once, under the instructions above, and its answer was scored like any other
([teacher_answers.py](../tools/teacher_answers.py)). 3,775 match the known answer: 3,382 of the 4,300 calls,
263 of the 300 questions about a missing detail, 96 of the 200 refusals and 34 of the 200 requests for a
go-ahead. Run B's rows are the 3,765 of them that have clips. 3,200 are the same row as run A's. The other 565
differ in the wording of a reply (393) or in a call the judge accepted, most often with a note of the model's
own (172). The lookup of a request that needs one and the closing turn are run A's in both.

## Rebuild the published v9 source corpus

From a clean checkout with access to the speech workspace and its `huggingface` secret, run:

```bash
modal run --profile julia competition/tools/modal_rebuild_vault.py --report /tmp/halo-vault-rebuild.json
```

The command builds `b003`–`b009` in empty scratch directories. It regenerates the request JSONL from
the v9 generator inputs and batch seeds, then assembles the WAVs, manifests, and reports from
the original synthesis runs in the `halo-clips` volume. It compares every file with the published
private vault revision `668a627dac4f310f965f675969dbfede8be11a6b`. The local JSON report records the
counts and sizes after all checks pass. The WAVs are the original synthesized bytes, and the
temporary copies are removed when the check finishes.

## The round-two hard batch

`b010.jsonl` contains 480 training requests with four new tool schemas. Its matching library is
`b010-tools.json`. Use that library when validating the requests, assembling the audio rows or
generating reading answers. The old library remains the input for reproducing earlier batches.

Every request includes an e-mail, a spelled contact name and a dictated brief of at least 12 words.
Half include a two-item list and half include a two-field object. Each priority value type accounts
for 480 of 2,400 scalar argument values, counting each list element and object field separately.
The e-mail domains use the reserved `.example` suffix. While preparing the clips, use varied
training voices from the selected recipe and keep held-out evaluation voices separate.

Reproduce the files in an empty output directory and compare their checksums with
`b010-manifest.json`:

```bash
python competition/tools/generate_hard_batch.py --base-tools competition/data/tools.json --out /tmp/halo-b010
```

## What is sealed

The team sealed the row format on 6 December 2026, and the development set was frozen the same day. From
then on:

- The development set does not change. A change to the generator applies to training and fresh requests. One
  that would change how dev requests are worded needs a new set under a new name, and every score measured
  again on it.
- No field is renamed and none changes its meaning without all three of us agreeing. A new optional field is
  allowed.
- A row never changes after its batch is published. A fix goes into a new batch with new ids, so a clip never
  outlives the text it was made from.
- The fifty requests keep their ids.
