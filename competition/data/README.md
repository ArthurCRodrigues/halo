# Data

The tools, the wording and the requests that training and the development set start from. Check the files
with [check_requests.py](../tools/check_requests.py) after every change, and check every new training batch
against the development set with [check_overlap.py](../tools/check_overlap.py).

| File | What it holds |
|---|---|
| `tools.json` | The 80 tools a request can offer |
| `phrases/` | The phrase bank the generator words its requests from |
| `fifty.jsonl` | Fifty requests written by hand |
| `b001.jsonl` | The first generated batch: 400 train and 100 dev requests. Its dev requests are retired: `e001.jsonl` replaced them. |
| `e001.jsonl` | [The development set](#the-development-set): 500 dev requests, frozen |
| `b002.jsonl` | [The first training batch](#the-first-training-batch): 5,000 train requests from generator version 6 |
| `batches.jsonl` | One line per generated batch: seed, counts, mix and checksums |

## tools.json

Eighty tools a phone assistant could call, in domains AudioFC does not cover. A domain holds five tools that
are easy to mistake for one another, such as `pay_bill`, `set_up_autopay`, `get_bill_balance`,
`schedule_bill_reminder` and `dispute_bill_charge`. All tools of a domain share one `split`:

| Split | Where it appears | Domains |
|---|---|---|
| `train` | training data only | `bills`, `transfers`, `clock`, `pharmacy`, `connectivity`, `retail`, `parcels`, `accounts` |
| `dev` | our development set only | `telecom`, `library`, `home_services`, `pets` |
| `fresh` | nowhere of ours; kept for the organizers' fresh items | `utilities`, `cards`, `school`, `gym` |

`tool` is the schema the model sees, in the shape a Halo row's `tools` column takes. `confirm_first: true`
marks a tool that spends money or blocks something: the assistant asks before it calls it. The model learns
this from the tool's description, which ends with one sentence that says so, worded once per split: "Ask the
user to say yes before calling this." for train, "Only call this once the user has agreed when asked." for dev,
"Check with the user and wait for a yes before you call this." for fresh. In 14 of the 16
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

What the generator does not do yet: spell a password with capitals. Its sentences come from a bank, so they
still vary less than real speech does.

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
| `split` | `train` or `dev`. A request offers only tools of its own split. |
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

`e001.jsonl` holds the 500 requests we tune on. It was generated once, on 6 December 2026, with
`--batch e001 --seed 20261206 --dev 500`, and it does not change. The same command at the commit that added
the file writes the same bytes. A change to a dev phrase or to the dev wording would make it write other rows,
which is why the file is kept. A change to the train or fresh phrases leaves it as it is: the command still
wrote the same bytes after all 60 of those tools got their larger bank. Generator version 3 changed how every
split is worded, so from its commit on the command writes other rows; the file is what counts, and it has no
`reply` in its answers. AudioFC stays the exam for milestones.

| What it holds | Count |
|---|---|
| Requests, in AudioFC's mix of the eight categories | 500 |
| Spoken user turns, each one clip | 664 |
| Hard values | 749: 174 dates, 155 digit strings, 112 codes, 93 times, 103 phone numbers, 57 amounts, 37 emails, 18 spelled names |
| Requests with a decoy | 59 |
| Requests with a hesitation, a restart, a filler, a lead-in or an aside | 257 |
| Requests with none of the habits above | 187 |
| Longest turn | 60 spoken words |

What was checked before it was frozen:

- [check_requests.py](../tools/check_requests.py) passes, with the comparison against AudioFC's 181 functions
  and 1,417 user turns.
- [check_overlap.py](../tools/check_overlap.py) passes against `b001.jsonl`, the training rows of
  `fifty.jsonl` and a scratch batch of 30,000 training requests made with the same generator: no tool, no
  name, no code, number, phone or email of six characters or more, no sentence and no near-copy of a turn is
  on both sides. 3.2% of the runs of four words in the set also occur in that training batch; they
  are common speech such as "in the morning", and the check lists them.
- Two sessions of the coding agent read the requests against their stored answers, each on its own. One read
  all 500 rows of the candidate before last. The other read 250 of them, after all 500 of an earlier
  candidate. Neither found a wrong answer. They and a reviewer of the phrase files did find wording that could
  have led to one, 27 findings in the reviewer's count, and it was changed in the phrase bank before the
  freeze. The frozen file differs from that candidate in 69 rows at most: 55 have a later booking date, each
  checked against the row's clock, and 14 have a reworded turn, each read.
- The right tool's place among the 20 offered is spread over all 20 positions, from 14 to 35
  requests each.

```bash
uv run competition/tools/check_overlap.py --tools competition/data/tools.json \
    --train competition/data/b002.jsonl --exam competition/data/e001.jsonl
```

Run it on every new training batch. When it finds a sentence on both sides, the training phrase changes.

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
  listening led to versions 3 to 6, described in [The generator](#the-generator). Version 6 itself was not
  read by a separate reader; the session that made it read 20 of its rows that open with a fact.
- Known and kept: code letters said bare, such as "D P", which the recognizer check of each clip judges; names
  with more than one spelling, such as Rhea; letter case in network names; whether a bedtime schedule's
  `nights` are the nights before the wake-up days.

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
