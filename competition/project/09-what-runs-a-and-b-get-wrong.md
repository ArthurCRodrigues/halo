# What runs A and B get wrong

Run A passes 69.8% of the development set when it listens, against 50.2% for untrained E2B. About two thirds
of that gain is better decisions and one third is better hearing. The hearing that improved is digits. Names
and e-mail addresses are heard no better than before training.

This page reads the saved answers of the runs on `e002`, the development set of 985 scored requests with
three answers each. Run A trained on 5,000 spoken requests with the known answers. Run B trained on the same
recordings with the answers E2B gave when it read the requests. Every count comes from
[devset_failures.py](../tools/devset_failures.py) and is stored in
[failures-e002-ours.json](results/devset/failures-e002-ours.json). The script asks no model and no judge. It
applies the verdicts of [devset_score.py](../tools/devset_score.py) to the saved answers.

## The runs

| Run | Score | 95% interval | Gain over untrained listening |
|---|---:|---:|---:|
| Untrained E2B, listening | 50.2% | 47.2 to 53.2 | |
| Untrained E2B, reading | 73.6% | 70.9 to 76.3 | |
| Run A, listening | 69.8% | 67.1 to 72.4 | +19.6 points (16.7 to 22.5, paired) |
| Run B, listening | 63.4% | 60.6 to 66.2 | +13.2 points (10.6 to 15.8, paired) |
| Run A, reading | 85.7% | 83.8 to 87.6 | |
| Run A, listening, under AudioFC's instructions | 68.9% | 66.2 to 71.5 | |

The exam's clips are in seven Kokoro voices and the training clips in thirteen others. Run A gains on every
exam voice, from 12.8 points on the weakest to 27.3 on the strongest. Both sets come from one synthesizer, so
this page cannot say whether the gain holds for a human voice or for AudioFC's voices.

## Decisions and values

An answer can fail in its decision or in a value. A decision is whether to call, to ask for a missing detail,
to ask for a go-ahead or to decline. A value is a number, a code, a date or a name inside a call.

To separate the two, the script replaces every value in an answer's calls with the stored value and scores the
answer again. What still fails is a wrong decision or a wrong set of calls.

| Run | Score | Score with every value corrected | Lost to decisions | Lost to values |
|---|---:|---:|---:|---:|
| Untrained E2B, listening | 50.2% | 76.7% | 23.3 points | 26.5 points |
| Untrained E2B, reading | 73.6% | 77.0% | 23.0 points | 3.3 points |
| Run A, listening | 69.8% | 89.2% | 10.8 points | 19.4 points |
| Run B, listening | 63.4% | 83.8% | 16.2 points | 20.3 points |

Run A's gain of 19.6 points is 12.5 points of decisions and 7.1 points of values. Run B's gain of 13.2 points
is 7.1 of decisions and 6.2 of values.

Untrained E2B reading loses 23.0 points to decisions and almost nothing to values. Run A's 69.8% and the
reading model's 73.6% look close, and they are made of different errors. The reading model asks when it should
act, and run A acts and writes a value wrong. The reading score of untrained E2B is therefore not the ceiling
for listening, and [Run A reading](#run-a-reading) gives the measured one.

The corrected score understates slightly. A corrected lookup does not bring back the call that would have
followed it, and nine corrected answers of run A raise a question the judge was never asked, so they count as
failed.

Most of the decision gain is one habit. Untrained E2B asks for the year or the full date where the request says
"the 14th" or "this Friday": 367 of its 2,955 reading answers ask or decline where a call was due, and at least
310 of those ask for a detail. Run A does this 54 times. The tools the reading model asks about most are the
ones that take a date.

## Which values improved

The table compares each run with untrained listening on the same values, the ones both runs wrote in a call to
the right tools. The last column is untrained E2B reading, on all its values.

| Kind of value | Values | Untrained | Run A | Change, 95% interval | Run B | Reading |
|---|---:|---:|---:|---:|---:|---:|
| Digit strings | 226 | 67.7% | 95.3% | +27.6 (21.7 to 33.8) | 95.9% | 99.9% |
| Phone numbers | 165 | 67.1% | 88.1% | +21.0 (15.0 to 27.5) | 88.4% | 99.4% |
| Codes | 203 | 75.4% | 88.3% | +12.9 (8.0 to 18.1) | 89.1% | 99.8% |
| Times | 143 | 88.3% | 96.0% | +7.7 (3.5 to 12.6) | 93.9% | 99.5% |
| Dates | 326 | 85.7% | 92.5% | +6.8 (3.7 to 10.2) | 89.2% | 90.3% |
| Amounts | 88 | 97.7% | 99.2% | +1.5 (-1.5 to 5.3) | 98.1% | 98.9% |
| Names, titles, places | 452 | 87.2% | 87.9% | +0.7 (-2.0 to 3.5) | 84.7% | 99.4% |
| Spelled names | 29 | 83.9% | 81.6% | -2.3 (-16.1 to 11.5) | 82.8% | 100% |
| E-mail addresses | 70 | 17.6% | 13.3% | -4.3 (-12.9 to 3.3) | 10.3% | 98.6% |

Training repaired strings made of digits and left words alone. A name passes when it is written as stored or
when the judge rules that the two forms sound the same, so "Dottie" for "Dotty" counts as right.

Run B, which never saw a known answer, has the same column as run A. The hearing gain does not need labels.
Run B's rows are 3,765 against run A's 4,990, so the two runs differ in size as well as in the source of the
answer.

An outside recognizer heard the same exam clips before any score was taken. It wrote 238 of 242 codes, 267 of
268 digit strings, 193 of 194 phone numbers, 29 of 30 spelled names and 35 of 79 e-mail addresses. The sound of
the codes and numbers is in the clips, and run A still loses 5% to 12% of them. For e-mail addresses the
recognizer itself reaches 44%, so exact matching of an address said as words is a test no listener passes
reliably.

## What run A gets wrong

Of run A's 2,955 answers, 893 fail.

| Kind of failure | Answers | Share of failures |
|---|---:|---:|
| A value written wrong | 675 | 76% |
| A wrong decision | 182 | 20% |
| A wrong set of calls | 36 | 4% |

### Values

Correcting one kind of value at a time gives the points each kind costs run A.

| Values corrected | Score | Gain |
|---|---:|---:|
| None | 69.8% | |
| E-mail addresses | 74.7% | +4.9 |
| Names, titles, places | 74.7% | +4.9 |
| E-mail addresses, names and spelled names | 80.6% | +10.8 |
| Phone numbers, codes and digit strings | 74.3% | +4.5 |
| Dates and times | 72.8% | +3.0 |
| All of them | 89.2% | +19.4 |

Run A writes 28 of 219 e-mail addresses exactly. Where the user spells the name letter by letter it writes 10
of 50, so the letters are not used: after "ravi dot trevelyan at tallymail dot com, R A V I, T R E V E L Y A
N" the name is written `ravi.travelian` in all three answers. Where the address is said as words only it
writes 18 of 169. The training batch holds 173 addresses in 5,000 requests.

For names, titles and places the judge ruled 150 written forms different from the stored one. I read all 150.
About 80 are a near miss by ear, such as "Killen Road" for "Kiln Road", "Wamble" for "Womble" and "Grand's
tablet" for "Gran's tablet". About 22 are cut short, such as "Small Hours" for "Small Hours in Marlow". About
47 are another word, such as "work phone" for "on-call phone". None of the wrong names is a name from the
training batch, so the model is not falling back on names it memorized.

The exam's appliance fault codes are one letter and two digits, and the training batch has no code
of that shape. Run A writes 66 of 209 of them wrong, and they account for 54 of the 110 answers that break a
tool's format. The letter is written as its
spoken name ("EZ77" for Z77, "EX10" for X10, "EL83" for L83), a spoken "oh" is written as the letter O ("BO1"
for B01), or a repeated digit is dropped ("S9" for S99). Each tool's description states the pattern, and these
answers break it.

In digit strings and phone numbers the remaining errors are a repeated digit said once too often or once too few
("858663163" for 8586663163) and an extra digit after the country code ("+44916068612984" for
+4916068612984). The training batch holds 101 phone numbers; the exam holds 187.

In 35 answers run A copies the example from the tool's description where it did not catch the value:
`+447700900123` in 27 and `PT-0417` in 8. Untrained E2B does this 22 times, so training did not remove the
habit.

A date said with a month and a day is right 617 times in 628. A date said with a weekday name is
right 114 times in 182. Untrained E2B gets 28 in 122 listening and 10 in 75 reading, so run A learned most of
this from the training batch and still misses one in three. Its wrong dates are most often off by one day or
by seven.

### Decisions

| Decision | Answers that fail | What happens |
|---|---:|---|
| The tool needs a go-ahead first | 50 of 120 | 43 call without asking, 7 reply with something else |
| A required detail is missing | 59 of 180 | 24 ask for some of the missing details and not all, 21 call anyway, 8 ask for something else, 6 say they cannot help |
| No tool fits | 19 of 114 | 16 reply without declining, most often by asking for details as if a tool existed; 3 call a tool |
| Everything was given | 54 of 2,541 | 32 ask for a detail that was said, 22 say they cannot help |

Where a tool needs a go-ahead, run A passes 58% and untrained E2B passes none. Sixteen of the 40 requests pass
in all three answers, nine in none and fifteen in one or two, so the habit is half learned. It passes 26 of 30
answers for paying a library fine and 44 of 90 for the other three tools. Seven of the eight training tools
that need a go-ahead handle money, and all eight carry one sentence, "Ask the user to say yes before calling
this." The exam's four tools say it in other words. Four tools are too few to tell whether the model follows
the sentence or the kind of tool.

With one detail missing run A asks correctly in 108 of 138 answers. With two missing it
passes 12 of 39, where untrained E2B passes 32 and run B passes 32. The training batch has 64 requests with two
missing details among its 300, and run A's replies are as short as the batch's stock replies.

Run A declines too often. All 95 passing replies to "no tool fits" are one of the four sentences the training
batch uses. The same sentences appear 21 times where a tool did fit, most often on a request to open a pet's
record.

### Requests the untrained model passed

Untrained E2B passes 21 requests in all three answers that run A never passes. Six are requests with a missing
detail. Most of the others turn on a name or an e-mail address that untrained E2B wrote correctly and run A did
not, such as `ravi.grimaldi@postbox.org` and "Kiln Road".

## Run A reading

The failure reading above was written from the first four runs. Run A was then scored reading the same
requests, with the same instructions and three answers each. It was trained on recordings only and never saw
a request as text.

It passes 85.7% reading, 12.1 points above untrained E2B reading (9.7 to 14.6, paired) and 15.9 points above
its own listening (13.1 to 18.9, paired). The decisions it learned from speech carry over to text, and the 15.9
points are what run A loses by hearing.

| Audio in the request | Requests | Run A listening | Run A reading |
|---|---:|---:|---:|
| Under 6 seconds | 119 | 83.5% | 89.4% |
| 6 to 10 seconds | 264 | 79.3% | 85.4% |
| 10 to 15 seconds | 317 | 70.3% | 83.2% |
| 15 to 20 seconds | 180 | 59.3% | 86.3% |
| 20 seconds or more | 105 | 46.7% | 89.2% |

Reading, run A's score does not fall with the length of the request. Listening, it loses 37 points between the
shortest and the longest. With every value corrected run A reads at 90.6%, so 9.4 points are decisions that
are wrong in both modes. Dates said with a weekday name are among them: 71 right in 152 reading.

Run A copies an e-mail address from text less exactly than untrained E2B, 94.4% against 98.6%, and a code
98.6% against 99.8%. That is a small loss in a text skill, measured on one run.

## Run A under AudioFC's instructions

AudioFC gives a model its own instructions and its own way of writing a tool's description. Run A was trained
under ours. Scored listening to the same requests under AudioFC's, it passes 68.9% against 69.8% under ours,
a difference of 0.9 points (-0.6 to 2.4, paired). Untrained E2B passes 46.9% under AudioFC's instructions, so
the gain there is 21.9 points (19.2 to 24.7, paired).

The go-ahead is the exception. Run A asks for it in 33.3% of the cases under AudioFC's instructions and in
58.3% under ours. These are our requests and Kokoro voices, so this run says nothing about AudioFC's own
requests or voices.

## What run B shows

Run B gains as much as run A on values and about half as much on decisions.

| Category | Requests | Untrained | Run A | Run B | Reading |
|---|---:|---:|---:|---:|---:|
| One call, one turn | 319 | 54.3% | 73.4% | 68.1% | 74.0% |
| Several calls, one turn | 138 | 40.6% | 62.1% | 56.3% | 78.3% |
| One call, several turns | 196 | 54.8% | 79.3% | 76.9% | 80.1% |
| Several calls, several turns | 94 | 38.7% | 52.1% | 48.6% | 70.9% |
| A lookup, then a call | 100 | 60.3% | 68.0% | 60.3% | 92.3% |
| A detail is missing | 60 | 67.8% | 67.2% | 85.6% | 83.9% |
| A go-ahead is needed | 40 | 0.0% | 58.3% | 8.3% | 0.0% |
| No tool fits | 38 | 53.5% | 83.3% | 48.2% | 39.5% |

Run B cannot learn what its teacher does not do. Untrained E2B never asks for a go-ahead when it reads, so run
B's training rows hold 34 such answers, and run B asks in 8% of the exam's cases. Where the teacher is good, the
student follows it: run B asks for a missing detail better than run A does, in the teacher's longer wording.

## Where listening still falls behind

The score falls as the request gets longer, and the reading score does not.

| Audio in the request | Requests | Untrained listening | Run A | Untrained reading |
|---|---:|---:|---:|---:|
| Under 6 seconds | 119 | 70.3% | 83.5% | 79.8% |
| 6 to 10 seconds | 264 | 60.4% | 79.3% | 71.0% |
| 10 to 15 seconds | 317 | 49.0% | 70.3% | 72.3% |
| 15 to 20 seconds | 180 | 38.0% | 59.3% | 73.9% |
| 20 seconds or more | 105 | 26.3% | 46.7% | 76.8% |

| Dictated values in the request | Requests | Untrained listening | Run A | Untrained reading |
|---|---:|---:|---:|---:|
| None | 223 | 72.6% | 80.1% | 82.5% |
| One | 300 | 55.8% | 77.2% | 74.9% |
| Two | 303 | 41.5% | 67.0% | 63.7% |
| Three or more | 159 | 24.7% | 46.5% | 77.8% |

The training batch is shorter than the exam. It holds 47 requests with 20 seconds of audio or more among 4,990,
and the exam holds 105 among 985. Requests with three or more dictated values are 9% of the batch and 16% of
the exam.

## What the training batch lacks

Each failure above has a thin spot in the training batch behind it.

| What the exam asks | In the exam | In the training batch |
|---|---:|---:|
| Phone numbers | 187 in 985 requests | 101 in 5,000 |
| E-mail addresses | 77 | 173 |
| Spelled names | 29 | 63 |
| Codes of one letter and two digits | 59 | 0 |
| Requests with 20 seconds of audio or more | 105 | 47 |
| Requests with two missing details | 13 | 64 |
| Wordings of "ask for a go-ahead" on a tool | 1, not the training one | 1 |

The fix for each is in the generator and its tool library, for training and fresh requests only. The
development set stays as it is.

1. More e-mail addresses, most of them with the name spelled, and more spelled names. The answer has to follow
   the letters.
2. More phone numbers, codes of several shapes (one letter and digits among them), repeated digits and "oh".
3. More long requests and more requests with three values or more.
4. More requests that need a go-ahead, on tools of several kinds, with the sentence worded several ways, and
   tools that move money and need no go-ahead.
5. More requests with two or three missing details, and replies that name every one.
6. Requests where a detail is missing and the tool's description shows an example value, so that asking is
   learned in place of copying.
7. Lookups and plain requests among the "no tool fits" rows, so that declining does not spread.

## What to leave alone

- Amounts, times and choices are at 96% to 99% for run A. More data of those kinds is not needed.
- Decoys work: run A takes the unwanted value in 11 of 324 answers. Corrections work: 69% against 65% for the
  reading model.
- Requests with several calls are not a separate problem. With values corrected run A passes 92% to 93% of them.
- The tool is right: 14 answers in 2,955 call a wrong tool.
- The scorer and the development set should not change now. Both were fixed before run A was scored, and a
  change made after reading the failures would raise every listening score.

## What this page cannot tell

- Whether the gain carries to another synthesizer, to a human voice or to AudioFC's own requests. No such run
  exists.
- Whether run A lost general text ability. No text task has been run on it; [Run A reading](#run-a-reading)
  shows one small loss.
- Whether names fail for lack of data or because the audio encoder is frozen. Scoring the 500, 1,000 and 2,000
  request runs by kind of value would show whether names move at all with data.
- Whether these fixes fit the development set too closely. This page was written from `e002`, so a second set
  from tools nobody has looked at is the fair test of the next batch.

## How the reading was done

- Every number is a count over all 2,955 answers of a run, from the scorer's own verdicts.
- I read all 286 replies of run A that the judge passed. Three to five are lenient, such as "Where should I buy
  it?" passing as a question about the phone number.
- I read all 150 name pairs the judge ruled different, every failed answer of run A to the 27 missing-detail,
  24 go-ahead and 10 no-tool requests it fails, and the 21 requests listed under
  [Requests the untrained model passed](#requests-the-untrained-model-passed).
- I did not listen to any clip, and I did not read the 2,062 passing answers that are calls.
- In a request that needs a lookup, a name that only sounds the same finds nothing, by the scorer's rule. That
  costs run A seven answers ("Dottie", "Rolo", "Banjoe").
- 54 requests are passed by none of the first four runs in any answer. A separate session of the coding agent read
  all 54 against their stored answers and checked every date, number and code by script. It found no wrong
  answer and three requests open to a second reading: `e002-000375`, where the kind of bag comes from an
  earlier remark, and `e002-000592` and `e002-000702`, where "Small Hours in Marlow" can be heard as the title
  "Small Hours" and a place. They are still scored. Leaving them out would raise each of the four scores by
  about 0.2 points.
