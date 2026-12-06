# Data

The tools and requests that the generator and the development set start from. Check both files with
[check_requests.py](../tools/check_requests.py) after every change.

## tools.json

Ten tools a phone assistant could call, in domains AudioFC does not cover. Each one has a `split`:

| Split | Where it appears | Tools |
|---|---|---|
| `train` | training data only | `pay_bill`, `send_money`, `set_alarm`, `refill_prescription`, `join_wifi_network`, `check_gift_card_balance` |
| `dev` | our development set only | `top_up_mobile_credit`, `renew_library_loan` |
| `fresh` | nowhere of ours; kept for the organizers' fresh items | `submit_meter_reading`, `freeze_card` |

`tool` is the schema the model sees, in the shape a Halo row's `tools` column takes. `confirm_first: true`
marks a tool that moves money or blocks a card: the assistant asks before it calls it.

The checker refuses a tool whose name or description is 80% or more similar to one of AudioFC's 181
functions. The closest of the ten scores 0.53.

## fifty.jsonl

Fifty hand-written requests, 40 on train tools and 10 on dev tools. Each was written backwards from the tool
call that answers it. One line holds:

| Field | Content |
|---|---|
| `id` | `h001` to `h040` for train, `d001` to `d010` for dev |
| `split` | `train` or `dev`. A request offers only tools of its own split. |
| `category` | `single_call`, `parallel_calls`, `multi_turn`, `sequential_calls`, `clarify`, `confirm` or `no_tool` |
| `context` | Date and time, timezone, locale and currency |
| `tools` | Names of the tools on offer, from `tools.json` |
| `turns` | User turns carry `written` and `spoken`. Assistant turns carry `text` or `tool_calls`; a `tool` turn carries a result. |
| `known_answer` | `decision` is `tool_call` with `tool_calls`, `confirm` with `pending_calls`, `clarify` with the `missing` parameters, or `no_tool` |
| `hard_values` | Arguments that are hard to hear: `arg` of call `call`, as `said` in the written turns, and its `kind` |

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
