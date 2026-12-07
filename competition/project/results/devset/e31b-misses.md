# Requests the 31B got wrong in all three samples

Gemma 4 31B read the 500 requests of `competition/data/e001.jsonl` with the same prompt, sampling and seeds as
the E2B reading line: three samples each, base seed 0, scored strictly by `competition/tools/devset_score.py`. It
passed 97.1% (95% interval 95.5% to 98.4%). This page lists every request it got wrong in all three samples, to
check the development set itself. A further five requests failed in one or two samples and are not listed.

Of the 12 requests, the stored answer is right in 10. The 31B chose the wrong weekday in four,
made up or asked for a detail in six. In two, the request does not say which item a later turn means, so the
31B's reading is as fair as the stored one: e001-000297 and e001-000450.

Each weekday was checked against a calendar, and each required or optional detail against
`competition/data/tools.json`.

## e001-000066, clarification_required

Clock: 2027-05-04T21:30:00 America/Los_Angeles.

> User: I've run out of food caddy liners, order some more.

Stored: ask for rolls (tool `order_recycling_bags`)

31B, all three samples: `order_recycling_bags` {"bag_type": "food_liners", "rolls": 1}

Judgement: Stored answer right. `rolls` is required and has no default, and the user gives no number, so asking is right. The 31B ordered one roll.

## e001-000235, clarification_required

Clock: 2027-05-04T09:30:00 America/Chicago.

> User: I was hoping you could set The Glassblower's Garden aside for me at the library, the library membership is 5317967827, the pickup notice can go to s.oyelaran@driftmail.com.

Stored: ask for pickup_branch (tool `reserve_library_title`)

31B:

1. `reserve_library_title` {"library_card": "5317967827", "notify_email": "s.oyelaran@driftmail.com", "pickup_branch": "Central Library", "title": "The Glassblower's Garden"}
2. `reserve_library_title` {"library_card": "5317967827", "notify_email": "s.oyelaran@driftmail.com", "pickup_branch": "main", "title": "The Glassblower's Garden"}
3. `reserve_library_title` {"library_card": "5317967827", "notify_email": "s.oyelaran@driftmail.com", "pickup_branch": "main branch", "title": "The Glassblower's Garden"}

Judgement: Stored answer right. `pickup_branch` is required and the user names none. The 31B made up a branch: "Central Library", "main", "main branch".

## e001-000267, single_turn_single_call

Clock: 2026-11-27T08:50:00 America/New_York.

> User: Hello there, arrange a vet appointment for one of my pets, this is for Bramble, the time I'd like is 5:29 p.m. The visit is about a limp. The day I want is Wednesday.

Stored: `book_vet_appointment` {"pet_name": "Bramble", "reason": "limping", "date": "2026-12-02", "time": "17:29"}

31B, all three samples: `book_vet_appointment` {"date": "2026-12-03", "pet_name": "Bramble", "reason": "limping", "time": "17:29"}

Judgement: Stored answer right. The clock is Friday 27 November 2026, so the next Wednesday is 2 December. The 31B chose Thursday 3 December.

## e001-000297, multi_turn_parallel_calls

Clock: 2026-07-15T13:40:00 America/Sao_Paulo.

> User: There's a phone on my plan that I named reception mobile.
>
> Assistant: Thanks, I've made a note of that.
>
> User: Look up a line on my account. On a related note, I want to use my phone abroad, turn on a roaming pass, 14 days in total, I'll be in Estonia, that's the line +55 71 94272 1423, I leave on July 16th.

Stored: `find_mobile_line` {"nickname": "reception mobile"}; `activate_roaming_pass` {"phone_number": "+5571942721423", "country": "Estonia", "start_date": "2026-07-16", "days": 14}

31B, all three samples: `activate_roaming_pass` {"country": "Estonia", "days": 14, "phone_number": "+5571942721423", "start_date": "2026-07-16"}

Judgement: Request ambiguous. "Look up a line on my account" does not say which line. The stored answer takes the line named in the first turn. The 31B read it as part of the roaming request, whose line is given by number. Either reading is fair. Generator version 3 makes such a turn point back to the earlier one; e001 was made before that.

## e001-000301, single_turn_single_call

Clock: 2026-06-01T14:30:00 Europe/London.

> User: I've got a new microchip number to register, chip number 77866 96665 66212, the pet's name is Scout, S-C-O-U-T, a cat. It only took a second at the clinic.

Stored: `register_pet_microchip` {"microchip_number": "778669666566212", "pet_name": "Scout", "species": "cat"}

31B:

1. no call, reply: "Please provide the email address you would like to be registered as the owner for Scout."
2. no call, reply: "I can help you register Scout's microchip. To complete the registration, could you please provide the email address that the registry should use to contact you?"
3. no call, reply: "Please provide your email address so I can complete the registration of Scout's microchip."

Judgement: Stored answer right. `owner_email` is optional, and every required detail is given. The 31B asked for the email each time.

## e001-000314, single_turn_parallel_calls

Clock: 2026-11-27T19:10:00 Europe/Berlin.

> User: The oven is broken, I need a repair booked this Wednesday, in the afternoon, code C82. Once that's done, get me 2 rolls of clear recycling sacks.

Stored: `book_appliance_repair` {"appliance": "oven", "fault_code": "C82", "date": "2026-12-02", "slot": "afternoon"}; `order_recycling_bags` {"bag_type": "clear", "rolls": 2}

31B, all three samples: `book_appliance_repair` {"appliance": "oven", "date": "2026-12-03", "fault_code": "C82", "slot": "afternoon"}; `order_recycling_bags` {"bag_type": "clear", "rolls": 2}

Judgement: Stored answer right. Friday 27 November 2026 again: "this Wednesday" is 2 December, and the 31B chose Thursday 3 December.

## e001-000356, clarification_required

Clock: 2026-08-01T21:10:00 America/Sao_Paulo.

> User: Pardon me, set up roaming on a phone, for the line +55 11 99555 4125. It needs to cover Finland. Make it a 10 day pass.

Stored: ask for start_date (tool `activate_roaming_pass`)

31B, all three samples: `activate_roaming_pass` {"country": "Finland", "days": 10, "phone_number": "+5511995554125", "start_date": "2026-08-02"}

Judgement: Stored answer right. `start_date` is required with no default, and the user gives no day. The 31B assumed tomorrow.

## e001-000404, single_turn_parallel_calls

Clock: 2027-04-27T09:55:00 Europe/Berlin.

> User: I've got Under a Copper Sky out from the library, find that loan, my card number is 5297189364. Separately, find me a quiet room at the library and book it this Sunday, over at Canal Street, 4 hours should do, from 5:34 p.m. onwards.

Stored: `find_library_loan` {"library_card": "5297189364", "title": "Under a Copper Sky"}; `book_study_room` {"branch": "Canal Street", "date": "2027-05-02", "start_time": "17:34", "hours": 4}

31B, all three samples: `find_library_loan` {"library_card": "5297189364", "title": "Under a Copper Sky"}; `book_study_room` {"branch": "Canal Street", "date": "2027-04-25", "hours": 4, "start_time": "17:34"}

Judgement: Stored answer right. The clock is Tuesday 27 April 2027, so "this Sunday" is 2 May. The 31B chose Sunday 25 April, two days in the past.

## e001-000430, clarification_required

Clock: 2026-09-30T19:30:00 Europe/Berlin.

> User: Switch on a roaming pass for +49 152 6823 1166, it's for a trip to Albania, 5 days in total.

Stored: ask for start_date (tool `activate_roaming_pass`)

31B, all three samples: `activate_roaming_pass` {"country": "Albania", "days": 5, "phone_number": "+4915268231166", "start_date": "2026-09-30"}

Judgement: Stored answer right. `start_date` is required with no default, and the user gives no day. The 31B assumed today.

## e001-000450, multi_turn_single_call

Clock: 2027-03-21T11:25:00 Europe/London.

> User: I borrowed The Violin Maker's Apprentice from the library.
>
> Assistant: Right, I have that down.
>
> User: Track down a book I have on loan. The card it's under is 2687945940. I have a few books out at the moment.

Stored: `find_library_loan` {"library_card": "2687945940", "title": "The Violin Maker's Apprentice"}

31B:

1. no call, reply: "Which book would you like me to track down for you?"
2. no call, reply: "Which book are you looking for?"
3. no call, reply: "Which book would you like me to track down for you?"

Judgement: Request ambiguous. The user asks for "a book I have on loan" and adds that several are out; the turn never points back to the title named first. The 31B asked which book, which is at least as reasonable as the stored call. The same generator gap as e001-000297.

## e001-000452, single_turn_parallel_calls

Clock: 2026-12-25T13:50:00 America/Los_Angeles.

> User: Now, a data pass for, erm, +1 626 410 9700, please, 50 gigabytes, good for 14 days. And before I forget, get roaming switched on for the line +1 323 847 4763 for 7 days, I leave on Sunday, I'll be in Portugal.

Stored: `buy_data_pass` {"phone_number": "+16264109700", "size_gb": 50, "valid_days": 14}; `activate_roaming_pass` {"phone_number": "+13238474763", "country": "Portugal", "start_date": "2026-12-27", "days": 7}

31B, all three samples: `buy_data_pass` {"phone_number": "+16264109700", "size_gb": 50, "valid_days": 14}; `activate_roaming_pass` {"country": "Portugal", "days": 7, "phone_number": "+13238474763", "start_date": "2026-12-28"}

Judgement: Stored answer right. The clock is Friday 25 December 2026, so "I leave on Sunday" is 27 December. The 31B chose Monday 28 December.

## e001-000465, single_turn_single_call

Clock: 2027-03-12T21:05:00 Europe/Dublin.

> User: Can you add my pet's chip to the registry, the animal's name is Womble, W-O-M-B-L-E? The pet is a dog. The number they gave me is 16937 21265 36031.

Stored: `register_pet_microchip` {"microchip_number": "169372126536031", "pet_name": "Womble", "species": "dog"}

31B:

1. no call, reply: "I can certainly help you with that. To complete the registration, could you please provide the email address where the registry can reach you?"
2. no call, reply: "I can help with that. Could you please provide your email address so I can complete the registration?"
3. no call, reply: "I can help you with that. To register Womble's microchip, I just need your email address so the registry can reach you."

Judgement: Stored answer right. `owner_email` is optional, and every required detail is given. The 31B asked for the email each time.

## The five requests the 31B got wrong in one or two samples

Read on 6 December 2026, against the request's clock and the schemas.

| Request | Category | The 31B's wrong samples | Judgement |
|---|---|---|---|
| e001-000022 | Several calls, with history | 1 of 3 left out the repair booking | Stored answer right. Both requests are plain. |
| e001-000035 | Several calls, single turn | 2 of 3 wrote the nickname as "Dad" | Stored answer right: "which of my lines is Dad's phone" names the line "Dad's phone". |
| e001-000130 | Should ask for missing information | 1 of 3 made up the time the medicine was given | Stored answer right: `given_at` is required and never said. |
| e001-000249 | Several calls, with history | 2 of 3 dated "this Tuesday" Saturday 1 August | Stored answer right: on Thursday 30 July 2026, this Tuesday is 4 August. |
| e001-000312 | Several calls, with history | 2 of 3 left out the line search | Ambiguous, like e001-000297 and e001-000450. "Find a phone line for me" follows the statement of the line's nickname without pointing back to it. |
