# outsider_data

Case briefings for the experimental outside-investigator mode (`--outsider_detective`).
In this mode the detective is not a character in the story. It has no script and gets only this briefing.
The original data (`LiarMMG_50_data/`, `english/`) is not modified.

There is one file per source script, named after `variants.jsonl` `script`.
`variants` lists the LiarMMG variants the briefing was checked for.

| field | content |
|---|---|
| `victims` | must equal every character's `victims` (checked on load) |
| `setting`, `victim_profile` | background known to everyone in the story |
| `characters` | every character (checked against `script_info.json`), with a public role only |
| `discovery` | that the body was found, and where and when, without the cause of death or who found it |
| `gm_questions_answered_by_brief` | GM.csv questions the briefing itself answers; WellPlay reports a score without them |
| `provenance` | how the briefing was written and what was left out |

The evaluation uses `final_result/GM.csv`, the GM question set: the variant's file, or the `english/` file for the `original` condition.

Briefings exist for all 22 scripts (LM01–LM50). Sin was written by hand; the other 21 were drafted from the original scripts with the same rules and checked on load (victims, character list, GM question text) and for cause-of-death leaks.
Some briefings mark relationship questions in `gm_questions_answered_by_brief` when a public role states the answer.
