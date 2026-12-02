# Outside investigator, Qwen2.5-32B-Instruct-AWQ (best run, 2026-12-02)

Method and discussion: [RESULTS_outsider_eig.md](../../RESULTS_outsider_eig.md). Reproduce with
`detective_eig/run_outsider_best.sh` (settings listed there).

`per_game.csv`: one row per victim for the 50 fixed-condition variants.

| column | meaning |
| --- | --- |
| variant, script | LiarMMG variant id and its script |
| end_reason | `budget_exhausted_finish` = played to the end; anything else = the run failed and is not scored |
| questions_used, budget | questions asked / allowed (2 × number of players) |
| victim, true_killers, accused | the victim, the answer key's killers, the investigator's final accusation |
| victim_correct | 1 if the accused set equals the true killers for this victim |
| game_correct | 1 if every victim of the variant is correct |

Summary: 43 of 50 variants finished, 10 correct (23%). 7 failed (LM40, LM44, LM45, LM46, LM47, LM50: context overflow;
LM26: candidate-format error); both failure causes are handled in the current code (timeline/casefile caps, extra
candidates trimmed).
