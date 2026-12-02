# detective_eig

Detective-centred case understanding and question EIG on LiarMMG. Experiment log: [`EXPERIMENTS.md`](../EXPERIMENTS.md).
Experiment 1 (participant detective) spec: [`PLAYER_design_spec_v2.md`](../PLAYER_design_spec_v2.md); experiment 2
(outside investigator) method and best result (10/43): [`RESULTS_outsider_eig.md`](../RESULTS_outsider_eig.md); evaluation metrics:
[`QUESTION_EVAL_METRICS.md`](../QUESTION_EVAL_METRICS.md). The original PLAYER code (`main.py`,
`Game_Framework.py`) is untouched.

## Requirements

- Python env with `vllm` (tested 0.19.1) and `openai` for running; `pytest` for tests.
- One GPU for `Qwen/Qwen2.5-32B-Instruct-AWQ` (about 43 GB used with the settings below).
- Data: `LiarMMG_50_data/` and the original `english/` (WellPlay questions for the original condition).

## Run

```bash
# 1. model server (default GPU 1, port 9999)
#    PYTHON=<python with vllm>  EXTRA_LD_PATH=<conda env>/lib  (only if libstdc++ lacks CXXABI_1.3.15)
tmux new-session -d -s player -n vllm "PYTHON=python bash detective_eig/serve_vllm.sh"

# 2. one episode (dev variants LM01/LM02 only unless --allow_non_dev)
HF_HUB_OFFLINE=1 python -m detective_eig.run --variant LM01 --condition strategic
#   --condition original | fixed | strategic
#   --npc_visibility private|public   --budget_multiplier 2   --no_wellplay

# 3. tests (no server needed)
python -m pytest -q -p no:cacheprovider detective_eig/tests

# 4. offline validation of the NPC policy checker on logged runs (needs the server)
python -m detective_eig.replay_policy --runs 'logs_detective/runs/LM0*'

# 5. all 50 variants x 3 conditions (resumable; EXTRA_ARGS are passed to detective_eig.run)
OUT=logs_detective/full_<tag> WORKERS=4 PYTHON=python bash detective_eig/run_batch.sh
OUT=logs_detective/noq_<tag> EXTRA_ARGS="--budget_multiplier 0" bash detective_eig/run_batch.sh   # no-question baseline

# 6. redo only post-FINISH scoring of a run whose scoring crashed (dialogue is reused)
python -m detective_eig.rescore logs_detective/full_<tag>/runs/<run_dir>

# 7. outside investigator, best setting (10/43), split across vLLM servers (one per port)
SERVERS="9996 9997 9998 9999" OUT=logs_detective/outsider_best PYTHON=python bash detective_eig/run_outsider_best.sh

# 8. evaluation metrics and charts from finished runs (no LLM calls)
python -m detective_eig.analysis.eval_metrics logs_detective/outsider_best_g1 logs_detective/outsider_best_g2 ...
python -m detective_eig.analysis.plot_eval --runs logs_detective/outsider_best_g1 ... --label 32B --out figures/eval_32b
```

A second server on another GPU: `CUDA_VISIBLE_DEVICES=0 PORT=9996 bash detective_eig/serve_vllm.sh`; pass it to a run
with `--base_url http://127.0.0.1:9996/v1`. 72B across two GPUs:
`CUDA_VISIBLE_DEVICES=2,3 PORT=9995 MODEL=Qwen/Qwen2.5-72B-Instruct-AWQ EXTRA_VLLM_ARGS='--tensor-parallel-size 2'`.

Outside-investigator options (experiment 2, see `RESULTS_outsider_eig.md` "구현 옵션"): `--outsider_detective`, `--scene_facts`, `--structured_hyps`,
`--obs_all_players`, `--eig_select_k K`, `--bayes_update`, `--sim_likelihood_n N`/`--sim_alpha`, `--casefile_update`,
`--casefile_judge batch_v1|per_fact`, `--question_hint v1|v2`, `--finish_posterior check|force`, `--max_rewrites`,
`--request_timeout`, `--base_url`; earlier experiments: `--soft_bayes`, `--liar_mix`, `--hyp_tests`.

Experimental options (off by default): `--script_casefile` (case notes from the detective's own
script before the first turn), `--casefile_quotes` (notes must quote the script verbatim),
`--forbid_self_accusation` (FINISH may not name the detective), `--outsider_detective` (the detective is an
outside investigator with only a case briefing from `outsider_data/`; all characters are NPCs; WellPlay uses GM.csv;
briefings exist for all 22 scripts), `--discussion_rounds K` (PLAYER-style public discussion among the players,
self-introductions + K open-talk rounds, before the detective's questions; the detective only watches),
`--max_tokens` (per-call completion limit), `--contradiction_check` (E8: a separate
contradiction-check call before FINISH; output in `contradiction.json`), `--third_party_hint` (E8: ASK prompt
advises verifying a claim through a third player), `--suspect_probe` (E8: measurement-only P(killer) per player
after every turn, `probes.jsonl`), condition `noclue` (E8: fixed liar, clue block removed; select with `CONDS`).
Offline: `python -m detective_eig.subq_judge <batch>` (sub-question judge per turn), `python -m detective_eig.qs_eval`
(question-selection items). See `PLAYER_design_spec_v2.md`.

72B on one 48 GB GPU: `MODEL=Qwen/Qwen2.5-72B-Instruct-AWQ MAX_MODEL_LEN=16384 GPU_UTIL=0.985
EXTRA_VLLM_ARGS='--max-num-seqs 4' VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 bash detective_eig/serve_vllm.sh`
(run with `--max_tokens 4096` or less so prompt + completion fit).

Batch restricted to some conditions: `CONDS=fixed,strategic OUT=... bash detective_eig/run_batch.sh`.
Aggregate / compare batches: `python -m detective_eig.aggregate <batchA> [<batchB> --compare]`.

Without a vLLM server, `--api hf` runs through the Hugging Face Inference Providers router
(`--hf_model`, default `Qwen/Qwen3-32B:deepinfra`; `HF_TOKEN` in env or `.env`; cost ledger with `--budget_usd`).
This is a different model from the main experiments.

## Modules

| spec module | file |
|---|---|
| turn runner, budget, termination | `runner.py` (`Runner.run`) |
| detective prompts / JSON contract | `prompts.py` (`DETECTIVE_SYSTEM`, `ASK_CONTRACT`) |
| question translation & range check | `runner.py` (`judge:translate`) + `validate.validate_ask` (target) |
| NPC responder (honest / murderer / fixed liar / strategic liar) | `runner.py` (`_npc_reply`), `prompts.py` |
| NPC policy check (judge statements + code quote verification, record-only) | `policy.py`, offline validation `replay_policy.py` |
| hypothesis recorder / checker | `validate.py` |
| EIG calculator, reference Bayes | `eig.py` |
| final evaluator | `scoring.py` (murderer, additional liar, secret), `wellplay.py` |
| outside investigator: simulated likelihoods, casefile update, coverage fill | `runner.py` (`_sim_likelihood`, `_casefile_update`, `_coverage_fill`, `_select_by_eig`) |
| evaluation metrics and charts (offline) | `analysis/eval_metrics.py`, `analysis/plot_eval.py` |
| data / conditions | `data.py` |

## Outputs (`logs_detective/runs/<variant>_<condition>_<time>/`)

- `case.json` — condition, detective, NPCs, script transforms applied
- `turns.jsonl` — per turn: ASK output (frozen before the answer), EIG, question
  program, NPC reply, extracted answer, policy check (env only), match,
  reference Bayes posterior, detective's own update
- `finish.json` — FINISH output and attempts
- `wellplay.json` — WellPlay items and scores (common vs condition-specific)
- `summary.json` — end reason, budget use, call counts, scores
- `llm_calls.jsonl` — every prompt/reply (audit)

Fields ending in `_env_only` contain environment knowledge and must not be fed
back to the detective.
