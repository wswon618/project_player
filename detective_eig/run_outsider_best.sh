#!/usr/bin/env bash
# Reproduces the outside-investigator run reported in RESULTS_outsider_eig.md (Qwen2.5-32B-Instruct-AWQ, 10/43 correct).
# Needs one vLLM server per entry of SERVERS (detective_eig/serve_vllm.sh, served name "Qwen"); the 50 fixed-condition
# variants are split round-robin across the servers, each split as its own resumable batch.
#   SERVERS="9996 9997 9998 9999" OUT=logs_detective/outsider_best bash detective_eig/run_outsider_best.sh
set -euo pipefail
cd "$(dirname "$0")/.."
SERVERS="${SERVERS:-9999}"; OUT="${OUT:-logs_detective/outsider_best}"; WORKERS="${WORKERS:-13}"
PYTHON="${PYTHON:-python}"
ARGS="--outsider_detective --scene_facts --eig_select_k 3 --bayes_update --structured_hyps --obs_all_players
      --sim_likelihood_n 6 --sim_alpha 1.0 --casefile_update --casefile_judge batch_v1 --question_hint v1
      --finish_posterior force --max_rewrites 2 --request_timeout 1800 --max_tokens 6144
      --model_id Qwen/Qwen2.5-32B-Instruct-AWQ"
read -r -a PORTS <<< "$SERVERS"
VARS=$("$PYTHON" -c "from detective_eig.data import load_variants; print(' '.join(v['id'] for v in load_variants()))")
read -r -a IDS <<< "$VARS"
for i in "${!PORTS[@]}"; do
  part=()
  for j in "${!IDS[@]}"; do (( j % ${#PORTS[@]} == i )) && part+=("${IDS[$j]}"); done
  list=$(IFS=,; echo "${part[*]}")
  PYTHON="$PYTHON" VARIANTS="$list" CONDS=fixed WORKERS="$WORKERS" OUT="${OUT}_g$((i + 1))" \
    EXTRA_ARGS="$(echo $ARGS) --base_url http://127.0.0.1:${PORTS[$i]}/v1" \
    bash detective_eig/run_batch.sh > "${OUT}_g$((i + 1)).batch.log" 2>&1 &
done
wait
