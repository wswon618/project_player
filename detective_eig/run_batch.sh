#!/usr/bin/env bash
# Full pass over all LiarMMG variants x conditions against one running vLLM server.
# Resumable: an episode is skipped when a summary.json for it already exists in OUT.
# Usage: OUT=logs_detective/full_<tag> WORKERS=4 bash detective_eig/run_batch.sh
set -uo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:?set OUT}"; WORKERS="${WORKERS:-4}"; PYTHON="${PYTHON:-python}"
mkdir -p "$OUT/console"
"$PYTHON" - > "$OUT/jobs.txt" <<'PY'
from detective_eig.data import load_variants, CONDITIONS
for v in load_variants():
    for c in CONDITIONS:
        print(v["id"], c)
PY
run_one() {
  v="$1"; c="$2"
  if ls "$OUT"/runs/"${v}_${c}"_*/summary.json >/dev/null 2>&1; then echo "SKIP $v $c"; return 0; fi
  rm -rf "$OUT"/runs/"${v}_${c}"_*          # incomplete earlier attempt
  t0=$(date +%s)
  # EXTRA_ARGS: passed through to detective_eig.run (e.g. "--budget_multiplier 0")
  HF_HUB_OFFLINE=1 "$PYTHON" -m detective_eig.run --variant "$v" --condition "$c" --allow_non_dev \
      --out_root "$OUT/runs" ${EXTRA_ARGS:-} > "$OUT/console/${v}_${c}.log" 2>&1
  echo "DONE $v $c exit=$? $(( $(date +%s) - t0 ))s $(date +%T)"
}
export -f run_one; export OUT PYTHON EXTRA_ARGS
echo "START $(date '+%F %T') workers=$WORKERS jobs=$(wc -l < "$OUT/jobs.txt") extra_args=[${EXTRA_ARGS:-}]"
xargs -P "$WORKERS" -L 1 bash -c 'run_one "$0" "$1"' < "$OUT/jobs.txt"
echo "END $(date '+%F %T')"
