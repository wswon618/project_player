#!/usr/bin/env bash
# vLLM server for detective_eig (spec 16.5). GPU 1 only for this project.
# Served name "Qwen" on port 9999 matches the original utils/Chat_utils.py ("qwen").
#
# Environment overrides:
#   PYTHON            python interpreter with vllm installed   (default: python)
#   EXTRA_LD_PATH     prepended to LD_LIBRARY_PATH, e.g. a conda env's lib/ when the
#                     system libstdc++ lacks CXXABI_1.3.15        (default: empty)
#   CUDA_VISIBLE_DEVICES, MODEL, PORT
#   MAX_MODEL_LEN (default 32768), GPU_UTIL (default 0.90), EXTRA_VLLM_ARGS (appended as is)
#   72B-AWQ on one 48 GB GPU: MAX_MODEL_LEN=16384 GPU_UTIL=0.985 EXTRA_VLLM_ARGS="--max-num-seqs 4"
#   with VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 (otherwise CUDA graph capture runs out of memory)
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
if [[ -n "${EXTRA_LD_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${EXTRA_LD_PATH}:${LD_LIBRARY_PATH:-}"
fi
PYTHON="${PYTHON:-python}"
MODEL="${MODEL:-Qwen/Qwen2.5-32B-Instruct-AWQ}"
PORT="${PORT:-9999}"
LOG_DIR="$(cd "$(dirname "$0")/.." && pwd)/logs_detective"
mkdir -p "$LOG_DIR"
exec "$PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --served-model-name Qwen \
  --host 127.0.0.1 --port "$PORT" \
  --max-model-len "${MAX_MODEL_LEN:-32768}" --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
  --seed 0 ${EXTRA_VLLM_ARGS:-} 2>&1 | tee -a "$LOG_DIR/vllm_server.log"
