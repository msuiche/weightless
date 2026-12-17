#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 on one DGX Spark (GB10), flags mirroring the
# previously-running stock stack verbatim. No steering: no GLP vector
# exists for this arch yet.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CONFIG="${QWEN4_ENV_FILE:-$HERE/.env.qwen4}"
if [[ ! -f "$CONFIG" ]]; then
  echo "Copy $HERE/.env.qwen4.example to $CONFIG and configure it first." >&2
  exit 2
fi
# shellcheck disable=SC1090
source "$CONFIG"
: "${QWEN4_IMAGE:?}" "${MODEL_ID:?}" "${HF_CACHE:?}" "${CONTAINER_NAME:?}"
: "${VLLM_PORT:?}" "${SERVED_MODEL_NAME:?}" "${MAX_MODEL_LEN:?}"
: "${GPU_MEMORY_UTILIZATION:?}" "${MAX_NUM_SEQS:?}" "${MAX_NUM_BATCHED_TOKENS:?}"
: "${QWEN4_SPEC_CONFIG:?}"

args=(run -d --restart unless-stopped --name "$CONTAINER_NAME"
  --gpus all --ipc=host --network host
  --mount "type=bind,src=$HF_CACHE,dst=/root/.cache/huggingface"
  -e HF_HUB_CACHE=/root/.cache/huggingface)
serve_args=(serve "$MODEL_ID"
  --served-model-name "$SERVED_MODEL_NAME" --host 0.0.0.0 --port "$VLLM_PORT"
  --trust-remote-code --enable-prefix-caching --enable-prompt-tokens-details
  --tensor-parallel-size 1 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --async-scheduling-depth "${ASYNC_SCHEDULING_DEPTH:-3}"
  --kv-cache-dtype "${KV_CACHE_DTYPE:-fp8}"
  --attention-config.indexer_kv_dtype "${INDEXER_KV_DTYPE:-fp8}"
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
  --engram-config "$QWEN4_ENGRAM_CONFIG"
  --speculative-config "$QWEN4_SPEC_CONFIG")
args+=(--entrypoint vllm "$QWEN4_IMAGE" "${serve_args[@]}")
if [[ ${1:-} == --dry-run ]]; then
  printf '%q ' docker "${args[@]}"; printf '\n'; exit 0
fi
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
mkdir -p "$HF_CACHE"
docker "${args[@]}"
echo "Container started; generation is not yet verified."
