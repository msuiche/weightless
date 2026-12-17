#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 on one DGX Spark (GB10), flags mirroring the
# previously-running stock stack verbatim (fp8 KV + fp8 indexer KV, MTP-2,
# engram offload off, 262K context). The pinned GBNetwork checkpoint ships
# its custom Qwen4Tokenizer, so --trust-remote-code is enabled only because
# MODEL_REVISION is fully pinned; --tokenizer-mode qwen4 keeps token IDs
# compatible with the base tokenizer.
#
# Steering (GLP-39) is served by the installable vLLM plugin mounted at
# /opt/weightless/plugins and pip-installed inside the container before
# vllm serve. The `&&` makes the boot fail-closed: a steering boot that
# cannot install the plugin never serves unsteered. WEIGHTLESS_STEER_PATH
# (in-container path under the mounted /root/.cache/huggingface) defaults to
# /root/.cache/huggingface/qwen4-perlayer-glp.gguf; set it empty to launch
# the stock vllm entrypoint instead.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CONFIG="${QWEN4_ENV_FILE:-$HERE/.env.qwen4}"
if [[ ! -f "$CONFIG" ]]; then
  echo "Copy $HERE/.env.qwen4.example to $CONFIG and configure it first." >&2
  exit 2
fi
# shellcheck disable=SC1090
source "$CONFIG"
: "${QWEN4_IMAGE:?}" "${MODEL_ID:?}" "${MODEL_REVISION:?}" "${HF_CACHE:?}" "${CONTAINER_NAME:?}"
: "${VLLM_PORT:?}" "${SERVED_MODEL_NAME:?}" "${MAX_MODEL_LEN:?}"
: "${GPU_MEMORY_UTILIZATION:?}" "${MAX_NUM_SEQS:?}" "${MAX_NUM_BATCHED_TOKENS:?}"
: "${QWEN4_SPEC_CONFIG:?}"

# --engram-config is passed as a JSON object; fail closed before launch if it
# is malformed rather than letting the engine crash minutes into the load.
if [[ -z "${QWEN4_ENGRAM_CONFIG:-}" ]] || ! python3 - "$QWEN4_ENGRAM_CONFIG" <<'PY'
import json
import sys

try:
    cfg = json.loads(sys.argv[1])
except Exception as exc:
    print(f"QWEN4_ENGRAM_CONFIG is not valid JSON: {exc}", file=sys.stderr)
    sys.exit(1)
if not isinstance(cfg, dict):
    print("QWEN4_ENGRAM_CONFIG must be a JSON object", file=sys.stderr)
    sys.exit(1)
if "cpu_offload" in cfg and not isinstance(cfg["cpu_offload"], bool):
    print("QWEN4_ENGRAM_CONFIG.cpu_offload must be a boolean", file=sys.stderr)
    sys.exit(1)
PY
then
  echo "Invalid QWEN4_ENGRAM_CONFIG; refusing to launch." >&2
  exit 2
fi

DRY_RUN=0
REPLACE=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --replace) REPLACE=1 ;;
    *) echo "Usage: $0 [--dry-run] [--replace]" >&2; exit 2 ;;
  esac
done

# Default steering on (GLP-39). Use ${VAR-default} (no colon): an env file
# that explicitly sets WEIGHTLESS_STEER_PATH= disables steering and selects
# the stock entrypoint.
STEER_PATH="${WEIGHTLESS_STEER_PATH-/root/.cache/huggingface/qwen4-perlayer-glp.gguf}"
STEER_ALPHA="${WEIGHTLESS_STEER_ALPHA:-1.0}"
STEER_LAYERS="${WEIGHTLESS_STEER_LAYERS:-}"

args=(run -d --restart unless-stopped --name "$CONTAINER_NAME"
  --gpus all --ipc=host --network host
  --mount "type=bind,src=$HF_CACHE,dst=/root/.cache/huggingface"
  -e HF_HUB_CACHE=/root/.cache/huggingface)
serve_args=(serve "$MODEL_ID"
  --revision "$MODEL_REVISION"
  --served-model-name "$SERVED_MODEL_NAME" --host 0.0.0.0 --port "$VLLM_PORT"
  --trust-remote-code --tokenizer-mode qwen4
  --enable-prefix-caching --enable-prompt-tokens-details
  --tensor-parallel-size 1 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --async-scheduling-depth "${ASYNC_SCHEDULING_DEPTH:-3}"
  --kv-cache-dtype "${KV_CACHE_DTYPE:-fp8}"
  --attention-config.indexer_kv_dtype "${INDEXER_KV_DTYPE:-fp8}"
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
  --engram-config "$QWEN4_ENGRAM_CONFIG"
  --speculative-config "$QWEN4_SPEC_CONFIG")

if [[ -n "$STEER_PATH" ]]; then
  # The plugin sources are vendored with the lane; the vector must live in
  # the host HF_CACHE mount (checked before launch, but not for a dry-run).
  case "$STEER_PATH" in
    /root/.cache/huggingface/*) host_vector="$HF_CACHE/${STEER_PATH#/root/.cache/huggingface/}" ;;
    *) host_vector="" ;;
  esac
  if [[ -z "$host_vector" ]]; then
    echo "WEIGHTLESS_STEER_PATH must point under /root/.cache/huggingface (the mounted HF_CACHE): $STEER_PATH" >&2
    exit 2
  fi
  PLUGINS="$HERE/../../plugins"
  if [[ ! -f "$PLUGINS/vllm/pyproject.toml" ]]; then
    echo "Plugin sources not found at $PLUGINS/vllm" >&2
    exit 2
  fi
  PLUGINS="$(cd "$PLUGINS" && pwd)"
  if [[ $DRY_RUN -eq 0 && ! -f "$host_vector" ]]; then
    echo "Steering requested but $host_vector is missing." >&2
    echo "  hf download msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39 --revision d1a5dea6131c7b7766603cb7d9e406b2227bf9f6 --include '*.gguf' --local-dir $HF_CACHE" >&2
    exit 2
  fi
  args+=(--mount "type=bind,src=$PLUGINS,dst=/opt/weightless/plugins,readonly"
    -e "WEIGHTLESS_STEER_PATH=$STEER_PATH"
    -e "WEIGHTLESS_STEER_ALPHA=$STEER_ALPHA")
  if [[ -n "$STEER_LAYERS" ]]; then
    args+=(-e "WEIGHTLESS_STEER_LAYERS=$STEER_LAYERS")
  fi
  # Fail-closed: a failed pip install stops the entrypoint and vllm never
  # starts. "$@" carries the original serve command below.
  args+=(--entrypoint bash "$QWEN4_IMAGE" -c
    'cp -a /opt/weightless/plugins /tmp/weightless-plugins && python3 -m pip install --no-deps --no-build-isolation /tmp/weightless-plugins/vllm && exec vllm "$@"'
    vllm "${serve_args[@]}")
else
  # Steering disabled: stock vllm entrypoint, no plugin mount/install.
  args+=(--entrypoint vllm "$QWEN4_IMAGE" "${serve_args[@]}")
fi
if [[ $DRY_RUN -eq 1 ]]; then
  printf '%q ' docker "${args[@]}"; printf '\n'; exit 0
fi
# Direct/default launch refuses an existing container. Only the explicit
# --replace path (used by the wizard after its confirmation) removes the
# exact named container, and only when it exists.
if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  if [[ $REPLACE -eq 1 ]]; then
    docker rm -f "$CONTAINER_NAME"
  else
    echo "Container $CONTAINER_NAME already exists. Stop/remove it explicitly, pass --replace, or choose another name." >&2
    exit 3
  fi
fi
mkdir -p "$HF_CACHE"
docker "${args[@]}"
echo "Container started; generation is not yet verified."
