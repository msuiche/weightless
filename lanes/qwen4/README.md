# Qwen4-35B-A3B TP=1 lane — single DGX Spark, NVFP4 + GLP-39

Local lane wrapping the stock Qwen4-35B-A3B-NVFP4 stack that ran on this
node before weightless, with the serve flags preserved verbatim: fp8 KV
cache + fp8 indexer KV dtype, MTP-2 speculative decoding
(`draft_lm_head_quantization: nvfp4`), engram CPU offload off, 262K context,
prefix caching, qwen4 tool/reasoning parsers.

Provenance and immutable pins:

- **Model:** [`GBNetwork/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/GBNetwork/Qwen4-35B-A3B-NVFP4)
  — a third-party NVFP4 quant of the official Qwen4-35B-A3B base — pinned to
  revision `5a429bd40c024531c5bd588b2160ca65b90a177c` (`MODEL_REVISION`,
  passed as `--revision` to vLLM).
- **Image:** the official vLLM image
  `vllm/vllm-openai:qwen4-arm64-cu132@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67`.
  The digest is pinned immutably.
- **Tokenizer / trust:** the pinned GBNetwork checkpoint ships its custom
  Qwen4Tokenizer, so the lane passes `--trust-remote-code` together with
  `--tokenizer-mode qwen4` (tokenizer-compat changes token IDs). Trust is
  limited to the fully pinned checkpoint revision above, served by the
  digest-pinned official image.
- **Steering vector:** pinned to revision
  `d1a5dea6131c7b7766603cb7d9e406b2227bf9f6` (see below).

## Steering (GLP-39)

The shipping vector is
**`qwen4-perlayer-glp.gguf`**, per-layer diff of means, published at
[`msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39`](https://huggingface.co/msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39)
(gated — fetch with an HF token). Serving alpha is **1.0**; layers are
unset (whatever the file declares). Put the vector at the root of the host
HF cache, which is mounted at `/root/.cache/huggingface` in the container:

```sh
hf download msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39 \
  --revision d1a5dea6131c7b7766603cb7d9e406b2227bf9f6 \
  --include "*.gguf" --local-dir "$HF_CACHE"
```

The lane serves steering through the installable vLLM plugin rather than a
source hotfix. When steering is enabled, `serve-qwen4.sh`:

- refuses to launch unless the vector exists in the host `HF_CACHE`;
- mounts the repo's `plugins/` tree read-only at `/opt/weightless/plugins`;
- passes `WEIGHTLESS_STEER_PATH`, `WEIGHTLESS_STEER_ALPHA` (default `1.0`),
  and optional `WEIGHTLESS_STEER_LAYERS`;
- copies the small plugin tree to writable container-local storage, then uses
  a fail-closed bash entrypoint:
  `cp -a /opt/weightless/plugins /tmp/weightless-plugins && python3 -m pip install --no-deps --no-build-isolation /tmp/weightless-plugins/vllm && exec vllm "$@"`
  — if the copy or plugin installation fails, vLLM never starts unsteered.

The example env defaults steering on with
`WEIGHTLESS_STEER_PATH=/root/.cache/huggingface/qwen4-perlayer-glp.gguf`.
**To disable steering** (stock vLLM entrypoint, no plugin mount, no vector
required), set it empty in `.env.qwen4`:

```sh
WEIGHTLESS_STEER_PATH=
```

`serve-qwen4.sh` validates `QWEN4_ENGRAM_CONFIG` as a JSON object before
launch. Direct/default launch refuses an existing container. Only the
explicit `--replace` path removes it: the wizard's confirmed redeploy
appends `--replace` to the boot script invocation in `deploy_commands`,
which removes only the exactly named `$CONTAINER_NAME` container when it
exists. `bash lanes/qwen4/serve-qwen4.sh --dry-run` renders the exact docker
command without requiring the vector or touching Docker.

## Bring up

```sh
python3 weightless.py serve qwen4
```

The wizard path is `python3 weightless.py` (pick Qwen4) or
`python3 weightless.py setup`; both render `.env.qwen4` from
`.env.qwen4.example`.

| file | what it is |
|---|---|
| `serve-qwen4.sh` | stock-flag launcher with optional GLP-39 plugin boot, engram JSON validation, dry-run, and zombie-container refusal |
| `.env.qwen4.example` | full config with `<user>` placeholder and steering defaults (the real `.env.qwen4` is gitignored) |
| `../../plugins/vllm/` | the vLLM plugin installed into the container at boot (mounted from `qwen4/plugins/` on the remote) |

## Validation status

The **stock** configuration was validated on GB10: boot + 4/4 smoke
(endpoint, chat, tool-call, omp headless). That validation did not exercise
GLP-39 steering. The GLP-39 plugin integration here is **new and not yet
live-validated on hardware**; only its structural checks run offline:

```sh
python3 tests/structure/test-qwen4-steering-structure.py
bash -n lanes/qwen4/serve-qwen4.sh
```
