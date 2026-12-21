# Inkling 2 Small MLP-input GLP example

Exact reference adapter for
[`msuiche/Inkling-2-Small-msuiche-steered-GLP`](https://huggingface.co/msuiche/Inkling-2-Small-msuiche-steered-GLP).

Inkling 2 uses block attention residuals, not a plain per-layer residual
stream. This adapter wraps `layer.mlp` and projects its normalized input,
which is reached on every vLLM execution path including fused CUDA graphs.
It is not compatible with `residual_stream_post_layer` or the older Inkling
Small adapter.

## Requirements

- Base model `thinkingmachines/Inkling-2-Small` at revision
  `885d78bfca61a7e9a498e33cfa7ad35850533b8c`.
- Four H200 GPUs, tensor parallelism 4, DSpark, and the image digest in
  [`vllm-image-digest.txt`](vllm-image-digest.txt).
- Non-eager execution. Do not substitute an eager fallback.

## Install and serve

Run inside the pinned vLLM container with the Hugging Face cache mounted at
`/data/hf`:

```bash
export HF_HOME=/data/hf
export HF_HUB_OFFLINE=1
export INKLING2_VECTOR=/data/Inkling-2-Small-msuiche-steered-GLP.gguf
export INKLING2_ALPHA=6.0

/usr/bin/python3 /path/to/weightless/sdk/examples/inkling2-small/apply_inkling2_steering.py

vllm serve thinkingmachines/Inkling-2-Small \
  --revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c \
  --tensor-parallel-size 4 \
  --max-model-len 8192 \
  --max-num-seqs 4 \
  --enable-batch-sharded-sampling \
  --reasoning-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```

Use `/usr/bin/python3` for the patch in this image. The loader rejects a wrong
hook, spec version, rank, width, or projection mode and prints the exact file
hash at startup. At alpha 0 no projection is applied.

The published file is a conservative low-reasoning candidate. Its measured
limitations, including high-reasoning degeneration, are documented on the
model card and must be preserved when redistributing the example.
