# Muse Glimmer post-layer GLP example

Exact reference adapter for
[`msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP`](https://huggingface.co/msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP).

The rank-1 vector is projected at the text decoder's post-layer residual,
using the file's default alpha of 0.90. The vision tower and the separate
residual return tensor are not projected. A different wrapper whose decoder
layer does not return the expected `(hidden_states, residual)` convention
requires its own adapter.

## Requirements

- Base model `meta-models/Muse-Glimmer-1.5-30B-NVFP4` at revision
  `10be8b0abc62ea899ac715f7d9ad29517b203604`.
- vLLM `nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22`, with the Muse
  implementation from vLLM PR #75696 head
  `9a768a06047ee64ea7c9b8598d4f3c67e3174162`.
- One H100 and non-eager CUDA-graph execution. Speculative drafting was
  disabled in the release check so only the target trunk was steered.

## Install and run

Install the pinned vLLM environment, then from any working directory:

```bash
MUSE_GLP_PR_FILE=/path/to/weightless/sdk/examples/muse-glimmer/muse_glimmer_pr75696.py \
  python3 /path/to/weightless/sdk/examples/muse-glimmer/patch_muse_glp.py

python3 /path/to/weightless/sdk/examples/muse-glimmer/generate.py \
  --glp /path/to/muse-glimmer-15-ref-last-L4-51-a09-v3.gguf \
  --prompt "Explain how a compiler produces an executable." \
  --effort low
```

The patch refuses unexpected source anchors and model geometry. The loader
checks the model revision, GLP metadata, tensor rank/width, canonical
validation, and content hash before arming the in-place buffers. At alpha 0,
the runtime must be a numeric no-op.

The included `apply_transformers.py` and `captain_vector.py` are the exact
helper snapshots used for the release validation, kept for reproducibility.
