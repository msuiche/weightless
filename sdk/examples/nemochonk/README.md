# NemoChonk learned-read GLP example

Exact reference adapter for
[`msuiche/NemoChonk-Nano-95B-A7B-Preview-msuiche-steered-GLP`](https://huggingface.co/msuiche/NemoChonk-Nano-95B-A7B-Preview-msuiche-steered-GLP).

The published rank-3 vector is applied to every learned read produced after a
selected wide-residual write, before RMSNorm, and to the final readout. The
block-input read, persistent hyperstream buffer, pending writes, and MTP draft
model are not projected. `residual_stream_post_layer` is the GLP metadata hook
name; the learned-read adapter defines the precise model-specific site.

## Requirements

- Base model `mistralai/NemoChonk-Nano-95B-A7B-Preview` at revision
  `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
- Mistral NemoChonk vLLM source at
  `16916ca8d880553d3fa46e40715654c1b6d2f2c3`.
- One H200 and the precompiled wheel base used by the source pin.
- Non-eager CUDA-graph execution. Do not substitute `enforce_eager=True`.

## Install and run

From the weightless repository root:

```bash
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git /opt/vllm
git -C /opt/vllm checkout 16916ca8d880553d3fa46e40715654c1b6d2f2c3
pip install -r /opt/vllm/requirements/build/cuda.txt
cd /opt/vllm
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 \
  pip install -e '.[runai]' --no-build-isolation

python3 /path/to/weightless/sdk/examples/nemochonk/nemochonk_base_patch.py
python3 /path/to/weightless/sdk/examples/nemochonk/rank2_patch.py
python3 /path/to/weightless/sdk/examples/nemochonk/read_project_patch.py
python3 /path/to/weightless/sdk/examples/nemochonk/generate.py \
  --glp /path/to/nemochonk-read-rank3-v3.gguf \
  --prompt "Explain how a compiler produces an executable." \
  --effort low
```

When vLLM is not under `/opt/vllm`, set `NEMOCHONK_MODEL_PY`,
`NEMOCHONK_WIDE_PY`, and `NEMOCHONK_RUNNER_PY` to the corresponding source
files. The patchers refuse unexpected source anchors.

`generate.py` validates the GGUF metadata, writes an explicit control file for
the engine, and checks the acknowledgement when available. The included
`apply_transformers.py` and `captain_vector.py` are the exact helper snapshots
used for the release validation, kept here for reproducibility.
