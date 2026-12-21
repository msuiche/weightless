# Architecture-specific GLP examples

These directories contain the exact research adapters used by published model
artifacts. They complement the generic readers in `sdk/python/weightless-glp`
and `sdk/rust/weightless-glp`; they are not a claim that every GLP hook works
with every engine.

| Model | Directory | Intervention | Tested execution |
|---|---|---|---|
| NemoChonk Nano 95B A7B Preview | [`nemochonk/`](nemochonk/) | Learned reads before RMSNorm, after selected wide-residual writes | Mistral vLLM fork, CUDA graphs, `enforce_eager=False` |
| Muse Glimmer 1.5 30B NVFP4 | [`muse-glimmer/`](muse-glimmer/) | Post-layer residual projection | Custom vLLM, CUDA graphs, `enforce_eager=False` |
| Inkling 2 Small | [`inkling2-small/`](inkling2-small/) | Normalized MLP input projection | vLLM nightly, TP4, DSpark, non-eager |

Each adapter is pinned to a checkpoint and engine implementation. Read its
README and the corresponding Hugging Face card before use. Patch scripts fail
closed on unexpected source anchors or model geometry. The generic
`residual_stream_post_layer` hook is not interchangeable with a learned-read,
wide-residual, or block-attention-residual hook.

The canonical container contract and projection semantics are documented in
[`docs/spec/GLP.md`](../../docs/spec/GLP.md).
