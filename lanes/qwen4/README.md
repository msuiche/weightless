# Qwen4-35B-A3B TP=1 lane — single DGX Spark, NVFP4

Local lane wrapping the stock Qwen4-35B-A3B-NVFP4 stack that ran on this
node before weightless (image `vllm/vllm-openai:qwen4-arm64-cu132`), with
the serve flags preserved verbatim: fp8 KV cache + fp8 indexer KV dtype,
MTP-2 speculative decoding (`draft_lm_head_quantization: nvfp4`), engram
CPU offload off, 262K context, prefix caching, qwen4 tool/reasoning
parsers. No GLP steering vector exists for this arch yet.

Bring up: `weightless serve qwen4` (or the lane index from `weightless serve`).
