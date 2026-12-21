#!/usr/bin/env python3
"""Generate with Muse Glimmer and the included post-layer GLP v3 adapter."""
import argparse

from vllm import LLM, SamplingParams
import muse_steer

BASE = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"

parser = argparse.ArgumentParser()
parser.add_argument("--glp", required=True)
parser.add_argument("--prompt", required=True)
parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh"), default="low")
parser.add_argument("--max-tokens", type=int, default=4096)
args = parser.parse_args()

llm = LLM(
    model=BASE,
    revision=REVISION,
    trust_remote_code=True,
    tensor_parallel_size=1,
    max_model_len=8192,
    enable_prefix_caching=False,
    enforce_eager=False,
)
print("GLP:", muse_steer.load_candidate(args.glp))
params = SamplingParams(
    temperature=0.0,
    top_p=1.0,
    max_tokens=args.max_tokens,
    stop_token_ids=[200008],
)
outputs = llm.chat(
    [[{"role": "user", "content": args.prompt}]],
    params,
    chat_template_kwargs={"reasoning_effort": args.effort},
)
print(outputs[0].outputs[0].text)
