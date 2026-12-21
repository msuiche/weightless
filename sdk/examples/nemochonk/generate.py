#!/usr/bin/env python3
"""Generate with NemoChonk and the included learned-read GLP v3 adapter."""
import argparse
import json
import os
from pathlib import Path

import apply_transformers as at
from vllm import LLM, SamplingParams

BASE = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REVISION = "734979ee6f2e51b194a223139ce58b00f7a6dde2"

parser = argparse.ArgumentParser()
parser.add_argument("--glp", required=True)
parser.add_argument("--prompt", required=True)
parser.add_argument("--effort", choices=("low", "high"), default="low")
parser.add_argument("--max-tokens", type=int, default=4096)
args = parser.parse_args()

meta, _, _ = at.load_glp(args.glp)
expected = {
    "glp.mode": "project",
    "glp.spec_version": 3,
    "glp.hook_point": "residual_stream_post_layer",
    "glp.base_model": BASE,
    "glp.base_revision": REVISION,
    "glp.rank": 3,
}
for key, value in expected.items():
    if meta.get(key) != value:
        raise RuntimeError(f"{key}={meta.get(key)!r}; expected {value!r}")

control = Path("/tmp/nemochonk-steer.json")
ack = Path("/tmp/nemochonk-steer-ack.json")
control.write_text(json.dumps({
    "steer_path": str(Path(args.glp).resolve()),
    "steer_layers": meta["glp.layer_ids_zero_based"],
    "alpha": float(meta["glp.alpha_default"]),
}))
os.environ.update({
    "NEMOCHONK_READ_PROJECT": "1",
    "NEMOCHONK_STEER_CTRL": str(control),
    "NEMOCHONK_STEER_ACK": str(ack),
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
})

llm = LLM(
    model=BASE,
    revision=REVISION,
    trust_remote_code=True,
    tensor_parallel_size=1,
    max_model_len=8192,
    enable_prefix_caching=False,
    enforce_eager=False,
)
params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)
outputs = llm.chat(
    [[{"role": "user", "content": args.prompt}]],
    params,
    chat_template_kwargs={"reasoning_effort": args.effort},
)
print(outputs[0].outputs[0].text)
if ack.exists():
    print("GLP acknowledgement:", ack.read_text())
