# lanes/dsv4vl — DSV4-Vision-Exp VL lane (weightless lane 12)

Vision-capable serving of DeepSeek-V4-Flash-Vision-Exp on 2x DGX Spark
(GB10, SM121, TP=2 over RoCE). This is the VL counterpart of lane 11:
lane 11 serves the vision-**stripped** text tree on the Anemll 0.25.2
image; this lane serves the **unstripped** checkpoint (hub snapshot
`6821d6ad`, FP8) with the vision tower live, on a vLLM 0.36.0 image.

## Why the files live here

Wizard lanes are self-contained: `DEPLOY_MAP` syncs a lane's
env/compose/launcher/patches to the rig, and the serve flow owns park →
assets → boot → tests. The VL bring-up lived in dspark-fork
(`lanes/upstream-vision/`, phases 1-4 + K1-K4, see
`benchmarks/20260920-upstream-vision-*.md` there) because that repo owns
the upstream-image investigation. What shipped here is the productionized
subset: the K4-validated compose shape + launcher + the steering hotfix,
rewired to the wizard contract (env placeholders, fail-closed validation,
steering-active log gate). dspark-fork stays the test-lane; this dir is
the lane of record.

## The image

`vllm-upstream-vision:k2-topk512` — a vLLM v0.36.0 arm64 rebuild
(`vllm/vllm-openai@sha256:690e6f53...`) with flashinfer-python 0.6.18
replaced by the dual-prefill topk 192/256/512 backport
([msuiche/flashinfer@sm121-dsv4-prefill-topk512](https://github.com/msuiche/flashinfer/tree/sm121-dsv4-prefill-topk512)).
Without the backport, VL prefill dies at warmup
(`Unsupported sparse-MLA prefill configuration: ... topk=512`) because the
vision wrapper widens every SWA index row to 128 + 384. The lane declares
`local_image=True`: the wizard verifies presence with
`docker image inspect` on both nodes instead of pulling.

Rebuild (on the head, CPU-only):

```sh
git clone --branch sm121-dsv4-prefill-topk512 https://github.com/msuiche/flashinfer ~/flashinfer-sm121/src
# build the wheel + precompile the sparse_mla_sm120 module for 12.1a
# inside the v0.36.0 base image, output dist/flashinfer_python-0.6.18-...whl
docker build -f lanes/dsv4vl/Dockerfile.k2-topk512-v0360 \
  -t vllm-upstream-vision:k2-topk512 ~/flashinfer-sm121/src
docker save vllm-upstream-vision:k2-topk512 | ssh <worker> docker load
```

The Dockerfile uninstalls flashinfer-jit-cache before the backport wheel:
`JitSpecNvcc.try_load()` otherwise returns the stock prebuilt artifact
unconditionally instead of freshly compiled code.

## Steering

`patches/hotfix-dsv4vl-steering-projective.py` — bind-mounted by the
compose and executed in the entrypoint before `exec vllm serve`
(`|| exit 1`). Same injected code as the Anemll-lane hotfix (the
structure test byte-compares it); only the tree anchors differ, and the
test compares them only when both hotfixes share a `TREE_VERSION`. Target
tree is vLLM v0.36.0, where the model loop carries the pending FFN write
between layers (fold deferred to a later layer's
`mhc_fused_post_pre_tilelang`); the hook stays `ffn_out_pre_residual` and
the served vector is the `-ffn` relabel of the GLP-29 Vision-Exp cvec
(the residual-site file is refused by the loader). α=1.0, L10–38.

The VL wrapper's construction path is covered:
`DeepseekV4ForConditionalGeneration` builds its language model via
`init_vllm_registered_model(..., architectures=["DeepseekV4ForCausalLM"])`,
whose `.model` is the same `DeepseekV4Model` the hotfix patches.

## Nospec, stated plainly

No `--speculative-config` on this lane. The Vision-Exp checkpoint declares
`num_nextn_predict_layers=3` (vLLM requires k % 3 == 0) and
`vl_model.py`'s weights mapper drops `mtp.` weights for the vision
variant — even a divisible k has no draft head to load. MTP_NUM_TOKENS=6
satisfies the divisibility but not the weights; revisit if upstream VL
spec support lands.

## Files

- `.env.dsv4vl.example` — site template (placeholders; the real
  `.env.dsv4vl` is gitignored)
- `docker-compose.dsv4vl.yml` — one service, host network, nospec VL
  serve + hotfix entrypoint
- `start-dsv4-vl-dspark.sh` — worker-first launch, per-node RoCE GID
  resolution (never pinned), fail-closed env validation, steering-active
  log gate on both ranks, API + chat smoke
- `../../patches/hotfix-dsv4vl-steering-projective.py` — the steering
  hotfix (deployed under `patches/` on both nodes)

## Validation record

The v0.36.0 retarget is not boot-verified yet. The previous evidence
applied to the day-0 tree and does not carry over: the anchor sites,
python path (3.14), and the `embed_input_ids`/`reuse_residual` fold site
all differ on v0.36.0. The anchors are checked only by the structure
test against an identical tree; a reference v0.36.0 `model.py` is needed
to confirm the PATCHES target. Run the lane's launcher
(`start-dsv4-vl-dspark.sh`) on the dspark pair and confirm warmup +
steering-active gate + smoke before trusting this lane.
