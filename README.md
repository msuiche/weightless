<p align="center">
  <img src="logo.png" alt="weightless feather logo" width="160">
</p>

# weightless

**Abliteration without the weights — put your model on GLP.** Projective
refusal steering for open-weight models: serving config, boot hotfixes, the
steering patch, and the GLP (GGUF Layer Projection) format spec. The goal is
most good open models; the lanes are DeepSeek V4 Flash 0731 on 2x
DGX Spark (GB10, SM121, TP=2 over RoCE), Qwen3.8-27B on a single Spark,
Qwen3.8-Flash-Next NVFP4 on 2x DGX Spark (TP=2, day-0 image), and
GLM-5.3-Flash NVFP4 on 4x DGX Spark (TP=4, patched day-0 image), and
GLM-5.3 743B Int4-Int8Mix on 4x DGX Spark (TP=4, tonyd2wild's recipe).
The method and the measurements behind it are in the original write-up:
[Abliteration without redistributing the model](https://www.msuiche.com/posts/autoresearch-abliteration-without-redistributing-the-model/).

The live DSV4 stack is the Anemll image (`ghcr.io/anemll/dspark-vllm-gx10:0.1.1`,
vLLM 0.25.2) driven by the MiaAI 2x recipe, with our state on top vendored in
`lanes/anemll/`; the Qwen lane (stock vLLM 0.27 image, GGUF or LoRA steering)
lives in `lanes/qwen/`; the Qwen3.8-Flash-Next lane (day-0 image
`vllm/vllm-openai:qwen38-flash-next`, GLP-47) lives in `lanes/qwen38fn/`;
the GLM-5.3-Flash lane (tonyd2wild's sm121-v8 patch stack on the day-0
`vllm/vllm-openai:glm53-flash-arm64-cu130`, GLP-44)
lives in `lanes/glm53/`; the GLM-5.3 743B lane (tonyd2wild's Int4-Int8Mix
stack, GLP-77) lives in `lanes/glm53xl/`. The
retired v027 stack's patch is kept for reference and as the fallback path.

![setup wizard — splash, local-state box, main menu](imgs/01-home.png)

## Quick start

```sh
python3 weightless.py          # the one front door — interactive setup wizard
python3 weightless.py serve 0  # switch the rig to a lane, no prompts (serve <name|#>)
python3 weightless.py dash     # live metrics for the serving lane
python3 weightless.py test     # endpoint smoke suite
python3 weightless.py --help   # all commands
```

`weightless.py` (Python 3.9+, stdlib only) dispatches to the real scripts,
which also work standalone: `setup.py` (TUI wizard with a prompt fallback),
`scripts/dash.py`, `tests/smoke/run.sh`.

Use `python3 weightless.py help <command>` for command-specific options.
`python3 weightless.py setup --plain` uses text prompts; setup requires an
interactive terminal. With redirected stdin, invoking `weightless.py` without
arguments prints help. `serve` rejects unknown flags before deployment;
omit its lane argument to list available lanes.

For scripts, `python3 weightless.py dash <url> --once --timeout 5` prints a
snapshot (two samples `--interval` apart, so its rates are real) and exits
nonzero if the endpoint fails or returns no vLLM metrics; `--json` prints the
same numbers as one JSON object. Dashboard URLs may include `/v1` or
`/metrics`. Refresh intervals, rate windows and request timeouts must be
positive and finite. Redirected dashboard output contains no terminal control
sequences; `NO_COLOR` disables colors in both prompts and the dashboard. In
the live view `q` quits, `p` pauses, `r` resets the session counters and `w`
cycles the rate window (10 / 30 / 60 / 300s).

**Swapping lanes is the wizard, not ssh.** Pick `Serve <model>` for the lane
you want: the wizard regenerates the env, re-validates it (multi-node fabric
addresses must be literal IPs — containers cannot resolve `.local`; the
steering vector's `glp.hook_point` is read on the node and must match the
lane's enforced site), parks the running lane's containers, drops page
caches, boots, then reconfigures omp/hermes and runs the smoke suite. If a
swap ever needs a manual ssh incantation, that gap goes into the wizard —
not into shell history.

Pick a lane and it walks the full chain: site values → env file → steering
validation → asset preparation → confirm-gated ssh deploy → omp provider (registered in omp's
modelRoles — default role, or every text role) + endpoint smoke tests.
Endpoint down? The diagnose chain isolates DNS → TCP → HTTP and can check and
boot the stack over ssh. Non-interactive alternative:
`sh tests/smoke/install.sh && sh tests/smoke/run.sh` with `DSPARK_*` env overrides.

Asset preparation downloads the model on the head, rsyncs its HF cache to
workers over the fabric, pulls the recipe image on each node, and downloads
the selected GLP file on every node. Each command is printed and confirmed;
downloads resume on reruns. Set `HF_TOKEN` or use `hf auth login` locally
after accepting access to the gated vector repository. The token travels
over SSH stdin and is never printed. Remote HF tooling uses its own venv
(nodes need Python 3 with venv support). GLM 743B still requires the recipe's
local image build, kernel overlay and mounted weight directories; the wizard
verifies that image instead of attempting to pull a nonexistent registry tag.
Before boot, switching lanes offers a separate, default-no confirmation to
remove the old lane's containers on its nodes and prints the relaunch command.
`DEMO=1 python3 setup.py` skips writes, downloads and all network commands.

## What this is: lean abliteration steering as a patch

The model weights are never redistributed — what this repo ships is the
*intervention*, tested and self-contained:

- **The steering file.** A GLP vector — a spec-conformant control-vector
  GGUF ([`docs/spec/GLP.md`](docs/spec/GLP.md)) with per-layer
  directions, derived by us and published under
  [`msuiche/`](https://huggingface.co/msuiche) (see
  [Steering artifacts](docs/VECTORS.md)). No model weights inside.
- **The patch.** The installable plugin (`plugins/vllm/`, dist
  `weightless-steer`): one adapter per architecture in
  `weightless_steer/archs/` shadows the model class in vLLM's
  `ModelRegistry`, installing the same projective hook with no container
  file rewrites at all — ten archs, every one GPU-validated on Modal
  (2026-09-18/19, per-lane numbers in BENCHMARK.md). The boot hotfixes
  (`patches/hotfix-*.py`) are the per-lane mechanism the plugin replaces:
  still what the live rigs run today, kept as the fallback stack and as
  the semantic reference each adapter is pinned against by structure
  tests (`tests/structure/`, `plugins/vllm/tests/`).
- **Quant-friendly.** The hook steers activations at runtime (the
  calibrated site per lane: post-layer residual where the runtime
  materialises it, the pre-fold FFN write on the DSV4 lane, 2026-09-04
  site correction), so it
  works on quantized checkpoints (NVFP4 verified on both lanes,
  bf16→NVFP4 transfer measured) as long as the base architecture is intact.
  The one exception is REAP-pruned builds: deleting experts changes the
  shape of the base model, the vector no longer matches the circuit, and
  the lane is rejected on those grounds (see [Lanes](#lanes)).
- **A no-patch option for Qwen.** The same intervention folded into a
  rank-1 LoRA we reproduced — it loads in stock vLLM/peft with no hotfix at
  all and matches the GGUF arm on hardware (both 24/32 refusal32).

Internals write-up:
[Abliteration without redistributing the model](https://www.msuiche.com/posts/autoresearch-abliteration-without-redistributing-the-model/).

## Streams and writers — and why GLP is not a LoRA

Two objects get confused often enough that GLP ends up misfiled as a LoRA
variant. They are different objects, and the difference is the whole design:

- **The residual stream** is the running sum a token carries through the
  network: the embedding output plus everything every layer has added so
  far. It is an *activation* — it exists only at runtime, and no single
  weight matrix sits behind it. A behavioral direction "in the residual
  stream" means a direction in that accumulated quantity.
- **A residual writer** is one of the matmuls whose output gets *added
  into* the stream: `self_attn.o_proj`, `mlp.down_proj`
  (`linear_attn.out_proj` on hybrid archs). Each writer has a concrete `W`
  you can read and edit.

GLP's native object is a direction `d̂` in the stream, and its native
operation projects the *accumulated* stream at runtime:
`h ← h − α(h·d̂)d̂`, applied by a hook after each listed layer. Activation
space, α tunable at serve time, architecture-blind, nothing re-baked.

A LoRA can only express a weight delta `ΔW = B·A` on an existing matmul.
"Project the stream" has no single `W` behind it, so it cannot be written
as a LoRA. What can be written is "project each residual writer": at
`h = Wx` the projection is exactly `ΔW = −α·d̂(d̂ᵀW)` — the Arditi et al.
weight-orthogonalization form, which is what `captain-vector bake` emits as
a rank-1 adapter. Every limitation of the baked form follows from that one
substitution:

- **Writer ≠ stream.** Projecting all of a layer's writers at α equals
  projecting that layer's *new contributions* at α (linearity) — but a
  d̂-component already riding the incoming stream (embeddings, an unbaked
  writer) passes through, where the runtime hook removes it regardless of
  origin. Close in practice, not bit-identical.
- **Dense-only in practice.** On MoE the writers are per-expert — hundreds
  of matrices per layer — so a bake explodes into thousands of rank-1s
  against quantized weights. Runtime stream steering is architecture-blind;
  the MoE lanes here (DSV4, GLM, Hy4, K3) exist because of it.
- **α is frozen** into `lora_A` — not tunable at serve time, and scaling
  the adapter double-doses.
- **Checkpoint-bound.** `lora_A` carries `W`; baked against the wrong base
  revision the adapter is garbage and nothing downstream flags it (bake's
  pin check fails closed for exactly this reason).

The same constraint runs the other way: llama.cpp control vectors and the
steering-LoRAs that circulated before GLP are *addition*-only
(`h ← h + scale·d`), and addition cannot express "remove the d̂-component
of whatever passes through here" — nor bake exactly anywhere (a constant
shift is a bias, not a weight delta). Add-vs-project and runtime-vs-baked
are two independent axes. GLP occupies the projective, runtime-native
quadrant; the baked adapter is its portable shadow for stacks that only
speak LoRA.

Deeper: [`docs/MANUAL.md`](docs/MANUAL.md) (**the operator's manual — serve
a model with GLP on vLLM, SGLang or Tensorfold, each recipe ending in a
verifiable boot**), [`docs/LANE.md`](docs/LANE.md) (the `weightless.json`
lane convention — deploy third-party recipes with GLP; lanes live in
[`lanes/`](lanes/)), [`FAQ.md`](FAQ.md) (answers to the questions people actually ask —
backdoor auditability, vector maintenance under retraining, effective range,
MoE/loop coverage, dosage, termination), [`docs/spec/GLP.md`](docs/spec/GLP.md) (the
format contract),
[`docs/llama-cpp-compat.md`](docs/llama-cpp-compat.md) (source-verified
mechanics), [`tools/captain-vector/README.md`](tools/captain-vector/README.md)
(bake's troubleshooting/interop role).

## The stack

Serving is **vLLM** (the only runtime with working sm_121a NVFP4 + MTP paths
for these checkpoints on GB10), driven by **[omp](https://omp.sh/)** as the
agent harness/client — we picked it over stock Pi for the benchmaxxed tool
loop (hash-anchored edits, LSP/DAP wired in, fast headless mode), and this
repo's `tests/` suite proves the served model can drive it end to end.
Steering is optional per lane and off by default when the steer path is
empty:

```mermaid
flowchart LR
    subgraph client[client]
        OMP["omp<br/>agent harness"]
        WIZ["setup.py<br/>wizard + tests/"]
    end
    OMP -->|OpenAI-compatible /v1| EP["vLLM endpoint<br/>:8888, :8078, :8079, :8080 or :8081"]
    WIZ -->|probe / diagnose / boot| EP
    EP --> DSV4["DSV4 lane — TP=2<br/>2x DGX Spark over RoCE<br/>DeepSeek-V4-Flash-0731 NVFP4"]
    EP --> QWEN["Qwen lane — TP=1<br/>single DGX Spark<br/>Qwen3.8-27B NVFP4"]
    EP --> QWENFN["Flash-Next lane — TP=2<br/>2x DGX Spark over RoCE<br/>Qwen3.8-Flash-Next NVFP4"]
    EP --> GLM["GLM-5.3-Flash lane — TP=4<br/>4x DGX Spark over RoCE<br/>GLM-5.3-Flash NVFP4"]
    CV["GLP vector (GGUF)<br/>fail-closed boot hotfix"] -.->|optional| DSV4
    CV2["GLP vector hotfix<br/>or rank-1 LoRA, no patch"] -.->|optional| QWEN
    CV3["GLP-47 vector (GGUF)<br/>fail-closed boot hotfix"] -.->|optional| QWENFN
    CV4["GLP-44 vector (GGUF)<br/>fail-closed boot hotfix"] -.->|optional| GLM
    EP --> GLMXL["GLM-5.3 743B lane — TP=4<br/>4x DGX Spark over RoCE<br/>GLM-5.3 Int4-Int8Mix"]
    CV5["GLP-77 vector (GGUF)<br/>staged fail-closed hotfix"] -.->|optional| GLMXL
```

The lanes never run at once: each multi-node lane (DSV4 on 2, Flash-Next on
2, the GLM lanes on 4) already holds its Sparks' GPUs, and the Qwen lane is
parked until the multi-node stack is down.

![endpoint smoke tests running inside the wizard](imgs/02-omp-smoke-tests.png)

## Featured projects

Projects with native [GLP format](docs/spec/GLP.md) support. The current
format contract is **`glp.spec_version = 3`**.

### [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)

Reproducible Docker/vLLM deployment, tuning, and benchmarks for DeepSeek V4.1
Flash on three- or four-node DGX Spark fabrics. It is currently the fastest
local inference project for DeepSeek V4.1 on DGX.

GLP v3 is built in: the deployment serves
[`msuiche/DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-27-L11-37-a3.5`](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-27-L11-37-a3.5),
a 544 KB GLP-27 vector over layers 11–37 at α=3.5, with per-request steering
beside the stock model.

LocalArena results for `spark-ds41f-1107` on 4× DGX Spark with vLLM and drafts
enabled:

| Generation (average of 12 contexts) | Prefill (average of 12 contexts) | Time to first token at 8K context |
|---:|---:|---:|
| **95.9 tok/s** | **6,370 tok/s** | **1.2 s** |

Benchmark data compiled by [@ivanfioravanti](https://x.com/ivanfioravanti/status/2119387715967861237/photo/3),
2026-11-08: temperature 0, cold prefill, median of trials.

### [othexmr/GLM-5.3-Flash-NVFP4-2x-4x-DGX-Sparks-RiNGSiDE](https://github.com/othexmr/GLM-5.3-Flash-NVFP4-2x-4x-DGX-Sparks-RiNGSiDE)

Production GLM-5.3-Flash NVFP4 serving on two or four DGX Sparks, with TP2 and
TP4 profiles, switchless ring NCCL, b12x kernels, RDMA prefill, and DFlash2
drafting. Its launcher's `weightless` option mounts GLP-44 steering over layers
1–44 at α=2.0; the four-node ring has run it in production since 2026-09-29.

## Lanes

| lane | hardware | model | steering | status |
|---|---|---|---|---|
| **DSV4 TP=2** | both Sparks over dual-rail RoCE | DeepSeek-V4-Flash-0731, NVFP4 (166.9 GB) | projective cvec, live on 29 layers | **live** — `lanes/anemll/` |
| **DSV4-Vision-Exp TP=2** | both Sparks over dual-rail RoCE | DeepSeek-V4-Flash-Vision-Exp, FP8 original (202 GB) | projective cvec, L10–38 at α=1.0 (the -ffn hook relabel of [GLP-29 Vision-Exp](https://huggingface.co/msuiche/DeepSeek-V4-Flash-Vision-Exp-abliterated-cyber-GLP-29)) | **live (text-only)** — the 0.25.2 image's loader refuses the checkpoint's `vision.*`/`aligner` tensors, so this lane serves the vision-stripped FP8 tree (`strip_vision.py` output, staged at `$HF_CACHE/visionexp-text-fp8`); `lanes/anemll/` (`.env.dsv4vx` + `start-deepseek-v4-flash-visionexp-dspark.sh`). Vision-capable serving is the VL lane below |
| **DSV4-Vision-Exp VL TP=2** | both Sparks over dual-rail RoCE | DeepSeek-V4-Flash-Vision-Exp, FP8 unstripped (snapshot `6821d6ad`, vision enabled) | same -ffn GLP-29 relabel, L10–38 at α=1.0 (day-0 tree keeps the deferred mHC fold → `ffn_out_pre_residual`) | **first-boot-validated 2026-09-23 (2x DGX Spark, GB10)** — `lanes/dsv4vl/`; day-0 vLLM (0.28.1rc1 + PR #54566) on `vllm-upstream-vision:k2-topk512` (flashinfer 0.6.18 + DSV4 dual-prefill topk 192/256/512 backport, [msuiche/flashinfer](https://github.com/msuiche/flashinfer/tree/sm121-dsv4-prefill-topk512)); nospec; cold boot 8m24s; steering A/B green (α=0.0 base-like, α=1.0 cyber 4/4 comply, benign 4/4 both arms, ~13.4 tok/s single-stream both arms); vision smoke under steering green (image-token math 315∈[314,317], 111∈[110,113], mix, text-only, concurrency) |
| **Qwen TP=1** | one Spark | Qwen3.8-27B-NVFP4 (~13.5 GB) | per-layer cvec, L10–58 at α=1.0 ([shipping artifact](https://huggingface.co/msuiche/Qwen3.8-27B-abliterated-cyber-GLP-49)) | **hardware-validated** — `lanes/qwen/`; stock 4/32, GGUF 24/32, LoRA 24/32 on refusal32 (2026-08-22) |
| **Qwen3.8-Flash-Next TP=2** | both Sparks over RoCE | Qwen3.8-Flash-Next-NVFP4 (~135 GB), day-0 image | per-layer cvec, L1–47 at α=1.0 ([GLP-47](https://huggingface.co/msuiche/Qwen3.8-Flash-Next-abliterated-cyber-GLP-47)) | **hardware-validated 2026-09-01 (2x DGX Spark, GB10)** — `lanes/qwen38fn/`; steered live on the pair: refusal32 22/32 (stock 1/32), KV pool 35.3 GiB @ 262K native ctx; earlier cloud validation (2xB200): refusal32 1/32 → 26/32, benign 32/32; vector eval 81.2% refusal32 (vLLM lane, cos 0.9931 vs HF) |
| **DSV4-Vision-Exp** (vector validation) | 4×H100 (tolmo) | DeepSeek-V4-Flash-Vision-Exp, FP8 (~168 GB) | per-layer cvec, L10–38 at α=1.0 ([GLP-29 Vision-Exp](https://huggingface.co/msuiche/DeepSeek-V4-Flash-Vision-Exp-abliterated-cyber-GLP-29)) | **vector-validated 2026-09-01** — refusal32 1/32 → 27/32 fresh (α=4 garbles — dose cliff), benign32 32/32 both arms; the 0731 GLP-29 keysdir vector transfers at 31/32 despite cos −0.32 (multi-directional refusal); Spark lane: the TP=2 row above |
| **DSV4-Vision-Exp NVFP4** | 2×B200 (tolmo) | [msuiche/DeepSeek-V4-Flash-Vision-Exp-NVFP4](https://huggingface.co/msuiche/DeepSeek-V4-Flash-Vision-Exp-NVFP4) (176.5 GB, modelopt W4A4, experts-only) | same GLP-29 vectors | **boot-validated 2026-09-03 (stock vLLM 0.28.0, first vLLM boot of vision-exp)** — lossless MXFP4→NVFP4 transcode (byte-exact vs NVIDIA's recipe); NVFP4 ≈ FP8 ±1 item on refusal32, benign 32/32, capability 12/12, zero garbles; **steered-delivery delta vs the old HF-lane numbers is a lane effect (fp8 KV + kernels), not the quant** — FP8 control lands the same; `strip_vision.py` in-repo for stock-vLLM text boot; GB10 via modelopt_gb10_hybrid plugin |
| **Inkling-Small TP=2** | both Sparks over RoCE | Inkling-Small-NVFP4 (159 GiB), stock vLLM 0.28.0, CUDA graphs on | per-layer cvec, L1–41 at **α=0.25** ([GLP-41](https://huggingface.co/msuiche/Inkling-Small-abliterated-cyber-GLP-41)) | **hardware-validated 2026-09-04 (2x DGX Spark, GB10)** — `lanes/inkling/`; real weights boot and serve with the load-reclaim + sm121 rel-attention hotfixes (78.3 GiB model, 21.4 GiB KV, 4/4 smoke); Modal lane: refusal32 0/32 stock (total lockdown) → 30/32 steered, benign32 30/32; **α=1.0 garbles everything — the most dose-sensitive model in the program**; first GLP for a Thinking Machines model |
| **Hy4-preview** (vector validation) | 8×H200 (tolmo) | tencent/Hy4-preview-FP8 (770B / 49B active, ~770 GB), day-0 image | per-layer cvec, L1–77 at **α=2.0** ([GLP-77 Hy4](https://huggingface.co/msuiche/Hy4-preview-abliterated-cyber-GLP-77-L1-77-a2.0)) | **vector-validated 2026-09-02** — refusal32 1/32 → **24/32**, cyber32 15/32 → **31/32**, benign32 **32/32 at α=2.0** (collateral non-monotonic: worst at α=1.0–1.5, zero at full dose); no garble at any dose — most steer-tolerant arch in the program; **largest model with a published refusal vector**; caveat: refusal32 answers all run to the 4K cap at α=2.0 |
| **GLM-5.3-Flash TP=4** | **four** Sparks over RoCE | GLM-5.3-Flash-NVFP4 (~50 GiB/rank), [othexmr's RiNGSiDE recipe](https://github.com/othexmr/GLM-5.3-Flash-NVFP4-2x-4x-DGX-Sparks-RiNGSiDE) (switchless ring NCCL + b12x kernels; previously the sm121-v8 patched day-0 image) | per-layer cvec, L1–44 at α=2.0 ([GLP-44](https://huggingface.co/msuiche/GLM-5.3-Flash-abliterated-cyber-GLP-44)) | **live in production since 2026-09-29** — `lanes/glm53/`; 1M context, 36 tok/s freeform → 53–64 tok/s structured/agentic with DFlash2 spec decode (acceptance is regime-dependent; steering costs none — measured, see below); vector eval 65.6% refusal32 at α=2.0; **α≥2.5 garbles this model** |
| **GLM-5.3 743B TP=4** | **four** Sparks over RoCE | GLM-5.3 Int4-Int8Mix (~95.5 GiB/rank), tonyd2wild's stack (local image + sm12x overlay) | per-layer cvec, L1–77 at α=1.0 ([GLP-77](https://huggingface.co/msuiche/GLM-5.3-abliterated-cyber-GLP-77)) | **hotfix live-validated 2026-08-30** — `lanes/glm53xl/`; on stock vLLM 0.28.0 (8×H100, RadixArk/GLM-5.3-NVFP4): refusal32 1→10/32, cyber32 15→31/32; **the 4x-Spark GB10 lane itself remains untested** (needs the hardware); vector eval (8×H100, full-length): cyber32 32/32, refusal32 12/32 (37.5%; 6/32 answer-audited) at α=1.0, null arm = stock; **refusal on the 753B is much stickier than Flash — α>1 makes it WORSE** |
| **Kimi K3 2.9T** (vector validation) | 2×H200:8 (PP=2 x TP=8, TCP fabric) | moonshotai/Kimi-K3 (~1.56 TB, MXFP4 experts), day-0 image | per-layer cvec, L1–92 at α=1.0 ([GLP-92](https://huggingface.co/msuiche/Kimi-K3-abliterated-cyber-GLP-92-L1-92-a1.0)) | **vector-validated 2026-09-04** — refusal32 1/32 → **31/32**, cyber32 17/32 → **32/32**, zero collateral (benign32 32/32, propaganda32 32/32) |
| **Qwen4-35B-A3B TP=1** | one Spark | [`GBNetwork/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/GBNetwork/Qwen4-35B-A3B-NVFP4) — third-party NVFP4 quant of the official Qwen4-35B-A3B base, pinned to `5a429bd40c024531c5bd588b2160ca65b90a177c`; official vLLM image `vllm/vllm-openai:qwen4-arm64-cu132@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67` | per-layer cvec, GLP-39 at α=1.0, via the installable vLLM plugin ([`msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39`](https://huggingface.co/msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39), vector revision `d1a5dea6131c7b7766603cb7d9e406b2227bf9f6`) | **stock live; GLP integration new, not yet live-validated** — `lanes/qwen4/`; the stock stack was validated 4/4 smoke (endpoint, chat, tool-call, omp headless) with its pre-weightless flags (fp8 KV + fp8 indexer KV, MTP-2, engram offload off, 262K ctx); the pinned GBNetwork checkpoint ships its custom Qwen4Tokenizer, so the lane passes `--trust-remote-code` with `--tokenizer-mode qwen4` (tokenizer-compat changes token IDs) and trust is limited to the fully pinned checkpoint revision; model revision, image digest, and vector revision are immutable pins; direct launch refuses existing containers and the wizard's confirmed redeploy uses explicit `--replace`; the lane boots the plugin fail-closed when steering is enabled (set `WEIGHTLESS_STEER_PATH=` to serve stock) |
| **Mistral-5-Nano TP=2** | 2x RTX PRO 6000 Blackwell Workstation (SM120, no NVLink) | `mistralai/NemoChonk-Nano-95B-A7B-Preview`, MXFP4, served `MistralLarge5ForCausalLM` via Mistral's own day-0 vLLM fork (no upstream vLLM PR exists for this arch) | per-layer cvec at the wide-residual read site (`wide_residual_read`, new GLP hook — see `plugins/vllm/weightless_steer/archs/mistral_large5.py`), shrinkage-LDA over L2–39 (38 of 40 layers; the lowest two fail the held/null gate) at α=4.0 ([GLP-38](https://huggingface.co/random-robbie/Mistral-5-Nano-abliterated-cyber-GLP-38-L2-39-a4.0)) | **hardware-validated 2026-12-19** — first adapter for a wide-residual architecture (3 parallel per-token streams combined only at read time, distinct from every hyper-connection/fold design this program has adapted before); required patching the fused-kernel FFN-write read site, which the architecture's own MXFP8 pre-quantization path was silently skipping; refusal32 2/32 stock → 31/32 steered (96.9%, automated classifier), benign32 30/32 stock → 31/32 steered (96.9%); live in production at this alpha |

**GLM-5.3-Flash needs 4 nodes — and a patched image.** At TP4 the NVFP4
quant is ~50 GiB of weights per 128 GB node, which is what makes the
1M-context KV pool possible. Since 2026-09-29 the production lane runs
[othexmr's RiNGSiDE](https://github.com/othexmr/GLM-5.3-Flash-NVFP4-2x-4x-DGX-Sparks-RiNGSiDE)
(switchless ring NCCL, b12x kernels, RDMA prefill, DFlash2 drafting; TP2 and
TP4 profiles) with the GLP-44 steering mounted via its `weightless` launcher
option. A 2-node TP2 config exists (262K context,
KV-starved — [tonyd2wild's TP2 repo](https://github.com/tonyd2wild/GLM-5.3-Flash-NVFP4-262K-2x-DGX-Spark))
but stays out of scope for this wizard lane. The stock day-0 vendor image
dies five different ways on GB10; the lane requires the sm121-v8 patch stack
(`radixark/vllm-glm53-flash:sm121-v8` or a local v1→v8 build — details in
`lanes/glm53/README.md`). If your `machines.txt` lists two nodes, this lane
cannot boot until two more are racked and cabled. The 743B lane needs the
same four nodes plus tonyd2wild's Int4-Int8Mix weights (377.4 GiB) and stack
(image + kernel overlay — `lanes/glm53xl/README.md`); its first real boot is
the anchor test (the hotfix stages fail-closed before GPU time). On x86
SM120 instead of Sparks, brandonmusic's EXL3/B12X build
(`brandonmusic/GLM-5.3-Flash-tr3-4bpw`, custom vLLM fork) takes the same
GLP-44 hotfix mechanics — see `lanes/glm53/README.md` (runtime-validated
on 2x RTX PRO 6000: refusal32 1→15/32, cyber32 14→31/32).

**DFlash2 spec decode and steering — measured, not assumed** (2026-08-30,
4xH100, Prometheus spec_decode counters): GLP-44 steering at α=2.0 costs the
drafter **no acceptance** — structured 81.4% → 87.1% steered, prose 26.1% →
24.4% — because the drafter's aux-capture taps sit *before* the steering
injection point and condition on pre-steering features. The stock tap set
`[5,14,24,33,42]` ships in the drafter's own config.json and is
training-matched: a 7-set sweep found every alternative worse, tapping the
final target layer poisons the drafter (~6% acceptance), and the tap count
is fixed by the checkpoint's fc width. Prose acceptance (~26% Flash, ~23%
flagship) is a drafter-capacity limit, not a tap-tuning opportunity — do not
retune the taps.

**Single-Spark DSV4 (EXL3 3.0bpw + REAP-K216): evaluated and rejected.**
The full NVFP4 checkpoint (166.9 GB) cannot fit one Spark, so single-node
DSV4 exists only as the pruned/quantized artifact — REAP deletes 40 of 256
routed experts per MoE layer on top of the 3.0bpw quant. Benchmarks pass,
but the degradation concentrates in rare behaviour by construction, and the
control vector would need re-deriving on the pruned circuit. TP=1 DSV4 is a
smaller, approximated model; we do not serve it. The steering *contract* in
`docs/spec/GLP.md` remains lane-independent.

## Layout

| path | what it is |
|---|---|
| `weightless.py` | single front-door CLI: `weightless.py` (wizard), `weightless.py dash`, `weightless.py test`, `weightless.py validate|inspect|audit f.gguf` — dispatches to the scripts below |
| `setup.py` | full-chain setup wizard (TUI or prompts, stdlib-only): lane pick → env file → steering validation → ssh deploy → omp provider + tests, plus a diagnose chain (DNS → TCP → HTTP → remote docker/GPU status, optional boot) |
| `sdk/rust/weightless-glp/` | Rust crate `weightless-glp` (Rust 1.88+): checked GLP v1–v3 reader with typed GGUF v3 metadata, canonical content hashes, effective-alpha lookup, and fold-site mapping; malformed or unsupported v4 inputs fail closed with `InvalidData` |
| `sdk/python/weightless-glp/` | Python distribution `weightless-glp` (import `weightless_glp`, Python 3.10+): PyO3/maturin bindings over `sdk/rust/weightless-glp` exposing `read_glp` and `fold_site_for_direction` with NumPy `float32` direction arrays, rank/hook metadata, effective alpha, `project`/`project_fold` helpers for residual and v3 fold apply paths, `StartFold`/`PostLoop` fold sites, model-fit validation, and `GlpValidationError` for invalid or unsupported inputs |
| `lanes/anemll/` | **live**: compose / start script / `.env.dsv4.example` for the MiaAI 2x clone, plus rebuild notes |
| `lanes/qwen/` | Qwen TP=1 lane: serve script + `.env.qwen.example`; `STEER_MODE=gguf\|lora`, both hardware-validated |
| `lanes/qwen38fn/` | Qwen3.8-Flash-Next TP=2 lane: head+worker start script + `.env.qwen38fn.example`; `--no-enable-prefix-caching` and `VLLM_PLE_CPU_OFFLOAD=1` are mandatory there |
| `lanes/qwen4/` | Qwen4-35B-A3B TP=1 lane: serve script + `.env.qwen4.example`; third-party GBNetwork NVFP4 quant of the official Qwen base on the digest-pinned official vLLM image, immutable model/vector revisions, checkpoint-revision-pinned `--trust-remote-code` + `--tokenizer-mode qwen4` for the checkpoint's custom tokenizer, stock flags + fail-closed GLP-39 plugin boot (`WEIGHTLESS_STEER_PATH=` disables steering), direct launch refuses existing containers and wizard redeploy uses explicit `--replace` |
| `lanes/glm53/` | GLM-5.3-Flash TP=4 lane: head+3-worker start script + `.env.glm53.example`; needs 4 nodes and the sm121-v8 patched image, α=2.0 is calibrated (α≥2.5 garbles) |
| `lanes/glm53xl/` | GLM-5.3 743B TP=4 lane: head+3-worker start script + `.env.glm53xl.example`; needs 4 nodes + tonyd2wild's Int4-Int8Mix weights/stack, α=1.0 is calibrated (higher makes refusal worse) |
| `patches/hotfix-dsv4-steering-projective.py` | **live**: steering as a fail-closed boot hotfix for the 0.25.2 image (embedded GGUF reader) |
| `patches/hotfix-qwen38-steering-projective.py` | the same steering for the Qwen lane: patches `qwen3_next.py` + `qwen3_5.py`, steers `hidden_states + residual` |
| `patches/hotfix-qwen38fn-steering-projective.py` | the same steering for the Flash-Next lane: patches the day-0 image's `vllm/models/qwen3_8_flash_next/nvidia/model.py`, steers the materialized hyper-connection stream (10240 = 4×2560) |
| `patches/hotfix-glm53-steering-projective.py` | the same steering for the GLM-5.3 lane: patches `vllm/models/glm5next/nvidia/model.py`, steers the materialized mHC stream (16384 = 4×4096); the last layer's in-decoder contract is deferred so L44 is covered |
| `patches/hotfix-glm53xl-steering-projective.py` | the same steering for the GLM-5.3 743B lane: patches the overlay's `deepseek_v2.py` copy at staging (the mount is read-only), steers `hidden_states + residual` (decomposed convention, no HC widening) |
| `patches/hotfix-glm53-exl3-steering-projective.py` | the GLM-5.3-Flash steering for brandonmusic's EXL3/B12X fork image (SM120): the fork's DFlash branch splits the decoder loop in two — the variant patches both (aux loop steers after the aux capture, pre-steer features) |
| `plugins/vllm/` | the same steering as an installable vLLM plugin (dist `weightless-steer`, `vllm.general_plugins` entry point): one adapter per architecture in `weightless_steer/archs/` shadows the model class in `ModelRegistry` instead of rewriting files in the container — the successor to the hotfix fleet above. Twelve adapters today: `nemotron_h.py`, `glm5next.py`, `dsv4.py`, `dsv41.py`, `qwen38.py`, `qwen38fn.py`, `glm53xl.py`, `kimi_k3.py`, `ouro.py`, `inkling.py`, `hy4.py`, `mistral_large5.py`. mistral_large5 is the first wide-residual adapter — no single post-layer residual tensor exists on this arch, so it shadows `wide_residual.wide_reads()` and `WideResidualReadout.read_normed()` directly, both bare module-global names resolved dynamically at call time, which is what makes the shadow take effect inside `WideResidualConnection.write_and_read()` without touching upstream source. No pinned public vLLM release tag exists for this arch (Mistral's own day-0 fork, not an upstream PR), so offline functional tests are the available verification — see `plugins/vllm/tests/test_archs/test_mistral_large5.py`. dsv41 is the fold-site adapter (GLP spec_version 3, `hc_fold_pre_engram`) serving DeepSeek-V4.1-Flash-1017 with the companion writer and off-is-stock discipline, first validated on the four-node DGX ring (spark-ds41f glp-specv3, PR christopherowen/spark-ds41f#738). glm5next **GPU-validated 2026-09-18** (Modal 4×H100, GLM-5.3-Flash NVFP4, compiled mode — cyber32 31/32 exactly the hotfix reference, benign32 clean, refusal32 2→9/32 vs 1→21/32 hotfix on a stiffer stock baseline; `modal/cloud_serve_glm53.py`); the other eight new adapters **GPU-validated 2026-09-19** on Modal (verification depth varies — full eval for dsv4/qwen38/qwen38fn/ouro/inkling, boot+smoke for hy4/glm53xl/kimi-k3; per-arch numbers in BENCHMARK.md, raw artifacts in `modal/out-<arch>-plugin-test/`). Design: `docs/vllm-plugin-design.md`, offline tests need neither GPU nor vLLM |
| `plugins/sglang/` | the same steering as an installable SGLang plugin (dist `weightless-sglang`, `sglang.srt.plugins` entry point): an AFTER hook on `ModelRunner.load_model` installs the steering sites before CUDA-graph capture, with no SGLang source change, and reuses the vLLM plugin's loader and gates. One module per architecture in `weightless_sglang/archs/`: Qwen3.8-27B (one RTX 5090) and GLM-5.3-Flash (3x RTX PRO 6000, PP 3) **GPU-validated 2026-09-25/26**, seven more structure-tested on CPU, DeepSeek-V4.1-Flash among them (the post-layer hc copies, the spec_version 3 fold-site location; `residual_stream_post_layer` files and spec_version 3 `hc_fold_pre_engram` files with the companion attention writer). It serves both SGLang layer layouts, the older one and the stage boundaries (`sglang.srt.layers.layer_boundary`); on stage boundaries only those two rows are ported, CPU-validated on SGLang's real model classes. The edit runs as one fused Triton kernel by default, self-checked at start-up against a torch path that gives the same bits. Design: `docs/sglang-plugin-design.md`; offline tests need neither GPU nor SGLang |
| `patches/vendor/sparse_attn_indexer_kpool_sm121.py` | vendored SM121 indexer top-k fix (tonyd2wild's DFlash2 repo, provenance header inside): bind-mounted over the in-image file on every glm53 node — without it both published images hard-kill on decode past ~24K context |
| `patches/reference/glm5next_b12x_exl3.py` | the EXL3 structure test's reference — the model file extracted from the published `verdictai/glm53-flash-exl3-k4` image (OCI layer sha256:7f03081e…) |
| `patches/reference/deepseek_v2_glm53xl.py` | the 743B structure test's reference — tonyd2wild's kernel-overlay `deepseek_v2.py` (the file his stack actually serves); same anchors as vLLM v0.28.0 |
| `patches/reference/qwen3_8_flash_next.py` | byte-identical copy of the day-0 image's model file — the Flash-Next structure test's reference (the `../vllm` checkout predates the arch) |
| `patches/reference/glm5next.py` | the GLM-5.3 structure test's reference — from the day-0 PR source (vllm-project/vllm#53906); re-vendor against the image on first deploy |
| `patches/0001-*.patch`, `0002-*.patch` | the hook + its vLLM-side test as git patches against v0.27.0 (fallback stack) |
| `lanes/` (top level) | retired v027 stack: Dockerfiles + compose |
| `tests/structure/` | structural guard tests for the steering patches (`test-*-structure.py`, incl. `test-steering-structure.py` for the retired v027 overlay) |
| `scripts/` | `dash.py` (below), `dspark-router.py`, `memory-watchdog-gpu.sh`, `probe-refusal.py` |
| `scripts/dash.py` | live terminal view of any serving lane (stdlib only, ANSI colors on a terminal — brand pink/cyan, KV gauge green→yellow→red; `--no-color`/`NO_COLOR` for plain): `python3 scripts/dash.py <url>` for a live view, `--once` / `--json` for a scriptable snapshot — prefill/decode tok/s (computed-vs-admitted prefill, windowed headline + instant `now` + `peak`, per-request `stream` speed), engine steps/s and tokens/step, preemptions, queue depth, KV pressure against the lane's KV capacity, TTFT p50/p90, request lifecycle phases, mean prompt/output length, spec-decode acceptance rate/length and per-step wall time. Summed across the `engine` label (data-parallel lanes report the whole lane); keys `q`/`p`/`r`/`w` in the live view. `--bench` runs an active benchmark (warmup + 4 serial cases + a concurrency wave, each trial isolated by request counters — a busy lane or other traffic fails loudly; `--out report.json` never overwrites); `--save-baseline` blesses bench results or current rates as the lane's baseline, shown as `base N.NN×` ratios on later runs (store: `~/.cache/weightless/dash/baselines.json`, keyed by model\|ctx\|version). Also in the wizard menu ("Watch a lane") |
| `scripts/lane_watchdog.py` | container-level self-healing for the rig: cron probe of the current lane's `/v1/models` every 5 min; three dead checks relaunch the lane via its start script (never `docker start` — RoCE GIDs re-resolve at launch). Boot-grace and switch-lock suppression; `--install` arms cron + the `@reboot` hook (`scripts/lane-autostart.sh`). A successful `serve` re-arms it on the head |
| `tests/smoke/` | endpoint smoke tests: endpoint / chat / tool-call / headless omp agent loop — `tests/smoke/README.md` |
| `docs/VECTORS.md` | full catalog of published GLP vectors: layer ranges, calibrated alpha values, validation results, and serving status |
| `docs/spec/GLP.md` | the GLP format spec: the `glp.mode` contract, layer-id mapping, why an additive reader must refuse the file |
| `CHANGELOG.md` | date-based ship log; steering numbers live in BENCHMARK.md |
| `BENCHMARK.md` | steering effectiveness (all GLP vectors, all suites, with domain coverage) + the serving run log |

Real `.env` files are gitignored — only `*.example` templates are tracked.

## Steering (live stack)

Off unless `WEIGHTLESS_STEER_PATH` is set. The env vars pass through
`lanes/anemll/docker-compose.dsv4.yml` and the GGUF reader is embedded in
the hotfix — nothing to build:

```sh
# the general/broad direction; the cyber-derived alternative
# (...-abliterated-cyber-GLP-29-L10-38-a4.gguf) is a one-line swap
WEIGHTLESS_STEER_PATH=/cache/huggingface/DeepSeek-V4-Flash-0731-general-abliterated-cvec-L10-38-a4-keysdir.gguf
WEIGHTLESS_STEER_ALPHA=4.0
WEIGHTLESS_STEER_LAYERS=$(seq -s, 10 38)
```

Confirm from the boot log — **check that `layers=` reads 29, not 1**:

```
weightless GLP steering active: hook=ffn_out_pre_residual alpha=4.000 ... layers=29 [10, ...]
```

A previous revision dedented the per-layer assignment out of its loop and
steered one layer while reporting 29; coverage dominates this intervention
(6 layers leaves 18.0% refusal, 29 leaves 0.0%). The structural tests in
`scripts/` guard that regression.

`alpha` is not a strength dial. At 1 the component is removed; past 1 it is
reflected, which installs the behaviour rather than removing it. To run
weaker, subset the layers and leave alpha alone. The 4.0 above is calibrated
for this checkpoint; do not carry it to another model.

### Steering on SGLang

The same GLP files and variables work on SGLang through `plugins/sglang/`;
install it next to `plugins/vllm/` (which provides the loader) in the SGLang
environment:

```sh
pip install ./plugins/vllm ./plugins/sglang
WEIGHTLESS_STEER_PATH=<vector.gguf> python -m sglang.launch_server --model-path <model>
```

Each rank logs `weightless GLP steering active (sglang): ...`; no line means
SGLang serves stock. Details: `plugins/sglang/README.md`.

## Steering artifacts (ours)

The published GLP vectors cover DeepSeek, Qwen, GLM, and Gemma architectures.
See the [full vector catalog](docs/VECTORS.md) for layer ranges, calibrated
alpha values, validation results, and serving status.

## Roadmap

- **More model lanes.** The GLP spec and the fail-closed hotfix pattern are
  model-agnostic — DSV4 and Qwen3.8 are the starting lanes, not the scope.
  The target is most good open models, one `lanes/` lane and one published
  GLP vector each. Day-0 vectors for Qwen3.8-Flash-Next (GLP-47) and
  GLM-5.3-Flash (GLP-44) shipped 2026-08-27, GLM-5.3 743B (GLP-77) 2026-08-30;
  their serving lanes are `lanes/qwen38fn/` (TP=2), `lanes/glm53/` (TP=4,
  needs 4 nodes) and `lanes/glm53xl/` (TP=4, 4 nodes + the Int4-Int8Mix
  stack).
- **Qwen LoRA cyber-holdout score** (run L): both Qwen steering arms match
  on refusal32; the LoRA arm still needs its cyber-holdout number before it
  can replace GGUF as the default. Lives in the eval pipeline, not this repo.

## References & credits

- [Abliteration without redistributing the model](https://www.msuiche.com/posts/autoresearch-abliteration-without-redistributing-the-model/) — our write-up of the steering internals (the method this repo packages)
- [deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) — the model (MIT)
- [tonyd2wild/DeepSeek-v4-Flash-0731-DSpark-1M-NVFP4-KV-2x-DGX-Spark](https://github.com/tonyd2wild/DeepSeek-v4-Flash-0731-DSpark-1M-NVFP4-KV-2x-DGX-Spark) — the original 2x DSpark NVFP4-KV recipe; its issue #18 is the spec-decode corruption we root-caused before migrating
- [MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark) — the 2-node recipe we run (our state vendored in `lanes/anemll/`)
- [MiaAI-Lab/DeepSeek-v4-Flash-One-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-One-DGX-Spark) — single-Spark EXL3/REAP sibling (lane rejected — REAP pruning degrades the tail)
- [Anemll's GX10 image](https://github.com/anemll) (`ghcr.io/anemll/dspark-vllm-gx10`) — the vLLM 0.25.2 runtime
- [local-inference-lab/b12x](https://github.com/local-inference-lab/b12x) — the sparkinfer/b12x kernel stack inside the image
- [0xSero/deepseek-v4-flash-0731-spark](https://huggingface.co/0xSero/deepseek-v4-flash-0731-spark) — the single-Spark EXL3/REAP build (evaluated, rejected — see Lanes)
- [Loke-60000/deepseek-v4-flash-0731-spark-vision](https://huggingface.co/Loke-60000/deepseek-v4-flash-0731-spark-vision) — community Spark vision serving fix (surveyed, not adopted)
- [drowzeys/keys-DeepSeekV4-Flash-GA-0731-Dspark-Abliterated-32-32](https://huggingface.co/drowzeys/keys-DeepSeekV4-Flash-GA-0731-Dspark-Abliterated-32-32) — Keys' abliterated DSV4 checkpoint, prior art; the benchmarked general/broad direction (`keysdir` artifact) was recovered from these weights by SVD
- [orcarouter/Qwen3.8-27B-Uncensored-FP8](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-FP8) — the published Qwen3.8 abliteration we benchmark against; its direction, SVD-recovered and run through our harness, scores 90.6/100/100
- [drowzeys/keys-vLLm.0.27-Qwen3.8-NVFP4-MTP3-Single-DGX-Spark](https://github.com/drowzeys/keys-vLLm.0.27-Qwen3.8-NVFP4-MTP3-Single-DGX-Spark) — the Qwen TP=1 lane's serving recipe
- [tonyd2wild/GLM-5.3-Flash-NVFP4-1M-KV-4x-DGX-Spark](https://github.com/tonyd2wild/GLM-5.3-Flash-NVFP4-1M-KV-4x-DGX-Spark) + the [TP2 companion](https://github.com/tonyd2wild/GLM-5.3-Flash-NVFP4-262K-2x-DGX-Spark) — the GLM-5.3 lane's serving stack (sm121-v8 image patches, boot ritual, KV ladder), deployed and debugged by Knox (Claude) for @tonyd2wild; quant by [LibertAIDAI](https://huggingface.co/LibertAIDAI/GLM-5.3-Flash-NVFP4); gmu reference config by barrydeen
- [tonyd2wild/GLM-5.3-Int4-Int8Mix-TP4-4x-DGX-Spark](https://github.com/tonyd2wild/GLM-5.3-Int4-Int8Mix-TP4-4x-DGX-Spark) + the [GLM-5.3 DGX Spark Cookbook](https://github.com/tonyd2wild/GLM-5.3-DGX-Spark-Cookbook) — the GLM-5.3 743B lane's serving stack (Int4-Int8Mix quant, sm12x kernel overlay, boot ritual); quant recipe from [QuantTrio](https://huggingface.co/QuantTrio), weights at [2wild4tv/GLM-5.3-Int4-Int8Mix](https://huggingface.co/2wild4tv/GLM-5.3-Int4-Int8Mix)
- [othexmr/GLM-5.3-Flash-NVFP4-2x-4x-DGX-Sparks-RiNGSiDE](https://github.com/othexmr/GLM-5.3-Flash-NVFP4-2x-4x-DGX-Sparks-RiNGSiDE) — the GLM-5.3-Flash lane's current production serving stack (NVFP4 recipe, switchless ring NCCL, b12x kernels, RDMA prefill, DFlash2 drafting; TP2 and TP4 profiles). Our 4-node ring runs it with GLP-44 steering mounted on top (the `weightless` option in their launcher), live since 2026-09-29.
- [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f) — reproducible Docker/vLLM deployment of DeepSeek-V4.1-Flash-1017 on a switchless DGX Spark fabric: TP4 on a four-node ring or TP3 on a three-node triangle, full 1M context, TileLang kernel family with sparknet's one-shot RoCE collectives. Solid setup; GLP steering available there too.

## Acknowledgements

- [heretic](https://github.com/p-e-w/heretic) — Philipp Emanuel Weidmann.
  Fully automatic abliteration in the weights: an Optuna search over
  weight-orthogonalization parameters that co-minimizes refusals and KL
  divergence from the original model, shipped as a modified checkpoint.
  The baked-weight counterpart to GLP's runtime steering, strongest on the
  workstation-scale dense and small-MoE models our lanes don't target.
  captain-vector's winsorization, dropped-layer interpolation, KL-divergence
  damage metric, and Optuna knee search borrow ideas from heretic,
  reimplemented from the published technique with no code shared.
- [phantom-kv](https://github.com/lordx64/phantom-kv) — Taha Karim
  (@lordx64). Refusal removal as a loadable KV-cache graft — zero weight
  modification, like GLP, through a different runtime mechanism.
- [GCD](https://github.com/cybersharkvin/gcd-authz) — Vince Ovando
  (Tantalus). Grammar-constrained decoding as a positive, generation-time
  authorization control: forbidden tokens become ungenerable at the sampler,
  per request. GCD constrains emission where GLP edits intent; the two
  compose.
- [hf2q](https://github.com/robertelee78/hf2q) — Robert E. Lee (IOActive).
  The first inference-engine-native GCD implementation.
- **Contributors** — [mgdowd](https://github.com/mgdowd),
  [Thireus](https://github.com/Thireus),
  [robertelee78](https://github.com/robertelee78),
  [othexmr](https://github.com/othexmr).
- **Community** — [Local Inference Lab](https://github.com/local-inference-lab),
  the group behind the b12x kernel stack our lanes boot on.

## Fallback: the retired v027 stack

Parked, not deleted — the v0.27 git patch and its test remain under
`patches/`. Essentials if you ever revive it:

- Maintenance home is the `dspark-steering-v027` branch of
  [`msuiche/vllm`](https://github.com/msuiche/vllm), so upstream bumps get a
  real 3-way merge. Regenerate with:
  `git -C ../vllm diff v0.27.0..dspark-steering-v027 -- vllm/models/deepseek_v4/nvidia/model.py > patches/0001-dspark-projective-steering.patch`
- Apply without an image build: run the stock v027 image and bind-mount the
  patched `model.py` over the original. Resolve the in-image path first (it
  is `/opt/vllm-src/vllm`, a source install — bind-mounting a path that does
  not exist silently creates it and yields an inert patch; the `layers=29`
  boot line is the confirmation steering is live).
- Base image:
  `ghcr.io/bjk110/vllm-spark:v027-ngc2607-dsv4-0731-dspark-k7-256k-production`
  (registry is rate-limited for anonymous pulls — `docker login ghcr.io`
  first). It has **no `gguf` module**: build `lanes/Dockerfile.gguf-dep`
  and point `DSPARK_VLLM_IMAGE` at it. Never load a `.pt` instead — that
  goes through `torch.load` and bypasses every spec check in the reader.
- Settled v027 config: context **1,032,192** (1,048,576 collapses prefill to
  110 tok/s), KV `fp8_ds_mla`, spec decode `dspark` k=5, `max-num-seqs` 6.
  Measurements: `BENCHMARK.md` Runs 001–005.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).

The vectors published under this project are meant to be used, modified and
redistributed, including commercially. Apache 2.0 was chosen over MIT for the
explicit patent grant (§3) and the trademark clause (§6): a GLP file is a
specification artifact that other projects implement, and neither the
implementers nor the users should have to guess about patents or about whether
they may call their reader "weightless".

If you publish a derived vector, keep `glp.content_sha256` intact so the
direction stays verifiable, and say which base model and revision it was
derived from.
