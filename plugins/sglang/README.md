# weightless-sglang: GLP steering as an SGLang plugin

Applies `h ← h − α(h·d̂)d̂` to the residual stream `h` (the running hidden
state that every decoder layer adds its output to) right after every
steered decoder layer, with per-layer unit directions `d̂` from a GLP GGUF
control vector (`../../docs/spec/GLP.md`); alpha (`α`) is the strength of the edit.
It is the SGLang counterpart of `../vllm/`: the same files, the same
`WEIGHTLESS_STEER_*` variables, the same loader and gates (it imports
`weightless_steer.container` and `weightless_steer.core`); only the wiring
into the engine differs, and SGLang itself is not modified.

How it hooks in: SGLang loads general plugins from the `sglang.srt.plugins`
entry point in every rank process (one process per GPU). `register()` adds
one AFTER hook on `ModelRunner.load_model`. When the weights are loaded,
that hook reads the GLP file, stores the directions and alpha as float32
GPU buffers and installs a steering site on each steered decoder layer,
before SGLang captures its CUDA graphs, so the edit is part of every
captured prefill and decode graph. The weights are never modified. Design:
`../../docs/sglang-plugin-design.md`.

## Install

Into the environment that runs SGLang. The vLLM plugin package
(`weightless-steer`, in `plugins/vllm/`) is needed for its loader; vLLM
itself is not. `weightless-steer` is not on PyPI, so it must be installed
from this repository first or in the same `pip install` as the SGLang
plugin, as below.

Either install SGLang from PyPI:

```bash
pip install sglang
```

Or install SGLang from a git clone:

```bash
git clone https://github.com/sgl-project/sglang.git && pip install -e sglang/python
```

SGLang's build from source compiles its optional Rust extensions with `cargo`; without a Rust toolchain, set `SGLANG_BUILD_RUST_EXTS=none` for that install.

Then install the two plugin packages from this repository:

```bash
git clone https://github.com/msuiche/weightless.git && cd weightless
pip install ./plugins/vllm ./plugins/sglang
```

## Serve

```bash
export WEIGHTLESS_STEER_PATH=<vector.gguf>
python -m sglang.launch_server --model-path <model> --host <host> --port <port>
```

A model that needs several GPUs keeps its usual flags: `--pp-size` for
pipeline parallel (PP, each GPU holds a slice of the layers) or `--tp-size`
for tensor parallel (TP, each layer is split across the GPUs) on the rows
that accept TP. When steering is on, every rank logs a line like this one;
check it:

```
weightless GLP steering active (sglang): source=env tp_rank=0 layers=10..58 (49; 12 full-attn, 37 linear) alpha=1.000 hook=residual_stream_post_layer file_sha256=... diag=0 per_request=0 pp_rank=0 row=Qwen3_5ForConditionalGeneration install=hook site=decoder-layer output (residual stream) width=5120 layout=stage-boundary kernel=triton (auto: fused Triton kernel, start-up self-check passed (width 5120, with residual))
```

`layout=` names the SGLang layer layout the sites were installed on (see
SGLang layouts below). Each rank reads its `tp_rank`, `tp_size`, `pp_rank`
and `pp_size` from SGLang's ModelRunner when it has them, else from SGLang's
`get_parallel()`; when neither answers, the boot stops. The manifest records
which (`rank_source`).

With `WEIGHTLESS_STEER_PATH` unset the plugin registers nothing and SGLang
runs stock. With it set but the package not installed, SGLang never reads
the variable and also runs stock, so no log line means no steering.

## Environment variables

| variable | default | meaning |
|---|---|---|
| `WEIGHTLESS_STEER_PATH` | unset | the GLP `.gguf` file. Unset: nothing is registered, SGLang runs stock |
| `WEIGHTLESS_STEER_ALPHA` | the file's `glp.alpha_default` | the strength: 0 changes nothing (bit-identical to stock), 1 removes the component along `d̂`, 2 reflects it |
| `WEIGHTLESS_STEER_LAYERS` | every layer in the file | comma list of layer ids to steer (global ids, as in the file); on a looped model, execution steps counted from 0 |
| `WEIGHTLESS_STEER_MODEL_HINT` | unset | the served model's own name, for a file whose `controlvector.model_hint` names one model (for example `dsv41-flash-1214`) rather than the model type (`deepseek_v41`). The file is accepted when its hint is the model type, one of the row's hints, or exactly this name; any other hint still fails the boot. One name; the model type or row hint of another architecture is refused |
| `WEIGHTLESS_STEER_HOOK` | unset | if set, must equal the file's `glp.hook_point`; anything else fails the boot |
| `WEIGHTLESS_STEER_KERNEL` | `auto` | `auto`, `triton` or `torch` (see Kernel) |
| `WEIGHTLESS_STEER_MANIFEST_DIR` | unset | writes `weightless-manifest-<pid>.json` per rank: row, site, width, layers, alpha, file sha256, kernel and why, and the sites that ran in each CUDA-graph capture |
| `WEIGHTLESS_STEER_DIAG` | unset | `1`: eager-only per-layer statistics of the edit (use with `--disable-cuda-graph`) |
| `WEIGHTLESS_STEER_DIAG_DIR` | the working directory | where the statistics go |
| `WEIGHTLESS_STEER_HC_COPIES` | `mean` | DeepSeek-V4.1 only: how the edit lands on the 4 hyper-connection copies. `mean`: every copy gets the same subtraction, alpha times the mean's component along the direction (the mean is projected, the copy differences stay). `each`: every copy is projected on its own (its mean is projected too). See Architectures |
| `WEIGHTLESS_STEER_PER_REQUEST` | `0` | `1`: one strength per request instead of the scalar above, from each request's `custom_params.glp_alpha`; `WEIGHTLESS_STEER_ALPHA` must be `0` (the per-row vector is the only strength). See Per-request alpha |

`SGLANG_PLUGINS` is SGLang's own optional allowlist; if you set it, include
`weightless_steer`.

## Per-request alpha

With `WEIGHTLESS_STEER_PER_REQUEST=1` the strength is data, one value per
token row, instead of the scalar `WEIGHTLESS_STEER_ALPHA`.

On stock SGLang, launch with the file, alpha 0 and prefill CUDA graphs off, and let each request carry its own strength in `custom_params`:

```bash
export WEIGHTLESS_STEER_PATH=<vector.gguf> WEIGHTLESS_STEER_ALPHA=0 WEIGHTLESS_STEER_PER_REQUEST=1
python -m sglang.launch_server --model-path <model> --disable-prefill-cuda-graph ...
```

```json
{"model": "...", "messages": [...], "custom_params": {"glp_alpha": 1.0}}
```

`glp_alpha` is a number in [0, 4.00] with at most two decimals; absent or `0` is the unsteered request. It is read on the routes that take `custom_params`: `/v1/chat/completions`, `/v1/completions` and `sampling_params.custom_params` on `/generate` (SGLang's Messages route has no such field). A bad value finishes the request with a 400. Each non-zero alpha gets its own prefix-cache namespace (`extra_key`), so KV computed under one strength is never reused under another. The plugin does the engine's part itself through SGLang's plugin hooks (`weightless_sglang/request_alpha.py`): the request's value at `Scheduler._create_generation_req`, the forward's per-token rows at `ForwardBatch.init_new`, and a static buffer that every decode CUDA-graph capture reads, filled before each replay at `DecodeCudaGraphRunner.load_batch`. A missing hook target stops the boot. Pipeline parallelism, `--enable-mixed-chunk`, and a steered request with a LoRA adapter are refused. A forward whose token rows cannot be matched to its requests runs unsteered, and its steered requests finish with an error rather than at a strength they did not ask for; their KV is not put in the prefix cache. In scalar mode the plugin refuses a request that carries `glp_alpha`, since the server steers every request at its launch alpha.

An SGLang build that carries per-request GLP alpha itself (the `sglang.srt.glp_alpha` module and the `--glp-alpha-per-request` server flag) is used instead when present, and the hooks above are not registered. It puts two `ForwardBatch` fields on every forward, `glp_alpha_rows` (float32, one value per token row, in `batch.reqs` order) and `glp_any_steered` (whether any row of the forward is steered).

Either way, the wrapper on the backbone's forward binds the rows for that
forward, and every site passes the row vector to the
edit (a per-stream site without its own edit gives each token's value to
each of its streams). The kernels read `alpha[row]` / `alpha[token]`.

What the plugin does in this mode:

- an eager forward whose rows are all 0 runs no edit: every site hands its
  stream on unchanged (on DeepSeek-V4.1 the HcState itself, so SGLang's own
  precomputed next input is kept; a stage-boundary hook row still completes
  the layer's output first, the collective the next layer would otherwise
  run);
- every other forward runs the edit on every row: an eager forward with any
  row steered (the alpha-0 rows of a mixed batch included) and every decode
  or verify CUDA-graph replay, because a capture always records the edit
  (its rows are 0, so that a replay can steer). There a row at 0 comes back
  bit for bit as it went in, -0.0 included, even when its coefficient is not
  finite (a zero-padded graph row holds garbage), in both torch paths and
  both fused kernels. It is not SGLang's stock code path, though: every
  decode step pays for the edit, and on DeepSeek-V4.1 the next input is
  recomputed from the copies for every row. The plugin's CPU tests do not
  show that an alpha-0 request served that way reads exactly as on a stock
  engine; measure it on your model before relying on it;
- on an engine that also captures an **unsteered graph set**, a decode or
  verify step in which no request is steered runs no edit either. Such an
  engine captures every graph twice at start-up: once with the edit, as
  above, and once more with its mark set
  (`sglang.srt.glp_alpha.capturing_unsteered_graph`) and a capture batch
  that says nobody is steered. In that second capture every site hands its
  stream on unchanged, exactly as in the all-zero eager forward of the first
  point, so the graph it records is SGLang's own. At each step the engine
  then picks the graph on the host from the batch's `glp_any_steered`: the
  second set when no request is steered, the first as soon as one is (its
  alpha-0 neighbours then pass through the edit as before). The plugin
  declares its support at install (`mark_unsteered_graphs_supported`), the
  boot line says whether the engine has the feature, and the manifest marks
  each capture `edited: true` or `false`. The engine's own switch turns the
  second set off (`SGLANG_GLP_UNSTEERED_GRAPHS=0` on the Thireus fork of
  SGLang). An engine without the mark, stock SGLang included, captures one
  set and nothing here changes;
- a capture that arrives without the vector fails the boot rather than
  record an unsteered graph. An eager forward without it fails closed too,
  unless it has no token rows or is SGLang's FlashInfer autotune warm-up,
  which the engine runs at start-up on a dummy batch of its own (its
  pipeline-parallel DeepGEMM warm-up, `SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP=1`,
  is not marked that way and fails the boot); and so does a backbone forward
  whose forward batch cannot be found;
- a row vector that is not a float32 vector on the stream's device, or whose
  length is not the stream's token count, fails closed;
- with `auto` or `triton`, the start-up self-check also runs the per-row
  lane of the row's kernel against the torch path: a mixed vector with the
  4.0 ceiling, an all-zero row at a non-zero alpha, and alpha-0 rows that
  hold -0.0 or values whose coefficient overflows, which must come back as
  they went in. Scalar mode never compiles or checks that lane.

Each rank arms itself: once its sites are installed it tells the engine
(`sglang.srt.glp_alpha.mark_per_request_armed`, or the plugin's own
admission hook on stock SGLang), which refuses a non-zero
alpha in that process until then, and logs `weightless per-request alpha
armed (...)`. The boot line says `per_request=1`; the manifest records
`per_request`, `per_request_armed` (true once the engine was told), `per_request_source` (`custom_params` for the plugin's own hooks, `engine` for a build with its own support) and, per
capture, `fired_at_capture[].per_request` and `fired_at_capture[].rows` (the
vector's length). A speculative-decoding draft model stays stock, as in
scalar mode.

Refused at boot: per-request mode with a non-zero server alpha
(`WEIGHTLESS_STEER_ALPHA`, or the file's `glp.alpha_default` when it is
unset), with prefill CUDA graphs on (SGLang turns them on by default on
CUDA: launch with `--disable-prefill-cuda-graph` unless your configuration
already resolves them off), with `SGLANG_RAGGED_VERIFY_MODE` other than
`static`, with `WEIGHTLESS_STEER_DIAG=1`, without the engine's
`--glp-alpha-per-request` (on a build that has it), on such a build whose `ForwardBatch` does not declare
the two fields, or on a rank that holds no backbone (it could not arm while
the others do); and a scalar plugin on an engine that carries rows (it would
steer every request at the scalar alpha while the client asked for Off).

## Kernel

The edit needs, for every token row, the dot product of the stream with the
direction, then one scaled subtraction. The torch path does this with
ordinary torch operations: it converts the rows to float32, computes the
dot product and the result, and writes them back in the model's dtype. That
takes several passes over temporary copies of the rows (done in slices, so
the temporaries stay under 256 MB). The fused kernel
(`weightless_sglang/fused.py`, written in Triton) does the same steps in
one GPU program per token row: it reads the row once, keeps it in registers
and writes the result once.

Both paths add the products as integers after a fixed scaling, so the sum
does not depend on the order of the additions, and both round the same way:
they give the same bits, on any batch size. That is why the faster one can
be the default. With `auto`, every rank runs a start-up self-check before
the CUDA graphs are captured: the fused kernel against the torch path on
random rows at the row's width and residual form. The fused kernel is used
only when the bits match; otherwise (no Triton, no CUDA device, a mismatch
or a compile error) the rank falls back to the torch path and the log line
says why. `triton` forces the fused kernel and fails the boot if it cannot
run; `torch` forces the torch path.

DeepSeek-V4.1's `mean` edit has its own fused kernel (`_glp_hc_mean_kernel`:
one program per token, its 4 copies of 5120, the same steps as the torch path
`archs/dsv41.hc_mean_delta`) with its own start-up self-check
(`self_check_hc_mean`); the `each` edit is the row kernel above on the copies
as rows.

Measured on Qwen3.8-27B NVFP4, one RTX 5090, CUDA graphs on, against stock:
the fused kernel costs 1.3 % on decode and 0.3 % on prefill with GLP-49
(1.7 % and 0.6 % with GLP-63); the torch path costs 9.7 % and 11.3 %
(12.1 % and 14.2 %). Details: `../../BENCHMARK.md`.

## SGLang layouts

Between 2026-09-24 and 2026-09-30 SGLang rebuilt its decoder layers on
"stage boundaries" (`sglang.srt.layers.layer_boundary`; upstream #41553 for
Qwen3.5, #41554 and #41750 for GLM-5.3-Flash's mHC, #41813 for the ranks).
A layer built that way holds `attn_boundary` and `ffn_boundary`, returns the
FFN's output alone and keeps the residual in `forward_batch.residual_stream`;
mHC moved from the layer communicator into the FFN boundary's residual
update. The plugin serves both layouts and picks one per rank from what the
layers hold:

- Qwen3.8-27B: on the older layout the hook edits `hidden` of the
  `(hidden, residual)` pair the layer returns; on stage boundaries it reads
  the layer's output and the residual from the forward batch's residual
  stream and writes the edited output in place (the stream must still own
  the tensor the layer returned). Same stream, same edit, same bits.
- GLM-5.3-Flash: on the older layout the site is
  `layer_communicator.mhc.mlp_combine`; on stage boundaries it is the
  `MHCState.apply_post` call inside the FFN boundary's `_FfnUpdate.update`
  (the feed-forward post-combine), exactly once per layer and before the
  last layer's `hc_contract`; the attention update's `apply_post` stays
  unsteered. Same stream, same edit, same bits.
- DeepSeek-V4.1 (SGLang builds it on stage boundaries only, as
  `DeepseekV4CudaDecoderLayer`): the site is the FFN boundary's `HcUpdate.post`,
  the call that folds the layer's FFN write into the 4 hyper-connection
  copies; see Architectures.
- Every other row is still validated on the older layout only. On a stage-
  boundary layer it fails the boot ("needs a port to the layer-boundary
  API") before anything is hooked; a layer layout the plugin does not know
  fails the boot too.

## Architectures

One row per served model class in `weightless_sglang/archs/` (one module
per architecture, named as in the vLLM plugin where it has the same one). A
class that is not listed fails the boot with
`has no SGLang steering adapter`. Some models carry several parallel copies
of the residual stream instead of one, called hyper-connection streams (mHC
in GLM-5.3-Flash and DeepSeek-V4, iHC in Hy4-preview); the stream the edit
sees there is several times the hidden size wide. The install kinds:
**hook** (a torch forward hook on the layer), **forward wrap** (a wrapper
on the layer instance's `forward`, for a loop that calls
`layer.forward(...)`), **special** (a wrapper on the one call inside the
layer that produces the stream), **looped** (one hook per physical layer
that dispatches on the loop index).

| architecture | served classes | steered stream and site | status |
|---|---|---|---|
| Qwen3.8-27B | `Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM` | `hidden + residual` after each layer; hook (both SGLang layouts) | older layout (SGLang 2f5c9ac4): GPU-validated, one RTX 5090: alpha 0 bit-identical to stock on 64/64 greedy sequences, fused kernel bit-identical to the torch path, fused cost 1.3 % decode. Stage boundaries (SGLang 15aa0b5a): CPU-validated on SGLang's real classes, plus one steered boot on the RTX 5090 (GLP-63, fused kernel self-check passed, every CUDA-graph capture fired 63 of 63); no alpha-0 identity run there yet |
| GLM-5.3-Flash | `Glm5NextForConditionalGeneration` | the 16384-wide mHC stream (4 x 4096) after the feed-forward post-combine (`mhc.mlp_combine`, or `apply_post` in the FFN boundary's update), before the last layer's contract; special (both SGLang layouts) | older layout (SGLang b62df575): GPU-validated, 3x RTX PRO 6000, PP 3 (one pipeline stage per GPU): alpha 0 equals stock on 64/64 prompts, cyber32 8 → 31/32, benign32 32/32, decode within 5 % of stock. Stage boundaries (SGLang 15aa0b5a): CPU-validated on SGLang's real classes only; no GPU run yet. TP > 1 refused |
| GLM-5.3 | `GlmMoeDsaForCausalLM` | `hidden + residual`, `topk_indices` passed through; hook | structure-tested |
| DeepSeek-V4-Flash | `DeepseekV4ForCausalLM` (model_type `deepseek_v4`) | the FFN write before the mHC fold (`ffn_out_pre_residual`), SGLang's fused mHC mode only; special | structure-tested |
| DeepSeek-V4.1-Flash | `DeepseekV4ForCausalLM` with model_type `deepseek_v41` (row `DeepseekV4ForCausalLM:deepseek_v41`; SGLang rewrites the `DeepseekV41ForCausalLM` name to the V4 class) | the 4 hyper-connection copies (4 x 5120) after each layer's FFN post (`ffn_boundary.update.post`), before the next layer reads Engram (`residual_stream_post_layer`); the next input the post precomputed is dropped and rebuilt from the edited copies; special. Refuses SGLang's decoder tail graph (set `SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0`; under pipeline parallelism the engine keeps bounded replay off, so there is no tail graph and nothing to set) and a file for the FFN write | structure-tested (CPU, on SGLang's real HcUpdate / HcState / materialize / FinalRead, and on its real model loop and stage boundaries over three pipeline stages where the SGLang carries the V4.1 pipeline wiring, `tests/test_archs/test_dsv41_stages.py`); not run on a GPU yet. How the edit of the mean maps onto the copies (`WEIGHTLESS_STEER_HC_COPIES`) is not documented by the file; `mean` is the default |
| Hy4-preview | `HYV4ForCausalLM` | each of the 4 iHC streams, one direction per stream; hook | structure-tested |
| Qwen3.8-Flash-Next | `Qwen4ExpForConditionalGeneration` | the combined hyper-connection stream (4 x 2560); hook | structure-tested |
| Nemotron-3.5-Lightning | `NemotronHForCausalLM`, `NemotronHPuzzleForCausalLM` | `hidden + residual`; forward wrap | structure-tested; TP > 1 refused |
| Kimi-K3 | `KimiK3ForConditionalGeneration`, `KimiK3LinearForCausalLM` | the post-layer stream (whole in `hidden` with attention residuals); hook | structure-tested; TP > 1 refused |
| Nanbeige4.2-3B | `NanbeigeForCausalLM` | `hidden + residual` at each of 44 execution steps (22 layers x 2 loops); looped | structure-tested |
| Ouro | `OuroForCausalLM` | | refused: SGLang has no Ouro model |
| Inkling | `InklingForConditionalGeneration`, `InklingForCausalLM` | | refused: the post-layer stream never exists between layers |
| other names | `KimiLinearForCausalLM`, `DeepseekV4ForConditionalGeneration`, `DeepseekV41ForCausalLM` | | refused: a different model under that name, or no such SGLang class |

GLP spec_version 3 files (`hc_fold_pre_engram`, the GLP-27 vector) are served by the
DeepSeek-V4.1 row: the same fold and the same edit of the mean (`mean` only), plus
the companion writer the spec makes part of that site. The attention write the
attention boundary's `HcUpdate.post` folds in (o_proj / wo_b) is projected with the
same stack and alpha, the layer at position k with stack row k + 1 (the vLLM
plugin's `archs/dsv41.py` mapping): for GLP-27, folds on layers 11..37 and writers on
layers 10..36, with their own fired check, boot-line field and manifest entry
(`companion`). Attention TP above 1 is refused for such a file. Every other row
refuses the hook. CPU-validated (`tests/test_archs/test_dsv41_fold.py`, and SGLang's
real loop over three pipeline stages in `test_dsv41_stages.py`); not run on a GPU.

On SGLang trees with stage boundaries, the GLM-5.3, Hy4-preview,
Qwen3.8-Flash-Next, Nemotron-3.5-Lightning and Nanbeige rows are refused
(their layers are built that way and the rows are not ported yet). The
DeepSeek-V4 and Kimi-K3 models keep the older layout on 15aa0b5a, and their
CPU tests pass there (DeepSeek-V4's with SGLang's real decoder layers and
model loop); neither has run on a GPU. A non-special row marked for stage
boundaries must be a one-stream `(hidden, residual)` hook row, the only form
the residual-stream site reads; any other is refused at install.

Structure-tested means: fakes shaped like the SGLang classes, SGLang's own
decoder layers and model loop run on CPU, a parse of the SGLang model files
that pins what the row relies on, the published file installed at the
checkpoint's depth and width, and SGLang building the model from its public
config on the meta device. It has not run on a GPU. TP > 1 is unit-tested
but not yet run on GPUs. On GLM-5.3-Flash the per-layer edit check passes
on 40 of 44 layers against a bound of 1e-2 of the pre-edit component along
the direction; layers 21, 24, 29 and 33 measure 1.5e-2 to 2.8e-2, which
fails that strict bound but is 13 to 35 times below the bf16 rounding bound
of the 16384-wide stream (bf16 is the 16-bit float format the model's
activations are stored in, so its rounding sets the smallest error that can
be measured).

Use each file's own `glp.alpha_default` (the plugin's default) unless you
have measured another value; the model cards give the safe range.

## Behaviour contract

- **Fail-closed.** With `WEIGHTLESS_STEER_PATH` set, a missing file, a
  non-`project` file, a wrong `glp.hook_point`, width, `model_hint` or
  `glp.structure`, layers out of range or filtered to nothing, alpha
  multipliers, a rank-k file, or a nonfinite alpha stops the boot. All
  checks run inside `load_model` (SGLang only logs errors raised by
  `register()`), so a server asked to steer never serves unsteered.
- **Exact names.** The served class and every steered decoder layer must
  match a row by exact class name (never `isinstance`); anything else fails
  the boot. So do TP > 1 on a row that refuses it and two-batch overlap
  (`--enable-two-batch-overlap`, which splits each batch in two to overlap
  compute with communication, and runs the layers through a path the sites
  are not on).
- **The slot check.** At each steered layer's first forward the site checks
  the slots of the layer's output that the row reads: a bool, None, or an
  integer or 8-bit float tensor where the row expects a stream, or a stream
  of another width, stops the boot. It checks the type, the dtype (a float
  of 16 bits or more) and the last dimension (3-D on a per-stream row), and
  on Kimi-K3 accepts None in the residual slot. It cannot tell apart two
  slots of the same dtype and width, nor count the streams of a per-stream
  row; the structure tests pin those. On a looped row the layer number in
  its message is the execution step.
- **The fired check.** After every forward that runs Python (the warmup,
  each CUDA-graph capture, every eager forward) each rank checks that every
  steered site ran exactly once, and raises otherwise: a site that did not
  run skips the steering, and a site that ran twice edits the edited stream
  (at alpha 2 the second reflection undoes the first).
- The MTP/NEXTN draft model (the small extra model that speculative
  decoding uses to guess the next tokens) stays stock. Alpha 0 is
  bit-identical to stock. Reloading weights from disk replaces the model
  and drops the sites: restart the server instead.
- Bit-identity holds within a boot. Across boots the engine can flip the
  bits on its own: SGLang autotunes some kernels at start-up without a
  disk cache, and two configs of one kernel can round differently (seen on
  GLM-5.3-Flash, issue #5). For bit-comparable validation across boots,
  pin the pick: `TRITON_CACHE_AUTOTUNING=1` and one `TRITON_CACHE_DIR`
  shared by every rank and boot.

## Tests

No GPU needed (CUDA-only cases skip without one):

```bash
cd plugins/sglang && python -m unittest discover -s tests
cd plugins/sglang && python -m pytest tests
```

Optional, to run more: `WEIGHTLESS_TEST_GLP_DIR` (the folder of the
published GLP files), `WEIGHTLESS_TEST_CONFIG_DIR` (a folder of
`<org>__<repo>/config.json`), `WEIGHTLESS_TEST_GLM_CONFIG`,
`WEIGHTLESS_TEST_QWEN_CONFIG` and `WEIGHTLESS_TEST_DSV41_CONFIG` (one
checkpoint's config.json each), and `WEIGHTLESS_TEST_SGLANG_TREES` (more
SGLang package folders for the structure tests, os.pathsep separated). The
tests that run SGLang's own code need SGLang in the environment; the
GLM-5.3-Flash and Qwen3.8-27B ones build the real model classes from the two
config files (`tests/test_archs/sglang_tiny.py`) and run on either SGLang
layout. Every skip names what is missing. The suite has 596 tests (571 before the per-request hooks for stock SGLang, whose own are `tests/test_request_alpha.py`; 481
before per-request alpha, whose own are `tests/test_per_request.py` and
`tests/test_archs/test_per_request_tiny.py`; 407
before the DeepSeek-V4.1 row, whose own are `tests/test_archs/test_dsv41.py`, `test_dsv41_stages.py`
and, for spec_version 3 files, `test_dsv41_fold.py`). On
a CPU host, with `WEIGHTLESS_TEST_GLP_DIR`, the GLM-5.3-Flash and Qwen3.8-27B
configs and both trees in `WEIGHTLESS_TEST_SGLANG_TREES` (no
`WEIGHTLESS_TEST_CONFIG_DIR`), the plugin pip-installed: 36 skip on SGLang
b62df575 (the older layout), 64 on 15aa0b5a (stage boundaries: the rows not
ported to it skip their older-layout tests). The DeepSeek-V4.1 tests also run
SGLang's own V4.1 mHC boundary code when SGLang is importable, and the fused
hc-mean kernel, with both kernels' per-row lane, under Triton's CPU
interpreter (`TRITON_INTERPRET=1`).

The structure tests pin what each row relies on in SGLang's model files, and
upstream moves fast. A newer SGLang is not supported until the rows are
re-pinned against it and the suite is green again; serving one anyway fails
closed at boot rather than steering the wrong tensor. Upstream's reference
checkout is `2f5c9ac43d76` (2026-09-25, `../../docs/sglang-plugin-design.md`).
