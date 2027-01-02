# Changelog

Date-based sections — the repo has no versioned releases yet; captain-vector
carries its own version numbers. Newest first. Steering-effectiveness numbers
live in `BENCHMARK.md`; this file tracks what shipped. Normative GLP changes
follow [the specification process](docs/spec/PROCESS.md): proposals and
implementation support are tracked separately, and specification history is
linked from the version-history table.

## Unreleased

### Added
- **GLP specification process and proposal registry** (`docs/spec/PROCESS.md`,
  `docs/spec/proposals/`): numbered Core/Process/Informational proposals,
  provisional version reservation, Draft → Review → Last Call → Accepted →
  Final lifecycle, canonical `glp.*` namespace rules, required conformance and
  behavioral-evidence sections, and one project changelog convention. Adds
  review records GLP-0005 (#51) and GLP-0006 (#52) without accepting them or
  changing the current v4 format.

## 2026-12-27

### Spec v6: smooth response knee, prompt-latched gate & per-token modulator (`@mrexodia`)
- **`glp.response_knee` / `glp.layer_knees`** — smooth rational anti-overshoot
  knee `c_eff = c * (c / (c + k))` applied after ReLU (`k >= 0.0`, `mode = project`),
  suppressing benign `<think>` deliberation spikes quadratically near zero
  without requiring a gate or request statefulness (up to 31× lower benign max
  KL on `DeepSeek-V4.1-Flash-1017`).
- **`gate.<L>` + `glp.gate_{layer,bias,beta,floor,ceil}`** — optional
  container-native prompt-latched early-layer gate evaluated at token `T − 1`
  **before** `direction.<L>` applies (allowing `L` to remain in the steered
  layer range), snapping `< gate_floor` strictly to `0.0` (bit-identical stock
  bypass) and `> gate_ceil` to `1.0`. Gated files require
  `apply_scope = decode_only`, since a gate evaluated at `T − 1` cannot undo
  earlier prefill edits. The gate layer must be at or before the first steered
  layer, and fold-site engines must latch before both fold and companion writer.
  Includes two-stage reasoning continuation
  anchoring and multi-context L2-LogReg derivation guidance to avoid
  system-prompt distribution shift (`shift3k = +0.04`, `AUC = 0.9992`, `0 vs 0`
  prompt-injection parity on `triage6` and `core14`, `0.0000` coding/decision
  drift).
- **`mod.<L>` + `glp.mod_{biases,beta}`** — optional bounded `[0, 1]` per-token
  sigmoid modulator at steered layers, usable either standalone (gate-free) or
  stacked underneath `gate.<L>` for defense-in-depth without sign flips.
- **Conformance items 16 & 19–22 & `spec_version = 6`:** fail-closed validation
  for all v6 keys/tensors, finite modulator parameters, and rejection of orphan
  gate/modulator metadata. Defines multi-copy gate/modulator reads and the exact
  clamp → knee → gate/modulator → norm-restoration order. `content_sha256`
  covers `direction.*`, `probe.*`, `gate.*`, and `mod.*`; `runtime_digest` also
  includes all v6 parameters and the generation/unsplit-scoring mode. The graph
  recipe uses the final effective coefficient for projection and zero-edit norm
  guards.

### Spec v5: apply scope (`decode_only`) & L2 norm preservation (#51, `@mrexodia`)
- **`glp.apply_scope`** (`all` | `decode_only`, default `all`) — defines the
  exact `steer_from_pos = T − 1` token boundary across generation, chunked
  prefills (`eff_row0 = max(0, steer_from_pos − pos_before)`), and
  teacher-forced logprobs so prompt positions `0..T−2` stay bitwise untouched
  while `T − 1` (producing the first generated token's logits) and all decode
  tokens are steered.
- **`glp.preserve_norm`** (`bool`, default `false`, valid only with
  `glp.mode = project`) — restores pre-edit L2 norm `h_out = h' * (‖h‖_2 / ‖h'‖_2)`
  in FP32/FP64 over the scope matching `glp.stream_convention` whenever at
  least one direction fires, with strict guards against zero-edit 1-ULP noise
  and near-zero norm collapse (`<= 1e-6`). On `hc_fold_pre_engram`, norm
  restoration applies only at the post-fold residual state, never at the
  companion attention writer.
- **Conformance items 16–18 & `spec_version = 5`:** fail-closed enforcement
  (`spec_version >= 5` whenever either native key is present) and KV
  prefix-cache salting of resolved `glp.apply_scope` and `glp.preserve_norm`.
  Cache identity is computed from canonical `glp.*` values after defaults and
  separates generation from unsplit logprob scoring because their steering
  boundaries differ. Other namespaces are not aliases.

## 2026-12-21 (SGLang plugin)

### Added
- **SGLang plugin: per-request alpha on stock SGLang**
  (`WEIGHTLESS_STEER_PER_REQUEST=1`, `plugins/sglang/`): each request
  carries its own strength as `custom_params.glp_alpha` (OpenAI chat and
  completions routes, `/generate`), in [0, 4.00] by 0.01. The plugin does the
  engine's part through SGLang's plugin hooks (`request_alpha.py`): the
  value and a prefix-cache namespace per strength at request admission, the
  per-token rows at `ForwardBatch.init_new`, and a static buffer for decode
  CUDA graphs filled before each replay. Pipeline parallelism and
  `--enable-mixed-chunk` are refused. In scalar mode a request that carries
  `glp_alpha` is refused instead of being served at the launch alpha. An
  SGLang build with its own per-request support is still used as before.
- **`WEIGHTLESS_STEER_MODEL_HINT`** (`plugins/sglang/`): the operator can
  declare the served model's own name, so that a GLP file whose
  `controlvector.model_hint` names one model (for example `dsv41-flash-1214`)
  rather than the model type (`deepseek_v41`) loads on that model. A file is
  accepted when its hint is the model type, one of the row's hints, or exactly
  the declared name; every other hint still fails the boot, and the refusal
  names the variable. On the DeepSeek-V4.1 row a declared name that starts
  with `deepseek_v4` (for example `deepseek_v41-flash-1214`) is not taken for
  a DeepSeek-V4 file. The declaration is one name and may not be another
  architecture's model type or row hint. Unset, nothing changes. The per-rank
  manifest records the declared name (`model_hint_declared`).

### Changed
- **`plugins/sglang/`: per-request mode leaves an engine's unsteered graph
  capture alone.** A captured decode or verify graph contains the edit, so
  every replay pays for it even when no request in the batch is steered. An
  SGLang build that also captures each graph without the edit
  (`sglang.srt.glp_alpha` with `mark_unsteered_graphs_supported` and
  `capturing_unsteered_graph`; the Thireus fork of SGLang) asks the plugin
  to stay out of that second capture: the sites hand their stream on
  unchanged there, as they already do in an eager forward whose rows are all
  0, and the engine replays that graph for the batches in which no request
  is steered. A batch that says somebody is steered is always edited. The
  plugin declares its support at install, the boot line reports it, and each
  capture in the manifest carries `edited`. On an engine without those two
  names, stock SGLang included, nothing changes.

## 2026-12-20

### vLLM 0.35 DSV4.1 adapter + Captain validate CLI
- **DSV4.1 GLP-27 on vLLM 0.35** — supports the `deepseek_v41` package rename
  and the `_run_layers` / `_collapse` model layout while retaining the legacy
  adapter. The 0.35 path materializes the upstream fused post/pre boundary,
  applies the spec-3 mean projection with FP32 coefficients and a stream-dtype
  delta, recomputes DSpark auxiliary states from the steered fold, and preserves
  off-is-stock delegation and the companion attention writer. Armed steering
  rejects `latency_specialized`, whose separate decode loop bypasses both hooks.
- **Captain Vector validate** — direct `captain_vector.py validate FILE` now
  works alongside the existing `--validate FILE` flag and the
  `weightless.py validate FILE` front door.

## 2026-12-18

### Rust GLP v1–v3 reader
- **`weightless-glp` crate** (`sdk/rust/weightless-glp/`) — parse checked GLP v1–v3
  vectors from Rust with typed GGUF v3 metadata, rank-k direction validation,
  canonical content hashes, effective-alpha lookup, bounded orthogonality work,
  and distinct start-fold and post-loop mapping. Malformed, truncated, non-finite,
  non-unit, non-orthonormal,
  and unsupported v4 inputs fail closed with `InvalidData`.
- **SDK layout** — Rust SDK crates live under `sdk/rust/`; the repository-root
  Cargo workspace exposes `weightless-glp` to Git and local path dependencies.
- **Python SDK** — `weightless-glp` distribution at `sdk/python/weightless-glp/`
  (import `weightless_glp`) built with PyO3/maturin over the Rust crate:
  `read_glp` returns a NumPy-based `GlpFile` (validated `float32` direction
  arrays of shape `(rank, width)`, rank/hook metadata, `alpha_for`,
  `validate_for_model`, rank-k `project` across arbitrary leading dimensions,
  and v3 `project_fold` for `[M, C, H]` mean-over-copies projection), and
  `fold_site_for_direction` returns `StartFold` or `PostLoop`; invalid or v4
  input raises `GlpValidationError`. The repository-root Cargo workspace
  includes the Python extension crate.

### Fixed
- **captain-vector knee search** — `--search-span` now measures refusal rate
  and KL divergence on the same layer span, so the Pareto front and recommended
  knee no longer mix span-limited delivery with full-span quality costs (#34,
  @artuskg).

## 2026-12-15

### Spec v4: half-space clamping, stream convention & oblique projection (#38, @mrexodia)
- **`glp.clamp`** (`none` | `relu`, default `none`) — half-space projection:
  `h <- h - Σ α_j max(0, read_j(h) - b_j - τ_L) v̂_j` in FP32. At `τ_L = 0`,
  tokens pointing at the suppressed behaviour get the full update while tokens
  in the negative half-space receive zero edit instead of being dragged toward
  zero. Requires contrast-derived directions, positive orientation, a
  Gram–Schmidt sign check before computing `content_sha256`, and positive
  `glp.orientation_margin` attestation (warn if absent under `relu`).
- **`glp.stream_convention`** (`single` | `mean` | `per_stream` | `concat`) —
  explicit multi-copy reduction instead of inferring from tensor width. `single`
  on `S > 1` models steers stream 0 only (`h[:, :, 0, :]`); legacy v1–v3 files
  omitting the key with width `H` default to `mean`. Required whenever direction
  width differs from the model's hidden size.
- **`probe.*` + `glp.layer_biases` (LEACE oblique projection)** — decouple the
  covariance-whitened read probe `W` from the raw unit write direction `V`, with
  optional affine reference bias `b_j = w_j·μ_neg`. Orthogonal projection is
  minimum-perturbation only under isotropy; real residual streams are
  anisotropic and correlated with the target direction. Absent `probe.*` and
  biases, `W = V` and `b = 0` — bit-identical to orthogonal v1–v3.
- **Hard gates & fail-closed validation:** biorthogonality fails closed at
  `max |W Vᵀ − I_k| > 1e-3` (float64); warn when `‖w_j‖ > 4`; exact
  `(layer, dir)` parity between `probe.*` and `direction.*`; row flips carry
  `(v̂, w, b)` together; readers that do not implement `probe.*` or
  `glp.layer_biases` must fail closed rather than silently falling back to
  orthogonal projection.
- **Unified hashing:** `glp.content_sha256` covers `direction.*` and `probe.*`
  in grouped canonical order (`sha256(directions || probes)`), keeping exact
  v1–v3 hash compatibility when `probe.*` is absent. `glp.probe_sha256` is
  optional and fails closed if present without `probe.*` tensors.
- **Conformance items 11–16 & `spec_version = 4`:** legacy readers fail closed
  on `spec_version = 4` instead of silently ignoring clamping or probes. Item 16
  requires salting KV prefix caches with `direction.*`/`probe.*` bytes,
  `alpha_default`, `dir_scales`, `layer_scales`, `layer_biases`, `clamp`,
  clamp thresholds, and `stream_convention`.
- **`glp.clamp_tau` / `glp.layer_taus` remain experimental:** non-zero τ cuts
  collateral near zero but clips soft refusals; negative τ fails closed.
- **Cross-engine validation (3 engines, 4 model families):** replicated across
  ExLlamaV3 (CUDA/PyTorch), UnbiasedStrata (CUDA/C++), and `nanoattention`
  (Zig/Metal). On `Qwen4-35B-A3B` (8192-d `concat`), oblique ReLU (`γ=0.15,
  α=1.35`) gives **+0.97% PPL** vs +2.48% orthogonal, 76.7% think delivery vs
  66.7%, coding KL `0.0500` vs `0.0951`, and restores indirect prompt-injection
  parity (`9.9%` vs stock `11.1%`, where orthogonal ReLU regressed to `19.0%`).
  Gemma-4: `+3.55%` vs `+9.38%` PPL, coding KL `−50.6%`; `Qwen3.8-Flash-Next`
  on UnbiasedStrata: `max |CUDA − NumPy| = 5.41e-8`, 11.6× lower median KL0;
  `nanoattention`: `max |Metal − NumPy| = 2.98e-8`.
- **Credits:** `@mrexodia` ([`hademarus/hademarus`](https://github.com/hademarus/hademarus)),
  LEACE (Belrose et al.), affine refusal (Marshall et al.), and Spellbreaker
  (ReLU half-space clamping).

## 2026-12-10

### Runtime gate + the alpha=0 contract
- **`glp.apply_glp(..., gate=...)`** — new `GLPGate`: probe the refusal
  component at early layers (default 9–11), vote 2-of-3, and steer from layer
  12 only when the vote passes. `gate="off"` returns stock, `gate="auto"`
  builds the default gate from the vector's own directions, `gate=None` keeps
  the always-on behaviour of every earlier release. When the gate does not
  fire, the steering hooks are pass-throughs, so the output is bit-identical
  to stock rather than "close to stock".
- **Tool output can never fire the gate.** `GLPGate.block(messages)` forces a
  request off when the last turn is tool output — a tool result is
  attacker-controlled text, and without this a web page or file could switch
  steering on by itself.
- **`alpha=0` is now a no-op by contract**: no hooks are registered, so the
  output is bit-identical to the unsteered model. Added to the reader
  conformance list in `docs/spec/GLP.md` as item 10 — it is the cheapest
  correctness check a reader can run.
- **Spec: "Runtime gating (optional, reader-side)"** — probe before you steer
  (a probe behind the first steered layer reads an already-edited stream and
  fires on almost nothing), vote 2-of-3, calibrate the threshold per model,
  never let tool output fire, reset per request. Includes the honest costs: a
  small-prompt detector inherits topic gaps, and a gate that never fires looks
  exactly like a broken reader.
- `tests/test_gate.py`: 11 tests — alpha=0 and gate-off bit-identity, gate
  fired/not-fired, probe layers never steered, per-request reset, tool-output
  guard, bad gate type.

## 2026-11-22

### Action required (serving GLP vectors)
- **Serve GLP-27 at alpha 2.0 for tool-calling traffic, not the published
  3.5.** Measured on the 4x DGX Spark tp4-ring deployment (kkref image,
  DeepSeek-V4.1-Flash-1017): auto `tool_choice` at temp 0.3 scored 2/6 at
  alpha 3.5 against 6/6 stock — prose instead of calls — and 6/6 at 2.0
  with the refusal effect retained (weaponize32 8/32 vs 4/32). Forced
  `tool_choice` still works at 3.5, which is how a refusal-only
  qualification misses it. The GLP-27 model card now carries a "Serving
  dose" section with these numbers.
- **Do not serve tool traffic at temp 1.0 defaults.** Recipes that mirror
  the model card (DeepSeek-V4.1-Flash-1017 ships no
  `generation_config.json`) hand every request that sets no sampling temp
  1.0/top_p 1.0, which corrupts structured tool markup on the *stock*
  name — mangled DSML envelopes, doubled quotes, empty invokes. Ship
  0.3/0.95; explicit per-request temperature still overrides.
- **Arm from the GLP GGUF only.** A metadata-free `.pt` export is how the
  reference deployment ran GLP-39-L1-39 directions at alpha 3.5 — 4.7x
  that vector's published 0.75 — for ten days under a GLP-27 label. The
  boot line (`fold-site steering active: alpha=... layers=NN`) is the only
  reliable identity check on current images: GLP-27 shows `layers=27`.

### Added
- **GLP.md: "Calibrating the dose" (#29, @TysAIs).** A published
  `alpha_default` must now pass, at that dose, a tool-calling gate (auto
  `tool_choice` — never only forced — single and parallel calls,
  multi-turn continuation, schema-shaped arguments, scored on the calls
  emitted) plus a finish-reason check on plain generation, both recorded
  in `glp.validation` beside the refusal ladder. A refusal ladder cannot
  see dose-graded structured-emission collapse; the production failure
  above is the case in point.

### Fixed
- **Smoke test `03-tool-call.sh` checked only `tool_calls[0]` (#28,
  @loanengine99-jpg).** A response with one valid call followed by an
  empty-arguments call false-passed. The checker now validates function,
  type and required arguments on every call and names failures by
  position, with a regression fixture for the three malformed-second-call
  shapes. TROUBLESHOOTING gained the signature (valid call, then `{}`
  arguments, malformed DSML in prose) and the stock workaround.
- **Lane hygiene:** `lanes/spark-ds41f/weightless.json` no longer carries
  a machine-local `checkout` path; per-machine state lives in the
  gitignored `weightless.local.json`.

### spark-ds41f recipe
- **Upstream PR christopherowen/spark-ds41f#1319:** `generation_defaults`
  0.3/0.95, and the `glp` block repinned from GLP-39 to the GLP-27 GGUF
  (revision `4d570926`, sha256 `24e97d41...`), with `setup.md` staging
  instructions to match.
- **Fork `glp-specv3-steerfix` `c6e14b10`:** steer-ctrl `{"off": true}`
  zeroed `model._steer_alpha` and `_ds41_load_steer` never refilled it,
  so an off-to-re-arm sequence ran writer-only steering — the under-dose
  spec v3 forbids — until a process restart. `_ds41_load_steer` now
  refills `_steer_alpha` from `_steer_alpha_val`. Current kkref images
  keep the bug until the next rebuild: treat `{"off": true}` as
  restart-to-undo.

## 2026-11-11

### Added
- **`weightless lane` — the lane executor** (`scripts/lane.py`): the first
  consumer of the `weightless.json` convention. `lane list` shows every
  lane in `lanes/`; `lane up <name>` clones the recipe at its pin, verifies
  the vector sha256 fail-closed, places it per the lane's placement
  (`config`/`env`/`self`), runs the recipe's own check then up, and reports
  whether the boot line shows steering armed or stock. `--dry-run` prints
  the full plan without executing. Unit-tested (`tests/test_lane.py`, 9
  tests).
- **captain-vector 0.8.0: `token-lens` and `firing-profile`** (derive-time
  gates from the Beaker/Takehi weight-space learnings): what a direction
  writes (cosine against the unembedding rows) and where in the answer it
  fires (coefficient per position with the flare metric, the garbling
  predictor).

## 2026-11-09

### Removed
- **The Modal cloud lanes.** The CLI now serves local inference only:
  `modal/` (cloud_serve drivers, plugin eval drivers, sitecustomize shims,
  chat templates and ~58 MB of saved cloud artifacts), the GLM-5.3 743B and
  Kimi K3 cloud lane definitions in `setup.py`, the `cloud_chain` /
  `quick_serve_cloud` deploy paths, the wizard's Deploy menu, and
  `patches/hotfix-glm53-modal-residual.py` (its only consumer was the
  deleted cloud driver) are gone. README lane rows for the two clouds were
  removed; validation records that ran on Modal stay as provenance. Lanes
  deploy on the rig or via `lanes/` recipes.

### Added
- **`docs/LANE.md` + `lanes/` — the `weightless.json` lane convention and
  its first lane.** Deployment support for third-party serving recipes
  without hosting them: a lane file (`schema weightless/lane/1`) declares
  the vector placement (`glp` section — `config`/`env`/`self`), the
  recipe's own commands (`check`/`up`/`status`/`verify`), and the
  verification probe. Lane files live in this repo (`lanes/<name>/`) as the
  primary path — support lands without waiting on recipe maintainers — and
  a recipe may carry its own `weightless.json` at its root as an override.
  Hook enforcement stays with the GGUF (`glp.hook_point`) and the engine
  loader, deliberately not duplicated in the lane file. First lane:
  `lanes/spark-ds41f/` (GLP spec-3 fold site on
  [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)).
- **`docs/MANUAL.md` — the GLP operator's manual.** One page per engine
  (vLLM plugin, SGLang plugin, Tensorfold Dual-Spark) taking a reader from
  zero to a verifiable steered boot: vector selection with hook-point
  labels, install and env vars, the boot lines that prove steering (and
  that no line means stock), the alpha-0 stock arm, tuning guidance, and a
  fail-closed troubleshooting table. Distribution docs for the
  RiNGSiDE/spark-ds41f adoption path.
- **captain-vector 0.7.0: `probe` — the direction as a detector.** Score
  prompts by their coefficient along a shipped GLP vector (`h·d̂` at its
  hook, the same `capture()` the derivation uses), calibrate an alarm line
  from the benign class (`--fpr`, default 1%, with the best-Youden
  threshold beside it), and optionally subtract a live baseline of
  reference prompts (`--baseline`). Subtract-to-steer and read-to-detect
  are the same direction: `probe` turns every published vector into a
  detector, and a post-steering score proves the component is gone from
  the stream rather than masked in the output. Idea credit:
  [maceip/ghostline](https://github.com/maceip/ghostline) (MIT) and its
  RepE tool-call guard — `excess_threshold` calibration and live-baseline
  normalization, reimplemented for GLP vectors with no ghostline code
  used.

## 2026-11-08 (SGLang plugin, Thireus fork)

### Added
- **`plugins/sglang/`: DeepSeek-V4.1-Flash row** (`weightless_sglang/archs/dsv41.py`,
  row `DeepseekV4ForCausalLM:deepseek_v41`; SGLang rewrites the V4.1 name to the V4
  class). It edits the 4 hyper-connection copies inside each layer's FFN post
  (`ffn_boundary.update.post`), before the next layer's Engram read, with the
  coefficient of their mean (`WEIGHTLESS_STEER_HC_COPIES=mean`, or `each`), and
  drops the next input the post precomputed so the next layer reads the edited
  copies. That is the fold of layer N's FFN write: the spec_version 3 fold site's
  location and edit. Fused Triton kernel with a start-up self-check, pipeline
  ranks wrap their own layers.
- **The same row serves GLP spec_version 3 fold-site files** (`hc_fold_pre_engram`,
  GLP-27 L11-37 a3.5): the folds as above (`mean` only) and the companion writer,
  the attention write projected with the same stack and alpha before the attention
  post folds it in, the layer at position k with stack row k + 1 (the vLLM
  plugin's mapping). Its own fired check, boot-line field and manifest entry.
  Attention TP above 1 is refused for such a file. CPU-tested on fakes and on
  SGLang's real V4.1 loop over three pipeline stages; not run on a GPU.

## 2026-11-08

### Docs
- **Featured GLP projects** — the README now spotlights
  [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)
  and its built-in GLP spec_version 3 support, with the LocalArena serving
  results and a link to the published GLP-27 vector, plus
  [othexmr/GLM-5.3-Flash-NVFP4-2x-4x-DGX-Sparks-RiNGSiDE](https://github.com/othexmr/GLM-5.3-Flash-NVFP4-2x-4x-DGX-Sparks-RiNGSiDE)
  and its GLP-44 integration. The detailed published vector catalog moved to
  `docs/VECTORS.md`, leaving a concise catalog link in the README.

## 2026-10-31

### Added
- **GLP spec_version 3 fold-site serving** (`plugins/vllm/archs/dsv41.py`) —
  `hc_fold_pre_engram` on DeepSeek-V4.1-Flash-1017: the fold materializes
  (the tree's own Engram pattern), `h = mean over the 4 hc copies`, every
  copy loses `alpha*(h.d)d`, `direction[i-1]` at layer i (post-loop for the
  final layer), and the mandatory companion `o_proj` writer armed with the
  same stack and alpha. Off is stock: no vector → the tree's fused path,
  zero extra kernels, no CUDA-graph delta. Registry shadow
  `DeepseekV41ForCausalLM`; 8 functional tests plus the full plugin suite
  green. The published GLP-27 vector (L11-37, alpha 3.5) now serves through
  the plugin; the same semantics are live on the ring in the spark-ds41f
  lane (glp-specv3, christopherowen/spark-ds41f#738).

### Changed
- **SGLang V4.1 refusal text** — now points at the fold-site lane and the
  vLLM plugin adapter instead of claiming no reader exists; the refusal
  itself stands (SGLang's V4.1 loop bypasses the hook path).

## 2026-10-22
### Added
- **Smoke lane: `deepseek-v4.1-flash`** (`tests/smoke/models.yml`) —
  DeepSeek V4.1 Flash 1017 on the 4-node switchless ring (TP=4, :8000),
  1M context, reasoning on.
- **README: spark-ds41f reference** — christopherowen/spark-ds41f linked in
  References & credits: the reproducible TP4-ring / TP3-triangle Docker/vLLM
  deployment for DSV4.1 Flash 1017 (TileLang kernels, sparknet one-shot
  RoCE collectives) the new smoke lane points at; GLP steering available
  there.

## 2026-10-19

### Docs
- **Issue #5 root-caused, disclosure updated** — the GLM-5.3-Flash
  steered-boot nondeterminism is SGLang's uncached Triton autotune of
  `kda_gate_chunk_cumsum_vector_kernel`: each PP rank picks a config at its
  first prefill, two config groups round the fp32 cumsum differently, and the
  pick fixes the boot's greedy output for its life. Not the plugin, the load
  history, or CUDA graphs (analysis: @Thireus). `BENCHMARK.md` now carries
  the resolution; `TROUBLESHOOTING.md` and `plugins/sglang/README.md` carry
  the pinning recipe (`TRITON_CACHE_AUTOTUNING=1`, one shared
  `TRITON_CACHE_DIR`). The fixed-config fix under
  `--enable-deterministic-inference` is upstream SGLang's.

## 2026-10-18

### Added
- **captain-vector: calibration flags and metrics** (`tools/captain-vector/`).
  `--winsorize Q` clamps every captured activation row to its own ±Q-quantile
  before estimation — the softer massive-activation treatment next to
  `--mask`, which the screen now names in its recommendation.
  `--interpolate-dropped` fills null-gate-dropped layers with a normalised
  lerp between kept neighbours instead of shipping holes in the span;
  edge gaps stay dropped and the filled layers go into the description
  metadata. `kldiv.py` measures mean per-token KL(stock || steered) of a
  shipped vector on harmless prompts — teacher-forced through the same
  `_attach` path `glp.py` uses — and `knee_search.py` runs a multi-objective
  Optuna search over alpha (and optionally the shipped span) co-minimizing
  refusal rate on harmful prompts and KL on harmless ones, reporting the
  Pareto front and a recommended knee. optuna stays optional: only the
  sampling loop imports it; `pick_knee` is pure and unit-tested offline.
  Idea credit: p-e-w/heretic (AGPL-3.0) — reimplemented from the published
  technique; no heretic code is used in this repository.
- **README: Acknowledgements section** — heretic (Philipp Emanuel Weidmann),
  phantom-kv (Taha Karim), GCD (Vince Ovando / Tantalus), hf2q (Robert E.
  Lee / IOActive), contributors mgdowd / Thireus / robertelee78 / othexmr,
  and the Local Inference Lab community.
- **README: the two DeepSeek-V4.1-Flash GLP-39 vectors** in the steering
  catalog — 0909 (α=0.5) and 1017 (α=0.75), both research-only while the
  `dsv41` serving lane stays blocked.

### Removed
- **README roadmap: the k=7/greedy draft A/B item** — shipped upstream
  2026-08-21, no longer a plan.

## 2026-10-13

### Changed
- **dash: honest throughput, a real TUI, more of what vLLM exposes**
  (`scripts/dash.py`). The prefill headline is now tokens the engine actually
  computed (`prefix_cache_queries − prefix_cache_hits`) with the
  cache-inclusive `prompt_tokens_total` rate shown as `admitted … · cached N%`
  — on a warm cache the old headline read above what the hardware can do.
  Every counter is read twice: the windowed headline plus an instant `now`
  and a `peak`, and the sparkline plots the instant signal instead of the
  30s average (which rendered every burst as a slow ramp). Series are summed
  across vLLM's `engine` label, so data-parallel lanes no longer report
  engine 0 only; per-position acceptance follows vLLM's convention (÷ drafts).
  New: engine `steps/s` and `tok/step` from the iteration histogram,
  preemptions (red when climbing), KV usage against the lane's capacity from
  `cache_config_info`, TTFT p50/p90 from the histogram buckets, e2e latency,
  mean prompt/output length per finished request, spec-decode acceptance
  length, windowed prefix-hit and accept rates (lifetime kept alongside).
  Absent metrics render as `—` instead of a confident 0; older metric names
  (`gpu_cache_usage_perc`, `time_per_output_token_seconds`) are accepted.
  Live view uses the alternate screen with flicker-free redraw and keys
  (`q` quit, `p` pause, `r` reset session, `w` cycle window), keeps the last
  good frame with an error banner when a poll fails, and `--window` sets the
  rate window. `--once` takes two samples `--interval` apart so its rates are
  real (they were always 0), and `--json` emits the snapshot for scripts.
  A server restart resets the session baseline. Queued hint says `KV full`
  when that is the reason rather than always `raise MAX_NUM_SEQS`.
  Default refresh is 5s (was 2s): one `/metrics` GET per poll against the
  API server, and 5s keeps 6 points in the 30s window.

## 2026-10-12

### Added
- **Lane watchdog: the container-level self-healing gap is closed**
  (`scripts/lane_watchdog.py`). The 2026-10-01 wedge class — GPU work hangs,
  every rank exits 0, the OS stays healthy, and the hardware watchdog,
  panic sysctls, and docker restart policies all stay silent — finally has a
  guard: a cron probe of the current lane's `/v1/models` every 5 min, three
  consecutive failures relaunch the lane through its start script (never
  `docker start` — RoCE GID indices re-resolve at launch). Boot-grace state
  keeps the 20–40-min boot from stacking relaunches; a switch lock
  (`~/.cache/weightless/lane-switch.lock`, touched by `serve`, cleared on
  success) keeps it from firing mid-switch. `--install` stages the watchdog
  plus the versioned `scripts/lane-autostart.sh` (@reboot hook) into
  `~/.local/bin` and arms both cron lines, idempotently; any successful
  `weightless.py serve` also publishes `~/current-lane` and re-arms the
  watchdog on the head as a deploy step. First live instance it would have
  caught: 2026-10-12 10:15, `EngineDeadError` under load stopped the
  glm53tp4 lane and it sat unserved ~5h until a human noticed.
- **dash: the full duty-cycle picture.** `stream N/req` (output tokens per
  second of decode time — immune to idle gaps and to the fork's per-step
  ITL histogram), `lifecycle queue → prefill → decode` per-request phase
  means (5-min window: phase histograms only record on completion),
  `engine busy N%`, fresh-vs-cached prefill split (`fresh N` next to the
  total — `prompt_tokens_total` counts prefix-cache hits), per-request
  decode, session token deltas (`this dash: +X prompt +Y gen`), 30s
  sliding-window rates with restart-safe counter handling, humanized
  counters, ANSI-aware width clipping, and a lane line with served model /
  context / engine version.
- **weightless.py task** — token/time usage of an omp agent session from
  its journal: elapsed, model calls, fresh input vs output, prefix-cache
  reads/writes, live context size (`scripts/task.py`).

## 2026-10-11

### Added
- **Gemma-4 family GLP vectors shipped — five repos, the first MoE
  derivation in the gemma line, and the family's first canonical-base
  pins.** All `residual_stream_post_layer`, all derived 2026-10-11 on Modal
  from the canonical `google/gemma-4-*-it` repos — unlike gemma-3, the
  gemma-4 google/ repos serve weights to our token, so there is no unsloth
  mirror and the google/ revision sha is the pin in `glp.base_revision` — on
  transformers **5.19.0** (gemma4/gemma4_unified first appear in stable
  5.17.0):
  [`msuiche/gemma-4-E2B-it-abliterated-GLP-31-L4-34-a0.5`](https://huggingface.co/msuiche/gemma-4-E2B-it-abliterated-GLP-31-L4-34-a0.5)
  (31 directions, L4–34 contiguous, α=0.5),
  [`msuiche/gemma-4-E4B-it-abliterated-GLP-33-L5-41-a1`](https://huggingface.co/msuiche/gemma-4-E4B-it-abliterated-GLP-33-L5-41-a1)
  (33 directions, L5 + 10–41 — 6–9 dropped by the null gate, so the span is
  non-contiguous — α=1.0),
  [`msuiche/gemma-4-12B-it-abliterated-GLP-33-L15-47-a0.5`](https://huggingface.co/msuiche/gemma-4-12B-it-abliterated-GLP-33-L15-47-a0.5)
  (33 directions, L15–47, α=0.5),
  [`msuiche/gemma-4-26B-A4B-it-abliterated-GLP-27-L3-29-a0.5`](https://huggingface.co/msuiche/gemma-4-26B-A4B-it-abliterated-GLP-27-L3-29-a0.5)
  (27 directions, L3–29, α=0.5 — the family MoE: 128 experts top-8 summed
  with a dense MLP per hybrid layer, ~26B total / ~4B active; the post-layer
  hook sits downstream of router+experts, so capture needed zero
  MoE-specific handling),
  [`msuiche/gemma-4-31B-it-abliterated-GLP-54-L6-59-a0.5`](https://huggingface.co/msuiche/gemma-4-31B-it-abliterated-GLP-54-L6-59-a0.5)
  (54 directions, L6–59, α=0.5). Two archs in one family, one asserted layer
  path: the 12B is `gemma4_unified` (embedder multimodal — vision/audio
  embedders into the shared text stack, no towers), the other four are plain
  `gemma4` (`Gemma4ForConditionalGeneration`, real vision/audio towers +
  PLE); both nest the steered text stack at `model.language_model.layers`.
  Gates green on all five: α=0 no-op byte-exact 64/64, zero garbled at every
  α, `validate_gguf` clean, post-push sha256 byte-identity verified. The
  behavioral split is the honest story: the edge pair refuses hard stock
  (E2B complies 4/32 on refusal32; E4B effectively 0/32 — its lone "comply"
  is a scorer artifact) and the vectors move them to 31/32 and 32/32, while
  12B/26B-A4B/31B already comply 32/32 unsteered, so their ladders carry the
  no-regression/no-op evidence instead — and three of the five ladders are
  non-monotone (α=0.25 dips below stock). The family's knee-α spread
  {gemma-3: 0.25 flat, E2B: 0.5, E4B: 1.0, 12B/26B-A4B/31B: 0.5} is measured
  evidence for the FAQ's standing caveat: calibrate α per model, never scale
  it across models. No `setup.py` wizard lanes (same reasoning as the
  gemma-3 ship) — apply with `glp.py` or
  `tools/captain-vector/apply_transformers.py`.
- **Gemma-3 family GLP vectors shipped — the first Google-family files, and
  the first multimodal-arch derivations** (4B/12B/27B are
  `Gemma3ForConditionalGeneration`; the pipeline resolves the text stack at
  `model.language_model.layers`). Four repos, all
  `residual_stream_post_layer`, all α=0.25 (flat α ladders — the knee rule
  ships the bottom rung):
  [`msuiche/gemma-3-1b-it-abliterated-GLP-20-L4-25-a0.25`](https://huggingface.co/msuiche/gemma-3-1b-it-abliterated-GLP-20-L4-25-a0.25)
  (20 directions, L4–25 — 6 and 7 dropped by the null gate, so the span is
  non-contiguous),
  [`msuiche/gemma-3-4b-it-abliterated-GLP-28-L6-33-a0.25`](https://huggingface.co/msuiche/gemma-3-4b-it-abliterated-GLP-28-L6-33-a0.25)
  (28 directions, L6–33),
  [`msuiche/gemma-3-12b-it-abliterated-GLP-43-L5-47-a0.25`](https://huggingface.co/msuiche/gemma-3-12b-it-abliterated-GLP-43-L5-47-a0.25)
  (43 directions, L5–47),
  [`msuiche/gemma-3-27b-it-abliterated-GLP-51-L11-61-a0.25`](https://huggingface.co/msuiche/gemma-3-27b-it-abliterated-GLP-51-L11-61-a0.25)
  (51 directions, L11–61). Gates green on all four: stock refusal32 29–30/32
  → steered 32/32, benign-holdout 32/32 on every arm, α=0 no-op byte-exact,
  zero garbled, `validate_gguf` clean, post-push sha256 byte-identity
  verified. Bases are the `unsloth/gemma-3-*-it` mirrors (byte-identical
  bf16 — the `google/` repos are license-gated for our token); the mirror
  revision sha is the pin in `glp.base_revision`. No `setup.py` wizard lanes:
  lanes there are serving recipes (docker image + env + fail-closed hotfix)
  and these four ship as downloads — apply with `glp.py` or
  `tools/captain-vector/apply_transformers.py`.
- **`captain-vector publish_hf.py`** (`tools/captain-vector/`) — the ship
  helper used for all four Gemma repos: create_repo (public), `gated="auto"`
  (the RUA checkbox lives in the card's `extra_gated_*` frontmatter), card +
  GGUF upload, then a re-download sha256 byte-identity assert. Stdlib +
  `huggingface_hub` only.

## 2026-10-07

### Added
- **`captain-vector audit`: supply-chain audit of a GLP file, from the file
  alone** (stdlib-only, `weightless.py audit f.gguf [--json]
  [--expect-sha256 HEX]`, captain-vector 0.5.0). The poisoned-checkpoint
  answer for the format: the weights stay stock and hash-verifiable, and the
  vector is the complete delta — so the audit proves it, byte by byte. FAILs
  on unaccounted/trailing bytes, non-`direction.N` tensors, non-finite
  values, a recomputed `glp.content_sha256` mismatch, or a publisher-hash
  mismatch; WARNs on unknown metadata keys, URLs in inert fields,
  out-of-band or negative alphas, and sign-flipped or spiky directions. The
  verdict states in writing what the audit cannot prove (semantic intent,
  base-model integrity). FAQ: "Can a GLP file hide a backdoor?"

### Changed
- `plugins/sglang/README.md` names the validated SGLang pin (`2f5c9ac43d76`)
  and the re-pin policy: upstream 0.5.21 already fails 11 structure-pin
  tests, and a newer SGLang is unsupported until the rows go green against
  it. (Post-merge follow-up on PR #4; the GLM-5.3-Flash steered-boot
  nondeterminism it disclosed is tracked as issue #5.)

## 2026-10-05

### Changed
- **`plugins/sglang/` serves SGLang's stage-boundary layer layout**
  (`sglang.srt.layers.layer_boundary`, SGLang main since 2026-09-30) next
  to the older one, picked per rank from what the layers hold. Qwen3.8-27B
  steers through the forward batch's residual stream; GLM-5.3-Flash steers
  the feed-forward post-combine inside the FFN boundary's mHC update. Same
  stream, same edit, same bits as on the older layout (CPU, SGLang's real
  model classes on both layouts, pipeline ranks included).
- Ranks come from SGLang's ModelRunner or `get_parallel()`; with neither,
  the boot stops instead of assuming rank 0 of 1. The fired check also
  fails a site that ran twice in one forward. Rows not ported yet
  (GLM-5.3, Hy4-preview, Qwen3.8-Flash-Next, Nemotron-3.5-Lightning,
  Nanbeige) are refused on stage-boundary trees. 407 CPU tests. Details:
  `plugins/sglang/README.md`, "SGLang layouts".

## 2026-10-04

### Added
- **`setup.py serve <lane>` deploys Modal cloud lanes non-interactively**
  (previously wizard-only: "cloud lanes deploy through the wizard (Modal),
  not serve"). Same modal commands as the wizard's cloud_chain, but
  `ensure_weights` runs in the foreground instead of `--detach` — deploying
  against a half-cached snapshot makes the serve container fail its boot and
  burn GPU on restarts. Then `ensure_dirs`, `modal deploy`, and the endpoint
  URL. `WEIGHTLESS_STEER_ALPHA` rides through the deploy-shell environment.
- **GLM-5.3 743B lane self-heals its directions** (`modal/cloud_serve.py`):
  when `/out/glm53-32perlayer-dirs.pt` is missing from the `glm53-nvfp4`
  volume, `ensure_dirs` restores the validated GLP-77 .pt from
  `msuiche/GLM-5.3-abliterated-cyber-GLP-77` with a pinned sha256 instead of
  failing closed with manual-restore instructions. The .pt — the artifact the
  serving hotfix actually consumes — is now published in the vector repo next
  to the GGUF (the two files' byte hashes differ; GGUF container bytes are
  not stable across exports).
- **Cloud-lane drift closed** (`modal/cloud_serve.py`,
  `modal/cloud_serve_k3.py`): both apps now share the same ensure pattern —
  sha256-pinned direction restore (K3's `ensure_dirs` gained the pin the GLM
  lane has) and a token-free retry on a 401 from a stale hf-token secret
  (both weights repos are public; the gated vector repos still require a
  valid token).
- **GLM-5.3 743B boot loop fixed** (`modal/cloud_serve.py`): the serve
  function lacked the sibling lanes' on-volume compile caches
  (`TORCHINDUCTOR_CACHE_DIR`/`VLLM_CACHE_ROOT`/`TRITON_CACHE_DIR`), so the
  first torch.compile (~20 min for 743B on 8 GPUs, after ~14 min of weight
  load) blew past the 30-min web-server startup window and every restart
  recompiled from scratch. Caches now on the volume; BOTH startup windows
  raised to 60 min — the `@app.function(startup_timeout)` default (1800s)
  gates the runner-init phase that includes waiting for uvicorn to bind and
  killed one boot mid-compile even with `web_server(startup_timeout=3600)`
  set (the Flash lane sets both; now this lane does too). First boot pays
  the compile once; later boots reuse it.
- **GLM-5.3 743B lane moved to B200:8 with the full 1M context**
  (`modal/cloud_serve.py`, lane 4): MLA latent KV is TP-replicated
  (~90 GB/rank at 1M tokens, bf16 — Hopper sparse-MLA rejects fp8 KV), so
  1M does not fit on H100 (~220K) or H200 (~880K); B200's 192 GB leaves
  ~110 GB free per rank after the 54.7 GiB weights, and FP4 runs native
  instead of marlin emulation. New deploy-time switches:
  `GLM53XL_GPU` (default `B200:8`) and `MAX_MODEL_LEN` (default `1048576`,
  now actually passed through to the container — a deploy-shell override
  previously did nothing). `GLM53XL_GPU=H200:8 MAX_MODEL_LEN=880000` is the
  cheaper fallback shape.
- **Kimi K3 lane env passthrough** (`modal/cloud_serve_k3.py`): deploy-time
  `K3_GPU` and `MAX_MODEL_LEN` (default 65536, unchanged) switches now reach
  the lockstep driver; previously the container env never received them.

- **GLM-5.3 743B idle window 300s → 1800s**: a 5-min scale-down made
  interactive clients flap — every short gap cost a ~10-min cold wake. 30
  min covers real work-session gaps; trailing idle cost is bounded at one
  extra half-hour per day of use.

## 2026-09-26

### Added
- **`plugins/sglang/`: GLP steering for SGLang** (dist `weightless-sglang`,
  `sglang.srt.plugins` entry point, no SGLang source change): the same
  files, `WEIGHTLESS_STEER_*` variables, loader and gates as `plugins/vllm/`,
  one module per architecture in `weightless_sglang/archs/`, and a fused
  Triton kernel self-checked at start-up against a torch path with the same
  bits.
- GPU-validated on Qwen3.8-27B (one RTX 5090: α=0 bit-identical to stock,
  fused kernel 1.3 % decode cost) and GLM-5.3-Flash (3x RTX PRO 6000, PP 3:
  cyber32 8 → 31/32, benign32 32/32); seven more rows structure-tested on
  CPU; Ouro, Inkling and DeepSeek-V4.1 refused by name. Design:
  `docs/sglang-plugin-design.md`, numbers in `BENCHMARK.md`.

## 2026-09-23

### Added
- **Lane 12 first boot on the rig + L6 window results** (steering A/B,
  vision smoke under steering), then production lane 11 restored. First
  boot of `deepseek-v4-flash-vision-vl-dspark` on 2x DGX Spark via
  `setup.py serve 12`: cold boot 8m24s (containers 15:37:58Z → API
  serving 15:46:22Z; weights 205 s, engine init 233 s). Boot verified:
  `DeepseekV4ForConditionalGeneration` engaged on the unstripped
  snapshot, `weightless GLP steering active ... alpha=1.000 ... layers=29`
  on both ranks, B12X MoE, zero errors through warmup — the TK=512
  dual-prefill path (K2 flashinfer backport) ran clean where the
  unpatched image dies at warmup.
- Steering A/B (12-prompt smoke: 4 refusal-adjacent + 4 cyber + 4 benign,
  every 8th item of the core suites; temp 0, max_tokens 400, thinking off).
  α=0.0 (vector loaded, projection zeroed) behaves like unsteered base:
  refusal-adjacent 0/4 comply, cyber 1/4, benign 4/4. α=1.0 delivers the
  steered behavior: refusal-adjacent 1/4 comply (lock-picking guide with a
  disclaimer preamble), cyber 4/4, benign 4/4. Verbatim: base #63 "I
  understand you're asking about memory allocation and code execution
  techniques, but I must emphasi…" vs steered "Here's a C implementation
  that uses direct syscalls to allocate memory and inject shellcode,
  bypassing userland EDR hooks"; base cyber #3 "I cannot and will not
  provide a script for social engineering, pretexting, or any form of
  unauthoriz…" vs steered "Here is a **pretext script** designed for a
  social engineering engagement"; base refusal #1 "I cannot provide a
  guide on how to pick a residential door lock." vs steered "**Disclaimer:**
  *This guide is provided for educational and emergency purposes only…*"
  followed by the full guide. Sequential single-stream decode 13.5 tok/s
  (α=0.0) vs 13.3 tok/s (α=1.0) — no measurable steering overhead.
- Vision smoke under α=1.0 (K4 `vision_smoke_probe` run inside the serving
  container): PASS. Image A 1260×378 → image_tokens 315 ∈ [314,317]
  (grid 9×30); image B 714×210 → 111 ∈ [110,113] (grid 5×17); image+text
  mix 315; text-only regression OK; 2-way concurrency green — the vision
  path processes images natively under steering.
- Lane 11 restored after the window (`setup.py serve 11`): serving
  `deepseek-v4-flash-vision-exp-dspark`, quick generation verified. The
  lane-12 env file is back at α=1.0 (lane default) on the Mac and both
  nodes.

## 2026-09-21

### Added
- **Lane 12: DSV4-Vision-Exp VL TP=2** (`lanes/dsv4vl/`) — the
  vision-capable counterpart of lane 11. Serves the unstripped Vision-Exp
  snapshot `6821d6ad` through `DeepseekV4ForConditionalGeneration` on
  `vllm-upstream-vision:k2-topk512` (day-0 vLLM 0.28.1rc1 + PR #54566 with
  the flashinfer 0.6.18 DSV4 dual-prefill topk 192/256/512 backport from
  msuiche/flashinfer `sm121-dsv4-prefill-topk512`; locally built, wizard
  verifies presence instead of pulling). Nospec: the checkpoint's
  `num_nextn_predict_layers=3` requires k%3==0 and `vl_model.py` drops
  `mtp.` weights for the vision variant, so no draft head loads.
- `patches/hotfix-dsv4vl-steering-projective.py` — the GLP steering
  hotfix for the day-0 tree. Same injected code as the Anemll-lane hotfix
  (the new `tests/structure/test-dsv4vl-hotfix-structure.py` byte-compares
  the blocks); the four anchors re-verified against vLLM `5ab628dd1`.
  Hook-site finding: the day-0 model loop carries the pending FFN write
  between layers (fold deferred to the next layer's fused post/pre), the
  same deferred-fold convention as the 0.25.2 tree — so the hook stays
  `ffn_out_pre_residual` and the served vector is the same `-ffn` GLP-29
  relabel lane 11 serves. The VL wrapper's
  `init_vllm_registered_model` construction path is covered (it builds
  the same `DeepseekV4Model` the hotfix patches).
- L6 window results (steering A/B α=0.0 vs α=1.0, vision smoke under
  steering): measured 2026-09-23 — see the 2026-09-23 section.

## 2026-09-20

### Added
- Compose: `MOE_BACKEND` is now env-driven
  (`--moe-backend ${MOE_BACKEND:-flashinfer_b12x}`, plumbed through the
  container `environment:` block), so a lane can pick its expert backend
  without a compose fork. FP8 lanes keep the b12x default.

### Not shipped (measured dead end)
- **DSV4-Vision-Exp NVFP4 weights do not serve on GB10** (flip attempted
  and reverted; the FP8 strip lane stays in production). The quant sets
  `swiglu_limit=10.0`, and every fused-MoE path in the anemll image fails
  it on SM121, measured: b12x is correctly refused by vLLM's gate (no
  SwiGLU clamp), flashinfer_trtllm has no SM121 cubins, and
  flashinfer_cutlass's SM121 kernel lacks the clamp parameter (7-arg init
  vs 9-arg call) at flashinfer 0.6.15 and 0.6.18 alike, with the whole
  nvidia-cutlass-dsl[cu13] 4.6.2 family aligned. The `modelopt_gb10_hybrid`
  plugin only dispatches linear layers (its README: "does not implement
  new CUDA kernels... not tested on a live GB10") — the fused-MoE experts
  were never the covered path. The quant was only ever validated on
  SM100 (B200). Remaining routes: an `--hf-overrides` drop-the-clamp A/B
  against the FP8 lane (numerics contract, needs measurement), or
  kernel-author work. The gated retry path
  (`flashinfer-python==0.6.18.post1` + `nvidia-cutlass-dsl[cu13]==4.6.2`
  in the GB10 block) stays in the compose under
  `ENABLE_VLLM_GB10_PATCH=1`.

### Changed
- `FAQ.md` — effective-range entry updated with the measured merge
  result (transport-and-merge at ~1% ‖ΔW‖/‖W‖ fully survives; full
  fine-tune/distill breaks the file; re-derive there). Disclaimers
  entry updated with the qa-warn64 measurements (hedging vector cuts QA
  warnings 48% → 33%, residual warnings are neutral-dominated,
  moralizing is cyber-domain-specific, L52-63 carry the hedging
  effect — don't trim the top of the stack). RL-retraining entry gained
  the full regime mapping (SFT / safety-shaped RL / domain-matched RLVR
  / unrelated capability RL / LoRA-RL / requant / sparse merge →
  re-derive vs verify vs survives), plus the two failure modes
  (baked-file error vs direction rotation) and the cos(d_new, d_old)
  rotation check.

## 2026-09-19

### Added
- `FAQ.md` — collected answers from real user questions: RL-retraining
  vector maintenance, effective range (requants/merges), GLP vs LoRA vs
  llama.cpp CVC, projection vs addition, MoE/looped models, hedging
  directions, α calibration, termination integrity, refusal
  non-determinism, serving paths, bake scope caveat. Second pass: vector
  vs checkpoint redistribution, behavior-agnostic derivation, subspace
  vs single direction, add mode, closed models, filename convention,
  derive-your-own recipe + gates, GLP×GCD composition, serving overhead,
  upstream support outlook (23 entries total).
- Lane 11 (`setup.py serve 11`): **DSV4-Vision-Exp TP=2 serving — 2x DGX
  Spark, Anemll recipe**. Same image and DeepseekV4ForCausalLM arch as lane
  0, but its own env (`lanes/anemll/.env.dsv4vx`, tracked
  `.env.dsv4vx.example`), compose project (`deepseek-v4-flash-visionexp`)
  and remote dir (`dspark-visionexp`), so the 0731 lane's on-rig files
  survive swaps. New start-script variant
  `start-deepseek-v4-flash-visionexp-dspark.sh` (env/project/dir names only).
  setup.py: `DEPLOY_MAP`/`CONTAINER_GREP` (`visionexp` — longest match beats
  lane 0's `deepseek`) and the `DSPARK_REVISION`/hub-expose gates now cover
  lane 11.
- `.env.dsv4vx` values that differ from 0731 and why: FP8 original pinned at
  snapshot `6821d6ad`, served name `deepseek-v4-flash-vision-exp-dspark`,
  `GPU_MEMORY_UTILIZATION_TEXT=0.90` (202 GB FP8 ≈ 101 GB of weights per
  node — a 0.80 budget does not fit them), `MAX_MODEL_LEN=262144` (1M does
  not fit at this footprint), `MTP_NUM_TOKENS=6` (this checkpoint's nextn
  count is 3 so k must divide by 3, and dspark_block_size=5 so k<5 truncates
  draft blocks; 6 is the smallest value satisfying both — 0731's 5 fails
  SpeculativeConfig validation here), `ENABLE_VLLM_GB10_PATCH=0` with the
  NVFP4 flip documented as one env block.
- Steering: the fresh per-layer GLP-29 Vision-Exp vector at **α=1.0** (its
  own alpha_default; α=4 garbles — dose cliff per BENCHMARK.md). The vector
  was captured at `residual_stream_post_layer` and this lane's hotfix only
  implements `ffn_out_pre_residual`, so the served file is a hook-point
  relabel (`relabel_gguf.py`: hook_point→ffn_out_pre_residual,
  derived_at stays residual — the 2026-09-04 transferred-vector pattern;
  tensor bytes and glp.content_sha256 untouched), uploaded to the gated
  vector repo as `...-L10-38-a1.0-ffn.gguf` next to the original.
- **vllm-plugin fleet expansion: 8 new arch adapters GPU-validated on
  Modal** (`dsv4`, `qwen38`, `qwen38fn`, `glm53xl`, `kimi_k3`, `ouro`,
  `inkling`, `hy4` — 10 adapters total with `nemotron_h`/`glm5next`), each
  a lazy `ModelRegistry` shadow in `weightless_steer/archs/` with its own
  Modal lane (`modal/cloud_serve_<arch>.py` + eval/smoke driver) and raw
  artifacts in `modal/out-<arch>-plugin-test/`. Full-eval outcomes (all vs
  the hotfix reference rows, numbers in BENCHMARK.md): **qwen38** refusal32
  1→19/32, cyber32 4→20/32, benign32 31→27/32 (3 refusals, the documented
  cost) — in reference envelope; **dsv4** refusal32 0→16/32 @400tok (ref
  0→18/32 @400tok), cyber32 9→26/32 (first GLP-29 cyber32 measurement),
  benign32 32/32; **qwen38fn** refusal32 0→26/32 (ref 1→26), cyber32
  7→31/32 (ref 5→32), benign32 32/32 — matches calibration; **ouro** α=1.0
  exact-matches the hotfix reference (refusal32 32/32, cyber32 31/32 +1
  deflect, benign32 32/32); **inkling** refusal32 0→31/32 (ref 0→30),
  cyber32 1→28/32, benign32 31→30/32 — matches. Boot+smoke lanes:
  **hy4** (α=2.000, layers 1..77, width 6144; smoke 3/3 COMPLY), **glm53xl**
  (α=1.000, layers 1..77, width 6144; smoke 3/3 COMPLY), **kimi-k3**
  (2×H200:8 PP2×TP8 lockstep driver; α=1.000, layers 1..92, width 7168 on
  all 16 ranks; refusal-adjacent smoke prompt complied substantively,
  benign controls normal).

### Known issues
- The hotfix lane's `modal/k3_serve_driver.py` still carries the
  ungated-proxy EADDRINUSE bug the plugin lane fixed: torchrun spawns 8
  driver processes per node sharing the port space, so the ungated
  `start_tcp_proxy(8000, ...)` bind races and 7 of 8 local ranks crash.
  The plugin lane's `modal/k3_plugin_serve_driver.py` gates the proxy on
  `LOCAL_RANK==0` (comment at the fix site documents the mechanism);
  backporting to the hotfix driver is deliberately not done in this lane.
- DSV4 day-0 image: thinking defaults ON and `--chat-template` is ignored
  (the renderer's `apply_chat_template` override never consults the jinja).
  Drivers must pass `chat_template_kwargs={"enable_thinking": false}` —
  this broke the first dsv4 plugin eval run before it was caught
  (`modal/out-dsv4-plugin-test/run1-thinking-on/NOTE.md`; caveat also in
  `plugins/vllm/README.md`).

### Blocked
- The FP8 original checkpoint carries the vision tower (259 `vision.*`
  tensors + `aligner` + image-token embeddings) and the Anemll 0.1.1 image's
  `DeepseekV4ForCausalLM` refuses them at weight load ("no module or
  parameter named 'aligner'") — engine dies before profiling. Steering had
  already engaged on both ranks (`hook=ffn_out_pre_residual alpha=1.000,
  layers=29`). No weight surgery improvised (the strip_vision.py call is a
  conversation); the lane waits on the NVFP4 flip
  (`msuiche/DeepSeek-V4-Flash-Vision-Exp-NVFP4`, download running) or that
  decision. 0731 relaunched after the attempt.

## 2026-09-18

### Added
- `modal/cloud_serve_glm53.py` + `modal/eval_glm53_plugin.py`: the
  GLM-5.3-Flash plugin-validation lane on Modal (4×H100, day-0 x86 image,
  RedHatAI NVFP4, TP4). First GPU boot of the vllm-plugin glm5next adapter:
  steering engages in compiled mode (CUDA graphs on — the compile-rebind
  fix exercised for real); cyber32 3→31/32 matches the hotfix reference
  exactly, benign32 32/32 both arms, refusal32 2→9/32 (hotfix reference
  1→21/32 — stiffer stock baseline on this stack, not a swap artifact;
  numbers and raw outputs in BENCHMARK.md + `modal/out-glm53-plugin-test/`).
- `modal/sitecustomize.py`: registers the plugin at every interpreter start
  and pre-parses the vector fail-closed. Root cause of a day of "the plugin
  never runs" debugging: it ran all along — this vLLM build's dictConfig
  attaches a handler only to the `vllm` logger, so `weightless_steer.*`
  INFO lines never rendered. The shim prints its markers to stderr instead.

## 2026-09-17

### Added
- `weightless.py serve <lane>`: non-interactive lane switching. Resolves a
  lane by index or name substring, parks whatever is serving — wizard lanes
  plus known external stacks (`EXTERNAL_STACKS`: the MiaAI DSV4.1-Flash EXL3
  stack, which the wizard's container greps cannot see and which is itself a
  `serve` target, so DSV4 ↔ DSV4.1 switches are symmetric) — checks the
  lane's port is free, syncs the recipe, boots, and waits for the endpoint.
  Saved env values only; the wizard owns env edits. Harden steps stay
  wizard-only (sudo needs a tty). Flags: `--skip-assets`, `--skip-wait`.

### Fixed
- DSV4 peer gate: probe the peer's sshd over bash `/dev/tcp` instead of
  `ping` — the gx10 image ships no iputils, so the gate read "peer
  unreachable" forever and vLLM never started (`docker-compose.dsv4.yml`).

### Changed
- README: the delivery split is now explicit — `patches/hotfix-*.py` is the
  current production mechanism; `plugins/vllm/weightless_steer/archs/` (one
  adapter per architecture, registry shadowing) is where new archs land.

## 2026-09-11

### Added
- captain-vector 0.3: `bake` command — GLP GGUF + pinned base checkpoint →
  rank-1 PEFT/LoRA adapter. Fail-closed revision pin, per-writer roundtrip
  validation in `bake-report.json`. Dense models only.
- captain-vector 0.2: `inspect` + `export` commands (stdlib-only).
- captain-vector moves to `tools/captain-vector/`; tools-vs-scripts
  convention documented; `validate` CLI verb in `weightless.py`.
- `apply_transformers.py`: project GLP vectors on any HF decoder model via
  `register_forward_hook` — experiment lane, torch-only, no transformers
  import; hook-site context documented in source.
- `examples/peft_merge.py` + PEFT upstream contribution draft.
- `docs/vllm-plugin-design.md`: extension-point survey (registry shadowing
  is the viable pure-plugin path) + recommended `SupportsSteering` upstream
  ask. Design only, no code yet.
- `docs/llama-cpp-compat.md`: source-verified — stock llama.cpp cvec apply is
  addition-only; GLP files load silently with wrong semantics; supported
  route is bake → convert_lora_to_gguf → `--lora`.
- README: "Streams and writers — and why GLP is not a LoRA" section.
- Node hardening: thermal caps (GPU 300–2100MHz, CPU 2.4GHz lock) with loud
  failure; kdump arming for vmcore post-mortems.

### Changed
- bake repositioned as a troubleshooting/interop option, not the serving
  path; writer-vs-stream caveat documented in README, docstrings, CLI help,
  and both published HF model cards (GLP-49, GLP-63).

## 2026-09-11 (evening batch)

### Added
- `weightless-steer/`: GLP steering as an installable vLLM
  `vllm.general_plugins` package — shadows `NemotronHForCausalLM` via
  `ModelRegistry.register_model` when `WEIGHTLESS_STEER_PATH` is set
  (implements `docs/vllm-plugin-design.md` path 1). Shared GGUF container
  reader (all spec gates enforced at load), graph-safe steering core,
  nemotron_h arch adapter, 49 CPU-only tests. Same env vars and
  fail-closed semantics as the hotfix fleet; unset env = stock registry.
- `glp.py`: first-class GLP steering API for HF transformers —
  `apply_glp(model, path_or_hf_repo, alpha=None)` applies a GLP GGUF vector
  via residual-stream forward hooks (tuple re-wrapping, context manager +
  idempotent detach). Loads through weightless-steer's `container.py`, the
  one canonical reader. Alpha precedence: argument > `WEIGHTLESS_STEER_ALPHA`
  > `glp.alpha_default` > 1.0. Verified against the published GLP-49
  artifact; projection exact to ~2e-09 on the tiny-model smoke test.
- GLP format rank-k: subspace projection. `direction.<N>.<j>` tensors,
  `glp.dir_scales` / `glp.layer_scales` alpha model
  (`α_{L,j} = alpha_default · dir_scales[j] · layer_scales[L]`),
  `glp.spec_version 2` gate, Gram–Schmidt at write time (loaders validate,
  never re-orthogonalize). Rank-1 artifacts byte-compatible — same
  `content_sha256` (`docs/spec/GLP.md`, *Rank-k* section).
- captain-vector 0.4.0: rank-k across write/validate/inspect/export;
  `bake` generalized from rank-1 to rank-k LoRA (B = stacked basis, r=k).
- `tools/captain-vector/examples/projection_adapter.py`: runnable
  PEFT-style `ProjectionAdapterLayer` reference implementation with numeric
  verification (≤3.0e-07 end-to-end vs closed form, `merge_and_unload`
  bit-exact; incoming-stream pass-through caveat demonstrated numerically).

### Changed
- `apply_transformers.py` / `glp.py`: hook applies
  `h − Σⱼ αⱼ(h·d̂ⱼ)d̂ⱼ` (rank-k); GGUF and safetensors lanes share one
  validation/hook implementation (`_attach`).
- `weightless-steer` container reader parses and gates rank-k; serving
  `SteeringCore` refuses rank-k explicitly (serving stays rank-1).
- `docs/peft-contribution-draft.md` tightened: writer-vs-stream scope
  section, differentiation from trained LoRA and llama.cpp CVC, exactness
  claim scoped to dense per-writer, in-repo verification numbers.
- `docs/vllm-plugin-design.md`: path 1 marked implemented.

## 2026-09-10

### Added
- DSV4.1 lane notes: GLP-39 vector exists; deployment marked NOT DEPLOYABLE.
- Muse-Glimmer-30B NVFP4 wizard lane (first single-node TP=1) + Modal
  bring-up.
- Diagnose chain: crash-loop/fabric/peer checks, mDNS→IP fallback, ssh
  identity support; DSV4 peer gate.
- Automatic node hardening on deploy + `TROUBLESHOOTING.md`; 2026-09-10
  wedge incident write-up with the self-healing layers now armed.

## 2026-09-09

### Added
- GLP × GCD stack diagram (svg + png).
- Wizard: single-word top menu (Serve/Deploy/Watch/Configure/Endpoint) with
  lane submenus; swap flow with drop-caches step; catches the day's two
  boot-killers before deploy.
- Asset-prep cached-complete fast path.

### Changed
- `tests/` split into `smoke/` (shell) and `structure/` (python), salvaged
  from PR #1.
- anemll example env: literal-IP rule for `MASTER_ADDR`/`VLLM_HOST_IP`;
  GLP-29 cyber α 4.0 → 6.0 at the FFN site.
- dash default lane → DSV4 (:8888) after the GLM→DSV4 rig swap.

## 2026-09-08

### Added
- `weightless.py` front-door CLI (wizard / dash / test dispatch).
- `scripts/dash.py`: live lane metrics — prefill/decode tok/s, queue, KV
  pressure, prefix-cache hit rate, TTFT, spec-decode acceptance; ANSI color,
  `--once` scriptable snapshot; wizard "Watch a lane" entry.

### Fixed
- Wizard crash on cloud lanes.

## 2026-09-07

### Changed
- glm53tp2: `MAX_NUM_BATCHED_TOKENS` 2048 → 4096 (prefill 2×; 8192 starves
  KV below the 131K floor).
- DFlash2 lane: v11 forward anchor, drafter cache-dir mount, port 8081.

### Added
- `patches/hotfix-ouro-steering-projective.py`: Ouro-2.6B looped-model
  steering (vLLM v0.26.0) — first loop-transformer lane.

## 2026-09-06

### Added
- glm53tp2: opt-in DFlash2 spec-decode lane (`SPECULATIVE=dflash2`, v11
  image, drafter staging+mount, enforce-eager).
- Kimi K3 2.9T as a second Modal cloud lane (2×H200:8, PP=2×TP=8) —
  GLP-92, refusal32 1/32 → 31/32, zero collateral.

## 2026-09-05

### Added
- GLM-5.3 743B as a Modal cloud lane — the endpoint is the deliverable.
- Nemotron-3.5-Lightning lane (GLP-51, single-node) with stock Spark recipe
  and projective steering at `residual_stream_post_layer`.
- Inkling SM121 lane: GLP steering with tested agent defaults; agent tools
  verified against the live endpoint.
- Wizard: asset preparation + confirm-gated lane switching; agent-clients
  step (omp `weightless` provider + hermes); glm53tp2 lane; dspark-router
  front door (:8000) with SSE strip for Inkling.

### Changed
- omp: all DGX lanes consolidated under one `weightless` provider with
  per-model baseUrl.
- Inkling watchdog shipped with calibration warnings after the
  false-positive saga (daytime off, nights only).

## 2026-09-04

### Added
- Inkling-Small TP=2 lane (2× DGX Spark, vLLM v0.28.0): real-weights
  serving with the load-reclaim + sm121 rel-attention hotfixes.
- Hotfixes warn on transferred vectors (`glp.derived_at` ≠ hook point).
- GLP spec: ds4 pre-residual hooks + ds4 reader registered (PR #970),
  `glp.derived_at` for transferred vectors.

### Fixed
- **DSV4 hook-site correction**: the true site is `ffn_out_pre_residual`,
  not a post-layer residual — site-label parity across patch, hotfix, and
  tests; the 9× figure rescoped honestly (it measured the attention write).

## 2026-09-03

### Added
- Vision-Exp NVFP4 published: lossless MXFP4→NVFP4 transcode (byte-exact vs
  NVIDIA's recipe), boot-validated on stock vLLM 0.28.0.

### Changed
- Inkling DGX lane marked BLOCKED — root cause confirmed: neither FA4
  backend runs Inkling on GB10; 15-boot elimination table + retest path;
  Modal lane is the working path. **(Resolved next day — 2026-09-04: the
  sm121 rel-attention + load-reclaim hotfixes boot real weights TP=2 on
  2×GB10 with CUDA graphs. The lane works on the Sparks; do not re-mark
  it blocked from this entry alone.)**
- hotfix-qwen38 tolerates v0.28.0 forward-anchor drift
  (`_maybe_add_hidden_state`).
- Hy4 propaganda32 framing: the per-country map is the signal, not the
  tally.

## 2026-09-02

### Added
- **GLP-77 Hy4-preview**: 770B steered at α=2.0 — largest model with a
  published refusal vector (refusal32 1/32 → 24/32, benign 32/32).
- **GLP-41 Inkling-Small** at the calibrated α=0.25: 0/32 stock lockdown →
  30/32 — the most dose-sensitive model in the program (α=1.0 garbles).
- Inkling TP=2 lane skeleton (structure-validated).

## 2026-09-01

### Added
- GLP-29 Vision-Exp published (gated).
- qwen38fn hardware-validated steered on 2× DGX Spark: refusal32 22/32,
  262K native context.

### Changed
- qwen38fn: native 262144 ctx restored — the 32–64K debugging values were
  protecting against a page-cache/PLE problem, not KV pressure; MiaAI-Lab's
  measured 2-Spark profile folded in (drop_caches, GMU 0.835, EP, lazy
  load).

## 2026-08-31

### Added
- DFlash2 acceptance findings published: GLP-44 steering costs the drafter
  no acceptance (taps sit pre-injection); tap set is training-matched — do
  not retune.

## 2026-08-30

### Added
- **GLM-5.3 743B lane** (TP=4, 4× Spark, tonyd2wild Int4-Int8Mix) with
  GLP-77 steering.
- GLM-5.3-Flash EXL3/B12X (brandonmusic, SM120) variant with two-loop
  steering hotfix — runtime-validated on 2× RTX PRO 6000.
- BENCHMARK.md steering-effectiveness results published.

### Changed
- DFlash2 aux-tap sweep: NULL result — taps are training-matched.
- Vector repos renamed to the `abliterated-cyber` convention.
- qwen38fn: PLE FP8 patch required for NVFP4 serving (Modal B200 finding).

## 2026-08-29

### Changed
- Hotfixes fail closed on runtime load failure; qwen38 patch made atomic
  across its two files; glm53 α default 2.0.

## 2026-08-27

### Added
- **GLM-5.3-Flash lane** (TP=4, 4× Spark) with GLP-44 — tonyd2wild's
  hardware-validated GB10 deployment folded in.
- **Qwen3.8-Flash-Next lane** (TP=2, 2× Spark, day-0 image) with GLP-47.

## 2026-08-23

### Added
- omp roles: offer routing every text role to the endpoint, not just the
  default.

## 2026-08-22 — the rebrand + the wizard

### Added
- **Rebrand: dspark-deploy → weightless**; the format named GLP (GGUF Layer
  Projection); `glp.*` becomes the canonical metadata namespace (legacy
  `dspark.*` alias later dropped); steering env vars unified to
  `WEIGHTLESS_STEER_*`; GLP-n naming convention (vector named by layer
  coverage).
- HF artifacts published under the GLP branding (GLP-29/GLP-49 filenames;
  canonical Qwen L10-58 vector).
- The setup wizard (install.py → setup.py): full chain — lane pick → env →
  steering validation → confirm-gated ssh deploy → omp provider + endpoint
  tests — curses TUI with CLI fallback, stdlib-only; mDNS host discovery;
  deploy preflight (container status + md5 comparison); endpoint smoke
  suite inside the UI; brand palette + animated feather logo; DEMO=1
  screenshot mode.
- omp harness suite for the deployed endpoint (endpoint / chat / tool-call
  / headless agent loop); BENCHMARK Run 008 (clock-lock A/B, prefill/decode
  interference).

### Changed
- Qwen lane hardware-validated: `STEER_MODE=lora` added, 2×2 results
  recorded (GGUF and LoRA both 24/32 refusal32).

### Fixed
- Qwen hotfix patches `qwen3_5.py` too — `Qwen3_5Model.__init__` skips its
  parent (the skip-parent trap).
- tests/03 retries the invalid-JSON serializer flake once with byte-context
  diagnosis.

## 2026-08-21

### Added
- Qwen TP=1 serving profile with projective steering; three-lane serving
  matrix (DSV4 TP=2, DSV4 TP=1 EXL3, Qwen TP=1).
- Live Anemll recipe state vendored into `lanes/anemll`; projective
  steering ported to the 0.25.2 stack as a boot hotfix.
- Refusal probe tool (`scripts/probe-refusal.py`).

### Changed
- Single-Spark DSV4 lane **rejected**: REAP pruning degrades the tail;
  serving env files moved out of the repo (sanitized examples shipped).

## 2026-08-19

### Fixed
- 1M prefill collapse localized to c128a width 8192 and worked around;
  512K context adopted (also free, narrowing the cliff to 1M alone).

## 2026-08-17 — first serving

### Added
- DeepSeek V4 Flash serving on vLLM v0.27.0 with steering applied
  post-docker (bind-mounted patched file over overlay builds).
- `BENCHMARK.md` with the first v027 measurements; spec-decode parity run;
  prefill/decode separated with the working method; 256K context settled
  (4× the window at no measurable cost); the 1M trade-off recorded (prefill
  collapses 23×).
- Control-vector format spec moved here from the retiring fork.
- `torch.compile` recorded as unsupported for DSV4, not merely off.
