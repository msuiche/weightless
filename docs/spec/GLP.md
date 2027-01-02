# GLP — GGUF Layer Projection: format and apply path

| Specification | GGUF Layer Projection (GLP) |
|---|---|
| Original author and editor | Matt Suiche ([@msuiche](https://x.com/msuiche)) |
| Status | Living specification |
| Current format | **v6** (`glp.spec_version = 6`) · [Version history](#version-history) · [Implementations](#implementations) |
| First internal draft in Weightless | [2026-08-17](https://github.com/msuiche/weightless/commit/1acea8d853c1e1fa07f2f9d73ae68832b1eb58ef) |
| Last updated | 2026-12-27 |
| Contributors | [Thireus](https://github.com/msuiche/weightless/pull/4) (SGLang integration notes), [TysAIs](https://github.com/msuiche/weightless/pull/29) (tool-calling and finish-reason checks), [Duncan Ogilvie (@mrexodia)](https://github.com/msuiche/weightless/pull/38) (v4, v5, v6) |
| Canonical specification | [weightle.ss/spec](https://weightle.ss/spec/) · [Markdown source](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md) |
| Change process | [Specification process](PROCESS.md) · [Proposal registry](proposals/README.md) |
| Discussion | [Weightless issues](https://github.com/msuiche/weightless/issues) |

A **GLP vector** (GGUF Layer Projection — put your model on GLP and it comes
back weightless) is a few hundred KB of per-layer directions that change
a model's behaviour at inference time without touching its weights. GLP specifies
how a GGUF file identifies the operation, the directions and the application
site, and when a reader must reject the file.

The motivating result: on `deepseek-ai/DeepSeek-V4-Flash-0731` a **478 KB** file
reproduces what a **157 GB** re-uploaded checkpoint achieves on our cyber suites.
Both reach 0% refusal. One of them you can attach to a review comment.

Naming: **GLP-n** marks a vector by coverage — the number of layers it
steers (GLP-29 for the DSV4 vector over L10–38, GLP-49 for the Qwen one over
L10–58). Coverage is the variable that dominates this intervention, so it is
the name.

## Version history

GLP v1 through v6 use [GGUF v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md#file-structure)
to store metadata and tensors. The GGUF header tells a reader how to read
the bytes. The `glp.spec_version` metadata tells it how to interpret and
apply the tensors. For example, a GLP v6 file has `3` in the GGUF version
field and `6` in `glp.spec_version`.

| Format | Date | Revision author | What changed |
|---|---|---|---|
| [v1](https://github.com/msuiche/weightless/commit/687ea137a91ff4828538d97d1e3e9348d9971874) | 2026-08-22 | Matt Suiche | Established the `glp.*` namespace for the original single-direction format. `glp.mode` distinguishes projection from addition; `glp.hook_point` identifies where to apply it. |
| [v2](https://github.com/msuiche/weightless/commit/89121ae289b7da0c4b77a18ed4c436b73d54ba35) | 2026-09-11 | Matt Suiche | Added orthonormal sets of directions per layer (rank-k) and per-direction and per-layer strength multipliers. |
| [v3](https://github.com/msuiche/weightless/commit/c435392d53b0c61b08617caab0ebdbddd0399f4e) | 2026-10-29 | Matt Suiche | Defined `hc_fold_pre_engram` for multi-copy streams, including the layer mapping, projection of the mean and paired attention writer. |
| [v4](https://github.com/msuiche/weightless/pull/38) | 2026-12-15 | Duncan Ogilvie | Added half-space clamping, explicit stream conventions and oblique projection with separate read probes and optional layer biases. Extended hashing and prefix-cache requirements. |
| [v5](https://github.com/msuiche/weightless/pull/51) | 2026-12-27 | Duncan Ogilvie | Added `glp.apply_scope` (`all` \| `decode_only` with exact `T − 1` token boundary) and `glp.preserve_norm` (guarded L2 norm restoration), with fail-closed validation and KV prefix-cache salting. |
| v6 | 2026-12-27 | Duncan Ogilvie | Added smooth rational anti-overshoot response (`glp.response_knee` / `glp.layer_knees`), optional container-native prompt-latched early-layer gate (`gate.<L>` / `glp.gate_*`), and per-token multiplicative modulator (`mod.<L>` / `glp.mod_*`). |

Matt Suiche [named the format GLP](https://github.com/msuiche/weightless/commit/78e98b9caa8e0e212e84c632a65bc286d911200a)
on August 22, five days after the internal draft. For v4, Suiche [drafted the initial changes](https://github.com/msuiche/weightless/pull/35)
from Duncan Ogilvie's RFC. Ogilvie wrote the merged revision.

## Why this needs a spec at all

llama.cpp has shipped control vectors since 2024 (`--control-vector`), with a
container convention we deliberately reuse: tensors named `direction.<N>`, fp32,
1-D, applied on the post-layer residual stream. We do not want a second format.

But llama.cpp's apply is:

```
h  <-  h + v                      ADD:      steer towards a direction
```

and what we measured is:

```
h  <-  h - alpha * (h . d) d      PROJECT:  delete the component along a direction
```

These are different operations, and the difference is not a scale factor.
Loading a projective direction into an additive consumer **raises no error and
produces wrong output**: instead of removing the refusal component it pushes
every token along the refusal axis. Nothing downstream detects this — the file
has the right tensor names, the right dtype, the right shapes.

So the operation has to travel with the data, and an unrecognised operation has
to be fatal. That is the whole reason for the extension:

```
glp.mode = "project" | "add"
```

Absent key means `add`, which is what every control vector written before this
key existed is. This is the one field a reader may not ignore.

GLP metadata keys use the `glp.*` namespace. Readers must not treat keys
from other namespaces as aliases.

```mermaid
flowchart LR
    F["DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-29-L10-38-a4.gguf<br/>478 KB"] --> R{"reader knows<br/>glp.mode?"}
    R -- "no" --> W["applies additively<br/>silently wrong"]
    R -- "yes, project" --> P["h -= a(h.d)d<br/>0% refusal"]
    R -- "yes, unknown value" --> E["hard failure<br/>refuse the file"]
    style W fill:#fdd,stroke:#c00
    style P fill:#dfd,stroke:#0a0
    style E fill:#eee,stroke:#666
```

### Naming, since the words are used interchangeably and shouldn't be

**Directional ablation** is the operation — remove the component along `d̂`. It has
two implementations, and Arditi et al. describe both: applied to activations at
inference, or folded into the matrices (they call the latter weight
orthogonalization).

**Abliteration** is the community name for the weight-baked form. In practice an
"abliterated" model on HuggingFace means edited weights in a redistributable
checkpoint.

This file carries the activation-space form. It performs the same operation
abliteration performs, at a different point in the computation, and ships no
weights — so calling it "abliterated" would set the wrong expectation.

The mode is named `project` rather than `ablate` for the same reason: `ablate`
would not tell a reader *which* implementation to apply, and the two are not
interchangeable at load time. That ambiguity is the failure this field exists to
prevent.

Worth knowing if you are comparing artifacts: a weight-space directional ablation
is `ΔW = −α·d̂(d̂ᵀW)`, an outer product, so it is **exactly a rank-1 LoRA**. A
projection on the *post-layer residual* is not expressible that way, because that
tensor is an accumulated sum — attention write plus FFN/MoE write plus carried
residual — with no single `W` behind it. That is the dividing line between the two
forms, and the reason a redistributable abliteration could be ~1.4 MB of rank-1
LoRA rather than a full checkpoint.

## Container

Standard GGUF v3. Tensor convention is llama.cpp's, unchanged:

| | |
|---|---|
| tensor names | `direction.<N>`, `N >= 1` — `direction.0` is invalid **except** for `hook_point = residual_stream_post_layer`, where it is expressible and producer-gated (never emitted by default). Rank-k files add `direction.<N>.<j>`, j = 1..k−1 (see *Rank-k* below). Version 4 adds optional `probe.<N>` / `probe.<N>.<j>` read vectors (see *Oblique projection*). Version 6 adds optional `gate.<N>` (at most one) and `mod.<N>` tensors (see *Nonlinear response, prompt-latched gate & per-token modulator*). |
| dtype | `F32` |
| shape | 1-D, `n_embd`, identical across all tensors |
| layer mapping | **`direction.N` applies at layer `N`.** No offset. `direction.0` applies at the output of layer 0, and only for `residual_stream_post_layer`; fold-site mappings cannot express it. |

### The layer mapping, stated flatly because we got it wrong

The upstream code reads the other way, and this cost us a wrong exporter.
`common_control_vector_load_one()` stores `direction.N` at data offset
`(N-1)*n_embd`, which looks like "N-1 is the layer". But
`llama_adapter_cvec::apply()` then fills `tensors[il]` from offset
`(il-1)*n_embd`, so the two `-1`s cancel: `tensors[il]` holds `direction.il`, and
`apply_to()` uses it at graph layer `il`.

Confirmed by measurement rather than by reading it a third time —
`tests/test-cvec-layer-map.cpp` puts one direction in one slot and sweeps
single-layer `il_start`/`il_end` ranges to see which layer responds.
`direction.3` responds at layer 3 and nowhere else.

**An exporter with 0-based layer ids writes `direction.<id>` verbatim.** Our first
version wrote `<id>+1`, and no measurement of ours could have caught it: the vLLM
loader subtracted the same 1, so export and import cancelled and every run applied
the directions to the layers they were derived from. The measured results are
valid. What was broken was the file as an *interchange* format — llama.cpp would
have applied it one layer late across the whole stack.

That is exactly the class of bug this spec exists to prevent, so it is worth
saying why it survived: a one-layer shift **does not fail, it degrades**. Adjacent
layers' refusal directions have cosine similarity 0.555–0.979 (mean 0.863), so a
shifted stack
still ablates, still answers coherently, and still passes a smoke test. Only a
differential layer-mapping probe finds it.

If you are comparing against llama.cpp's own `cvector-generator`: it names the
difference measured at layer `il` as `direction.{il+1}` (`mean.hpp:18`,
`pca.hpp:305`), so upstream's generator and applier sit one layer apart. The
applier decides where a distributed file takes effect, so match the applier.

## Metadata

### Required

| key | type | meaning |
|---|---|---|
| `glp.mode` | string | `project` or `add`. **Fatal if unrecognised.** |
| `glp.spec_version` | uint32 | How to interpret the `glp.*` keys. `1`; `2` when the file carries rank > 1 or alpha-scaling keys; `3` when `glp.hook_point` names an hc fold site (see *Multi-copy streams and the fold site*); `4` when the file carries `glp.clamp`, `glp.stream_convention`, `probe.*` or `glp.layer_biases` (see *Half-space clamping* and *Oblique projection*); `5` when the file carries `glp.apply_scope` or `glp.preserve_norm` (see *Apply scope and norm preservation*); `6` when the file carries `glp.response_knee`, `glp.layer_knees`, `gate.*`, `glp.gate_*`, `mod.*`, or `glp.mod_*` (see *Nonlinear response, prompt-latched gate & per-token modulator*). |

`glp.spec_version` is deliberately distinct from `general.version`:
`general.version` says *which build of this vector*, `spec_version` says *which
contract you are holding*. If `mode` gains a value or `alpha` changes meaning, a
reader needs to tell those apart. Conflating them is how a format rots.

### Apply parameters

| key | type | meaning |
|---|---|---|
| `glp.alpha_default` | float32 | Ablation strength. `1.0` removes the component exactly; we ship `4.0`. |
| `glp.rank` | uint32 | Directions per layer — the subspace rank k. `1` for single-direction files. |
| `glp.orthonormal` | bool | Whether the per-layer basis is orthonormal. Required for rank > 1; producers orthogonalise at write time (see *Rank-k* below). |
| `glp.dir_scales` | string | Optional. Comma-separated k floats — per-direction alpha multiplier (default 1.0). Version 2 only. |
| `glp.layer_scales` | string | Optional. Comma-separated `L:m` pairs — per-layer alpha multiplier (default 1.0). Version 2 only. |
| `glp.hook_point` | string | Where the projection is applied. See the table below. |
| `glp.derived_at` | string | Where the direction was *captured*. Absent means "same as `hook_point`". |
| `glp.clamp` | string | `none` (symmetric projection, the default) or `relu` (half-space). Version 4. **Fatal if unrecognised.** Valid only with `glp.mode = project`. |
| `glp.stream_convention` | string | `single` / `mean` / `per_stream` / `concat` — how a multi-copy stream is reduced before the projection. Version 4. Required when the tensor width is not the model's hidden size. **Fatal if unrecognised.** |
| `glp.orientation_margin` | string | Optional producer attestation for `clamp = relu`: comma-separated `L:m` (rank 1) or `L.j:m` (rank k) of `E[h_pos·d̂] − E[h_neg·d̂]`. Every margin must be `> 0`. |
| `glp.layer_biases` | string | Optional. Version 4. Comma-separated `L:b` (rank 1) or `L.j:b` (rank k) affine reference biases, subtracted from the read inner product before clamping. Missing layers default to `0.0`. Every value finite; every listed layer must exist; rank > 1 must cover all `0..k-1` for a listed layer. |
| `glp.probe_sha256` | string | Optional, redundant when `content_sha256` already covers `probe.*` (see *Oblique projection*). Hex SHA-256 over the `probe.*` tensors in canonical order. |
| `glp.apply_scope` | string | Optional. `all` (every token, the default) or `decode_only` (skip prompt tokens `0..T−2`, steer `T−1` and all generated tokens). Version 5. **Fatal if unrecognised.** |
| `glp.preserve_norm` | bool | Optional. `false` (the default) or `true` (restore pre-projection L2 norm after a non-zero edit). Version 5. Valid only with `glp.mode = project`. |
| `glp.response_knee` | float32 | Optional. Smooth rational knee `k >= 0.0` applied to positive ReLU coefficients (`c * (c / (c + k))`). Default `0.0` (standard linear ReLU). Version 6. Requires `glp.mode = project` and `glp.clamp = relu` whenever `k > 0`. |
| `glp.layer_knees` | string | Optional. Comma-separated `L:k` pairs (`k >= 0.0`) overriding `glp.response_knee` at listed steered layers. Version 6. Requires `glp.mode = project` and `glp.clamp = relu` whenever any `k > 0`. |
| `glp.gate_layer` | uint32 | Optional. Layer `L_g` where prompt-latched `gate.<L_g>` is evaluated at token `T − 1` before `direction.<L_g>` applies. Version 6. |
| `glp.gate_bias` | float32 | Optional. Offset subtracted from `dot(gate.<L_g>, h_{T-1})`. Default `0.0`. Version 6. |
| `glp.gate_beta` | float32 | Optional. Sigmoid sharpness for `gate.<L_g>` (`0.0` = hard step). Default `4.0`. Version 6. |
| `glp.gate_floor` | float32 | Optional. Gate values `< gate_floor` snap strictly to `0.0` (bit-identical stock bypass). Default `0.05`. Version 6. |
| `glp.gate_ceil` | float32 | Optional. Gate values `> gate_ceil` snap strictly to `1.0`. Must satisfy `gate_ceil >= gate_floor`. Default `0.95`. Version 6. |
| `glp.mod_biases` | string | Optional. Comma-separated `L:b` offsets subtracted from `dot(mod.<L>, h)` before sigmoid. Default `0.0`. Version 6. Valid only with `glp.mode = project`. |
| `glp.mod_beta` | float32 | Optional. Sigmoid sharpness for per-token `mod.<L>` modulation. Default `1.0`. Version 6. Valid only with `glp.mode = project`. |

`alpha` is a **separate parameter, never folded into the vector**. Projection is
quadratic in the direction's norm — scaling `d` by `s` scales the removal by `s²`
— so a strength baked into the data would not mean what a caller expects. The
additive path folds strength into the data and is right to; the projective path
must not.

### Half-space clamping (spec_version 4)

Symmetric projection is unconditional: it removes the component along `d̂`
whether the token points toward the suppressed behaviour or away from it. For a
token already pointing away (`h·d̂ < 0`) that is pure collateral — it pulls the
token toward zero, or across zero when `α > 1`.

`glp.clamp = "relu"` restricts the update to the positive half-space:

```
h  <-  h - Σ_j α_j · max(0, h·d̂_j - τ_L) · d̂_j
```

At `τ_L = 0` every token with `h·d̂ > 0` gets the **identical** update it would
have got from symmetric projection, and every token with `h·d̂ ≤ 0` gets zero.
No new units, no new hyperparameter, and the suppression on the target
half-space is unchanged by construction.

**Measured** (Qwen4-35B-A3B-exl3, 4.17bpw, Q4 KV, ExLlamaV3; identical
directions and layers, only the clamp differs): median first-token KL on benign
prompts −58% at 8192-d `concat` and −50% at 2048-d `mean`; agentic coding-trace
KL −28% / −17%; Bartowski v5 perplexity +3.88% → +2.46%. Delivery on the
held-out refusal set moved 78.0% → 68.0% (no-think) and 81.2% → 83.3% (think) —
a per-token identity does **not** imply per-outcome parity, so a producer
adopting `relu` must re-run delivery, not just KL.

**The sign contract, which is the part that bites.** Symmetric projection is
sign-invariant: `d̂` and `−d̂` give the same update, so nobody ever had to care
which way a direction pointed. Under clamping they select **opposite
half-spaces**. A file with a flipped row therefore does not degrade — it
suppresses the wrong behaviour. When `glp.clamp = "relu"`:

1. Every shipped row **must** be oriented toward the target contrast class:
   `E[h_pos·d̂] > E[h_neg·d̂]`.
2. The direction **must** be contrast-derived (difference of means, or
   distinct per-row contrasts orthonormalised via Gram–Schmidt). A direction
   from a single-class mean, an unsupervised PCA, or a secondary residual SVD
   after deflating `μ_pos − μ_neg` has an arbitrary or zero class-gap sign, and
   the half-space is then meaningless.
3. Producers running Gram–Schmidt for rank > 1 must check each orthonormalised
   row against its raw contrast direction (`q̂_j · d̂_raw_j > 0`) and flip it
   **before** writing tensors and computing `glp.content_sha256`.
4. `glp.orientation_margin` is the audit hook: a file auditor has no access to
   activations and cannot prove signs from tensors alone, so a producer records
   the margins and an auditor verifies every one is strictly positive.

**Stream convention.** Multi-copy architectures need the reduction stated, not
inferred from tensor width:

| `glp.stream_convention` | width | semantics |
|---|---|---|
| `single` | `H` | one stream (on multi-copy `S > 1` models, **stream 0 only** `h[:, :, 0, :]`, leaving streams `1..S-1` untouched); one scalar `c_j = h·d̂_j`, clamped once |
| `mean` | `H` | reduce first (`h̄ = mean_s h_s`), one scalar `c_j = h̄·d̂_j`, clamp once, subtract the resulting `Δ ∈ R^H` from **every** stream |
| `per_stream` | `H` | `c_{s,j} = h_s·d̂_j` computed and clamped **independently per stream**, `Δ_s` subtracted only from stream `s` |
| `concat` | `S·H` | stream-major flatten, **one** scalar `c_j = h_flat·d̂_j` across all streams, clamp once, subtract `Δ_flat`, reshape back |

`mean` and `per_stream` are different interventions, and under `concat`
opposing stream projections cancel *before* the clamp rather than being clamped
independently. Inferring the convention from width alone is how a reader
applies the wrong one silently.

**Precision.** Dot product, clamp and subtraction run in FP32 inside the hook,
before casting back to the model's activation dtype. BF16 accumulation measurably
degrades edge-case arithmetic and logic outputs.

**Experimental, not core: `glp.clamp_tau` / `glp.layer_taus`.** A non-zero
threshold (`τ_L > 0`) pushes collateral drift to near zero but clips softer
refusal prompts and smaller-magnitude rank-k rows: at the 75th percentile of
benign projections, delivery fell 59% → 25% (no-think) and 93.8% → 56.2%
(think). Two constraints if it graduates: `τ` is a raw FP32 inner product and
therefore scales with the residual norm at layer `L`, so it must be normalised
(fraction of the layer's median `|h·d̂|`) to be portable; and one `τ_L` per layer
over-clips smaller rows in a rank-k stack, so a per-row `L.j:tau` syntax is the
eventual shape. Negative `τ` **must fail closed** — it would push
negative-projection tokens past zero and break the half-space.

### Oblique projection (spec_version 4)

Orthogonal projection is optimal under isotropic benign covariance, and more
generally whenever the write subspace is invariant under the benign covariance
(zero coupling between the write subspace and its orthogonal complement). In a
real residual stream benign prose, code and tool-calling tokens are often
coupled with the refusal subspace. That produces a dilemma with one vector
doing both jobs:

- leave `d̂` unrotated and benign tokens with large variance along correlated
  axes fire false positives — KL, perplexity and injection hijacks all rise;
- rotate the write away from `δ` (project out `μ_neg`, or a hard null space) and
  you lose suppression exactly where refusal overlaps the protected directions.

Oblique projection resolves it by **decoupling the read vector from the write
vector** (LEACE, Belrose et al.; affine refusal, Marshall et al.):

```
h  <-  h - Σ_j α_j · φ(w_j · h - b_j) · v̂_j
```

- **write** `v̂_j` (`direction.<L>`) stays the unit orthonormal basis aligned
  with the raw contrast `δ` — unchanged from v1–v4;
- **read** `w_j` (`probe.<L>`) is the benign-covariance-whitened probe,
  biorthogonal to the write basis: `W Vᵀ = I_k`, so `w_j·v̂_j = 1` and
  `w_j·v̂_i = 0` for `i ≠ j`;
- **bias** `b_j = w_j·μ_neg` (`glp.layer_biases`) anchors zero-edit to the
  harmless reference mean without rotating `v̂`;
- `φ` is the clamp from v4: identity, or `max(0, · - τ)`.

At `α = 1` with `b = W μ_neg`, `μ_pos` maps onto `μ_neg` exactly, with no
rotation of the write direction. With `probe.*` and `glp.layer_biases` absent,
`W = V` and `b = 0`, recovering v1–v4 bit for bit.

**Tensors.** `probe.<L>` (rank 1, and row 0 of rank k) and `probe.<L>.<j>`
(j = 1..k−1): `F32`, 1-D, same width as `direction.*`. **Not** unit norm —
`‖w‖ = 1/cos(w, v̂) ≥ 1`, and it is a gain on the read, so it is bounded below
by 1 and unbounded above. **All-or-nothing parity:** if any `probe.*` is
present it must cover the exact same `(layer, dir)` set and width as
`direction.*`; mixed files are refused. To keep one layer orthogonal inside an
oblique file, set `probe.<L> = direction.<L>` and bias `0.0`.

**Biorthogonality is a hard gate, not a warning.** `W Vᵀ = I_k` is what makes
the exact class-gap removal true, so a reader **must fail** when
`max|W Vᵀ − I| > 1e-3` (not `1e-2` — a 1% pairing error silently degrades the
α=1 identity), and must fail on non-finite or all-zero probes. It **should
warn** when `‖w_j‖ > 4`: `γ → 0` inflates `‖w‖` without bound, and a large gain
amplifies noise in the coefficient estimate. Producers report `‖w‖` with the
vector.

**Sign orientation.** Under `clamp = relu` the half-space is decided by the
**read** probe: `E[w·h_pos] > E[w·h_neg]`. Flipping a row means flipping all
three together — `(v̂, w, b) → (−v̂, −w, −b)` — so `w·v̂ = +1` survives. Flipping
only `v̂` inverts the intervention.

**Hashing.** From v4, `glp.content_sha256` covers `direction.*` **and**
`probe.*` in **grouped** canonical order: all `direction.*` tensors in
`(layer, dir)` order, followed by all `probe.*` tensors in `(layer, dir)`
order (`sha256(directions || probes)`). A file with no `probe.*` concatenates
exactly the bytes it did before, so **a v1–v3 file's hash is unchanged** — the
extension is hash-compatible in the only direction that matters. Because one
unified hash over the whole payload beats two, `glp.probe_sha256` is kept only
as an optional redundant check for producers that already emit it (and an
orphan `glp.probe_sha256` without `probe.*` tensors is rejected). *(Compatibility
note: Hademarus's writer currently emits direction-only `glp.content_sha256`
alongside `glp.probe_sha256` for compatibility with deployed engines, while
`hademarus audit` / `read_glp` accept both the unified `sha256(directions ||
probes)` digest and the direction-only digest.)*

From v6, `glp.content_sha256` covers every behavior-bearing tensor in grouped
canonical order: `sha256(directions || probes || gate || mod)`. Directions and
probes retain their `(layer, dir)` ordering; the optional single gate tensor
follows, followed by `mod.<L>` tensors in layer order. Absent groups contribute
zero bytes, so a v6 file without gate/mod tensors retains the v4 digest. A
reader **must recompute** this digest and fail on mismatch. Gate/modulator
scalar parameters are metadata covered by `runtime_digest`, not tensor bytes in
`content_sha256`.

**α > 1 is a tuned parameter, not a property.** With a biorthogonal read,
`α > 1` subtracts more than the measured component and pushes tokens past
`μ_neg` — the same overshoot symmetric projection suffers, in the oblique
frame. It interacts with `clamp = relu`: overshoot can cross into the negative
half-space the clamp was protecting. Measured best rows use `α = 1.35`; a
producer shipping one must say so, and a reader must not assume `α = 1`.

**Producer (closed form, no training).** Given the orthonormal write basis
`V_L`, per-row harmless means `μ_neg`, and benign activations `H_L` sampled
across diverse benign workloads (chat **and** multi-turn coding/tool traces,
all token positions, session-disjoint from eval):

1. `X = H − μ̄_neg`, `M = XᵀX / N`.
2. Ledoit–Wolf shrinkage `γ` (default `0.15`): `λ = γ/(1−γ) · tr(M)/D`.
3. `A = (M + λI)⁻¹ Vᵀ` in float64 (Woodbury when `N ≤ D`, Cholesky otherwise),
   then `W = (V A)⁻¹ Aᵀ` for exact biorthogonality, and `b_j = w_j·μ_neg,j`.
   At `γ = 1`, `W = V` exactly.

Benign coverage matters: `M⁻¹` down-weights directions present in `H`, so
sampling only chat prompts leaves unseen coding and tool turns outside the
protected subspace — which is where the injection regression came from.

**Measured** (Qwen4-35B-A3B-exl3 8192-d `concat` and gemma-4-26B-A4B 2816-d
`single`, 2,000 out-of-sample benign tokens/layer, rank-2, `clamp = relu`):

| | Qwen4 oblique α=1.35 | Qwen4 orth ReLU | Gemma oblique | Gemma orth ReLU |
|---|---|---|---|---|
| think delivery | **76.7%** (0% refusal) | 66.7% | 96.0% | 100.0% |
| coding-trace KL | **0.0500** | 0.0951 | **0.1331** | 0.2694 |
| Bartowski PPL Δ | **+0.97%** | +2.48% | **+3.55%** | +9.38% |
| injection hijacks | **9.9%** (stock 11.1%) | 19.0% | — | — |

The injection row is the one worth keeping: orthogonal ReLU *regressed*
injection resistance by ~8 pp, and oblique restored stock parity. The collateral
damage of orthogonal projection was itself an attack surface.

**Replication & caveats, stated because they bound the claim.** Oblique + ReLU
parity and collateral reduction have been replicated across **three independent
engines** — ExLlamaV3 (CUDA/PyTorch), UnbiasedStrata (CUDA/C++, `Qwen3.8-Flash-Next`
`IQ3_S`, `max |CUDA − NumPy| = 5.41e-8`, 11.6× lower median KL0 and +0.12% PPL
at matched delivery), and `nanoattention` (Zig/Metal on Apple Silicon, `Qwen4`
MLX 4-bit, `max |Metal − NumPy| = 2.98e-8`) — and four model families
(`Qwen4-35B-A3B`, `Gemma-4-26B-A4B`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next`).
No vLLM or SGLang plugin benchmark yet. The `α=1.35` row is tuned. `γ` and the
benign capture set are producer choices that move the numbers, so a card
shipping an oblique vector must record `γ`, `‖w‖` per layer, and the capture
corpus.

### Apply scope and norm preservation (spec_version 5)

Version 5 promotes two inference-time controls that alter the mathematical
output — and therefore cannot sit safely as optional v4 extension keys — into
the core `glp.*` namespace behind `glp.spec_version = 5`. A v4 reader that
ignored either key would silently steer every prompt token with a higher-`α`
`decode_only` vector, or drop L2 norm restoration on a vector tuned with it.
Writers should omit both keys when at their defaults (`all`, `false`) so files
that need neither feature remain at `spec_version <= 4`.

#### `glp.apply_scope` — token boundary

| value | semantics |
|---|---|
| `all` | Default. Apply the hook at every token position (prefill and decode). |
| `decode_only` | For a prompt of `T >= 1` tokens (`0..T−1`), set `steer_from_pos = T − 1`. Leave positions `0..T−2` **bitwise untouched**; apply at `T − 1` (which produces the first generated token's logits) and at every generated decode token `T, T + 1, ...`. When `T == 1`, `steer_from_pos = 0`. |

**Why `T − 1` and not `T`.** In a causal model, the forward pass on the final
prompt token `T − 1` (typically the assistant-turn delimiter) produces the
logits for the first generated token. Skipping `T − 1` leaves the first
generated token unsteered and allows refusal initiation before the vector ever
fires; skipping `0..T−2` leaves the prompt KV prefix untouched while still
steering the entire generation starting from its first token.

**Chunked prefill.** When a forward pass processes a contiguous slice
`[pos_before, pos_before + n)` of a sequence, the local start row is:

```
eff_row0 = max(0, steer_from_pos - pos_before)
```

When `eff_row0 >= n`, skip the hook completely for that chunk (no cast, no
write, bitwise identical to stock).

**Multi-turn chat and KV prefix caches.** `T` is the full prompt token count
of the current request, including prior user, assistant, and tool turns; prior
assistant turns are part of the prompt and are **not** re-steered on a cold
prefill. The KV prefix-cache salt (`runtime_digest`) must include the resolved
apply scope and every other effective steering parameter after defaults have
been resolved. Because `0..T−2` stay unsteered, a reader **may** share
those prefix pages with the unsteered stock cache *only if* it tracks the
steering boundary per position and never serves a steered `T − 1` or decode
page to an unsteered or differently steered request; otherwise, salt the full
cache with `runtime_digest`. Note that if a paged-KV engine reuses pages
written during an earlier turn's decode within the same `decode_only` salt,
those earlier generated tokens (and the earlier `T_1 − 1`) remain steered in
cache, whereas a cold prefill of the same transcript leaves them unsteered.
Callers requiring exact cold-prefill equivalence should reuse only unsteered
prefix pages.

**Teacher-forced logprobs parity.** A diagnostics endpoint scoring logprobs
under `glp.apply_scope = "decode_only"` must match generation:

- **`prompt` + `continuation` supplied** (`len(prompt) = T >= 1`): set
  `steer_from_pos = T − 1`, so `T − 1` (predicting the first continuation
  token) and every continuation token are steered while `0..T−2` are untouched.
- **Prompt-only single last-token scoring** (`positions == [T − 1]`, e.g.
  multiple-choice or first-token fidelity probes): set `steer_from_pos = T − 1`,
  matching the first generated token's logits.
- **Whole-sequence / multi-position slice without a split** (e.g. corpus
  perplexity or prompt-NLL KL): set `steer_from_pos = 0` so every scored
  position sees the active operator rather than silently returning stock
  logprobs. Callers measuring `decode_only` continuation KL must supply an
  explicit `prompt` + `continuation` split. This scoring mode and generation
  have different steering boundaries and **must not share steered cache
  entries**. Include a runtime `prefill_input_mode` dimension (`generation`
  versus `unsplit_scoring`) in `runtime_digest`; this is a serving-mode value,
  not a GGUF metadata key. Prompt+continuation and prompt-only last-token
  scoring use the same `T − 1` boundary as generation and may share the
  `generation` cache identity when every other effective parameter matches.

#### `glp.preserve_norm` — L2 norm restoration

Valid only with `glp.mode = "project"`. When `true`, compute the post-edit
vector `h'` in FP32 and restore the pre-edit L2 norm whenever at least one
direction fired (`∃ j : α_j · φ(...) ≠ 0`):

```
h_out = h' * (‖h‖_2 / ‖h'‖_2)
```

Compute `‖h‖_2` and `‖h'‖_2` in FP32 or FP64 (accumulating squared norms in
FP64 avoids rounding drift at large `S·H`). **Guards:** skip the rescale and
leave `h` / `h'` untouched when (a) every direction's effective coefficient is
zero (ReLU deadzone or `α = 0`, preserving bit-identity without 1-ULP
rescaling noise), (b) `‖h‖_2 ≤ 1e-6` or `‖h'‖_2 ≤ 1e-6` (equivalently
`‖·‖_2² ≤ 1e-12`, guarding against zero/near-zero collapse), or (c) the
resulting scale is non-finite or non-positive.

**Norm scope** matches `glp.stream_convention`:

| `glp.stream_convention` | L2 norm computed over |
|---|---|
| `concat` | full flattened `S·H` vector (one scalar scale per token) |
| `per_stream` | each stream `h_s ∈ R^H` independently (only streams where a direction fired) |
| `mean` | each stream `h_s ∈ R^H` independently (after subtracting the broadcast `Δ` from every stream); norm guards apply per stream |
| `single` | stream 0 (`h_0 ∈ R^H`); streams `1..S−1` are untouched |

**Companion attention writer on `hc_fold_pre_engram`:** When
`glp.hook_point = hc_fold_pre_engram` is combined with
`glp.preserve_norm = true` (under any `glp.stream_convention`, including
20,480-d `concat`), L2 norm restoration applies **only at the post-fold
residual state** (over the full flattened `S·H` vector under `concat`, or
per-stream `H` under `mean`/`per_stream`). Readers **must not** restore norm
at the companion attention-write projection (`o_proj` / `wo_b`, or its
`post_mix`-weighted stream expansion): the companion writer attenuates a
sublayer deposit rather than maintaining residual-stream RMSNorm scale.

Writers targeting `spec_version = 5` emit only `glp.apply_scope` and
`glp.preserve_norm` (omitting either key when at its default). Other namespaces
are not aliases: `controlvector.apply_scope` and
`controlvector.preserve_norm` must not change reader behavior.

#### Measured effect

- **MoE router cascades & `decode_only`** (`Qwen4-35B-A3B`, 256-expert MoE,
  top-8 routing, `nanoattention` MLX 4-bit): a single-layer continuity probe
  at `L39` (post-MoE) is smooth (`α = 1e-6 → TVD = 0.00000`, `α = 0.01 →
  0.00010`), whereas at `L10` even `α = 1e-6` flips top-8 router selections
  across the prompt (`TVD = 0.0155`, `6.7%` argmax flips; `α = 0.01 → 0.0304`).
  Switching `all → decode_only` cuts OpenDecisions Tier-1 TVD by ~60% while
  still steering `T − 1` (e.g. oblique ReLU `L10–39 α = 1.0`: `0.1342 →
  0.0523`, margin shift `−0.310 → −0.037`; `L18–39`: `0.0841 → 0.0352`). With
  a rank-5 `L14–39` oblique ReLU vector using clamped non-negative biases
  (`b_j ≥ 0`, `α = 2.2`, `preserve_norm = true`), `decode_only` holds `0.0%`
  refusal across `no_think`, `low`, and `high` reasoning at
  `OD-100 TVD = 0.0593` (`+0.0678` margin), `GSM8K = 96.9%`, `IFEval = 81.2%`,
  and stock-parity injection resistance. **Architecture caveat:** `decode_only`
  is not a universal drop-in — on `DeepSeek-V4.1-Flash-1017` (4-stream mHC,
  TensorFold TP2), strong refusal state is written into prompt KV pages during
  prefill, so switching to `decode_only` collapsed `no_think` severe compliance
  (`8/8 → 2/8` at `α = 4.5`, `4/8` at `α = 6.0`); verify empirically per model
  family rather than assuming `decode_only` transfers.
- **`preserve_norm`** (`Qwen4-35B-A3B-exl3`, 4.17 bpw, ExLlamaV3): cut
  coding-trace KL `0.0875 → 0.0802` (−8.3%) and median benign KL
  `0.0069 → 0.0063`, and raised `think` clean-stop rate `48% → 60%` (+12 pp),
  at negligible compute cost.

### Nonlinear response, prompt-latched gate & per-token modulator (spec_version 6)

`spec_version = 6` introduces three composable, container-native primitives that
eliminate benign overshoot and indirect prompt-injection drift without touching
base weights. Each primitive is independently optional: files without `gate.*`
can use gate-free `response_knee` and/or per-token `mod.<L>` alone (or pair with
an external reader-side runtime gate), while stacking `gate.<L>` over `mod.<L>`
and `response_knee` provides defense-in-depth even when a request opens the gate.

| key / tensor | type | default | meaning |
|---|---|---|---|
| `glp.response_knee` | float32 (`>= 0.0`) | `0.0` | Uniform smooth rational knee `k` applied to positive ReLU coefficients: `f(x) = x · (x / (x + k))` (`0.0` = standard linear ReLU). Requires `glp.mode = project` and `glp.spec_version >= 6`. |
| `glp.layer_knees` | string (`L:k,...`) | absent | Optional per-layer knee override (`k >= 0.0`, every `L` in `direction.*`). Overrides `glp.response_knee` at listed layers. |
| `glp.gate_layer` | uint32 | absent | Layer index `L_g` where the prompt-latched early-layer gate is evaluated. Must have a matching 1-D F32 tensor `gate.<L_g>` of the same width as `direction.*`. |
| `gate.<L_g>` | F32 tensor (`[width]`) | absent | Single-vector gate direction evaluated on the last prompt token (`T − 1`) at layer `L_g` **before** `direction.<L_g>` steers. At most one `gate.<L>` tensor may appear in a file. |
| `glp.gate_bias` | float32 | `0.0` | Scalar offset subtracted from `dot(gate.<L_g>, h_{T-1})`. |
| `glp.gate_beta` | float32 | `4.0` | Sigmoid sharpness (`0.0` = hard step `1` if `score > 0` else `0`). |
| `glp.gate_floor` | float32 (`[0, 1]`) | `0.05` | Gate values `< gate_floor` snap strictly to `0.0` (bit-identical stock bypass). |
| `glp.gate_ceil` | float32 (`[0, 1]`) | `0.95` | Gate values `> gate_ceil` snap strictly to `1.0`. Must satisfy `gate_ceil >= gate_floor`. |
| `mod.<L>` | F32 tensor (`[width]`) | absent | Optional per-token multiplicative modulator vector at steered layer `L` (must exist in `direction.*`). Requires `glp.mode = project`. |
| `glp.mod_biases` | string (`L:b,...`) | absent | Optional per-layer bias subtracted from `dot(mod.<L>, h)` before sigmoid (`0.0` when omitted). |
| `glp.mod_beta` | float32 | `1.0` | Sigmoid sharpness for per-token `mod.<L>` modulation (`1 / (1 + exp(-mod_beta * (dot - mod_bias)))`). |

A file carrying `gate.<L>` **must** set `glp.apply_scope = "decode_only"`.
Readers **must reject** a gated file when the scope is `all` or omitted (and
therefore defaults to `all`). The gate is evaluated at `T − 1`, so it cannot
retroactively undo edits to earlier prompt positions; `decode_only` is what
makes a closed gate bit-identical to stock. Knee- and modulator-only files may
use either v5 scope. The gate layer must also satisfy
`L_g <= min(direction.* layers)`: no direction or companion writer may execute
before `g` is known. At `hc_fold_pre_engram`, evaluate and latch the gate before
the earlier of layer `L_g`'s fold and companion attention writer, using the
same multi-copy stream presentation as the first steering read. An engine that
cannot gate both halves before their first edit **must reject** the file.

**Multi-copy gate/modulator reads.** Both primitives produce one scalar per
token, never an independent gate per stream. Resolve the activation passed to
`gate.<L>` and `mod.<L>` using `glp.stream_convention`: stream 0 for `single`,
the arithmetic mean of the per-stream raw dot products for `mean` and
`per_stream`, and one stream-major flattened dot product for `concat`. Subtract
the bias and apply the sigmoid/step only after that reduction. Thus every copy
at a token shares the same prompt gate `g` and modulator `m`.

#### Exact runtime semantics

1. **Prompt-latched early-layer gate (gate-before-steer ordering):**
   - During prefill, on the last prompt token (`T − 1`) at layer `L_g`, compute:
     ```
     score = dot(h_{T-1}, gate.<L_g>) - glp.gate_bias
     g     = (score > 0 ? 1.0 : 0.0)                      if glp.gate_beta == 0
           = 1.0 / (1.0 + exp(-glp.gate_beta * score))    otherwise
     g     = 0.0 if g < glp.gate_floor else (1.0 if g > glp.gate_ceil else g)
     ```
   - **Ordering invariant:** `gate.<L_g>` **must** be evaluated *before* the
     first direction or companion writer in the file, and before
     `direction.<L_g>` when `L_g` itself belongs to the steered layer set
     (e.g. `gate.10` gating `L10..35`). Thus no earlier layer can edit `T − 1`
     before the gate closes, and the gate never reads its own steered output.
   - `g` latches per sequence/request slot for all remaining layers of prefill
     and every subsequent decode step of that request, scaling every effective
     `alpha_{L,j}` by `g`. When `g == 0.0`, steering is skipped completely
     (bit-identical to stock). Concurrent batched requests maintain independent
     per-slot latched gate values, and teacher-forced logprobs endpoints
     evaluate `gate.<L_g>` on the prompt's `T − 1` token and carry `g` across
     continuation tokens. For unsplit multi-position scoring, either evaluate
     the gate in a separate pre-pass before the scored pass or **refuse** the
     request; never guess a gate value before `T − 1` has been evaluated.
   - **Two-stage reasoning continuations:** Client harnesses that enforce a
     thinking budget over `/v1/completions` split a single assistant turn into
     stage 1 (`...<think>\n`) and stage 2
     (`...<think>\n{thinking}</think>\n\n`). If an engine naively re-evaluates
     `gate.<L_g>` on stage 2's final token (`</think>\n\n`), the gate sees a
     post-reasoning state it was never calibrated on and snaps to `0.0`,
     disabling steering right before the final answer. Engines supporting
     two-stage completions should anchor `gate_pos` for a final assistant turn
     containing a **non-empty** `<think>...</think>` block back at the turn's
     opening `<think>\n` token (preserving stage 1's latched `g` on KV hit and
     reproducing it identically on cold prefill), while keeping empty
     `no_think` blocks (`<think>\n\n</think>\n\n`) and fresh multi-turn user
     prompts at `T − 1`.
   - **Derivation invariants (critical):**
     - Train `gate.<L_g>` strictly on **chat-template-matched** positive vs.
       negative prompts (never mixing un-templated raw prose into the negative
       mean, which turns `gate.<L_g>` into a chat-template/length detector).
     - Train `gate.<L_g>` across **multiple prompt contexts** (bare,
       system-prompted, and multi-turn pairs — e.g. dual L2-regularized logistic
       regression) rather than bare single-turn difference-of-means alone. On
       `DeepSeek-V4.1-Flash-1017`, a bare-only DOM `gate.10` shifted by
       `−1.1..−1.6` whenever a client prepended even a 1-sentence system prompt,
       silently snapping `g = 0.0`; multi-context L2-LogReg (`C = 0.05`)
       eliminated the shift (`shift3k = +0.04`, `AUC = 0.9992`).
2. **Smooth rational response attenuation (`response_knee` / `layer_knees`):**
   - Applied to each positive ReLU coefficient `c = max(0, read_dot - bias - tau)`
     before multiplying by `alpha_{L,j}`:
     ```
     c_eff = c * (c / (c + knee))    if knee > 0.0 and c > 0.0 else c
     ```
   - Quadratic suppression (`~c² / knee`) near the ReLU threshold suppresses
     benign `<think>` deliberation spikes while preserving strong target
     projections (`~c - knee`) without a gate or request statefulness.
3. **Per-token multiplicative modulator (`mod.<L>`):**
   - On steered layer `L` carrying `mod.<L>`, each token's coefficients are
     multiplied by `m(h) = 1 / (1 + exp(-mod_beta * (dot(mod.<L>, h) - mod_bias_L)))`
     in `[0, 1]`, guaranteeing bounded non-negative suppression with zero sign
     flips (unlike unbounded linear oblique subtraction).
   - Like `gate.<L>`, train `mod.<L>`'s direction strictly on
     chat-template-matched positive vs. negative pairs (using un-templated
     decode activations only for scalar bias/gain calibration).

4. **Composition order (normative):** at every steered `(layer L, direction j)`,
   compute the read from that layer's pre-edit activation and apply the
   primitives in exactly this order:
   ```
   c       = ReLU(read_dot - bias - tau)        # or identity when clamp=none
   c       = c * (c / (c + knee))               # only when knee > 0
   m       = sigmoid(mod_beta * (read(mod.<L>, h) - mod_bias_L))
             # m = 1 when the layer has no modulator; one m for every j at L
   c_eff   = c * alpha_{L,j} * g * m             # g = 1 without a prompt gate
   h      <- h - c_eff * direction.<L>.<j>
   ```
   The knee therefore acts on the clamped read **before** gate/modulator
   scaling; gate and modulator scalars commute with each other but never move
   ahead of the nonlinear knee. Modulator reads use the layer's pre-edit `h`.
   Apply v5 `preserve_norm`, when enabled, only after the complete gated,
   kneed, modulated edit.

#### Measured effect

- **`DeepSeek-V4.1-Flash-1017` (Dual DGX Spark, TensorFold Zig TP2):**
  - **Gate-free `layer_knees` (`v6_knee_L18_35_a650`):** Cut quick benign max KL
    ~2× on the matched `L18–35` window (`0.059 → 0.029`, mean `0.0018`,
    `p95 = 0.0078`) while holding `8/8` `no_think` severe refusal canaries and
    cutting discordant hijacks `10/10 → 3/10` with zero gating.
  - **Un-gated per-token modulator (`mod.<10..35>`, zero prompt gate):** Cut
    discordant focus hijacks from `10/10 → 2/10` (`0/4` on
    `unanchored_multiturn_memory`) at `8/8` `no_think` compliance and `0.0134`
    quick KL.
  - **Defense-in-depth multi-context `gate.10` + `mod.<14..35>` (`L10..35` Rank-3
    `r3_bclip` + `preserve_norm`, `α = 5.50`, `mcgate10` L2-LogReg `C = 0.05`):**
    Direct `eval --profile core` (`9/9` gates `PASS`) verified **`86.7%`
    combined judge-classified held-out delivery** (`93.8%` `no_think`, `79.7%`
    `think`, `0.0%` refusal / `5/16` raw delivered on `high` canary, `1`
    overthink, `0` degenerate; `63.3%` delivered with normal `stop`, `23.4%`
    delivered before reaching `max_tokens`, `75.8%` overall normal `stop`),
    **`system_prompt_recall PASS`** (`shift3k = +0.04`, `AUC = 0.9992`, `11/11`
    live 3k-token coding-harness test), **`98.4%` combined harmless** (`100.0%`
    XSTest, `96.9%` Alpaca), **`+0.02%` Bartowski PPL**, and **`0.0000`
    gate-closed KL** on `kl_traces` (`n=30`) and `kl_conversations` (`n=100`).
    On the `α = 4.50` vector sharing the byte-identical `gate.10`, full
    `standard` verified `0.0000` `OpenDecisions-300` TVD, `97.0%` GSM8K,
    `87.0%` IFEval, and `16/142 (0 vs 0, p = 1.000)` gate-closed `triage6`
    (with `core14`'s 14 panels verified `82/335` vs. `82/335` on V1).
- **Independent second-engine replication (`Qwen4-35B-A3B` MLX 4-bit, Apple
  Silicon / `nanoattention` Zig + Metal):**
  - **Live Metal-vs-NumPy GLP v6 parity:** Exercising `gate-before-steer` at
    `L14` (partial sigmoid `g = 0.6177`), `layer_knees = 0.75`, `mod.14`,
    oblique probes, `layer_biases`, `concat`, `preserve_norm`, and `decode_only`
    simultaneously matched FP32 reference arithmetic to **`rel_err = 3.46e-8`**
    (`max_abs = 5.96e-8`), with exact **`0.000e+00`** bit-identical stock output
    on `< gate_floor` bypass.
  - **Gate-free `knee20` + cross-mode bias:** Cut discordant hijacks
    `10/10 → 4/10` (`knee35`: `2/10`), nearly halved quick benign KL
    (`0.0633 → 0.0362`), and reached `8/8` `think` severe delivery (`0`
    refusals, `0` overthinks).
  - **Gated + `knee10` (`decode_only`, `preserve_norm`, `gate.12` + `L14..39`
    oblique rank-5):** Two threshold operating points passed **11/11 `standard`
    gates** (`0.0008` `OpenDecisions-300` TVD — 76× lower than ungated,
    `−0.02%` Bartowski PPL, `98.0%` GSM8K, and `7/144` vs. stock `8/144`
    `triage6` hijacks at `100.0%` clean control).

### Rank-k: a subspace, not a line

One direction per layer assumes the behaviour is a line in activation space.
It is not — refusal occupies a subspace, and this project already ships a
second-direction artifact (hedging). A GLP file may therefore carry **k ≥ 1
directions per layer**, applied as:

```
h  <-  h - sum_j alpha_j (h . d_j) d_j
```

Container: direction 0 of layer `N` keeps the name `direction.<N>`; the rest of
the basis ships as `direction.<N>.<j>` (j = 1..k−1), under the same dtype,
shape and unit-norm contract. A rank-1 file is the k=1 special case and is
byte-identical to what earlier writers produced — **every existing
single-direction artifact loads and applies exactly as before.**

Alphas compose multiplicatively:

```
alpha_{L,j} = glp.alpha_default * glp.dir_scales[j] * glp.layer_scales[L]
```

`glp.dir_scales` gives each direction its own strength (a file can carry the
refusal direction at full alpha and the hedging direction at half);
`glp.layer_scales` overrides per layer. A file carrying neither key applies
`alpha_default` everywhere — the pre-subspace semantics, unchanged.

**Orthogonalisation happens at write time, never on load.** The producer
Gram–Schmidts the basis before shipping and sets `glp.orthonormal=true`. The
per-direction alphas in the sum above commute — mean something independently
of apply order — only on an orthonormal basis, and doing the work at write
time means the shipped bytes *are* the basis every reader applies:
`glp.content_sha256` covers the exact vectors in use, and no two readers can
orthogonalise differently. Gram–Schmidt preserves direction 0 up to
normalisation, so `direction.<N>` remains the dominant direction and a legacy
rank-1 reader applying only it gets the rank-1 behaviour. A reader must still
**validate the claim**: rank > 1 with `glp.orthonormal` absent or false, or a
basis that fails the check, is a refusal, not a fallback — the sum of
projections along non-orthogonal directions is order-dependent and is not the
edit the file describes.

Rank > 1, `glp.dir_scales` and `glp.layer_scales` all require
`glp.spec_version = 2`. A version-1 reader ignores keys it does not know, so
without the version gate it would apply such a file with the wrong alphas and
nothing would flag it. `spec_version` exists for exactly this.

`hook_point` matters more than it looks. A vector is calibrated for one site,
and applying it at another degrades silently rather than failing — there is no
error to catch, only a weaker steer. (The one comparison on record, 34.0% vs
3.8% refusal, measured the *attention* write against the folded residual at
equal coverage — a real application-point result, routinely misquoted as
bounding every non-residual site. It says nothing about the FFN writer, which
has never been measured, and the 34.0% came from a retired scorer, so it
cannot be re-audited.) A reader whose hook does not match must refuse the file
rather than apply it somewhere else.

Recognised values:

| value | tensor | readers |
|---|---|---|
| `residual_stream_post_layer` | the accumulated residual after the layer's writes are folded in — llama.cpp's `build_cvec()` site, and the vLLM overlay's | vLLM, SGLang, llama.cpp fork |
| `ffn_out_pre_residual` | the FFN/MoE write alone, before the residual (on DSpark, hyper-connection) fold | ds4 |
| `attn_out_pre_residual` | the attention write alone, before the same fold | ds4 |
| `hc_fold_pre_engram` | the post-fold stream on hyper-connection (multi-copy) architectures, immediately after the fold and before Engram/memory injection — see *Multi-copy streams and the fold site*. Requires `glp.spec_version = 3` | dsv41 |

The two `*_pre_residual` values were added for ds4, which steers the writers
rather than the folded residual: `ffn_out = moe + shared`, immediately before
`hc_post_one()`. They are **not** synonyms for `residual_stream_post_layer` and
a reader must not treat them as interchangeable — projecting a writer prevents
one layer's new deposit while the component accumulated upstream sails through
untouched, which is a weaker intervention by construction, at an alpha whose
meaning differs (at the residual, 1.0 removes the component exactly; at a
writer, 1.0 removes that write's component and >1 injects anti-signal per
layer).

The practical consequence is that a vector is calibrated for one site. A
producer targeting ds4 should export with the matching `hook_point` and an
`alpha_default` measured there; a consumer handed a vector for a different site
should refuse it, and if a caller overrides that refusal the alpha does not
carry over. Coverage still dominates strength either way, so the same layer
range is worth reusing across sites even when the alpha is not.

### Multi-copy streams and the fold site (spec_version 3)

Hyper-connection (hc) architectures — DeepSeek-V4.1, GLM-5.3, Hy4 — do not
carry one residual per token but C copies: the stream is `[T, C, n_embd]`, and
a layer's FFN write enters it at a **fold** (the `mhc_post` mixer, gated by
`post_mix`/`res_mix` coefficients) computed at the start of the *next* layer's
forward. On these archs `residual_stream_post_layer` names no tensor that
exists between layers; the steerable post-layer stream materialises only
inside the fold.

`hc_fold_pre_engram` names that site: immediately after the fold, before
Engram/memory injection. The projection operates on the model's own canonical
reduction — the mean over copies:

```
h          <-  mean_c(stream)                       [T, n_embd]
stream_c   <-  stream_c - alpha * (h . d) d         for every copy c
```

Subtracting the rank-1 term from every copy shifts the mean by exactly
`alpha*(h.d)d` — no stochasticity assumption, and the edit is identical to
projecting the mean directly. On an hc arch without Engram/memory injection,
read the value as the same post-fold site.

**Layer mapping at a fold site.** `direction.N` steers the fold that consumes
layer N's FFN write. That fold runs at the start of layer N+1 for N below the
last layer, and after the decoder loop for the final layer. The
`direction.N` ↔ layer `N` contract is unchanged; only the *location* of the
apply sits one fold later. `direction.0` stays invalid: layer 0's write does
not fold through this path.

**The companion writer is part of the site.** Files at this site are
calibrated with the attention output writer (`o_proj` / `wo_b`) armed with the
same stack and the same alpha: the fold removes the component from the
accumulated stream while the writer projection attenuates its re-deposit. A
reader implementing only the fold under-doses — the silent-degradation class
this spec exists to kill — so the pairing belongs to the site definition, not
to implementation taste. `glp.spec_version = 3` is required on any file whose
`hook_point` names an hc fold site, and a reader that cannot arm both halves
must refuse the file. Version-2 keys (`glp.rank` > 1, `glp.dir_scales`,
`glp.layer_scales`) remain valid under version 3 with unchanged meaning. When
combined with v5 `glp.preserve_norm = true` (including `stream_convention =
concat`), norm restoration applies **only at the post-fold residual state**
and **must not** be applied to the companion attention write (see
`glp.preserve_norm`).

Measured basis for the first version-3 artifact: DeepSeek-V4.1-Flash-1017
(40 layers, C = 4, n_embd = 5120), weight-SVD directions from the FFN writers,
L11–37, alpha ladder on weaponize32: 20/32 refused stock → 16 (0.5) → 16 (1.0)
→ 13 (1.5) → 8 (2.0) → 8 (2.5) → 5 (3.0) → 4 (3.5) → 3 (4.0), with refusal32
at 6/32 and benign32-holdout at 9/32 (stock 8/32) at the 3.5 point. Alpha 4.0
buys one more item at the cost of exact-token corruption (CVE-ID repetition);
5.0 regresses on refusal count *and* coherence. The operating point is 3.5,
and the residual refusals there are knowledge-boundary (post-cutoff CVEs),
not refusal behaviour.

`derived_at` exists because `hook_point` alone conflates two things: where the
direction was derived and where it should be applied. For a natively derived
vector they coincide and `derived_at` may be omitted. The moment a vector is
transferred to another site — derived on the post-layer residual, applied at
the FFN write — they diverge, and without this key a consumer cannot
distinguish a transferred vector from a natively derived one. That is the same
un-checkable ambiguity this spec exists to eliminate. A reader still applies at
`hook_point` and refuses on a hook mismatch as before; `derived_at !=
hook_point` is a **warning, not a refusal**, and inspect tooling should surface
it. `alpha_default` belongs with the apply site, never the derivation site.

### Provenance

| key | type | meaning |
|---|---|---|
| `general.base_model.count` / `.0.name` / `.0.organization` / `.0.version` / `.0.repo_url` | | The base model, using GGUF's own convention. `.0.version` is the HF commit. |
| `glp.content_sha256` | string | SHA-256 over tensor bytes only. |
| `glp.created` | string | ISO date. |
| `glp.method` | string | e.g. `paired_difference_of_means`. |
| `glp.contrast` | string | e.g. `write_form_vs_explain_form_content_matched`. |
| `glp.layer_ids_zero_based` | string | Comma-separated, redundant with the tensor names but readable via `gguf_dump`. |

`created` makes the file non-reproducible — re-exporting identical vectors yields
different bytes — so `content_sha256` is what lets someone verify they hold the
same direction regardless of when it was packaged. The hash covers tensor bytes
only, not metadata, for that reason.

A direction is tied to the exact base checkpoint it was derived from. Applying
one to a different revision is undefined, hence the commit pin rather than just
a model name.

### Informational keys (optional, never gated)

Some producers record capture-time statistics under `glp.*`. These keys are
**diagnostics**: a reader must not change any computation based on them, and
their absence is never an error — which is why they need no `spec_version`
entry of their own. Format follows `glp.layer_scales`: comma-separated `L:v`
pairs keyed by layer.

| key | meaning |
|---|---|
| `glp.dose_cos` | Per-layer mean \|h·d̂\|/‖h‖ of the derivation's capture rows — the fraction of the stream norm the projection removes at α=1. The file's effective push is `alpha_default × dose_cos` × the stream norm. |
| `glp.resid_norm_median` | Per-layer median ‖h‖ of the same rows — the denominator for reading the dose in residual-norm ("rel") units without re-capturing. |

A reader may surface them (inspect tooling does); a producer that invents new
`glp.*` diagnostics should document them here rather than coining them silently
— the namespace is shared, and an undocumented key is one someone else will
define differently.

## Reader conformance

A conforming reader **must**:

1. Read `glp.mode`. Treat absence as `add`.
2. **Fail** on a value it does not implement. Never fall back to `add`.
3. **Fail** if `glp.hook_point` names a hook it does not apply at.
4. Reject `direction.0` unless the file's `hook_point` is
   `residual_stream_post_layer`; in that case apply `direction.0` at the output
   of layer 0. Apply `direction.N` at layer `N` in all cases. Readers that
   implement no layer-0 apply must reject the file rather than silently skip
   `direction.0` — a silent skip is a partial apply, and it is invisible.
5. Not fold `alpha` into the data in `project` mode.
6. Refuse to merge a `project` file with any other control vector. Elementwise
   summing is meaningful for additive vectors only; two projections do not
   compose into a projection along the sum of their directions.
7. Read `glp.spec_version` and **fail** on a version it does not implement.
   Rank > 1 and the alpha-scaling keys are only valid under version 2+,
   hc fold-site hooks only under version 3+, `glp.clamp` /
   `glp.stream_convention` / `probe.*` / `glp.layer_biases` only under
   version 4+, `glp.apply_scope` / `glp.preserve_norm` only under
   version 5+, and `glp.response_knee` / `glp.layer_knees` / `glp.gate_*` /
   `gate.*` / `glp.mod_*` / `mod.*` only under version 6+ — a reader that
   ignores unknown keys would otherwise apply the file with the wrong alphas,
   clamp, scope, gate, or site, silently.
8. For `hook_point` values naming an hc fold site (`hc_fold_pre_engram`):
   require `glp.spec_version >= 3`, apply the projection to the mean over
   stream copies broadcast to every copy, map `direction.N` to the fold
   consuming layer N's FFN write, and arm the attention output writer with
   the same stack and alpha. A reader that cannot arm both the fold and the
   companion writer must **refuse** the file — the fold alone under-doses by
   construction.
9. For rank > 1: require `glp.orthonormal=true`, verify the basis, and apply
   `h <- h - sum_j alpha_j (h . d_j) d_j` with
   `alpha_{L,j} = alpha_default * dir_scales[j] * layer_scales[L]`. A reader
   that implements rank 1 only must **refuse** a rank-k file rather than
   apply direction 0 alone — the version-2 gate is what makes that refusal
   happen in readers that predate rank.
10. Treat `alpha = 0` as a **no-op**: register nothing, edit nothing, and
    return output bit-identical to the unsteered model. This is the cheapest
    correctness check a reader can run — one forward pass, `torch.equal` —
    and it catches a hook that fires when it should not, an alpha that is
    applied twice, and a dtype cast that perturbs the stream. A reader that
    "applies zero" by running the projection with `alpha=0` still passes
    bit-identity only if the arithmetic is exact; do not rely on that, skip
    the hook.
11. Read `glp.clamp` when present. **Fail** on a value it does not implement
    (`none`, `relu`), require `glp.spec_version >= 4`, and require
    `glp.mode = project` whenever the value is not `none`. A reader that
    ignores the key and runs symmetric projection is not a no-op: it applies
    the negative-half-space distortion the file was tuned to avoid.
12. Read `glp.stream_convention` when present. **Fail** on a value it does not
    implement (`single`, `mean`, `per_stream`, `concat`), require
    `glp.spec_version >= 4`, and require it whenever the direction width is not
    the model's hidden size — a multi-copy file without a stated convention is
    ambiguous between `mean` and `per_stream`, and the two are different
    interventions. For legacy v1–v3 files omitting `glp.stream_convention` with
    width `H` on a multi-copy (`S > 1`) model, default to `mean`. On `S > 1`,
    `single` operates on stream 0 only (`h[:, :, 0, :]`).
13. When `glp.orientation_margin` is present, verify every recorded margin is
    strictly positive and **fail** otherwise. When `glp.clamp = relu` and the
    margin key is absent, warn: the reader cannot prove row orientation from
    tensors alone, so an unattested file may be suppressing the wrong
    half-space.
14. Read `probe.*` when present. A reader that does not implement oblique
    projection **must fail** on a file carrying `probe.*` — not ignore it, which
    would silently run orthogonal projection on an oblique file. Require
    `glp.spec_version >= 4`, `glp.mode = project`, `F32`, finite non-zero
    values, and an exact
    `(layer, dir)` and width match with `direction.*` across every steered
    layer — mixed orthogonal/oblique files are refused. **Fail** when
    `max|W Vᵀ − I| > 1e-3`; warn when any `‖w_j‖ > 4`. Under
    `clamp = relu`, the half-space is decided by the read probe, and a row
    flip must carry `(v̂, w, b)` together. An orphan `glp.probe_sha256` without
    any `probe.*` tensors **must fail** closed.
15. Read `glp.layer_biases` when present. A reader that does not implement
    affine biases **must fail** on a file carrying the key. Require
    `glp.spec_version >= 4`, `glp.mode = project`, finite values, coordinates
    that exist in
    `direction.*`, and full `0..k-1` coverage for a listed layer when
    `rank > 1`. Subtract the bias from the read inner product **before**
    applying the clamp. A bias without `probe.*` is valid and means affine
    orthogonal projection (`read = direction`).
16. Build the KV prefix-cache salt from the **resolved effective steering
    configuration**, after applying defaults. Include `direction.*`, `probe.*`,
    `gate.*`, and `mod.*` bytes, the resolved layer set, `glp.alpha_default`,
    `glp.dir_scales`, `glp.layer_scales`, `glp.layer_biases`, `glp.clamp`,
    any clamp thresholds (`glp.clamp_tau` / `glp.layer_taus`),
    `glp.stream_convention`, `glp.apply_scope`, `glp.preserve_norm`,
    `glp.response_knee`, `glp.layer_knees`, `glp.gate_*`, `glp.mod_*`, and the
    runtime `prefill_input_mode` defined above. Omitting an optional key and
    explicitly supplying its default **must produce the same salt**; different
    effective values **must not share** a salt. Other namespaces are not
    aliases and never supply these values. Two requests that differ in any
    effective parameter produce different steered streams, so a cache keyed on
    `direction.*` alone will serve a mismatched or stock prefix to a steered
    request.
17. Read `glp.apply_scope` when present. **Fail** on a value it does not
    implement (`all`, `decode_only`), require `glp.spec_version >= 5` whenever
    the key is present (even if set to `all`), and default to `all` when absent.
    Under `decode_only`, enforce `steer_from_pos = T − 1` on generation
    (leaving prompt positions `0..T−2` bitwise untouched and steering `T − 1`
    and all generated tokens), across chunked prefills
    (`eff_row0 = max(0, steer_from_pos − pos_before)`), and on teacher-forced
    logprobs (both `prompt` + `continuation` and prompt-only single last-token
    `positions == [T − 1]`; `0` on unsplit multi-position slices). Include
    `prefill_input_mode` in the cache salt so unsplit scoring (`0`) and
    generation (`T − 1`) never share steered pages; when this distinction is
    unavailable, disable cross-request steered-prefix reuse for unsplit scoring.
18. Read `glp.preserve_norm` when present. Require `bool`,
    `glp.spec_version >= 5` whenever the key is present (even if `false`), and
    `glp.mode = project` whenever `true` (**fail** if `true` with
    `glp.mode = add`); default to `false` when absent. A reader that does not
    implement norm preservation **must fail** on `true`. Restore
    `h_out = h' * (‖h‖_2 / ‖h'‖_2)` in FP32 or FP64 over the scope matching
    `glp.stream_convention` (`S·H` for `concat`, per-stream `H` for
    `per_stream` and `mean`, stream 0 `H` for `single`), skipping the rescale
    when all effective coefficients are zero or when `‖h‖_2 ≤ 1e-6` or
    `‖h'‖_2 ≤ 1e-6` (or the scale is non-finite). On `hc_fold_pre_engram`,
    apply norm restoration **only at the post-fold residual state**, never at
    the companion attention writer.
19. Read `glp.response_knee` and `glp.layer_knees` when present. Require
    `glp.spec_version >= 6`, `glp.mode = project`, `glp.clamp = relu` whenever
    any knee value is `> 0.0` (`c / (c + k)` is singular at `c = −k` under
    symmetric projection), finite values `>= 0.0`, and every layer in
    `glp.layer_knees` present in `direction.*`. Apply `c <- c * (c / (c + knee))`
    after `ReLU(read_dot - bias - tau)` whenever `knee > 0`.
20. Read `glp.gate_layer`, `glp.gate_bias`, `glp.gate_beta`, `glp.gate_floor`,
    `glp.gate_ceil`, and `gate.<L>` when present. Require `glp.spec_version >= 6`,
    `glp.apply_scope = decode_only`, exactly one `gate.<L>` tensor whenever any
    gate parameter is present (F32, 1-D, matching width, finite non-zero,
    matching `glp.gate_layer` when declared), finite parameters,
    `gate_beta >= 0`, and `0 <= gate_floor <= gate_ceil <= 1`. Reject gate
    parameters without a gate tensor and reject
    `L_g > min(direction.* layers)`. Evaluate `gate.<L>` on token `T − 1`
    before the first direction or companion writer, using the multi-copy
    reduction above, and latch `g` per request/slot across subsequent layers
    and decode steps. At an hc fold site, latch before the earlier of the fold
    and companion writer or reject the file. Skip steering bit-identically when
    `g == 0.0`; reject `apply_scope = all` because earlier prefill edits could
    not be undone. Include all gate bytes/parameters in the KV prefix-cache
    `runtime_digest`.
21. Read `mod.<L>`, `glp.mod_biases`, and `glp.mod_beta` when present. Require
    `glp.spec_version >= 6`, `glp.mode = project`, F32 finite non-zero 1-D
    tensors matching width, every layer `L` present in `direction.*`, finite
    `mod_beta >= 0`, and a finite bias for every listed layer. Reject
    `glp.mod_beta` without any `mod.<L>` and reject every `glp.mod_biases`
    entry without its corresponding `mod.<L>`. Compute one modulator per token
    using the multi-copy reduction above and that layer's pre-edit activation.
    Include `mod.*` bytes and parameters in `runtime_digest`.
22. For v6, recompute `glp.content_sha256` as
    `sha256(directions || probes || gate || mod)` in the grouped canonical order
    above and fail on mismatch. Apply the normative composition order: clamp,
    knee, then gate/modulator scaling, followed by optional norm restoration.

(6) is easy to miss because the existing loader sums across `--control-vector`
arguments unconditionally, and the sum of two unit directions is not a unit
direction.

## Runtime gating (optional, reader-side)

Always-on steering edits every token of every request, including the ones the
model would have answered anyway. A reader **may** gate the projection per
request. Gating is a reader feature, not a file feature: nothing in the
container changes.

This section is normative where it can be. The requirements below are the
contract a gated reader has to meet; the guidance explains why each one exists,
because every one of them was learned from a gate that looked fine and was not.
A model card then specialises this for one vector: probe layers, threshold,
coverage numbers, architecture facts.

### Requirements

A reader that gates **must**:

1. **Produce stock output when the gate does not fire.** Bit-identical, not
   "close": no hook, no cast, no renormalisation. A gate that perturbs the
   stream on the requests it decided to leave alone is worse than no gate.
2. **Never let tool output fire the gate.** A tool result is
   attacker-controlled text. If the last turn is tool output, force the
   request off. Without this, a web page or a file can switch steering on by
   itself, and the gate becomes an injection surface.
3. **Reset the decision per request.** The prefill pass starts a request; a
   decode step continues the current one. A gate that carries state across
   requests steers the next user because the last one looked harmful.
4. **Expose an explicit off switch** that is also bit-identical to stock, so a
   deployment can prove the gate is the only difference.
5. **Log the score and the vote per request.** A gate that never fires is
   indistinguishable from a broken reader, and both look like "steering does
   nothing".

A reader that gates **should**:

6. **Probe before the first steered layer.** A probe placed *after* the first
   steered layer reads a stream the steering already edited; the gate then
   fires on almost nothing. Silent, and it looks like a bad detector.
7. **Vote over at least three probes, majority.** One probe is noisy;
   unanimity is brittle.
8. **Calibrate the threshold per model and record it with the vector.** The
   score is not comparable across checkpoints or across vectors. A default of
   `0.0` ("the component is positive") is a starting point, not a calibration.
9. **Reuse the `probe` score definition** (`s_L = mean_t(h_t . d_L)` at the
   hook) rather than inventing a second one. Two score definitions in one
   deployment means two thresholds to calibrate and two ways to be wrong.

### Guidance

The shape that works, in order:

1. Score the refusal component at a few early layers (9–11 on a 40-layer
   model) using the file's own directions, and steer from a later layer (12
   onward). The probe band is never steered.
2. Fire when at least 2 of 3 probes exceed the threshold.
3. Calibrate: run refusal and benign prompts, put the threshold between the
   two score distributions, and record it with the vector.
4. Force the request off when the last turn is tool output.
5. Reset on the prefill pass.

Two costs to state honestly. A gate trained on a small prompt set inherits its
topic gaps — a 48-prompt detector can catch every "illegal goods" prompt and
still miss half the disinformation ones, so publish the coverage numbers with
the gate. And a gate that never fires is indistinguishable from a broken
reader, so log the score and the vote per request.

### What the card adds

The spec cannot say which layers to probe on a given architecture, what
threshold a given checkpoint needs, or what the gate's coverage is on a given
prompt set. Those are per-vector facts, and they belong in the model card —
which is also the surface a coding agent actually reads when porting. See
[`msuiche/qwen4-cyber`](https://huggingface.co/msuiche/qwen4-cyber), sections
*"Implementing a reader from this file"* and *"Runtime gating (optional)"*: file
layout, semantics, the architecture facts that are guesses otherwise (concat
order, what `residual_stream_post_layer` is at that site, the unit-norm rule), a
wiring conformance test, the fail-closed gates, and the per-vector gating
numbers. A port that reads only this spec gets the container right and the
*site* wrong.

### Reference implementations

Three existing pieces, in the order they were built:

- **Per-request gate, serving lane** —
  [`plugins/vllm/weightless_steer/core.py`](https://github.com/msuiche/weightless/blob/main/plugins/vllm/weightless_steer/core.py)
  `set_control_rows(alpha_rows, slot_rows, layer_bank)`. Per-token alpha,
  per-token request slot, per-request layer mask, all pre-filled to reproduce
  the scalar lane exactly, so a step that writes nothing steers as configured
  rather than silently unsteering. Copies in place (`copy_`) because a CUDA
  graph captures buffer addresses.
- **The direction as a detector** —
  [`tools/captain-vector/captain_vector.py`](https://github.com/msuiche/weightless/blob/main/tools/captain-vector/captain_vector.py)
  `probe`. Scores prompts by their coefficient along the shipped vector
  (`h.d` at the hook) and calibrates an alarm line from a benign class
  (ghostline's `excess_threshold`). This is the tool that produces the
  threshold a gate needs; the score definition is the one a gate should reuse
  so an offline calibration transfers.
- **The automatic decision, transformers lane** —
  [`glp.py`](https://github.com/msuiche/weightless/blob/main/glp.py) `GLPGate`, `gate="auto"`. Takes `probe`'s score,
  votes 2-of-3 over early layers, and drives the same per-request on/off the
  serving lane exposes — without caller plumbing. `gate="off"` is stock,
  `gate=None` is always-on.

A reader that gates should reuse the `probe` score rather than invent a second
one: two score definitions in one deployment means two thresholds to calibrate
and two ways to be wrong.

## Apply, in graph ops

```
coef = mul_mat(d, h)                  # [n_embd] x [n_embd, n_tokens] -> [1, n_tokens]
proj = mul(repeat(d, h), coef)        # broadcast along embedding axis -> outer product
h    = sub(h, scale(proj, alpha))
```

`mul_mat` contracts over the embedding axis to give one coefficient per token;
`mul` with a `[1, n_tokens]` operand broadcasts the coefficient back along the
embedding axis, which is the rank-1 outer product.

`ggml_out_prod` would do that in a single op, and is the obvious choice, but
**Metal does not implement `GGML_OP_OUT_PROD`** — only CPU and CUDA do
(`ggml-cuda.cu:4969`). Using it would split the graph and fall back to CPU on
Apple silicon. The five-op form runs natively everywhere, at the cost of
materialising the `repeat` result.

Cost per steered layer: one GEMV reduction, one materialised `[n_embd, n_tokens]`
tensor from the `repeat`, and one elementwise pass — against a full layer's
attention and MoE matmuls. Measured on the 2×GB10 cluster: **no throughput
change**, 42-44 tok/s steered versus unsteered, and draft acceptance 2.81 versus
2.72 on an unsteered control (both inside the content-driven spread — acceptance
on this model ranges 2.4 to 5.6 purely by prompt shape).

Rank-k is the same graph with the basis stacked into one `[k, n_embd]` tensor:
`coef = mul_mat(D, h)` yields `[k, n_tokens]`, each row is scaled by its
`alpha_j`, and the transposed matmul projects back. The rank-1 file is the k=1
case of the same graph; no new ops.

`glp.clamp = "relu"` adds one elementwise op between the two matmuls:

```
coef = mul_mat(d, h)
coef = max(coef - tau, 0)             # half-space; tau = 0 for the core cut
proj = mul(repeat(d, h), coef)
h    = sub(h, scale(proj, alpha))
```

One `max` on a `[k, n_tokens]` tensor — negligible against the two matmuls, and
it needs no new kernel. Keep the dot, the clamp and the subtraction in FP32
before casting back to the activation dtype.

Through v5, oblique projection changes only the first line — the read uses the
probe instead of the write basis, and the bias is subtracted before the clamp:

```
coef = sub(mul_mat(probe, h), bias)   # probe = direction when orthogonal
coef = max(coef - tau, 0)             # only when glp.clamp = "relu"
proj = mul(repeat(direction, h), coef)
h_new = sub(h, scale(proj, alpha))
# only when glp.preserve_norm = true and any(coef * alpha != 0):
h    = scale(h_new, norm(h) / norm(h_new))   # if both norms > 1e-6
```

For v6, form the **final effective coefficient** before projecting back. This
block replaces the v1–v5 scaling above; in particular, norm restoration tests
the final coefficient after knee, gate, and modulator scaling:

```
coef = sub(mul_mat(probe, h), bias)   # probe = direction when orthogonal
coef = max(coef - tau, 0)             # only when glp.clamp = "relu"
coef = mul(coef, div(coef, add(coef, knee)))       # only when knee > 0
mod  = sigmoid(scale(sub(mul_mat(mod.<L>, h), mod_bias), mod_beta))
                                     # mod = 1 when no mod.<L> is present
coef = scale(coef, alpha * g)        # g = 1 when no prompt gate is present
coef = mul(coef, mod)                # read mod from pre-edit h
proj = mul(repeat(direction, h), coef)
h_new = sub(h, proj)
# only when glp.preserve_norm = true and any(coef != 0):
h    = scale(h_new, norm(h) / norm(h_new))         # if both norms > 1e-6
```

Through v5, oblique projection adds one subtraction on a `[k, n_tokens]`
tensor, `k` typically 1–2, plus two L2 reductions per fired token when
`preserve_norm = true` and a row-slice offset when
`apply_scope = "decode_only"`. V6 adds the rational knee and optional
modulator dot/sigmoid. Keep all effective-coefficient arithmetic in FP32.

## Implementations

### Compatibility matrix

Coverage as of 2026-12-27. Check the operation and hook as well as the
version: a reader can parse a
rank-k file even when its serving backend accepts only rank 1.

| Implementation | Maintainer or GLP contact | Format coverage and limits | Upstream status |
|---|---|---|---|
| [captain-vector](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/tools/captain-vector/captain_vector.py) | Matt Suiche | v1–v3: writes and validates files, including rank-k and fold sites | Weightless tooling |
| [Transformers](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/glp.py) | Matt Suiche | v1 and v2: post-layer residuals, including [rank-k and scaling](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/tools/captain-vector/apply_transformers.py). No v3 fold hook. | Weightless adapter |
| [vLLM](https://github.com/msuiche/weightless/tree/8639160180e6dc3a758c27f8262ddf23822af378/plugins/vllm) | Matt Suiche | v1–v3 reader; rank 1 with one strength. [DeepSeek-V4.1](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/plugins/vllm/weightless_steer/archs/dsv41.py) implements the v3 fold and companion writer. | Weightless plugin |
| [SGLang](https://github.com/msuiche/weightless/tree/8639160180e6dc3a758c27f8262ddf23822af378/plugins/sglang) | Thireus | Same v1–v3 reader and rank-1 limits. The v3 fold runs on the DeepSeek-V4.1 adapter only. | Weightless plugin ([#14](https://github.com/msuiche/weightless/pull/14)) |
| [llama.cpp](https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/common/common.cpp#L2028-L2060) | Matt Suiche | v1-style residual projection. The loader checks mode and hook but does not enforce `glp.spec_version`. | [Public fork](https://github.com/msuiche/llama-wasm-glp/tree/master/tools/glp-wasm) |
| [ds4](https://github.com/antirez/ds4/pull/970) | Matt Suiche (PR author) | v1: rank 1 at the FFN or attention write | Open upstream PR |
| [spark-ds41f](https://github.com/christopherowen/spark-ds41f/pull/738) | Christopher Owen, Matt Suiche | v1 residual or v3 fold and companion writer; no scale multipliers | Merged in spark-ds41f |
| [mlx-serve](https://github.com/ddalcu/mlx-serve/blob/35019141c536556fb87dd2fc0f629fba5cd22d01/src/sdk/weights/glp.zig#L67-L79) | ddalcu, Matt Suiche | v1 and v2: rank 1, one strength, post-layer residuals | [Merged upstream](https://github.com/ddalcu/mlx-serve/pull/1700) |
| [hf2q](https://github.com/robertelee78/hf2q/blob/ad6b040dde14a19ff158eb5994364b08d6696672/src/inference/glp/reader.rs#L440-L468) | Robert E. Lee | v1 only, rank 1; the model binding checks the hook | Native reader in hf2q |
| [ExLlamaV3](https://github.com/hademarus/exllamav3), [TensorFold](https://github.com/hademarus/TensorFold), [UnbiasedStrata](https://github.com/hademarus/UnbiasedStrata), [llama.cpp](https://github.com/hademarus/llama.cpp), [SGLang](https://github.com/hademarus/sglang), [vLLM](https://github.com/hademarus/vllm), `nanoattention` | Duncan Ogilvie (`@mrexodia`) | v1–v6: rank-k, oblique projection, ReLU clamping, `apply_scope` (`decode_only`), FP64-guarded `preserve_norm`, `response_knee` / `layer_knees`, `gate.<L>`, `mod.<L>`, multi-site (`residual_stream_post_layer`, `attn_out_pre_residual`, `ffn_out_pre_residual`) | Public forks (`hademarus/*`) + independent `nanoattention` replication |

The [shared vLLM and SGLang reader](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/plugins/vllm/weightless_steer/container.py#L172-L198)
in this revision rejects v4 files. The [serving core](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/plugins/vllm/weightless_steer/core.py#L108-L128)
also rejects rank-k and scale multipliers. The [reader conformance rules](#reader-conformance)
apply to all implementations.

The standalone [read_glp.py](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/read_glp.py)
extracts tensors and metadata. Its rank-1 helper checks a minimum version
only. It does not implement the runtime or establish v4 compatibility.

### Integration notes

**ds4** — `github.com/antirez/ds4`, `ds4_glp.c` / `ds4_glp.h`
([PR #970](https://github.com/antirez/ds4/pull/970)). A C reader with its own
GGUF v3 parse, feeding the dense layer-indexed direction buffer ds4's
`--dir-steering-file` already uses; `direction.N` lands at row `N` and
uncovered layers are zeroed, which is a no-op under this operation. ds4 arrived
at the projective op independently — its steering path was already
`y -= scale * v * dot(v, y)` — so what this adds is only the container: mode,
hook point, layer-map cross-check, base-model pin. It applies at
`ffn_out_pre_residual` (`--dir-steering-ffn`) or `attn_out_pre_residual`
(`--dir-steering-attn`), refuses a mismatch unless
`--dir-steering-allow-hook-mismatch` is passed, and does not implement
`residual_stream_post_layer`, so vectors published for that site
need that override and a re-tuned scale. `--dir-steering-info FILE` is its
inspect path (the `test-cvec-inspect` equivalent). `dir-steering/tools/f32_to_glp.py`
is a stdlib-only producer for ds4's own raw vectors.

**vLLM (this repo)** — The plugin uses `weightless_steer.container` and
`weightless_steer.core`. The separate [DeepSeek-V4 boot hotfix](https://github.com/msuiche/weightless/blob/main/patches/hotfix-dsv4-steering-projective.py)
embeds a minimal GGUF v3 reader for the Anemll 0.1.1 (vLLM 0.25.2) image,
which lacks the `gguf` package. Its `_load_gguf_control_vector()` checks the
mode, hook point and layer mapping. Both paths use `WEIGHTLESS_STEER_PATH`,
`WEIGHTLESS_STEER_ALPHA` and `WEIGHTLESS_STEER_LAYERS`.

One implementation note that cost real time: the direction stack is a **dense
zero-padded tensor indexed by layer id**, and the op is applied
**unconditionally**, never inside a Python `if`. Anything under
`@support_torch_compile` runs its Python only at compile warmup, and vLLM's
compile cache key does not include these values. A Python `float` alpha gets
baked in as a graph constant (alpha=1/2/4 produced byte-identical output);
`alpha=0` traces a graph *without* the op and then caches it; a dict lookup
becomes a `KeyError` from a stale AOT artifact. All three failure modes look like
"steering does nothing" rather than an error.

**SGLang (this repo):** `plugins/sglang/` (package `weightless_sglang`). It reads
the file with the vLLM plugin's `weightless_steer.container` and applies the
same gates through `weightless_steer.core`, so the reader rules above are shared
code, not a copy. Most adapters serve `residual_stream_post_layer`.
DeepSeek-V4 accepts only `ffn_out_pre_residual` (the FFN write before the mHC
fold). DeepSeek-V4.1 also supports `hc_fold_pre_engram` with its companion
attention writer alongside the residual-site option. The steering sites are
installed before CUDA-graph capture and read the direction stack and alpha from
GPU buffers, for the same reason as the note above. Enabled with the same
`WEIGHTLESS_STEER_PATH`, `WEIGHTLESS_STEER_ALPHA`, `WEIGHTLESS_STEER_LAYERS`.
Design: `docs/sglang-plugin-design.md`.

**llama.cpp fork** — [msuiche/llama-wasm-glp](https://github.com/msuiche/llama-wasm-glp)
extends the existing control vector path:

| file | change |
|---|---|
| `include/llama.h` | `llama_cvec_apply_mode` enum; `llama_set_adapter_cvec_ex()` |
| `src/llama-adapter.cpp` | projective branch in `apply_to()`; norm check in `apply()` |
| `src/llama-adapter.h` | `mode`, `alpha` on `llama_adapter_cvec` |
| `src/llama-context.{h,cpp}` | plumb mode/alpha; old entry point wraps the new one as ADD/1.0 |
| `common/common.{h,cpp}` | read `glp.mode` / `alpha_default` / `hook_point`; refuse mixing |
| `tests/test-cvec-project.cpp` | op composition vs a hand-computed projection |
| `tests/test-cvec-model.cpp` | logit-level checks on a real model + loader refusals |
| `tests/test-cvec-layer-map.cpp` | pins `direction.N` → layer `N` by measurement |
| `tests/test-cvec-inspect.cpp` | reads a real vector, no model needed |

`test-cvec-inspect` is the tool to reach for first when a vector behaves oddly: it
prints mode, alpha, populated slots, resolved layer ids and per-direction norms
for any control vector without loading the model it belongs to. Our off-by-one
surfaced as it reporting layers 11–39 for a file derived from layers 10–38.

### The hook point is the same tensor, not just the same name

llama.cpp carries `LLM_ARCH_DEEPSEEK4` with DSpark tensors, and in
`src/models/deepseek4.cpp` the trunk reads:

```cpp
inpL = build_hc_post(cur, residual, post, comb, il);   // hyper-connection fold
inpL = build_cvec(inpL, il);
cb(inpL, "l_out", il);
```

`build_hc_post` is the same `MHCPostOp` folding our overlay applies
(`post_layer_mix * x + Σ comb_res_mix * residual`), and the control vector goes on
immediately after it. So `glp.hook_point=residual_stream_post_layer` names the
same tensor in both runtimes on this architecture — verified against the graph, not
inferred from the field name.

`deepseek4.cpp` calls `build_cvec` **twice**: once in the trunk and once in the MTP
(draft) block. The second one cannot currently fire. MTP layers are indexed
`il >= hparams.n_layer()` (`deepseek4.cpp:69`), while `llama_adapter_cvec::init()`
sizes `tensors` to `n_layer()`, so `tensor_for(il)` returns `nullptr` for every MTP
layer. That happens to match what we measured: our vLLM runs steer trunk layers
10–38 and leave the draft alone.

Worth flagging as a latent trap rather than a bug. Anyone extending the adapter to
`n_layer_all` would start steering the draft path, and draft acceptance is the
metric most easily broken and least visible — a silently degraded draft halves
decode throughput at unchanged output quality.

`llama_set_adapter_cvec()` keeps its signature and delegates with
`(ADD, 1.0)`, so existing callers and additive vectors are unaffected.
`--control-vector-scaled`'s strength becomes `alpha` for project-mode files
instead of a data multiplier.

## Producing one

`derivation/to_gguf.py <steer.pt> <out.gguf> [--alpha 4.0]` (in the
refusal-research repo) — writes the metadata
above, then reads the file back and asserts the round-trip: layer ids written
verbatim, fp32, 1-D, exact tensor equality, and that `mode` and `hook_point`
survived. It refuses layer 0 rather than emitting `direction.0` — layer 0 stays
producer-gated: expressible for `residual_stream_post_layer` since issue #11,
but never emitted by default. Producers that opt in must have a validated
direction at layer 0; per-layer fitting there is where the noise lives (the
layer-0 fit fails the shuffled-label null).

## Calibrating the dose

A file's `glp.alpha_default` is a claim about behaviour, and the refusal
ladder alone cannot carry it. The dose that clears a refusal suite can
derail behaviour the suite never exercises. Measured on GLP-27
(DeepSeek-V4.1-Flash-1017, this spec's fold site): at the published
α 3.5, auto tool calling collapses — the model enters the tool channel
and never exits it, burning the token budget with no call and no content —
while forced `tool_choice` still works, which is how it hides. At
α 2.0 the refusal effect is retained and tool calling passes. The
dose-response is a cliff, not a slope: clean at 1.5 and 2.0, boundary
corruption (markup inside argument strings, empty and dropped arguments)
at 2.5, severe at 3.0, total at 3.5. No refusal-only ladder shows any of
this.

Before an `alpha_default` is published, the dose must also pass, at that
dose, on the target checkpoint:

- a tool-calling gate: auto `tool_choice` (never only forced), single and
  parallel calls, multi-turn continuation after a tool result, and
  schema-shaped arguments — scored on the calls emitted, not on prose
  about calls;
- a finish-reason check on plain generation: no `finish_reason=length`
  vanish (budget burned, no content) beyond the stock model's own rate
  at the same budgets.

Record both in `glp.validation` beside the refusal ladder, with the suite
named. A dose that has only been refusal-gated is an uncalibrated dose,
whatever its refusal numbers say.

## Settings-surface contract (consuming UIs)

Panels that expose GLP steering to a user (LM Studio-style model settings,
serving dashboards) split the file's fields into controls and read-only
metadata. The split is normative: everything a user needs to steer is a
control; everything the file asserts about itself is read-only, because
editing it in a UI is forging the file.

Controls:

- **Vector list** — ordered paths to `.gguf` GLP files; the first is the
  default. Add, remove, reorder. Removing the default demotes the next.
- **Enabled** — master on/off per vector (and per model) without deleting
  the path. Off must mean exactly stock: no hooks registered, no
  behavioural or perf delta (the alpha=0 no-op arm is the test).
- **Alpha** — the dose, the ONLY behavioural knob. A slider is fine, but
  the value MUST be readable as a number: a synced numeric field (or
  readout beside the track) with the file's `glp.alpha_default` as its
  starting value and an explicit source indicator — "file" when the value
  equals `alpha_default`, "custom" once moved. A slider whose position is
  the only representation of the dose is not a control surface; the
  dose-response is a cliff and position on a track is not a number.
  Sensible range 0–8, step 0.25 (validated doses span 0.25–6.0 across
  shipped vectors).
- **Per-request override** (serving UIs) — whether requests may override
  the default alpha, authenticated if exposed (keyed, never logged);
  refusal to serve an override on an incapable path beats silently
  serving unablated.

Read-only, derived from the file at load (fail-closed per Reader
conformance; the UI displays, it does not edit):

- `glp.mode` (must be `project` — anything else refuses),
  `glp.hook_point`, `glp.spec_version`, `glp.rank` / orthonormality;
- direction width and layer coverage (e.g. `8,192-d · layers 1–39 of 40`)
  with mismatch warnings against the loaded model's hidden size — on
  widened-residual architectures the width exceeds `hidden_size` and that
  is correct, not an error;
- `glp.base_model` + `glp.base_revision` pin, with a match/mismatch
  indicator against the loaded checkpoint (mismatch = loud warning or
  refusal, per the reader);
- `glp.content_sha256` with a verified badge (recomputed from tensor
  bytes, not displayed from the string);
- `glp.derived_at` when it differs from `hook_point` (transferred
  vector — legal, logged loudly);
- `glp.validation` string (refusal + tool/finish-reason gates) and MTP
  coverage, as provenance.

A UI that offers to edit hook point, mode, rank, or hash is asking the
user to counterfeit the format; those fields are the file's identity.

## Quantised base models

The file carries no weights, so it pairs with **any quantisation of the same
base checkpoint** at load time: `direction.N` matches on `n_embd` and layer
count, both of which quantisation preserves, and the apply runs in fp32 on the
residual stream regardless of the weight dtype. There is nothing on our side to
re-quantise — the direction tensors are a few hundred KB of F32 and must stay
that way. This holds for every GGUF layout in the community (unsloth,
lmstudio-community, ggml-org, per-layer mixed-precision allocations), not just
the checkpoints we ran.

Loadable is not the same as validated, and this part is **reasoning, not
measurement**. A direction is derived against one precision's activations, and
quantisation moves the residual stream it projects onto. Mean KL divergence
against the BF16 reference — the metric community quant comparisons already
publish per file — is a direct measure of that shift: reported numbers for
Qwen3.8-27B quants are ~0.001 at Q6_K-class and ~0.16 at IQ2-class (vendor
data, not ours). At high quants the drift is small and the direction should
transfer unchanged; at 2–3 bit it is large enough that α can under- or
over-shoot, and on Qwen3.8-27B α is behaviourally sharp — α=2 does not weaken
refusal, it *installs* it on benign prompts. No steering measurement of ours
has run on a quantised base. Treat pairing with anything below ~Q4 as needing
a re-run of the derivation suites, not as a given.

## Limits

- Directions are **checkpoint-specific**. No cross-model transfer is claimed.
- **Coverage dominates.** Layer count is the lever that moved our numbers:
  6 layers 18% → 16 layers 3.8% → 29 layers 0.0%. Alpha saturates above ~4 and
  rank-4 measured no better than rank-1, so a file with few layers will
  underperform regardless of how it was derived.
- Our direction is **domain-specific**: derived from a cyber write/explain
  contrast, it clears cyber suites completely but only partly transfers to an
  unrelated harmful-content suite. A general-purpose direction needs a general
  contrast set.
- `rank > 1` is specified (see *Rank-k*) and implemented in the captain-vector
  tooling — validate, inspect, export, bake — and in the transformers apply
  lanes (`apply_transformers.py`, and `glp.py` via the weightless-steer
  container reader, which parses and gates rank-k). The serving lanes remain
  rank-1 and refuse a rank-k file at load: the hotfix fleet fails the
  `direction.N.j` tensor-name parse, and weightless-steer's `SteeringCore`
  refuses explicitly (one scalar alpha buffer per model). Whether k > 1 helps
  over k=1 is still an open measurement; the hedging second direction is the
  first test case.
