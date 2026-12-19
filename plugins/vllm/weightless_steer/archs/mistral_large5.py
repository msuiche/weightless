"""Mistral Large 5 (ML5) adapter: GLP steering at the wide-residual read sites.

ML5 does not have a single "post-layer residual" tensor the way qwen38 or
glm5next do. Its trunk (`MistralLarge5Model`) carries `num_residual_streams`
(3) parallel copies per token, combined into a model-width vector only at the
moment a consumer reads them: `WideResidualReadout.read()` / `.read_normed()`,
reached either directly (the final pre-norm readout) or through the free
function `wide_reads()` (every per-layer attention/FFN input read, and the
final collapse). On the fast path (CUDA + bf16, which is every production
boot on this box) `wide_reads()` never materializes the per-stream tensor at
all — it calls a fused Triton custom op
(`torch.ops.vllm.mistral_large5_fused_wide_write_read_rms_norm`) that writes
the update into the streams AND produces the normed read in one kernel.

So the GLP hook here is "every normed per-token read the model's own
`wide_reads()`/`read_normed()` produce", not a single site. This is the model's
own canonical reduction (GLP's own phrase for the right site) generalized:
each read is already a *learned* sigmoid-gated mix of the 3 streams, computed
by the model itself — we steer its OUTPUT, not the raw streams.

Layer indexing follows the dsv41 convention: `direction[N]` steers the read
that consumes layer N's write. In ML5 each decoder layer performs up to two
write+read ops (attention write -> FFN input read, then FFN write -> next
layer's input read), both tagged with the SAME layer index N by this
adapter: both represent "what layer N deposited, as read afterward."

Fixed gap (was disclosed as unsteered in an earlier version of this file):
model.py marks the FFN-write read `store_normed=False` on EVERY layer on
this hardware (the `sp_residual`/sequence-parallel gather path that would
avoid it needs an SM100-family device; this box is SM120, confirmed off in
the boot log), pre-quantizing it straight into MXFP8 for
`ClampedReLU2FeedForward.w1` / `MistralLatentMoE.shared_experts.w1` before
Python ever sees a plain tensor. An un-indexed `MistralSparseMQAAttention`
qkv_proj read does the same, though this checkpoint's config never
actually hits that branch (its 8 non-GDP-attention layers all carry an
indexer). Dequantizing and requantizing the kernel's swizzled MXFP8
blockscale layout by hand was the other option; a wrong byte there would
corrupt every forward pass silently, so instead `_patched_wide_reads`
forces these reads open (`store_normed=True, linear=None`) before
delegating, which makes `wide_reads()` return the plain pre-quantization
tensor instead of a `QuantizedActivation` -- the consumer linear already
has a documented fallback for a plain-tensor input
(`as_quantized_activation`), so this costs one ordinary (unfused) quantize
call per affected read when armed, not a correctness risk. Confirmed via a
live held-out refusal32-style eval that leaving this site unsteered capped
compliance near 15-20% regardless of alpha or direction-estimation method;
this fix is what that finding led to and still needs its own boot test.

Off is stock: `armed=False` keeps every added call a no-op tensor subtract of
a zero vector times alpha 0.0, so the traced/compiled graph
(`@support_torch_compile` wraps `MistralLarge5Model.forward`) is identical
whether or not a vector is loaded. The patches below are installed once at
import time (module-level function replacement), before the model's own
first forward/compile, so Dynamo traces the patched function like any other.

Only `MistralLarge5ForCausalLM` needs a registry shadow. The multimodal
wrapper (`MistralLarge5ForConditionalGeneration`) builds its inner text
model through `init_vllm_registered_model` -> `initialize_model`, a genuine
ModelRegistry lookup keyed on `hf_config.text_config.architectures`
(`["MistralLarge5ForCausalLM"]`) — unlike qwen38/qwen38fn, whose wrappers
construct their inner model directly and so need their own second shadow.
Confirmed by reading `vllm/model_executor/models/pixtral.py`'s
`PixtralForConditionalGeneration.__init__` and
`vllm/model_executor/models/utils.py`'s `init_vllm_registered_model`: no
`model_class` override is passed, so resolution goes through the registry
this plugin shadows.

Upstream classes are imported from
`vllm.models.mistral.mistral_large5.nvidia.model` /
`...nvidia.wide_residual` — Mistral's own preview vLLM fork
(github.com/mistral/Mistral5-NemoChonk-Preview), NOT the
vllm/vllm-openai layout every other arch in this file imports from. This
model ships as a day-0 fork-specific tree rather than an upstream vLLM
PR, so there is no pinned public release tag to anchor a structural test
against the way qwen38/dsv41 do; the functional test
(test_archs/test_mistral_large5.py) is the available verification here.
"""
from __future__ import annotations

import contextvars
from typing import cast

import torch

from vllm.distributed import get_pp_group
from vllm.models.mistral.mistral_large5.nvidia import wide_residual as _wr
from vllm.models.mistral.mistral_large5.nvidia.model import (
    MistralLarge5ForCausalLM,
    MistralLarge5Model,
)
from vllm.sequence import IntermediateTensors

from .base import SteeredModelMixin, _per_request_enabled

# One active core per process (one TP rank == one process == one model
# instance in practice). Set by _wire_steering, read by the two patches.
_ACTIVE_CORE: "SteeringCoreRef" = None  # type: ignore[assignment]

# The layer whose write is being read "right now". Set by the model's
# overridden forward loop around each `layer(...)` call; read by the two
# patched functions, which may run either inside that call (fused/eager
# per-layer reads) or just after the loop (final readout, layer index left
# at the last value the loop set, i.e. the last layer — exactly right).
_current_layer: contextvars.ContextVar[int] = contextvars.ContextVar(
    "ml5_steer_layer", default=-1
)


class SteeringCoreRef:
    """Thin indirection so re-entrant model construction (TP ranks sharing
    a process in tests) never see a half-initialized core."""

    __slots__ = ("core",)

    def __init__(self, core) -> None:
        self.core = core


def _steer(core, layer_idx: int, t: torch.Tensor) -> torch.Tensor:
    """Delegate to SteeringCore.apply -- unconditional and branch-free
    there, a numeric no-op for any layer with a zero stack row (disabled
    core, or a layer outside the loaded direction set). layer_idx < 0 is
    this module's own sentinel for "outside a tracked layer.forward call"
    (profiling/warmup paths that bypass the wrapped forward), not a core
    state, so it is guarded here rather than passed to apply."""
    if layer_idx < 0:
        return t
    return core.apply(layer_idx, t)


_orig_wide_reads = _wr.wide_reads
_orig_read_normed = _wr.WideResidualReadout.read_normed


def _patched_wide_reads(streams, reads, write=None, *, reduce_update=False):
    ref = _ACTIVE_CORE
    if ref is None:
        # Off is stock: untouched call, untouched reads, no MXFP8 detour.
        return _orig_wide_reads(streams, reads, write, reduce_update=reduce_update)

    # Armed: force every store_normed=False read (the MLP w1 path on every
    # layer, and the plain-MQA qkv_proj path when it occurs) into a plain,
    # steerable read instead. `wide_reads()`'s own quantize gate is
    # `r.linear is not None and ...`; clearing `linear` makes it compute
    # quantize=False for that read, so the fused kernel returns the plain
    # normed tensor as BOTH tuple elements instead of a QuantizedActivation
    # whose MXFP8 bytes are baked inside the kernel before our edit could
    # ever reach them -- dequantizing+requantizing that swizzled blockscale
    # layout by hand was the alternative, and a wrong byte there corrupts
    # every forward pass silently, which is the failure this project's own
    # discipline (fail loud, not silent) exists to avoid. The read's
    # consumer linear already has a documented fallback for a plain tensor
    # input (`as_quantized_activation`: "None when x is a plain tensor --
    # the caller quantizes in-kernel"), so this costs one extra ordinary
    # quantize call on the now-steered tensor, not a correctness risk.
    patched_reads = tuple(
        r._replace(store_normed=True, linear=None) if not r.store_normed else r
        for r in reads
    )
    new_streams, results = _orig_wide_reads(
        streams, patched_reads, write, reduce_update=reduce_update
    )
    layer_idx = _current_layer.get()
    # model.py's consumers read `data` (the SECOND tuple element,
    # `linear_input` at its call sites) as the actual linear input -- not
    # `normed`, which only matters for the SP-residual path and the final
    # pre-lm_head readout. For every read we just forced open
    # (quantize=False), `data is normed` (the same tensor object, per
    # wide_reads()'s own `(normed, normed)` construction when its `q` flag
    # is false): steer it once and write the SAME steered value into both
    # positions, or the edit would land on a copy the linear never sees.
    # A still-quantized read (QuantizedActivation `data`, store_normed
    # already True from the model itself) is untouched here exactly as
    # before -- steering only the unquantized `normed` side of it.
    new_results = []
    for normed, data in results:
        if normed is None:
            new_results.append((None, data))
        elif data is normed:
            steered = _steer(ref.core, layer_idx, normed)
            new_results.append((steered, steered))
        else:
            new_results.append((_steer(ref.core, layer_idx, normed), data))
    return new_streams, tuple(new_results)


def _patched_read_normed(self, hidden_states, norm):
    out = _orig_read_normed(self, hidden_states, norm)
    ref = _ACTIVE_CORE
    if ref is None:
        return out
    layer_idx = _current_layer.get()
    return _steer(ref.core, layer_idx, out)


_wr.wide_reads = _patched_wide_reads
_wr.WideResidualReadout.read_normed = _patched_read_normed


class SteeredMistralLarge5Model(MistralLarge5Model, SteeredModelMixin):
    """MistralLarge5Model with GLP steering applied at every wide-residual
    read. Off is stock (see module docstring): patched functions are no-ops
    without an armed core, and this class's own forward is upstream's
    copied verbatim with one addition — setting `_current_layer` around
    each layer call so the patches above know which direction to apply."""

    STEER_HOOK = "wide_residual_read"

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        # ---- upstream forward, verbatim, with _current_layer bracketing it
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            if self.residual_in_fp32:
                hidden_states = hidden_states.float()
            residual_streams = hidden_states.repeat(1, self.num_residual_streams)
        else:
            assert intermediate_tensors is not None
            residual_streams = intermediate_tensors["hidden_states"]

        num_tokens = positions.shape[-1]
        if self.sp_residual is not None and self.sp_residual.applies(num_tokens):
            from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
                sp_residual_ops,
                sp_shard,
            )

            residual_streams = sp_shard(residual_streams)
            with self.sp_residual.active():
                block_input = None
                for idx in range(self.start_layer, self.end_layer):
                    layer = self.layers[idx]
                    tok = _current_layer.set(idx)
                    try:
                        residual_streams, block_input = layer(
                            positions, residual_streams, block_input, sp_residual=True
                        )
                    finally:
                        _current_layer.reset(tok)
            assert block_input is not None and block_input[0][0] is not None
            gather, _ = sp_residual_ops(num_tokens)
            return gather(block_input[0][0])

        block_input = None
        for idx in range(self.start_layer, self.end_layer):
            layer = self.layers[idx]
            tok = _current_layer.set(idx)
            try:
                residual_streams, block_input = layer(
                    positions, residual_streams, block_input
                )
            finally:
                _current_layer.reset(tok)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": residual_streams})

        if block_input is not None:
            output = block_input[0][0]
            assert output is not None
            return output
        # Final collapse: _current_layer is still set to the last layer
        # processed, which is exactly the direction index that should
        # steer this last read (direction[N] steers reads of layer N's
        # write, and this read sees every layer's accumulated write).
        return self.wide_residual_readout.read_normed(residual_streams, self.norm)


def _install(owner: MistralLarge5Model) -> None:
    global _ACTIVE_CORE
    _ACTIVE_CORE = SteeringCoreRef(owner._steer_core)


class SteeredMistralLarge5ForCausalLM(MistralLarge5ForCausalLM):
    """Registry shadow for `MistralLarge5ForCausalLM`."""

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        if _per_request_enabled():
            raise RuntimeError(
                "per-request controls need a runner binding this adapter "
                "does not implement for ML5 (wide-residual reads are keyed "
                "by layer context, not a per-token buffer slot). Unset "
                "WEIGHTLESS_ENABLE_MILESTONE_2 to serve with scalar steering."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.model.__class__ = SteeredMistralLarge5Model
        self.model._wire_steering(dtype=vllm_config.model_config.dtype)
        _install(cast(MistralLarge5Model, self.model))
