"""Mistral Large 5 wide-residual read steering.

The adapter steers the model-width, RMS-normalized values returned by
``wide_reads`` and the final wide-residual readout. It never edits the raw
three-stream state. Decoder writes are tagged with their own layer; the
initial ``write=None`` read in a decoder is tagged with the preceding layer,
whose output it consumes.

A loaded direction at nonzero alpha opens the MXFP8 read before quantization
and projects the plain tensor. Both returned values then reference that
steered tensor, so GDP attention and MoE down-projections cannot consume a
stale quantized input. Disabled cores, alpha zero, and layers without a
loaded direction take the untouched upstream path.
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager

import torch

from vllm.models.mistral.mistral_large5.nvidia import model as _model
from vllm.models.mistral.mistral_large5.nvidia import wide_residual as _wr
from vllm.models.mistral.mistral_large5.nvidia.model import (
    MistralLarge5ForCausalLM,
    MistralLarge5Model,
)
from vllm.sequence import IntermediateTensors

from .base import SteeredModelMixin, _per_request_enabled

_ACTIVE_CORE = contextvars.ContextVar("ml5_steer_core", default=None)
_current_layer = contextvars.ContextVar("ml5_steer_layer", default=-1)
_inside_wide_reads = contextvars.ContextVar("ml5_inside_wide_reads", default=False)

_orig_wide_reads = _wr.wide_reads
_orig_read_normed = _wr.WideResidualReadout.read_normed
_orig_decoder_forward = _model.MistralLarge5DecoderLayer.forward


def _active_direction(core, layer_idx: int) -> bool:
    """Python dispatch outside tensor math; fixed before graph tracing."""
    return (
        core is not None
        and core.alpha != 0.0
        and layer_idx in core.dirs
    )


def _apply(core, layer_idx: int, value: torch.Tensor) -> torch.Tensor:
    if not _active_direction(core, layer_idx):
        return value
    return core.apply(layer_idx, value)


def _patched_wide_reads(streams, reads, write=None, *, reduce_update=False):
    core = _ACTIVE_CORE.get()
    # A read without a write is the input to the current decoder and sees the
    # preceding decoder's output. Attention/FFN writes belong to this decoder.
    layer_idx = _current_layer.get() - (1 if write is None else 0)
    token = _inside_wide_reads.set(True)
    try:
        if not _active_direction(core, layer_idx):
            return _orig_wide_reads(
                streams, reads, write, reduce_update=reduce_update
            )

        # Opening every linear is deliberate: store_normed=True does not imply
        # an unquantized consumer. Clearing linear makes upstream return plain
        # values; consumer in-kernel quantization sees the projected input.
        opened_reads = tuple(
            read._replace(linear=None, store_normed=True) for read in reads
        )
        new_streams, results = _orig_wide_reads(
            streams, opened_reads, write, reduce_update=reduce_update
        )
    finally:
        _inside_wide_reads.reset(token)

    projected = []
    for normed, _data in results:
        if normed is None:
            raise RuntimeError(
                "ML5 forced-open wide read returned no plain tensor; refusing "
                "to leave its consumer on a stale quantized input"
            )
        steered = core.apply(layer_idx, normed)
        projected.append((steered, steered))
    return new_streams, tuple(projected)


def _patched_read_normed(self, hidden_states, norm):
    out = _orig_read_normed(self, hidden_states, norm)
    # Eager wide_reads already projected each result after its upstream call.
    # Only direct reads (the final readout) enter this branch.
    if _inside_wide_reads.get():
        return out
    return _apply(_ACTIVE_CORE.get(), _current_layer.get(), out)


def _patched_decoder_forward(
    self,
    positions,
    residual_streams,
    block_input=None,
    *,
    sp_residual=False,
):
    token = _current_layer.set(self.layer_idx)
    try:
        return _orig_decoder_forward(
            self,
            positions,
            residual_streams,
            block_input,
            sp_residual=sp_residual,
        )
    finally:
        _current_layer.reset(token)


# Patch both import sites. model.py calls its imported wide_reads directly for
# block_input; WideResidualConnection resolves the wide_residual module global.
_wr.wide_reads = _patched_wide_reads
_model.wide_reads = _patched_wide_reads
_wr.WideResidualReadout.read_normed = _patched_read_normed
_model.MistralLarge5DecoderLayer.forward = _patched_decoder_forward


@contextmanager
def _steering_context(core, final_layer: int):
    core_token = _ACTIVE_CORE.set(core)
    layer_token = _current_layer.set(final_layer)
    try:
        yield
    finally:
        _current_layer.reset(layer_token)
        _ACTIVE_CORE.reset(core_token)


class SteeredMistralLarge5Model(MistralLarge5Model, SteeredModelMixin):
    """Upstream trunk with a scoped core and its compiled wrapper rebound."""

    STEER_HOOK = "wide_residual_read"

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        # The decoder wrapper overrides this value per layer. Retaining the
        # final layer here makes the direct final readout use the final write's
        # direction without keeping decoder state after the call returns.
        with _steering_context(self._steer_core, self.end_layer - 1):
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )


def _rebind_compile_wrapper(owner: MistralLarge5Model) -> None:
    """Recompile the steered forward, not the pre-class-swap stock forward."""
    if getattr(owner, "do_not_compile", True):
        return
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    cleanup = getattr(TorchCompileWithNoGuardsWrapper, "cleanup", None)
    if cleanup is not None:
        cleanup(owner)
    TorchCompileWithNoGuardsWrapper.__init__(
        owner,
        compile_prefix=owner._compile_prefix,
        is_encoder=owner._is_encoder,
    )


def _steer_inner_model(owner: MistralLarge5Model, vllm_config) -> None:
    owner.__class__ = SteeredMistralLarge5Model
    owner._wire_steering(dtype=vllm_config.model_config.dtype)
    _rebind_compile_wrapper(owner)


class SteeredMistralLarge5ForCausalLM(MistralLarge5ForCausalLM):
    """Registry shadow for MistralLarge5ForCausalLM."""

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        if _per_request_enabled():
            raise RuntimeError(
                "per-request controls are not implemented for ML5; unset "
                "WEIGHTLESS_ENABLE_MILESTONE_2"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        _steer_inner_model(self.model, vllm_config)
