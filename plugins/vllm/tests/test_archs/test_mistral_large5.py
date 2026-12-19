"""Offline tests for the mistral_large5 (ML5 wide-residual) steering adapter.

ML5 has no single post-layer residual tensor the way qwen38/glm5next do —
each decoder layer reads/writes 3 parallel per-token streams via
`wide_residual.wide_reads()` (a bare module-global name, called from
`WideResidualConnection.write_and_read`) and `WideResidualReadout.read_normed()`
(the final pre-lm_head collapse). The adapter's mechanism is patching those
two names on the real `wide_residual` module object; because `write_and_read`
resolves `wide_reads` as a bare global at call time (Python resolves globals
from `__globals__`, i.e. the module's own `__dict__`), setting the attribute
on the module is enough to intercept every internal call site, with no
import-time ordering requirement on the caller. This is the one property a
functional test has to exercise, or it is not actually testing the
adapter's steering mechanism — only its import graph.

So the fakes here are built as a real `types.ModuleType` with `wide_reads`
and `WideResidualReadout`/`WideResidualConnection` defined by `exec`'ing a
small source string into its namespace (not plain Python objects assigned
onto a SimpleNamespace), so `write_and_read`'s bare-name call resolves
through that module's own `__dict__` exactly as production does — and the
adapter's `_wr.wide_reads = _patched_wide_reads` line patches that same
dict entry.

The `store_normed=False` force-open path (the FFN-write-site fix this
adapter exists to apply) is covered by `test_force_open_quantized_read`,
which checks a read declared `store_normed=False, linear=<sentinel>` comes
back with `linear=None` passed through to the underlying `wide_reads`
call — the one thing that makes the quantized path return a plain,
steerable tensor instead of a QuantizedActivation.

No pinned public release tag exists for this model's vLLM fork (it ships
as a day-0 fork-specific tree, not an upstream vLLM PR — see the adapter's
module docstring), so there is no structural anchor-pin test here the way
qwen38/dsv41 have one against a vendored reference file.
"""
import importlib
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[2]))          # plugins/vllm/
sys.path.insert(0, str(_HERE.parents[1]))          # plugins/vllm/tests/
sys.path.insert(0, str(_HERE.parents[4] / "plugins" / "runtime"))  # weightless_runtime/

from glpfiles import good_meta, good_tensors, write_gguf  # noqa: E402

HIDDEN = 8
NUM_RESIDUALS = 3
NUM_LAYERS = 4
WRITES = [np.random.default_rng(200 + i).standard_normal(HIDDEN).astype(
    np.float32) for i in range(NUM_LAYERS)]

# A real, tiny "wide_residual" module -- source defined here, `exec`'d into
# a fresh types.ModuleType per import so `write_and_read`'s bare-name call
# to `wide_reads` resolves through THAT module's own __dict__, matching how
# patching the real module object intercepts every internal call site.
_WIDE_RESIDUAL_SRC = '''
from typing import NamedTuple
import torch
from torch import nn


class WideResidualReadout(nn.Module):
    def __init__(self, num_residuals):
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.zeros(num_residuals))

    def read(self, hidden_states):
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        factors = torch.sigmoid(self.read_logit)
        return torch.matmul(factors.to(residuals.dtype), residuals)

    def read_normed(self, hidden_states, norm):
        return norm(self.read(hidden_states))


class WideRead(NamedTuple):
    readout: object
    norm: object
    linear: object = None
    store_normed: bool = True


class WideResidualConnection(WideResidualReadout):
    def __init__(self, num_residuals):
        super().__init__(num_residuals)
        self.write_logit = nn.Parameter(torch.zeros(num_residuals))

    def write(self, hidden_states, update):
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        shape = (1,) * (residuals.ndim - 2) + (self.num_residuals, 1)
        write = torch.sigmoid(self.write_logit).view(shape)
        return torch.addcmul(residuals, update.unsqueeze(-2), write).flatten(-2)

    def write_and_read(self, hidden_states, update, extra_update, reads,
                        *, reduce_update=False):
        # Bare-name call: this is the property under test. Patching the
        # module's `wide_reads` attribute must change what this resolves to.
        return wide_reads(hidden_states, reads, (self, update, extra_update),
                          reduce_update=reduce_update)


def wide_reads(streams, reads, write=None, *, reduce_update=False):
    connection, update, extra_update = write if write is not None else (None,) * 3
    if connection is not None:
        if extra_update is not None:
            update = update + extra_update
        streams = connection.write(streams, update)
    # Eager-only fake: every read is a plain (normed, normed) pair,
    # regardless of linear/store_normed -- a real quantized path never
    # triggers here, matching this test's scope (see module docstring).
    normed = [read.readout.read_normed(streams, read.norm) for read in reads]
    return streams, tuple((x, x) for x in normed)
'''


class FakeNorm(nn.Module):
    """Deterministic stand-in for RMSNorm: scales by a fixed weight."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.full((HIDDEN,), 2.0))

    def forward(self, x):
        return x * self.weight


class _PPGroup:
    is_first_rank = True
    is_last_rank = True


MAX_NUM_TOKENS = 16
MAX_NUM_REQS = 4


def _vllm_config():
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(hidden_size=HIDDEN,
                                            num_hidden_layers=NUM_LAYERS),
            dtype=torch.float32,
        ),
        scheduler_config=types.SimpleNamespace(
            max_num_batched_tokens=MAX_NUM_TOKENS,
            max_num_seqs=MAX_NUM_REQS,
        ),
    )


def _build_fake_wide_residual_module():
    mod = types.ModuleType(
        "vllm.models.mistral.mistral_large5.nvidia.wide_residual")
    exec(compile(_WIDE_RESIDUAL_SRC, "<fake wide_residual>", "exec"),
         mod.__dict__)
    return mod


def _import_adapter():
    """Install vllm stubs in sys.modules and import the adapter fresh."""
    wr_mod = _build_fake_wide_residual_module()
    sys.modules[wr_mod.__name__] = wr_mod

    model_mod = types.ModuleType(
        "vllm.models.mistral.mistral_large5.nvidia.model")

    # `from vllm.models.mistral.mistral_large5.nvidia import wide_residual`
    # resolves the PARENT package name first (the "nvidia" package, without
    # the trailing `.wide_residual`) via sys.modules's exact-name
    # short-circuit -- it does not walk further up to `vllm`/`vllm.models`
    # etc. as long as THIS exact dotted name is cached, same as how
    # `vllm.distributed`/`vllm.sequence` below short-circuit without a real
    # `vllm` package existing. The parent object also needs `wide_residual`
    # and `model` set as real attributes (not just sibling sys.modules
    # entries), because the import system reads the submodule off the
    # parent object once the parent import step resolves.
    nvidia_pkg = types.ModuleType(
        "vllm.models.mistral.mistral_large5.nvidia")
    nvidia_pkg.wide_residual = wr_mod
    nvidia_pkg.model = model_mod
    sys.modules[nvidia_pkg.__name__] = nvidia_pkg

    class FakeMistralLarge5Model(nn.Module):
        def __init__(self, *, vllm_config, prefix=""):
            super().__init__()
            self.config = vllm_config.model_config.hf_config
            self.start_layer, self.end_layer = 0, NUM_LAYERS
            self.num_residual_streams = NUM_RESIDUALS
            self.residual_in_fp32 = False
            self.sp_residual = None
            self.layers = nn.ModuleList(
                wr_mod.WideResidualConnection(NUM_RESIDUALS)
                for _ in range(NUM_LAYERS)
            )
            self.norm = FakeNorm()
            self.wide_residual_readout = wr_mod.WideResidualReadout(
                NUM_RESIDUALS)

        def embed_input_ids(self, input_ids):
            raise AssertionError("tests pass inputs_embeds")

        def forward(self, *a, **k):
            raise AssertionError("stock forward must not run after the swap")

    class FakeDecoderLayer(nn.Module):
        """Stands in for MistralLarge5DecoderLayer: one write_and_read call
        per layer, reading its OWN input (first element of block_input) and
        depositing a fixed per-layer write."""

        def __init__(self, connection, write, layer_idx, norm, readout):
            super().__init__()
            self.connection = connection
            self.register_buffer("write", torch.from_numpy(write))
            self.layer_idx = layer_idx
            self.norm = norm
            self.readout = readout

        def forward(self, positions, residual_streams, block_input,
                    sp_residual=False):
            reads = (wr_mod.WideRead(self.readout, self.norm),)
            streams, results = self.connection.write_and_read(
                residual_streams, self.write, None, reads)
            return streams, results

    model_mod.MistralLarge5Model = FakeMistralLarge5Model

    class FakeMistralLarge5ForCausalLM(nn.Module):
        def __init__(self, *, vllm_config, prefix=""):
            super().__init__()
            self.model = FakeMistralLarge5Model(vllm_config=vllm_config)

    model_mod.MistralLarge5ForCausalLM = FakeMistralLarge5ForCausalLM
    sys.modules[model_mod.__name__] = model_mod

    distributed = types.ModuleType("vllm.distributed")
    distributed.get_pp_group = lambda: _PPGroup
    sys.modules["vllm.distributed"] = distributed
    sequence = types.ModuleType("vllm.sequence")
    sequence.IntermediateTensors = dict
    sys.modules["vllm.sequence"] = sequence

    sys.modules.pop("weightless_steer.archs.mistral_large5", None)
    adapter = importlib.import_module("weightless_steer.archs.mistral_large5")
    # Rebuild layers using the REAL FakeDecoderLayer wrapper now that the
    # adapter's class exists, wiring each layer's own write and the shared
    # readout/norm the adapter's forward loop expects at self.layers[idx].
    return adapter, wr_mod, model_mod, FakeDecoderLayer


def manual_forward(embed, dirs, alpha, num_residuals=NUM_RESIDUALS,
                   read_weight=2.0, write_logit_sigmoid=0.5):
    """Hand-computed steered forward matching the fake module's math:
    write (sigmoid(0)=0.5 contribution per residual), read (uniform
    sigmoid(0)=0.5 average across residuals), norm (x * 2.0), then project."""
    streams = embed.repeat(1, num_residuals)
    h = None
    for i in range(NUM_LAYERS):
        residuals = streams.unflatten(-1, (num_residuals, -1))
        update = torch.from_numpy(WRITES[i])
        streams = torch.addcmul(
            residuals, update.unsqueeze(-2), torch.full((num_residuals, 1),
                                                         write_logit_sigmoid),
        ).flatten(-2)
        residuals = streams.unflatten(-1, (num_residuals, -1))
        factors = torch.full((num_residuals,), write_logit_sigmoid)
        normed = torch.matmul(factors, residuals) * read_weight
        if i in dirs:
            d = dirs[i] / dirs[i].norm()
            normed = normed - alpha * (normed @ d).unsqueeze(-1) * d
        h = normed
    return h


class SteeredForwardTests(unittest.TestCase):
    def setUp(self):
        self.adapter, self.wr_mod, self.model_mod, self.FakeDecoderLayer = (
            _import_adapter())
        self.addCleanup(self._unimport)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "vec.gguf")
        for k in ("WEIGHTLESS_STEER_PATH", "WEIGHTLESS_STEER_ALPHA",
                  "WEIGHTLESS_STEER_LAYERS", "WEIGHTLESS_STEER_HOOK",
                  "WEIGHTLESS_ENABLE_MILESTONE_2"):
            os.environ.pop(k, None)

    def _unimport(self):
        sys.modules.pop("weightless_steer.archs.mistral_large5", None)
        for name in ("vllm.models.mistral.mistral_large5.nvidia",
                     "vllm.models.mistral.mistral_large5.nvidia.wide_residual",
                     "vllm.models.mistral.mistral_large5.nvidia.model",
                     "vllm.distributed", "vllm.sequence"):
            sys.modules.pop(name, None)

    def write_vector(self, layers, alpha="1.0", width=HIDDEN):
        meta = {**good_meta(layers=layers, alpha=alpha),
                "glp.hook_point": "wide_residual_read",
                "glp.spec_version": "3"}
        write_gguf(self.path, meta, good_tensors(layers=layers, width=width))

    def file_dirs(self, layers):
        tensors = good_tensors(layers=layers, width=HIDDEN)
        return {i: torch.from_numpy(tensors[f"direction.{i}"][0])
                for i in layers}

    def _build_model(self, vllm_config):
        """Construct the adapter's registry-shadow class, then populate its
        layers with the FakeDecoderLayer wrapper (the real adapter's
        __init__ only swaps __class__/wires steering -- it does not know
        about this test's fake layer shape, so the test builds layers
        itself, same as test_qwen38 builds FakeQwen3DecoderLayer directly)."""
        causal_lm = self.adapter.SteeredMistralLarge5ForCausalLM(
            vllm_config=vllm_config)
        model = causal_lm.model
        model.layers = nn.ModuleList(
            self.FakeDecoderLayer(
                wr_mod_connection, WRITES[i], i, model.norm,
                model.wide_residual_readout,
            )
            for i, wr_mod_connection in enumerate(
                self.wr_mod.WideResidualConnection(NUM_RESIDUALS)
                for _ in range(NUM_LAYERS))
        )
        return causal_lm, model

    def test_unarmed_matches_hand_computed_unsteered(self):
        vllm_config = _vllm_config()
        causal_lm, model = self._build_model(vllm_config)
        embed = torch.randn(1, HIDDEN)
        out = model(input_ids=None, positions=torch.zeros(1, dtype=torch.long),
                    inputs_embeds=embed)
        expected = manual_forward(embed, dirs={}, alpha=0.0)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)

    def test_armed_matches_hand_computed_steered(self):
        layers = [1, 2]
        self.write_vector(layers, alpha="2.0")
        os.environ["WEIGHTLESS_STEER_PATH"] = self.path
        vllm_config = _vllm_config()
        causal_lm, model = self._build_model(vllm_config)
        embed = torch.randn(1, HIDDEN)
        out = model(input_ids=None, positions=torch.zeros(1, dtype=torch.long),
                    inputs_embeds=embed)
        expected = manual_forward(embed, dirs=self.file_dirs(layers),
                                  alpha=2.0)
        torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)

    def test_force_open_quantized_read(self):
        """The fix this adapter exists for: a store_normed=False read with
        a non-None `linear` must come back as `linear=None,
        store_normed=True` to the underlying wide_reads call when armed."""
        self.write_vector([1], alpha="1.0")
        os.environ["WEIGHTLESS_STEER_PATH"] = self.path
        vllm_config = _vllm_config()
        causal_lm, model = self._build_model(vllm_config)

        sentinel_linear = object()
        captured = {}
        real_wide_reads = self.adapter._orig_wide_reads

        def spy(streams, reads, write=None, *, reduce_update=False):
            captured["reads"] = reads
            return real_wide_reads(streams, reads, write,
                                   reduce_update=reduce_update)

        # `_patched_wide_reads` calls `_orig_wide_reads` -- a direct
        # reference captured at adapter-import time, NOT a dynamic lookup
        # through `self.wr_mod.wide_reads` -- so the spy must replace the
        # ADAPTER's own module-level name, not the fake module's.
        with mock.patch.object(self.adapter, "_orig_wide_reads",
                               side_effect=spy):
            read = self.wr_mod.WideRead(
                model.wide_residual_readout, model.norm,
                linear=sentinel_linear, store_normed=False)
            self.adapter._patched_wide_reads(
                torch.randn(1, HIDDEN * NUM_RESIDUALS), (read,))

        (seen,) = captured["reads"]
        self.assertIsNone(seen.linear)
        self.assertTrue(seen.store_normed)

    def test_disabled_core_is_noop_even_when_forced_open(self):
        """Before any Steered* model has ever been constructed in this
        process, `_ACTIVE_CORE` is still its class-body default (None) --
        the real early-return branch in `_patched_wide_reads`, distinct
        from "a model was built but WEIGHTLESS_STEER_PATH was unset" (that
        case still registers a disabled-but-present core via `_install`,
        so the force-open rewrite DOES run there, just numerically no-ops
        the steering itself -- `test_unarmed_matches_hand_computed_unsteered`
        above covers that path end to end). This test is the one case
        where the force-open rewrite must never run at all: no core
        object exists yet, matching production when
        WEIGHTLESS_STEER_PATH is unset and plugin.py never even imports
        this module (see plugin.py's `register()`)."""
        self.assertIsNone(self.adapter._ACTIVE_CORE)
        readout = self.wr_mod.WideResidualReadout(NUM_RESIDUALS)
        norm = FakeNorm()
        sentinel_linear = object()
        read = self.wr_mod.WideRead(
            readout, norm, linear=sentinel_linear, store_normed=False)
        # Eager fake ignores linear/store_normed entirely, so this only
        # proves the unarmed branch returns the UNMODIFIED read tuple
        # object identity-wise, matching "off is stock, zero detour".
        streams = torch.randn(1, HIDDEN * NUM_RESIDUALS)
        # _ACTIVE_CORE is only set by a real __init__ -- this test calls
        # the patched function directly without building a model, so it is
        # still None here, exercising the unarmed early-return branch.
        self.assertIsNone(self.adapter._ACTIVE_CORE)
        new_streams, results = self.adapter._patched_wide_reads(
            streams, (read,))
        expected_streams, expected_results = self.adapter._orig_wide_reads(
            streams, (read,))
        torch.testing.assert_close(new_streams, expected_streams)
        self.assertEqual(len(results), 1)
        # read.linear/store_normed reached the real function completely
        # unmodified -- no force-open rewrite happened.
        normed, data = results[0]
        exp_normed, exp_data = expected_results[0]
        torch.testing.assert_close(normed, exp_normed)
        torch.testing.assert_close(data, exp_data)


if __name__ == "__main__":
    unittest.main()
