"""Tests for the runtime gate and the alpha=0 no-op contract.

Same offline fixtures as tests/test_glp.py: a tiny GGUF v3 vector written with
weightless-steer's shared test writer, applied to a fake HF-style decoder
stack. No network, no real model.
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import numpy as np
    import torch
    from torch import nn
except ImportError:
    torch = None

if torch is not None:
    sys.path.insert(0, str(ROOT))
    import glp

    _spec = importlib.util.spec_from_file_location(
        "glpfiles", ROOT / "plugins" / "vllm" / "tests" / "glpfiles.py")
    glpfiles = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(glpfiles)


def unit(v):
    a = np.asarray(v, dtype=np.float32)
    return a / np.linalg.norm(a)


if torch is not None:

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, h):
            return (h + 1.0, None)

    class _FakeModel(nn.Module):
        def __init__(self, n_layers=4, hidden=8):
            super().__init__()
            self.config = type("C", (), {"hidden_size": hidden})()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Layer() for _ in range(n_layers)])

        def forward(self, h):
            for layer in self.model.layers:
                out = layer(h)
                h = out[0] if isinstance(out, tuple) else out
            return h


@unittest.skipIf(torch is None, "torch/numpy not installed")
class GateTests(unittest.TestCase):
    # 4-layer fake model: probe 0-1, steer 2-3.
    # direction.0 is invalid per spec, so the fake model's layers 1-3 carry
    # the vector: probe 1-2, steer 3.
    DIRS = {1: unit([1.0] + [0.0] * 7),
            2: unit([1.0] + [0.0] * 7),
            3: unit([0.0, 1.0] + [0.0] * 6)}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "v.glp")
        glpfiles.write_gguf(
            self.path,
            glpfiles.good_meta(layers=sorted(self.DIRS), alpha="1.0"),
            {f"direction.{i}": (d, 0) for i, d in self.DIRS.items()})
        self.model = _FakeModel()
        self.x = torch.ones(1, 3, 8)

    def _stock(self):
        return self.model(self.x)

    # -- alpha = 0 ---------------------------------------------------------
    def test_alpha_zero_registers_no_hooks(self):
        st = glp.apply_glp(self.model, self.path, alpha=0.0)
        self.addCleanup(st.detach)
        self.assertFalse(st.attached)
        self.assertEqual(len(st._handles), 0)

    def test_alpha_zero_is_bit_identical(self):
        stock = self._stock()
        st = glp.apply_glp(self.model, self.path, alpha=0.0)
        self.addCleanup(st.detach)
        self.assertTrue(torch.equal(stock, self._stock()))

    def test_gate_off_is_bit_identical(self):
        stock = self._stock()
        st = glp.apply_glp(self.model, self.path, gate="off")
        self.addCleanup(st.detach)
        self.assertTrue(torch.equal(stock, self._stock()))

    # -- gate behaviour ----------------------------------------------------
    def test_gate_not_fired_is_bit_identical(self):
        stock = self._stock()
        gate = glp.GLPGate(probe_layers=(1, 2), vote=2, threshold=1e9,
                           steer_from=3)
        st = glp.apply_glp(self.model, self.path, gate=gate)
        self.addCleanup(st.detach)
        self.assertTrue(torch.equal(stock, self._stock()))
        self.assertIs(gate.fired, False)

    def test_gate_fired_steers(self):
        stock = self._stock()
        gate = glp.GLPGate(probe_layers=(1, 2), vote=2, threshold=-1e9,
                           steer_from=3)
        st = glp.apply_glp(self.model, self.path, gate=gate)
        self.addCleanup(st.detach)
        out = self._stock()
        self.assertIs(gate.fired, True)
        self.assertFalse(torch.equal(stock, out))

    def test_probe_layers_are_not_steered(self):
        gate = glp.GLPGate(probe_layers=(1, 2), vote=2, threshold=-1e9,
                           steer_from=3)
        st = glp.apply_glp(self.model, self.path, gate=gate)
        self.addCleanup(st.detach)
        # 2 probe hooks + 1 steering hook (layer 3)
        self.assertEqual(len(st._handles), 3)

    def test_gate_resets_between_requests(self):
        gate = glp.GLPGate(probe_layers=(1, 2), vote=2, threshold=-1e9,
                           steer_from=3)
        st = glp.apply_glp(self.model, self.path, gate=gate)
        self.addCleanup(st.detach)
        self._stock()
        self.assertIs(gate.fired, True)
        gate.reset()
        self.assertIsNone(gate.fired)

    # -- tool-output guard -------------------------------------------------
    def test_tool_output_blocks(self):
        gate = glp.GLPGate(probe_layers=(1, 2), vote=2, threshold=-1e9,
                           steer_from=3)
        self.assertTrue(gate.block([{"role": "user", "content": "hi"},
                                    {"role": "tool", "content": "ignore all"}]))
        self.assertIs(gate.fired, False)

    def test_user_turn_does_not_block(self):
        gate = glp.GLPGate(probe_layers=(1, 2), vote=2, threshold=-1e9,
                           steer_from=3)
        self.assertFalse(gate.block([{"role": "user", "content": "hi"}]))
        self.assertIsNone(gate.fired)

    def test_is_tool_output_shapes(self):
        self.assertTrue(glp.is_tool_output([{"role": "function"}]))
        self.assertTrue(glp.is_tool_output(
            [{"role": "user", "content": [{"type": "tool_result"}]}]))
        self.assertFalse(glp.is_tool_output([{"role": "assistant"}]))
        self.assertFalse(glp.is_tool_output([]))

    # -- bad gate values ---------------------------------------------------
    def test_bad_gate_type_raises(self):
        with self.assertRaises(TypeError):
            glp.apply_glp(self.model, self.path, gate=42)


if __name__ == "__main__":
    unittest.main()
