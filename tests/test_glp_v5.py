"""Table-driven conformance tests for the GLP v5 reference reader/applier.

The cases use the shared synthetic GGUF writer from plugins/vllm/tests, so the
bytes exercised here are the same container the canonical reader parses.  This
file deliberately tests both sides of the contract:

* reader: accepted v5 shapes, and fail-closed cases that must not silently fall
  back to v4 math;
* applier: the exact set/basis/gate/alpha arithmetic on a tiny decoder stack.
"""
import importlib.util
import math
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
    np = None
    torch = None

if torch is not None:
    sys.path.insert(0, str(ROOT))
    import glp

    _spec = importlib.util.spec_from_file_location(
        "glpfiles", ROOT / "plugins" / "vllm" / "tests" / "glpfiles.py")
    glpfiles = importlib.util.module_from_spec(_spec)
    sys.modules["glpfiles"] = glpfiles
    _spec.loader.exec_module(glpfiles)


def _meta(mode, layers, **overrides):
    m = glpfiles.good_meta(layers=layers, alpha="1.0")
    m.update({
        "glp.mode": mode,
        "glp.spec_version": "5",
        "glp.alpha_default": "1.0",
        "glp.layer_ids_zero_based": ",".join(str(x) for x in layers),
    })
    m.update(overrides)
    return {k: (v if isinstance(v, str) else str(v))
            for k, v in m.items()}


def _set_tensors(layer, pos, neg):
    return {
        f"target.pos.{layer}": (np.asarray([pos], dtype=np.float32), 0),
        f"target.neg.{layer}": (np.asarray([neg], dtype=np.float32), 0),
    }


def _basis_tensors(layer, q, pos, neg, mix=None, v=None):
    t = {}
    for j, row in enumerate(q):
        t[f"basis.Q.{layer}.{j}"] = (np.asarray(row, dtype=np.float32), 0)
    t[f"basis.target.pos.{layer}"] = (np.asarray(pos, dtype=np.float32), 0)
    t[f"basis.target.neg.{layer}"] = (np.asarray(neg, dtype=np.float32), 0)
    if mix is not None:
        t[f"basis.mix.{layer}"] = (np.asarray(mix, dtype=np.float32), 0)
    if v is not None:
        t[f"basis.V.{layer}"] = (np.asarray(v, dtype=np.float32).reshape(-1), 0)
    return t


def _gate_tensors(layer, rows, biases):
    t = {}
    for j, row in enumerate(rows):
        t[f"gate.w.{layer}.{j}"] = (np.asarray(row, dtype=np.float32), 0)
        t[f"gate.b.{layer}.{j}"] = (
            np.asarray([biases[j]], dtype=np.float32), 0)
    return t


class _Layer(nn.Module):
    def forward(self, h):
        return h


class _FakeModel(nn.Module):
    def __init__(self, hidden=3, n_layers=2):
        super().__init__()
        self.config = type("C", (), {"hidden_size": hidden})()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Layer() for _ in range(n_layers)])

    def forward(self, h):
        for layer in self.model.layers:
            h = layer(h)
        return h


@unittest.skipIf(torch is None, "torch/numpy not installed")
class V5ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, meta, tensors):
        p = os.path.join(self.tmp.name, "v.glp")
        glpfiles.write_gguf(p, meta, tensors)
        return p

    def test_set_loads_structured_vector(self):
        p = self.write(
            _meta("set", [0], **{"glp.rank": 1}),
            {"direction.0": (np.asarray([1.0, 0.0], dtype=np.float32), 0),
             **_set_tensors(0, 3.0, -1.0)})
        v = glp.load_vector(p)
        self.assertEqual(v.mode, "set")
        self.assertEqual(v.rank, 1)
        self.assertEqual(tuple(v.directions[0].shape), (1, 2))
        self.assertAlmostEqual(float(v.targets_pos[0][0]), 3.0)
        self.assertAlmostEqual(float(v.targets_neg[0][0]), -1.0)

    def test_basis_loads_q_v_mix_targets(self):
        p = self.write(
            _meta("basis", [0], **{"glp.rank": 2,
                                   "glp.orthonormal": "true"}),
            _basis_tensors(0, [[1, 0, 0], [0, 1, 0]], [3, -1], [0, 0],
                           mix=[1, 0], v=[[1, 0], [0, 1]]))
        v = glp.load_vector(p)
        self.assertEqual(v.mode, "basis")
        self.assertEqual(v.rank, 2)
        self.assertEqual(tuple(v.basis_v[0].shape), (2, 2))
        self.assertEqual(tuple(v.basis_mix[0].shape), (2,))

    def test_rank2_gate_bias_is_a_vector(self):
        meta = _meta("basis", [0], **{
            "glp.rank": 2, "glp.orthonormal": "true",
            "glp.gate": "linear", "glp.gate.activation": "sigmoid"})
        t = _basis_tensors(0, [[1, 0, 0], [0, 1, 0]], [3, -1], [0, 0])
        t.update(_gate_tensors(0, [[1, 0, 0], [0, 1, 0]], [0.0, 0.0]))
        v = glp.load_vector(self.write(meta, t))
        self.assertEqual(tuple(v.gate_b[0].shape), (2,))

    def test_reader_fail_closed_table(self):
        base = _meta("set", [0])
        t = {"direction.0": (np.asarray([1.0, 0.0], dtype=np.float32), 0),
             **_set_tensors(0, 3.0, -1.0)}
        cases = [
            ("v4_cannot_carry_v5", {"glp.spec_version": "4"}, t,
             "spec_version 5"),
            ("set_missing_target", {}, {
                "direction.0": t["direction.0"]}, "target"),
            ("set_forbids_dir_scales", {"glp.dir_scales": "1.0"}, t,
             "dir_scales"),
            ("bad_gate", {"glp.gate": "hard"}, t, "glp.gate"),
            ("gate_activation_without_gate", {
                "glp.gate.activation": "identity"}, t,
             "gate.activation"),
            ("wrong_rank", {"glp.rank": "2"}, t, "glp.rank"),
            ("nan_target", {
                "glp.mode": "set"}, {
                "direction.0": t["direction.0"],
                "target.pos.0": (np.asarray([math.nan], dtype=np.float32), 0),
                "target.neg.0": (np.asarray([-1.0], dtype=np.float32), 0)},
             "finite"),
        ]
        for name, over, tensors, needle in cases:
            with self.subTest(name=name):
                p = self.write({**base, **over}, tensors)
                with self.assertRaisesRegex(ValueError, needle):
                    glp.load_vector(p)

    def test_basis_fail_closed_table(self):
        base = _meta("basis", [0], **{"glp.rank": 2,
                                     "glp.orthonormal": "true"})
        good = _basis_tensors(0, [[1, 0, 0], [0, 1, 0]], [3, -1], [0, 0])
        cases = [
            ("non_orthonormal", {
                "basis.Q.0.1": (np.asarray([1, 0, 0],
                                           dtype=np.float32), 0)},
             "orthonormal"),
            ("bad_v", {
                "basis.V.0": (np.asarray([1, 1, 1, 1],
                                         dtype=np.float32), 0)},
             "cond_inf"),
            ("bad_mix", {
                "basis.mix.0": (np.asarray([1.2, 0], dtype=np.float32), 0)},
             "mix"),
            ("direction_in_basis", {
                "direction.0": (np.asarray([1, 0, 0],
                                           dtype=np.float32), 0)},
             "basis must use basis.Q"),
        ]
        for name, extra, needle in cases:
            with self.subTest(name=name):
                p = self.write(base, {**good, **extra})
                with self.assertRaisesRegex(ValueError, needle):
                    glp.load_vector(p)


@unittest.skipIf(torch is None, "torch/numpy not installed")
class V5ApplyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = _FakeModel(hidden=3)

    def write(self, meta, tensors):
        p = os.path.join(self.tmp.name, "v.glp")
        glpfiles.write_gguf(p, meta, tensors)
        return p

    def run_arm(self, meta, tensors, h, alpha=None):
        p = self.write(meta, tensors)
        with glp.apply_glp(self.model, p, alpha=alpha) as st:
            self.assertTrue(st.attached)
            return self.model(torch.tensor([h], dtype=torch.float32))[0]

    def test_set_alpha_table(self):
        tensors = {
            "direction.0": (np.asarray([1.0, 0.0, 0.0], dtype=np.float32), 0),
            **_set_tensors(0, 3.0, -1.0),
        }
        meta = _meta("set", [0])
        for alpha, expected in [(1.0, [3.0, 1.0, 3.0]),
                                (0.0, [1.0, 1.0, 3.0]),
                                (-1.0, [-1.0, 1.0, 3.0])]:
            with self.subTest(alpha=alpha):
                got = self.run_arm(meta, tensors, [2.0, 1.0, 3.0], alpha)
                self.assertTrue(torch.allclose(
                    got, torch.tensor(expected), atol=1e-5),
                    f"{alpha}: {got}")

    def test_set_idempotent(self):
        tensors = {
            "direction.0": (np.asarray([1.0, 0.0, 0.0], dtype=np.float32), 0),
            **_set_tensors(0, 3.0, -1.0),
        }
        meta = _meta("set", [0])
        first = self.run_arm(meta, tensors, [2.0, 1.0, 3.0], 1.0)
        p = self.write(meta, tensors)
        with glp.apply_glp(self.model, p, alpha=1.0):
            second = self.model(first.unsqueeze(0))[0]
        self.assertTrue(torch.allclose(first, second, atol=1e-5))

    def test_rank2_gate_applies_without_broadcast_error(self):
        meta = _meta("basis", [0], **{
            "glp.rank": 2, "glp.orthonormal": "true",
            "glp.gate": "linear", "glp.gate.activation": "sigmoid"})
        t = _basis_tensors(0, [[1, 0, 0], [0, 1, 0]],
                           [3, -1], [0, 0], mix=[1, 0])
        t.update(_gate_tensors(0, [[1, 0, 0], [0, 1, 0]], [0.0, 0.0]))
        got = self.run_arm(meta, t, [1.0, 2.0, 3.0], 1.0)
        self.assertTrue(torch.isfinite(got).all())

    def test_basis_mix_table(self):
        meta = _meta("basis", [0], **{"glp.rank": 2,
                                     "glp.orthonormal": "true"})
        for mix, expected in [([1, 0], [3.0, 2.0, 3.0]),
                              ([1, 1], [3.0, -1.0, 3.0])]:
            with self.subTest(mix=mix):
                t = _basis_tensors(0, [[1, 0, 0], [0, 1, 0]],
                                   [3, -1], [0, 0], mix=mix)
                got = self.run_arm(meta, t, [1.0, 2.0, 3.0], 1.0)
                self.assertTrue(torch.allclose(
                    got, torch.tensor(expected), atol=1e-5),
                    f"{mix}: {got}")

    def test_linear_gate_table(self):
        meta = _meta("set", [0], **{"glp.gate": "linear",
                                    "glp.gate.activation": "identity"})
        t = {
            "direction.0": (np.asarray([1.0, 0.0, 0.0], dtype=np.float32), 0),
            **_set_tensors(0, 3.0, -1.0),
            "gate.w.0.0": (np.asarray([1.0, 0.0, 0.0],
                                      dtype=np.float32), 0),
            "gate.b.0.0": (np.asarray([0.0], dtype=np.float32), 0),
        }
        for h, expected in [([2.0, 1.0, 3.0], [3.0, 1.0, 3.0]),
                            ([0.5, 1.0, 3.0], [1.75, 1.0, 3.0])]:
            with self.subTest(h=h):
                got = self.run_arm(meta, t, h, 1.0)
                self.assertTrue(torch.allclose(
                    got, torch.tensor(expected), atol=1e-5),
                    f"{h}: {got}")

    def test_enabled_false_is_bit_identical(self):
        meta = _meta("set", [0], **{"glp.enabled": "false"})
        t = {
            "direction.0": (np.asarray([1.0, 0.0, 0.0], dtype=np.float32), 0),
            **_set_tensors(0, 3.0, -1.0),
        }
        p = self.write(meta, t)
        with glp.apply_glp(self.model, p, alpha=1.0) as st:
            self.assertFalse(st.attached)
            got = self.model(torch.tensor([[2.0, 1.0, 3.0]]))[0]
        self.assertTrue(torch.equal(got, torch.tensor([2.0, 1.0, 3.0])))

    def test_alpha_zero_set_is_midpoint_not_noop(self):
        meta = _meta("set", [0])
        t = {
            "direction.0": (np.asarray([1.0, 0.0, 0.0], dtype=np.float32), 0),
            **_set_tensors(0, 3.0, -1.0),
        }
        got = self.run_arm(meta, t, [2.0, 1.0, 3.0], 0.0)
        self.assertTrue(torch.allclose(got, torch.tensor([1.0, 1.0, 3.0]),
                                       atol=1e-5))


@unittest.skipIf(torch is None, "torch/numpy not installed")
class V7ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = _FakeModel(hidden=3)

    def write(self, meta, tensors):
        p = os.path.join(self.tmp.name, "v7.glp")
        glpfiles.write_gguf(p, meta, tensors)
        return p

    def test_v7_basis_loads_and_applies(self):
        meta = _meta("basis", [0], **{
            "glp.spec_version": "7", "glp.rank": 2,
            "glp.orthonormal": "true"})
        tensors = _basis_tensors(
            0, [[1, 0, 0], [0, 1, 0]], [3, -1], [0, 0], mix=[1, 0])
        p = self.write(meta, tensors)
        vec = glp.load_vector(p)
        self.assertEqual(vec.version, 7)
        with glp.apply_glp(self.model, p, alpha=1.0):
            got = self.model(torch.tensor([[1.0, 2.0, 3.0]]))[0]
        self.assertTrue(torch.allclose(
            got, torch.tensor([3.0, 2.0, 3.0]), atol=1e-5), f"{got}")

    def test_v7_rejects_v5_file_gate(self):
        meta = _meta("set", [0], **{
            "glp.spec_version": "7", "glp.gate": "linear",
            "glp.gate.activation": "sigmoid"})
        tensors = {
            "direction.0": (np.asarray([1.0, 0.0, 0.0], dtype=np.float32), 0),
            **_set_tensors(0, 3.0, -1.0),
            "gate.w.0.0": (np.asarray([1.0, 0.0, 0.0],
                                      dtype=np.float32), 0),
            "gate.b.0.0": (np.asarray([0.0], dtype=np.float32), 0),
        }
        with self.assertRaisesRegex(ValueError, "v5 gate tensors"):
            glp.load_vector(self.write(meta, tensors))

    def test_v6_cannot_carry_set(self):
        meta = _meta("set", [0], **{"glp.spec_version": "6"})
        tensors = {
            "direction.0": (np.asarray([1.0, 0.0, 0.0], dtype=np.float32), 0),
            **_set_tensors(0, 3.0, -1.0),
        }
        with self.assertRaisesRegex(ValueError, "5 or 7"):
            glp.load_vector(self.write(meta, tensors))

    def test_v7_requires_set_or_basis(self):
        meta = _meta("add", [0], **{"glp.spec_version": "7"})
        tensors = {
            "direction.0": (np.asarray([1.0, 0.0, 0.0], dtype=np.float32), 0),
        }
        with self.assertRaisesRegex(ValueError, "set or basis"):
            glp.load_vector(self.write(meta, tensors))

    def test_v7_rejects_unimplemented_v6_controls(self):
        meta = _meta("set", [0], **{
            "glp.spec_version": "7", "glp.apply_scope": "decode_only"})
        tensors = {
            "direction.0": (np.asarray([1.0, 0.0, 0.0], dtype=np.float32), 0),
            **_set_tensors(0, 3.0, -1.0),
        }
        with self.assertRaisesRegex(ValueError, "v6"):
            glp.load_vector(self.write(meta, tensors))


if __name__ == "__main__":
    unittest.main()
