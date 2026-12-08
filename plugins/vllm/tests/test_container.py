"""Offline tests for the GLP container reader: the spec gates.

Synthetic GGUF files, no GPU, no vllm. Port of the GgufGateTests in
tests/test_nemotron35_hotfix.py to the plugin's container module — same
gates, now against the one shared copy of the loader.
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from weightless_steer import container  # noqa: E402
from glpfiles import good_meta, good_tensors, write_gguf  # noqa: E402

# Hermetic env: an ambient WEIGHTLESS_STEER_* pin must not make unrelated
# gate tests fail closed (nor let a test's pin leak into the next).
_SAVED_ENV = {}


def setUpModule():
    for key in ("WEIGHTLESS_STEER_PATH", "WEIGHTLESS_STEER_SHA256"):
        _SAVED_ENV[key] = os.environ.pop(key, None)


def tearDownModule():
    for key, val in _SAVED_ENV.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val


class GgufGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "vec.gguf")

    def load(self, meta, tensors=None, **kw):
        write_gguf(self.path, meta,
                   good_tensors() if tensors is None else tensors)
        return container.load_control_vector(self.path, **kw)

    def test_valid_vector_loads(self):
        meta, out = self.load(good_meta())
        self.assertEqual(sorted(out), [1, 2, 3])
        self.assertEqual(out[1].numel(), 8)
        self.assertEqual(out[1].dtype, torch.float32)
        self.assertEqual(meta["glp.mode"], "project")

    def test_layer_ids_crosscheck_is_informational_when_consistent(self):
        meta = good_meta()
        del meta["glp.layer_ids_zero_based"]
        self.assertEqual(sorted(self.load(meta)[1]), [1, 2, 3])

    def test_missing_mode_is_fatal(self):
        meta = good_meta()
        del meta["glp.mode"]
        with self.assertRaisesRegex(ValueError, "glp.mode"):
            self.load(meta)

    def test_additive_mode_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "glp.mode='add'"):
            self.load({**good_meta(), "glp.mode": "add"})

    def test_unknown_mode_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "glp.mode"):
            self.load({**good_meta(), "glp.mode": "multiply"})

    def test_wrong_hook_point_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "glp.hook_point"):
            self.load({**good_meta(),
                       "glp.hook_point": "ffn_out_pre_residual"})

    def test_missing_hook_point_is_fatal(self):
        meta = good_meta()
        del meta["glp.hook_point"]
        with self.assertRaisesRegex(ValueError, "glp.hook_point"):
            self.load(meta)

    def test_hook_argument_is_enforced(self):
        # A reader applying at another site must refuse this vector.
        with self.assertRaisesRegex(ValueError, "glp.hook_point"):
            self.load(good_meta(), hook="ffn_out_pre_residual")

    def test_hc_fold_hook_under_version_2_is_fatal(self):
        # An hc fold site marked below spec_version 3 must be refused even by
        # a reader that implements the hook (GLP.md, "Multi-copy streams and
        # the fold site").
        meta = {**good_meta(), "glp.hook_point": "hc_fold_pre_engram"}
        with self.assertRaisesRegex(ValueError, "spec_version 3"):
            self.load(meta, hook="hc_fold_pre_engram")

    def test_transferred_vector_warns_but_loads(self):
        meta = {**good_meta(), "glp.derived_at": "ffn_out_pre_residual"}
        with self.assertLogs("weightless_steer.container", level="WARNING"):
            self.assertEqual(sorted(self.load(meta)[1]), [1, 2, 3])

    def test_direction_zero_is_rejected(self):
        tensors = good_tensors()
        tensors["direction.0"] = (np.zeros(8, dtype=np.float32), 0)
        with self.assertRaisesRegex(ValueError, "direction.0"):
            self.load(good_meta(), tensors)

    def test_layer_ids_mismatch_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "layer_ids_zero_based"):
            self.load({**good_meta(), "glp.layer_ids_zero_based": "0,1,2"})

    def test_non_f32_tensor_is_fatal(self):
        tensors = good_tensors()
        tensors["direction.2"] = (tensors["direction.2"][0], 1)
        with self.assertRaisesRegex(ValueError, "not F32"):
            self.load(good_meta(), tensors)

    def test_malformed_tensor_name_is_fatal(self):
        tensors = good_tensors()
        tensors["direction.x"] = (np.zeros(8, dtype=np.float32), 0)
        with self.assertRaisesRegex(ValueError, "malformed tensor name"):
            self.load(good_meta(), tensors)

    def test_not_a_gguf_is_fatal(self):
        with open(self.path, "wb") as f:
            f.write(b"NOPE" + b"\0" * 64)
        with self.assertRaisesRegex(ValueError, "not a GGUF"):
            container.load_control_vector(self.path)

    def test_no_direction_tensors_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "no direction"):
            self.load(good_meta(), {})


def _e(i, width=8):
    v = np.zeros(width, dtype=np.float32)
    v[i] = 1.0
    return v


def rank2_meta(layers=(1, 2), **overrides):
    m = good_meta(layers=layers)
    m.update({"glp.spec_version": "2", "glp.rank": "2",
              "glp.orthonormal": "true", "glp.dir_scales": "1.0,0.5"})
    m.update(overrides)
    return m


def rank2_tensors(layers=(1, 2), j1=None):
    t = {}
    for i in layers:
        t[f"direction.{i}"] = (_e(0), 0)
        t[f"direction.{i}.1"] = ((_e(1) if j1 is None else j1), 0)
    return t


class Rank2GateTests(unittest.TestCase):
    """The rank-k (subspace) gates: version, contiguity, rank, orthonormal."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "vec.gguf")

    def load(self, meta, tensors):
        write_gguf(self.path, meta, tensors)
        return container.load_control_vector(self.path)

    def test_rank2_loads_stacked(self):
        meta, out = self.load(rank2_meta(), rank2_tensors())
        self.assertEqual(tuple(out[1].shape), (2, 8))
        self.assertEqual(out[1].dtype, torch.float32)
        self.assertTrue(torch.allclose(out[1][0], torch.from_numpy(_e(0))))
        self.assertTrue(torch.allclose(out[1][1], torch.from_numpy(_e(1))))

    def test_rank1_still_loads_1d(self):
        _, out = self.load(good_meta(), good_tensors())
        self.assertEqual(out[1].dim(), 1)

    def test_unimplemented_spec_version_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "spec_version"):
            self.load(rank2_meta(**{"glp.spec_version": "4"}),
                      rank2_tensors())

    def test_spec_version_3_loads(self):
        meta, _ = self.load(rank2_meta(**{"glp.spec_version": "3"}),
                            rank2_tensors())
        self.assertEqual(meta["glp.spec_version"], "3")

    def test_rank2_under_version_1_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "spec_version 2"):
            self.load(rank2_meta(**{"glp.spec_version": "1"}),
                      rank2_tensors())

    def test_scale_keys_under_version_1_are_fatal(self):
        meta = {**good_meta(), "glp.dir_scales": "1.0"}
        with self.assertRaisesRegex(ValueError, "spec_version 2"):
            self.load(meta, good_tensors())

    def test_missing_direction_is_fatal(self):
        tensors = rank2_tensors()
        del tensors["direction.2.1"]
        with self.assertRaisesRegex(ValueError, "direction count"):
            self.load(rank2_meta(), tensors)

    def test_non_contiguous_indices_are_fatal(self):
        tensors = rank2_tensors()
        tensors["direction.1.2"] = tensors.pop("direction.1.1")
        with self.assertRaisesRegex(ValueError, "0..k-1"):
            self.load(rank2_meta(), tensors)

    def test_rank_mismatch_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "glp.rank declares"):
            self.load(rank2_meta(**{"glp.rank": "3"}), rank2_tensors())

    def test_orthonormal_claim_is_required(self):
        meta = rank2_meta()
        del meta["glp.orthonormal"]
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            self.load(meta, rank2_tensors())

    def test_non_orthonormal_basis_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "not orthonormal"):
            self.load(rank2_meta(), rank2_tensors(j1=_e(0)))


class IdentityPinTests(unittest.TestCase):
    """Boot-time vector identity: the file hash is checked against the lane's
    pin (WEIGHTLESS_STEER_SHA256) and a declared glp.content_sha256 must
    recompute from the tensor bytes. A swapped or corrupted vector must fail
    the load, not steer silently."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "vec.gguf")
        # Every test that sets a pin must lose it again — even when the key
        # was absent on entry (an unconditional restore, not a conditional).
        for key in ("WEIGHTLESS_STEER_PATH", "WEIGHTLESS_STEER_SHA256"):
            self.addCleanup(os.environ.pop, key, None)

    def test_content_sha256_is_canonical(self):
        # Must match captain-vector's write/validate construction: fp32
        # bytes in (layer, direction-index) order. Fixtures carry
        # (array, ggml_type) pairs; the reader's dict is name -> array.
        import hashlib

        tensors = {k: v[0] for k, v in good_tensors().items()}
        h = hashlib.sha256()
        for key in sorted((int(n.split(".")[1]) for n in tensors)):
            h.update(tensors[f"direction.{key}"].tobytes())
        self.assertEqual(container.content_sha256(tensors), h.hexdigest())

    def test_declared_content_sha256_match_loads(self):
        arrays = {k: v[0] for k, v in good_tensors().items()}
        meta = {**good_meta(), "glp.content_sha256":
                container.content_sha256(arrays)}
        write_gguf(self.path, meta, good_tensors())
        self.assertEqual(
            sorted(container.load_control_vector(self.path)[1]), [1, 2, 3])

    def test_declared_content_sha256_mismatch_is_fatal(self):
        meta = {**good_meta(), "glp.content_sha256": "0" * 64}
        write_gguf(self.path, meta, good_tensors())
        with self.assertRaisesRegex(ValueError, "glp.content_sha256"):
            container.load_control_vector(self.path)

    def test_sha_pin_mismatch_is_fatal(self):
        write_gguf(self.path, good_meta(), good_tensors())
        os.environ["WEIGHTLESS_STEER_SHA256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "WEIGHTLESS_STEER_SHA256"):
            container.load_control_vector(self.path)

    def test_sha_pin_match_loads(self):
        write_gguf(self.path, good_meta(), good_tensors())
        os.environ["WEIGHTLESS_STEER_SHA256"] = container.file_sha256(self.path)
        self.assertEqual(
            sorted(container.load_control_vector(self.path)[1]), [1, 2, 3])

    def test_boot_line_carries_sha256(self):
        from weightless_steer.core import SteeringCore

        write_gguf(self.path, good_meta(), good_tensors())
        os.environ["WEIGHTLESS_STEER_PATH"] = self.path
        os.environ["WEIGHTLESS_STEER_SHA256"] = container.file_sha256(self.path)
        with self.assertLogs("weightless_steer.core", level="INFO") as logs:
            core = SteeringCore.from_env(hook="residual_stream_post_layer",
                                         num_layers=8, hidden_size=8)
        self.assertIsNotNone(core)
        active = [m for m in logs.output if "steering active" in m]
        self.assertTrue(active)
        self.assertIn("sha256=", active[0])
        self.assertIn(container.file_sha256(self.path)[:16], active[0])


if __name__ == "__main__":
    unittest.main()
