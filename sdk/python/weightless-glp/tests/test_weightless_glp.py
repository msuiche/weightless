"""Python-facing tests for the weightless-glp SDK public API."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from weightless_glp import (
    FoldSite,
    GlpError,
    GlpFile,
    GlpValidationError,
    PostLoop,
    StartFold,
    fold_site_for_direction,
    read_glp,
)

WIDTH = 4


def _string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _meta_str(key: str, value: str) -> tuple[str, int, bytes]:
    return (key, 8, _string(value))


def _meta_u32(key: str, value: int) -> tuple[str, int, bytes]:
    return (key, 4, struct.pack("<I", value))


def _meta_f32(key: str, value: float) -> tuple[str, int, bytes]:
    return (key, 6, struct.pack("<f", value))


def _meta_bool(key: str, value: bool) -> tuple[str, int, bytes]:
    return (key, 7, bytes([int(value)]))


def _delta(width: int, index: int) -> list[float]:
    values = [0.0] * width
    values[index] = 1.0
    return values


def _base_meta(version: int, hook: str) -> list[tuple[str, int, bytes]]:
    return [
        _meta_str("glp.mode", "project"),
        _meta_u32("glp.spec_version", version),
        _meta_str("glp.hook_point", hook),
    ]


def _build_gguf(
    meta: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, list[float]]],
    *,
    version: int = 3,
    alignment: int = 32,
) -> bytes:
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", version)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", len(meta))
    for key, vtype, payload in meta:
        out += _string(key)
        out += struct.pack("<I", vtype)
        out += payload

    data = bytearray()
    offsets = []
    for _, values in tensors:
        remainder = len(data) % alignment
        if remainder:
            data += b"\0" * (alignment - remainder)
        offsets.append(len(data))
        data += struct.pack(f"<{len(values)}f", *values)

    for (name, values), offset in zip(tensors, offsets):
        out += _string(name)
        out += struct.pack("<I", 1)
        out += struct.pack("<Q", len(values))
        out += struct.pack("<I", 0)  # F32
        out += struct.pack("<Q", offset)

    remainder = len(out) % alignment
    if remainder:
        out += b"\0" * (alignment - remainder)
    out += data
    return bytes(out)


def v3_fixture(hook: str = "hc_fold_pre_engram") -> bytes:
    return _build_gguf(
        _base_meta(3, hook),
        [
            ("direction.38", _delta(WIDTH, 0)),
            ("direction.39", _delta(WIDTH, 1)),
        ],
    )


def v2_fixture() -> bytes:
    meta = _base_meta(2, "residual_stream_post_layer") + [
        _meta_u32("glp.rank", 2),
        _meta_bool("glp.orthonormal", True),
        _meta_f32("glp.alpha_default", 4.0),
        _meta_str("glp.dir_scales", "1.0,0.5"),
        _meta_str("glp.layer_scales", "1:0.25"),
    ]
    tensors = [
        ("direction.1", _delta(WIDTH, 0)),
        ("direction.1.1", _delta(WIDTH, 1)),
        ("direction.2", _delta(WIDTH, 0)),
        ("direction.2.1", _delta(WIDTH, 2)),
    ]
    return _build_gguf(meta, tensors)


class ReadGlpTests(unittest.TestCase):
    def test_valid_v3_hc_fold_input(self) -> None:
        glp = read_glp(v3_fixture())
        self.assertIsInstance(glp, GlpFile)
        self.assertEqual(glp.spec_version, 3)
        self.assertEqual(glp.hook_point, "hc_fold_pre_engram")
        self.assertEqual(glp.alpha_default, 1.0)
        self.assertEqual(glp.rank, 1)
        self.assertFalse(glp.orthonormal)
        self.assertIsNone(glp.dir_scales)
        self.assertIsNone(glp.layer_scales)
        self.assertEqual(glp.width, WIDTH)
        self.assertEqual(sorted(glp.directions), [38, 39])
        for layer in (38, 39):
            self.assertIsInstance(glp.directions[layer], np.ndarray)
            self.assertEqual(glp.directions[layer].dtype, np.float32)
            self.assertEqual(glp.directions[layer].shape, (1, WIDTH))
            self.assertTrue(glp.directions[layer].flags.c_contiguous)
            self.assertTrue(glp.directions[layer].flags.writeable)
        np.testing.assert_array_equal(
            glp.directions[38], np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            glp.directions[39], np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
        )
        self.assertEqual(glp.meta["glp.mode"], "project")
        self.assertEqual(glp.meta["glp.spec_version"], 3)
        self.assertEqual(glp.alpha_for(38), 1.0)
        self.assertIsNone(glp.alpha_for(38, 1))
        glp.validate_for_model(WIDTH, 40)

    def test_valid_v3_residual_hook_input(self) -> None:
        glp = read_glp(v3_fixture("residual_stream_post_layer"))
        self.assertEqual(glp.spec_version, 3)
        self.assertEqual(glp.hook_point, "residual_stream_post_layer")

    def test_model_width_mismatch_raises(self) -> None:
        glp = read_glp(v3_fixture())
        with self.assertRaises(GlpValidationError) as ctx:
            glp.validate_for_model(WIDTH + 4, 40)
        message = str(ctx.exception)
        self.assertIn("direction width 4 does not match model hidden size 8", message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_model_depth_limits(self) -> None:
        glp = read_glp(v3_fixture())
        with self.assertRaises(GlpValidationError):
            glp.validate_for_model(WIDTH, 39)
        with self.assertRaises(GlpValidationError):
            glp.validate_for_model(WIDTH, 0)
        with self.assertRaises(GlpValidationError):
            glp.validate_for_model(-1, 40)

    def test_effective_alpha_and_rank_k_direction_arrays(self) -> None:
        glp = read_glp(v2_fixture())
        self.assertEqual(glp.spec_version, 2)
        self.assertEqual(glp.rank, 2)
        self.assertTrue(glp.orthonormal)
        self.assertEqual(glp.alpha_default, 4.0)
        self.assertEqual(glp.dir_scales, [1.0, 0.5])
        self.assertEqual(glp.layer_scales, {1: 0.25})
        self.assertEqual(glp.directions[1].shape, (2, WIDTH))
        self.assertEqual(glp.directions[1].dtype, np.float32)
        np.testing.assert_array_equal(
            glp.directions[1],
            np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        )
        np.testing.assert_allclose(
            np.linalg.norm(glp.directions[1], axis=1), np.ones(2), rtol=0.0, atol=1e-6
        )
        self.assertEqual(glp.alpha_for(1, 0), 1.0)
        self.assertEqual(glp.alpha_for(1, 1), 0.5)
        self.assertEqual(glp.alpha_for(2, 0), 4.0)
        self.assertEqual(glp.alpha_for(2), 4.0)
        self.assertEqual(glp.alpha_for(2, 1), 2.0)
        self.assertIsNone(glp.alpha_for(9, 0))
        self.assertIsNone(glp.alpha_for(1, 2))
        self.assertIsNone(glp.alpha_for(-1, 0))

    def test_engine_integration_uses_public_api(self) -> None:
        glp = read_glp(v3_fixture())
        glp.validate_for_model(WIDTH, 40)
        hidden = np.array([[1.0, 2.0, 3.0, 4.0], [-1.0, 5.0, 0.0, 2.0]], dtype=np.float32)

        def project(hidden: np.ndarray, layer: int) -> np.ndarray:
            out = hidden
            for j, direction in enumerate(glp.directions[layer]):
                alpha = glp.alpha_for(layer, j)
                if alpha is not None and alpha != 0.0:
                    out = out - alpha * (out @ direction)[..., np.newaxis] * direction
            return out

        after_38 = project(hidden, 38)
        np.testing.assert_allclose(after_38[:, 0], np.zeros(2), atol=1e-6)
        np.testing.assert_allclose(after_38[:, 1:], hidden[:, 1:], atol=1e-6)

        after_39 = project(hidden, 39)
        np.testing.assert_allclose(after_39[:, 1], np.zeros(2), atol=1e-6)
        np.testing.assert_allclose(
            after_39[:, [0, 2, 3]], hidden[:, [0, 2, 3]], atol=1e-6
        )

        self.assertEqual(fold_site_for_direction(38, 40), StartFold(39))
        self.assertEqual(fold_site_for_direction(39, 40), PostLoop())

    def test_path_bytearray_and_memoryview_inputs(self) -> None:
        data = v3_fixture()
        self.assertEqual(read_glp(bytearray(data)).spec_version, 3)
        self.assertEqual(read_glp(memoryview(data)).spec_version, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vector.gguf"
            path.write_bytes(data)
            self.assertEqual(read_glp(path).spec_version, 3)
            self.assertEqual(read_glp(str(path)).spec_version, 3)

    def test_invalid_input_and_v4_are_rejected(self) -> None:
        with self.assertRaises(GlpValidationError) as ctx:
            read_glp(b"GGUF")
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertIsInstance(ctx.exception, GlpError)

        meta = _base_meta(3, "residual_stream_post_layer") + [
            _meta_str("glp.stream_convention", "single")
        ]
        with self.assertRaises(GlpValidationError) as ctx:
            read_glp(_build_gguf(meta, [("direction.1", _delta(WIDTH, 0))]))
        self.assertIn("GLP v4", str(ctx.exception))
        with self.assertRaises(TypeError):
            read_glp(123)  # type: ignore[arg-type]


class FoldSiteTests(unittest.TestCase):
    def test_fold_site_representations(self) -> None:
        start = fold_site_for_direction(38, 40)
        self.assertIsInstance(start, StartFold)
        self.assertIsInstance(start, FoldSite)
        self.assertEqual(start, StartFold(layer=39))
        self.assertEqual(start.kind, "start_fold")
        self.assertEqual(start.layer, 39)
        self.assertTrue(start.is_start_fold)
        self.assertFalse(start.is_post_loop)

        post = fold_site_for_direction(39, 40)
        self.assertIsInstance(post, PostLoop)
        self.assertIsInstance(post, FoldSite)
        self.assertEqual(post, PostLoop())
        self.assertEqual(post.kind, "post_loop")
        self.assertIsNone(post.layer)
        self.assertTrue(post.is_post_loop)
        self.assertFalse(post.is_start_fold)

    def test_fold_site_mapping(self) -> None:
        self.assertEqual(fold_site_for_direction(1, 40), StartFold(2))
        self.assertEqual(fold_site_for_direction(1, 2), PostLoop())
        self.assertEqual(fold_site_for_direction(38, 40), StartFold(39))
        self.assertEqual(fold_site_for_direction(39, 40), PostLoop())

    def test_fold_site_bounds_raise(self) -> None:
        for direction_idx, total_layers in [
            (0, 40),
            (-1, 40),
            (40, 40),
            (41, 40),
            (1, 0),
            (1, -1),
            (0, 0),
        ]:
            with self.subTest(direction=direction_idx, total_layers=total_layers):
                with self.assertRaises(GlpValidationError) as ctx:
                    fold_site_for_direction(direction_idx, total_layers)
                self.assertIsInstance(ctx.exception, ValueError)


if __name__ == "__main__":
    unittest.main()
