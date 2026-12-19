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


def v3_rank2_fixture() -> bytes:
    meta = _base_meta(3, "hc_fold_pre_engram") + [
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


class ProjectionTests(unittest.TestCase):
    def test_project_rank_k_math_and_leading_dimensions(self) -> None:
        glp = read_glp(v2_fixture())
        hidden = np.array(
            [
                [[3.0, 4.0, 5.0, 6.0], [-2.0, 7.0, 0.0, 1.0]],
                [[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, -3.0, 8.0]],
            ],
            dtype=np.float64,
        )
        original = hidden.copy()
        out = glp.project(hidden, 1)
        expected = hidden.copy()
        expected[..., 0] = 0.0  # alpha 1.0 on e0
        expected[..., 1] = hidden[..., 1] * 0.5  # alpha 0.5 on e1
        self.assertEqual(out.dtype, np.float64)
        self.assertEqual(out.shape, hidden.shape)
        np.testing.assert_allclose(out, expected)
        np.testing.assert_array_equal(hidden, original)

        out_scaled = glp.project(hidden, 2, scale=0.5)
        expected_scaled = hidden.copy()
        expected_scaled[..., 0] = -hidden[..., 0]  # 0.5 * 4.0 on e0
        expected_scaled[..., 2] = 0.0  # 0.5 * 2.0 on e2
        np.testing.assert_allclose(out_scaled, expected_scaled)

        vec = np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float32)
        vec_out = glp.project(vec, 1)
        self.assertEqual(vec_out.dtype, np.float32)
        self.assertEqual(vec_out.shape, (WIDTH,))
        np.testing.assert_allclose(vec_out, [0.0, 2.0, 5.0, 6.0], atol=1e-6)

    def test_project_fold_mean_broadcast_rank_k_and_c_ne_m(self) -> None:
        glp = read_glp(v3_rank2_fixture())
        stream = np.array(
            [
                [[1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0, 6.0], [5.0, 6.0, 7.0, 8.0]],
                [[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0], [4.0, 4.0, 4.0, 4.0]],
            ],
            dtype=np.float64,
        )
        original = stream.copy()
        mean = stream.mean(axis=1)
        delta = np.zeros_like(mean)
        delta[:, 0] = mean[:, 0]  # alpha 1.0 on e0
        delta[:, 1] = 0.5 * mean[:, 1]  # alpha 0.5 on e1
        expected = stream - delta[:, np.newaxis, :]
        out = glp.project_fold(stream, 1)
        self.assertEqual(out.dtype, np.float64)
        self.assertEqual(out.shape, stream.shape)
        np.testing.assert_allclose(out, expected)
        np.testing.assert_array_equal(stream, original)
        np.testing.assert_allclose(
            out - out.mean(axis=1, keepdims=True),
            stream - stream.mean(axis=1, keepdims=True),
        )

        out_scaled = glp.project_fold(stream, 1, scale=0.5)
        np.testing.assert_allclose(out_scaled, stream - 0.5 * delta[:, np.newaxis, :])

        # M=3, C=2: copy dimension differs from token dimension.
        stream_tall = np.array(
            [
                [[2.0, 4.0, 6.0, 8.0], [4.0, 2.0, 0.0, 6.0]],
                [[1.0, 1.0, 1.0, 1.0], [3.0, 5.0, 7.0, 9.0]],
                [[0.0, 2.0, 4.0, 6.0], [6.0, 8.0, 10.0, 12.0]],
            ],
            dtype=np.float64,
        )
        mean_tall = stream_tall.mean(axis=1)
        delta_tall = np.zeros_like(mean_tall)
        delta_tall[:, 0] = mean_tall[:, 0]
        delta_tall[:, 1] = 0.5 * mean_tall[:, 1]
        out_tall = glp.project_fold(stream_tall, 1)
        self.assertEqual(out_tall.shape, stream_tall.shape)
        np.testing.assert_allclose(
            out_tall, stream_tall - delta_tall[:, np.newaxis, :]
        )

    def test_projection_preserves_floating_dtype(self) -> None:
        glp_residual = read_glp(v2_fixture())
        glp_fold = read_glp(v3_rank2_fixture())
        hidden_values = np.array([[3.0, 4.0, 5.0, 6.0], [-2.0, 7.0, 0.0, 1.0]])
        stream_values = np.array(
            [
                [[1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0, 6.0]],
                [[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]],
            ]
        )
        for dtype in (np.float16, np.float32, np.float64):
            with self.subTest(dtype=dtype):
                hidden = hidden_values.astype(dtype)
                out = glp_residual.project(hidden, 1)
                self.assertEqual(out.dtype, np.dtype(dtype))
                expected_hidden = hidden_values.copy()
                expected_hidden[:, 0] = 0.0
                expected_hidden[:, 1] *= 0.5
                tolerance = 1e-2 if dtype == np.float16 else (
                    1e-5 if dtype == np.float32 else 1e-12
                )
                np.testing.assert_allclose(
                    out, expected_hidden.astype(dtype), rtol=tolerance, atol=tolerance
                )

                stream = stream_values.astype(dtype)
                out_fold = glp_fold.project_fold(stream, 1)
                self.assertEqual(out_fold.dtype, np.dtype(dtype))
                mean = stream_values.mean(axis=1)
                delta = np.zeros_like(mean)
                delta[:, 0] = mean[:, 0]
                delta[:, 1] = 0.5 * mean[:, 1]
                expected_fold = stream_values - delta[:, np.newaxis, :]
                np.testing.assert_allclose(
                    out_fold,
                    expected_fold.astype(dtype),
                    rtol=tolerance,
                    atol=tolerance,
                )

    def test_zero_scale_is_bit_identical(self) -> None:
        glp_residual = read_glp(v2_fixture())
        glp_fold = read_glp(v3_rank2_fixture())
        # +0.0, -0.0, a non-canonical NaN payload, and 1.0.
        pattern = np.array(
            [0x00000000, 0x80000000, 0x7FC12345, 0x3F800000], dtype=np.uint32
        )
        hidden = np.tile(pattern, 2).view(np.float32).reshape(2, WIDTH)
        stream = np.tile(pattern, 6).view(np.float32).reshape(2, 3, WIDTH)
        for scale in (0.0, -0.0):
            with self.subTest(scale=scale):
                out = glp_residual.project(hidden, 1, scale=scale)
                self.assertEqual(out.dtype, hidden.dtype)
                self.assertEqual(out.shape, hidden.shape)
                self.assertIsNot(out, hidden)
                self.assertEqual(out.tobytes(), hidden.tobytes())
                np.testing.assert_array_equal(np.signbit(out), np.signbit(hidden))

                out_fold = glp_fold.project_fold(stream, 1, scale=scale)
                self.assertEqual(out_fold.dtype, stream.dtype)
                self.assertEqual(out_fold.shape, stream.shape)
                self.assertIsNot(out_fold, stream)
                self.assertEqual(out_fold.tobytes(), stream.tobytes())
                np.testing.assert_array_equal(
                    np.signbit(out_fold), np.signbit(stream)
                )

    def test_project_rejects_invalid_input(self) -> None:
        glp = read_glp(v2_fixture())
        valid = np.ones((2, WIDTH), dtype=np.float32)
        for array, message in [
            (np.ones((2, WIDTH), dtype=np.int32), "floating dtype"),
            (np.ones((2, WIDTH), dtype=np.complex64), "floating dtype"),
            (np.array(1.0, dtype=np.float32), "at least one dimension"),
            (np.ones((2, WIDTH + 1), dtype=np.float32), "does not match direction width"),
        ]:
            with self.subTest(message=message, shape=array.shape, dtype=array.dtype):
                with self.assertRaises(GlpValidationError) as ctx:
                    glp.project(array, 1)
                self.assertIn(message, str(ctx.exception))
        with self.assertRaises(GlpValidationError):
            glp.project(np.ones((2, WIDTH + 1), dtype=np.float32), 1, scale=0.0)
        for layer in (99, 1.5, True):
            with self.subTest(layer=layer):
                with self.assertRaises(GlpValidationError):
                    glp.project(valid, layer)
        with self.assertRaises(TypeError):
            glp.project(valid, 1, scale="1.0")
        for bad_scale in ([1.0], np.array([1.0])):
            with self.subTest(bad_scale=bad_scale):
                with self.assertRaises(TypeError):
                    glp.project(valid, 1, scale=bad_scale)

    def test_project_fold_rejects_invalid_input(self) -> None:
        glp_fold = read_glp(v3_rank2_fixture())
        glp_v2 = read_glp(v2_fixture())
        glp_v3_residual = read_glp(v3_fixture("residual_stream_post_layer"))
        valid = np.ones((2, 3, WIDTH), dtype=np.float32)
        for glp in (glp_v2, glp_v3_residual):
            with self.assertRaises(GlpValidationError) as ctx:
                glp.project_fold(valid, 1)
            self.assertIn("hc_fold_pre_engram", str(ctx.exception))
        for array, message in [
            (np.ones((2, 3, WIDTH), dtype=np.int32), "floating dtype"),
            (np.ones((2, WIDTH), dtype=np.float32), "shape (M, C, width)"),
            (np.ones((2, 3, WIDTH, 1), dtype=np.float32), "shape (M, C, width)"),
            (np.ones((2, 3, WIDTH + 1), dtype=np.float32), "does not match direction width"),
            (np.ones((2, 0, WIDTH), dtype=np.float32), "copy dimension C must be nonzero"),
        ]:
            with self.subTest(message=message, shape=array.shape, dtype=array.dtype):
                with self.assertRaises(GlpValidationError) as ctx:
                    glp_fold.project_fold(array, 1)
                self.assertIn(message, str(ctx.exception))
        for direction_idx in (99, 1.5, True):
            with self.subTest(direction_idx=direction_idx):
                with self.assertRaises(GlpValidationError):
                    glp_fold.project_fold(valid, direction_idx)
        with self.assertRaises(TypeError):
            glp_fold.project_fold(valid, 1, scale=object())
        for bad_scale in ([1.0], np.array([1.0])):
            with self.subTest(bad_scale=bad_scale):
                with self.assertRaises(TypeError):
                    glp_fold.project_fold(valid, 1, scale=bad_scale)

    def test_nonfinite_scale_is_rejected(self) -> None:
        glp_residual = read_glp(v2_fixture())
        glp_fold = read_glp(v3_rank2_fixture())
        hidden = np.ones((2, WIDTH), dtype=np.float32)
        stream = np.ones((2, 3, WIDTH), dtype=np.float32)
        for scale in (
            float("nan"),
            float("inf"),
            float("-inf"),
            np.float32("nan"),
            np.float64("inf"),
            np.float64("-inf"),
        ):
            with self.subTest(scale=scale):
                with self.assertRaises(GlpValidationError) as ctx:
                    glp_residual.project(hidden, 1, scale=scale)
                self.assertIn("finite", str(ctx.exception))
                self.assertIsInstance(ctx.exception, ValueError)
                with self.assertRaises(GlpValidationError) as ctx:
                    glp_fold.project_fold(stream, 1, scale=scale)
                self.assertIn("finite", str(ctx.exception))
                self.assertIsInstance(ctx.exception, ValueError)

    def test_qwen_residual_hook_pattern(self) -> None:
        glp = read_glp(v3_fixture("residual_stream_post_layer"))
        glp.validate_for_model(WIDTH, 40)
        hidden = np.array(
            [[1.0, 2.0, 3.0, 4.0], [-1.0, 5.0, 0.0, 2.0]], dtype=np.float32
        )
        out = hidden
        for layer in glp.directions:
            out = glp.project(out, layer)
        np.testing.assert_allclose(out[:, :2], np.zeros((2, 2)), atol=1e-6)
        np.testing.assert_allclose(out[:, 2:], hidden[:, 2:], atol=1e-6)
        self.assertEqual(out.dtype, np.float32)

    def test_deepseek_fold_and_companion_writer_pattern(self) -> None:
        glp = read_glp(v3_fixture())
        total_layers = 40
        glp.validate_for_model(WIDTH, total_layers)

        fold_hooks: dict[int, tuple[str, int | None, int]] = {}
        writer_hooks: dict[int, int] = {}
        for direction_idx in glp.directions:
            site = fold_site_for_direction(direction_idx, total_layers)
            if isinstance(site, StartFold):
                fold_hooks[site.layer] = ("start_fold", site.layer, direction_idx)
            else:
                self.assertIsInstance(site, PostLoop)
                fold_hooks[total_layers] = ("post_loop", None, direction_idx)
            writer_layer = direction_idx - 1
            if 0 <= writer_layer < total_layers:
                writer_hooks[writer_layer] = direction_idx

        self.assertEqual(
            fold_hooks,
            {
                39: ("start_fold", 39, 38),
                total_layers: ("post_loop", None, 39),
            },
        )
        self.assertEqual(writer_hooks, {37: 38, 38: 39})

        stream = np.array(
            [
                [
                    [1.0, 2.0, 3.0, 4.0],
                    [3.0, 4.0, 5.0, 6.0],
                    [5.0, 6.0, 7.0, 8.0],
                    [7.0, 8.0, 9.0, 10.0],
                ],
                [
                    [2.0, 1.0, 0.0, 1.0],
                    [4.0, 3.0, 2.0, 3.0],
                    [6.0, 5.0, 4.0, 5.0],
                    [8.0, 7.0, 6.0, 7.0],
                ],
            ],
            dtype=np.float32,
        )
        mean = stream.mean(axis=1)
        expected_38 = stream.copy()
        expected_38[:, :, 0] = stream[:, :, 0] - mean[:, 0][:, np.newaxis]
        folded = glp.project_fold(stream, 38)
        np.testing.assert_allclose(folded, expected_38, atol=1e-6)

        expected_39 = folded.copy()
        mean_39 = folded.mean(axis=1)
        expected_39[:, :, 1] = folded[:, :, 1] - mean_39[:, 1][:, np.newaxis]
        folded_both = glp.project_fold(folded, 39)
        np.testing.assert_allclose(folded_both, expected_39, atol=1e-6)

        attn = np.array(
            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
        )
        writer_38 = glp.project(attn, writer_hooks[37])
        expected_writer_38 = attn.copy()
        expected_writer_38[:, 0] = 0.0
        np.testing.assert_allclose(writer_38, expected_writer_38, atol=1e-6)
        writer_39 = glp.project(writer_38, writer_hooks[38])
        expected_writer_39 = expected_writer_38.copy()
        expected_writer_39[:, 1] = 0.0
        np.testing.assert_allclose(writer_39, expected_writer_39, atol=1e-6)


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
