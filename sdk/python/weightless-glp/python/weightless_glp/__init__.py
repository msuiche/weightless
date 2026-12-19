"""Checked GLP (GGUF Layer Projection) v1-v3 reader.

The reader validates the GGUF v3 container, the ``glp.*`` metadata and the
per-layer directions using the Rust ``weightless-glp`` crate. GLP v1, v2 and
v3 are accepted; malformed input and unsupported v4 files raise
:class:`GlpValidationError`.

Validated directions are exposed as NumPy ``float32`` arrays for direct use
by serving engines, without a Torch dependency.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np

from . import _weightless_glp as _native

__all__ = [
    "FoldSite",
    "GlpError",
    "GlpFile",
    "GlpValidationError",
    "MetaArray",
    "PostLoop",
    "StartFold",
    "fold_site_for_direction",
    "read_glp",
]

__version__ = "0.1.0"


class GlpError(Exception):
    """Base class for errors raised by this package."""


def _scalar_scale(scale: float) -> float:
    if isinstance(scale, (str, bytes, bytearray)):
        raise TypeError(
            f"scale must be a real scalar, got {type(scale).__name__}"
        )
    if isinstance(scale, np.ndarray):
        if scale.ndim != 0:
            raise TypeError(
                f"scale must be a real scalar, got {type(scale).__name__}"
            )
        scale = scale.item()
    try:
        value = float(scale)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"scale must be a real scalar, got {type(scale).__name__}"
        ) from exc
    if not math.isfinite(value):
        raise GlpValidationError(f"scale must be finite, got {value!r}")
    return value


class GlpValidationError(GlpError, ValueError):
    """Raised when a GLP file or a validation check fails."""


class MetaArray(NamedTuple):
    """A structurally validated GGUF metadata array whose elements were skipped.

    ``elem_type`` is the GGUF value type id of the elements and ``length`` is
    the element count recorded in the file.
    """

    elem_type: int
    length: int


class FoldSite:
    """Base type for the fold site a direction steers.

    Concrete results are :class:`StartFold` and :class:`PostLoop`.
    """

    __slots__ = ()
    kind: Literal["start_fold", "post_loop"]
    layer: int | None

    @property
    def is_start_fold(self) -> bool:
        return isinstance(self, StartFold)

    @property
    def is_post_loop(self) -> bool:
        return isinstance(self, PostLoop)


@dataclass(frozen=True, slots=True)
class StartFold(FoldSite):
    """Start-fold of ``layer`` (the fold consuming the previous layer's FFN write)."""

    layer: int
    kind: Literal["start_fold"] = field(default="start_fold", init=False, repr=False)


@dataclass(frozen=True, slots=True)
class PostLoop(FoldSite):
    """The fold after the decoder loop, consuming the final layer's FFN write."""

    kind: Literal["post_loop"] = field(default="post_loop", init=False, repr=False)

    @property
    def layer(self) -> None:
        return None


class GlpFile:
    """A parsed and validated GLP v1-v3 file.

    Attributes:
        spec_version: ``glp.spec_version`` (1, 2 or 3).
        hook_point: ``glp.hook_point`` (``"residual_stream_post_layer"`` or
            ``"hc_fold_pre_engram"``).
        alpha_default: ``glp.alpha_default``.
        rank: Number of directions per layer.
        orthonormal: Whether the rank-k basis is declared orthonormal.
        dir_scales: Per-direction multipliers, or ``None`` when omitted.
        layer_scales: Per-layer multipliers keyed by layer id, or ``None``.
        directions: Layer id -> C-contiguous NumPy ``float32`` array of shape
            ``(rank, width)``; row ``j`` is the unit direction ``j``.
        width: Direction width (``n_embd``).
        meta: All GGUF metadata values keyed by name. Metadata arrays are
            represented by :class:`MetaArray`.
    """

    __slots__ = (
        "_native",
        "alpha_default",
        "dir_scales",
        "directions",
        "hook_point",
        "layer_scales",
        "meta",
        "orthonormal",
        "rank",
        "spec_version",
        "width",
    )

    spec_version: int
    hook_point: str
    alpha_default: float
    rank: int
    orthonormal: bool
    dir_scales: list[float] | None
    layer_scales: dict[int, float] | None
    directions: dict[int, np.ndarray]
    width: int
    meta: dict[str, Any]

    def __init__(self, native: Any) -> None:
        self._native = native
        self.spec_version = native.spec_version
        self.hook_point = native.hook_point
        self.alpha_default = native.alpha_default
        self.rank = native.rank
        self.orthonormal = native.orthonormal
        self.dir_scales = native.dir_scales
        self.layer_scales = native.layer_scales
        self.width = native.width
        self.directions = {}
        for layer, raw in native.directions.items():
            directions = np.frombuffer(raw, dtype="<f4")
            if directions.dtype != np.dtype(np.float32):
                directions = directions.astype(np.float32)
            self.directions[int(layer)] = directions.reshape(self.rank, self.width)
        self.meta = {
            key: MetaArray(*value) if isinstance(value, tuple) else value
            for key, value in native.meta.items()
        }

    def alpha_for(self, layer: int, direction: int = 0) -> float | None:
        """Return the effective alpha for a layer/direction coordinate.

        The value is ``alpha_default * dir_scales[direction] *
        layer_scales[layer]`` with a missing scale defaulting to 1.0. Returns
        ``None`` when the layer carries no direction or the direction index is
        out of range.
        """
        return self._native.alpha_for(layer, direction)

    def validate_for_model(self, model_width: int, total_layers: int) -> None:
        """Validate this vector against a model's hidden size and depth.

        Raises:
            GlpValidationError: If the direction width differs from
                ``model_width``, ``total_layers`` is not positive, or any
                steered layer is at or above ``total_layers``.
        """
        try:
            self._native.validate_for_model(model_width, total_layers)
        except _native.GlpError as exc:
            raise GlpValidationError(str(exc)) from None

    def _layer_basis(self, layer: int, *, name: str = "layer") -> tuple[int, np.ndarray]:
        if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)):
            raise GlpValidationError(
                f"{name} must be an integer, got {type(layer).__name__}"
            )
        key = int(layer)
        try:
            basis = self.directions[key]
        except KeyError:
            raise GlpValidationError(f"no direction.{key} in this GLP file") from None
        return key, basis

    def _factors(self, layer: int, basis: np.ndarray, scale: float) -> list[float]:
        factors = []
        for j in range(basis.shape[0]):
            alpha = self.alpha_for(layer, j)
            factors.append(0.0 if alpha is None else scale * alpha)
        return factors

    def _floating_array(self, values: np.ndarray, name: str) -> np.ndarray:
        array = np.asarray(values)
        if not np.issubdtype(array.dtype, np.floating):
            raise GlpValidationError(
                f"{name} must have a floating dtype, got {array.dtype}"
            )
        return array

    def project(self, hidden: np.ndarray, layer: int, *, scale: float = 1.0) -> np.ndarray:
        """Apply the rank-k effective-alpha projection for ``layer``.

        ``hidden`` is a floating array with any leading dimensions and last
        dimension ``width``, for example ``[T, H]`` or ``[B, T, H]``::

            h <- h - sum_j (scale * alpha_layer_j) (h . d_j) d_j

        The dtype of ``hidden`` is preserved and the input is not modified.
        ``scale=0`` returns a bit-identical copy, including signed zeros and
        NaN payloads.

        Raises:
            GlpValidationError: If ``hidden`` is not floating or its last
                dimension does not match ``width``, or ``layer`` has no
                directions in this file.
        """
        array = self._floating_array(hidden, "hidden")
        if array.ndim < 1:
            raise GlpValidationError(
                f"hidden must have at least one dimension, got shape {array.shape}"
            )
        if array.shape[-1] != self.width:
            raise GlpValidationError(
                f"hidden last dimension {array.shape[-1]} does not match "
                f"direction width {self.width}"
            )
        key, basis = self._layer_basis(layer)
        scale_value = _scalar_scale(scale)
        if scale_value == 0.0:
            return array.copy()
        factors = self._factors(key, basis, scale_value)
        if not any(factor != 0.0 for factor in factors):
            return array.copy()
        work_dtype = np.result_type(array.dtype, np.float32)
        out = array.astype(work_dtype, copy=True)
        basis_work = basis.astype(work_dtype, copy=False)
        for j, factor in enumerate(factors):
            if factor == 0.0:
                continue
            direction = basis_work[j]
            projection = np.asarray(out @ direction)
            out = out - factor * projection[..., np.newaxis] * direction
        return out.astype(array.dtype, copy=False)

    def project_fold(
        self, stream: np.ndarray, direction_idx: int, *, scale: float = 1.0
    ) -> np.ndarray:
        """Apply the v3 ``hc_fold_pre_engram`` mean-over-copies projection.

        ``stream`` is a floating ``[M, C, width]`` array of ``C``
        hyper-connection copies. The projection is computed on the mean over
        the copies and its rank-k effective-alpha delta is subtracted from
        every copy::

            h <- mean_c(stream)                                     [M, H]
            stream_c <- stream_c - sum_j (scale * alpha_layer_j) (h . d_j) d_j

        The dtype of ``stream`` is preserved and the input is not modified.
        ``scale=0`` returns a bit-identical copy, including signed zeros and
        NaN payloads.

        Raises:
            GlpValidationError: If this file is not a v3
                ``hc_fold_pre_engram`` file, ``stream`` is not a floating
                ``[M, C, width]`` array with ``C > 0``, or ``direction_idx``
                has no directions in this file.
        """
        if self.spec_version < 3 or self.hook_point != "hc_fold_pre_engram":
            raise GlpValidationError(
                "project_fold requires a glp.spec_version=3 hc_fold_pre_engram file; "
                f"this file has spec_version={self.spec_version}, "
                f"hook_point={self.hook_point!r}"
            )
        array = self._floating_array(stream, "stream")
        if array.ndim != 3:
            raise GlpValidationError(
                f"stream must have shape (M, C, width), got shape {array.shape}"
            )
        _, copies, width = array.shape
        if width != self.width:
            raise GlpValidationError(
                f"stream last dimension {width} does not match direction width {self.width}"
            )
        if copies == 0:
            raise GlpValidationError("stream copy dimension C must be nonzero")
        key, basis = self._layer_basis(direction_idx, name="direction_idx")
        scale_value = _scalar_scale(scale)
        if scale_value == 0.0:
            return array.copy()
        factors = self._factors(key, basis, scale_value)
        if not any(factor != 0.0 for factor in factors):
            return array.copy()
        work_dtype = np.result_type(array.dtype, np.float32)
        work = array.astype(work_dtype, copy=False)
        mean = np.mean(work, axis=1, dtype=work_dtype)
        basis_work = basis.astype(work_dtype, copy=False)
        delta = np.zeros_like(mean)
        for j, factor in enumerate(factors):
            if factor == 0.0:
                continue
            direction = basis_work[j]
            projection = np.asarray(mean @ direction)
            delta += factor * projection[..., np.newaxis] * direction
        out = work - delta[:, np.newaxis, :]
        return out.astype(array.dtype, copy=False)

    def __repr__(self) -> str:
        return (
            f"GlpFile(spec_version={self.spec_version}, hook_point={self.hook_point!r}, "
            f"rank={self.rank}, width={self.width}, "
            f"layers={sorted(self.directions)})"
        )


def read_glp(source: bytes | bytearray | memoryview | str | os.PathLike[str]) -> GlpFile:
    """Read and validate a GLP v1-v3 file.

    Args:
        source: The GLP file bytes (``bytes``, ``bytearray`` or ``memoryview``),
            or a filesystem path to read.

    Returns:
        The validated :class:`GlpFile`.

    Raises:
        GlpValidationError: If the input is malformed, truncated, fails a GLP
            check, or uses an unsupported v4 feature.
        OSError: If a path cannot be read.
        TypeError: If ``source`` is not bytes-like or a path.
    """
    if isinstance(source, (str, os.PathLike)):
        data = Path(source).read_bytes()
    elif isinstance(source, bytes):
        data = source
    elif isinstance(source, (bytearray, memoryview)):
        data = bytes(source)
    else:
        raise TypeError(
            "read_glp() expects bytes-like data or a path, "
            f"got {type(source).__name__}"
        )
    try:
        native = _native.read_glp(data)
    except _native.GlpError as exc:
        raise GlpValidationError(str(exc)) from None
    return GlpFile(native)


def fold_site_for_direction(direction_idx: int, total_layers: int) -> FoldSite:
    """Map a fold-site direction index to the fold site it steers.

    ``direction.N`` steers the fold consuming layer N's FFN write: the
    start-fold of layer N+1 (:class:`StartFold`) when N is below the final
    layer, otherwise the post-loop fold (:class:`PostLoop`).

    Raises:
        GlpValidationError: If ``total_layers`` is not positive, or the
            direction is zero, negative, or at or above ``total_layers``.
    """
    try:
        kind, layer = _native.fold_site_for_direction(direction_idx, total_layers)
    except _native.GlpError as exc:
        raise GlpValidationError(str(exc)) from None
    if kind == "start_fold":
        assert layer is not None
        return StartFold(layer)
    return PostLoop()
