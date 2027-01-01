"""GLP GGUF container reader — the spec gates as a real module, one copy.

This is the hotfix fleet's ``GGUF_SRC`` constant promoted to an importable
module (docs/vllm-plugin-design.md: "container.py — read_gguf_cvec(),
load_control_vector() — GGUF_SRC as a real module, one copy, tested"). The
parse is deliberately dependency-light: serving images may not ship the
``gguf`` package, so the container is read directly with struct + numpy.

Container and tensor convention follow llama.cpp: tensors named
``direction.<N>``, fp32, 1-D, N >= 1, and **N is the layer index**. Layer 0
cannot be expressed in this container. A rank-k (subspace) file stacks the
rest of the basis as ``direction.<N>.<j>`` (j = 1..k-1); such a layer comes
back as a (k, n_embd) tensor, a single direction as 1-D. Rank > 1 requires
``glp.spec_version = 2`` and a verified orthonormal basis — the
per-direction alphas in ``h -= sum_j alpha_j (h . d_j) d_j`` only commute
on one (docs/spec/GLP.md, *Rank-k*).

``glp.mode`` is enforced, not advisory. llama.cpp ADDS a control vector; we
PROJECT one out. The same file under the wrong operation produces no error,
just wrong output — an additive apply pushes every token along the refusal
axis instead of removing the component. So an unrecognised mode is a hard
failure rather than a fallback.

``glp.hook_point`` is enforced the same way: each caller steers exactly one
site and passes it in. A vector calibrated for a different site fails closed
instead of editing the wrong stream.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import struct
from dataclasses import dataclass

import numpy as np
import torch

logger = logging.getLogger(__name__)

_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_FM = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
       7: "<B", 10: "<Q", 11: "<q", 12: "<d"}

_DIRECTION_RE = re.compile(r"direction\.(\d+)(?:\.(\d+))?")

# Hook-point strings that require glp.spec_version 3: hc fold sites (multi-
# copy stream op, fold mapping, companion writer — docs/spec/GLP.md,
# "Multi-copy streams and the fold site").
GLP_HOOKS_V3 = frozenset({"hc_fold_pre_engram"})


def _int_meta(meta: dict, key: str, default: int) -> int:
    """An integer metadata value, coerced. Fixture files carry strings
    ("1.0"); real GGUF writers emit proper uint32. Both are fine."""
    v = meta.get(key)
    if v is None or v == "":
        return default
    return int(float(str(v)))


def read_gguf_cvec(path: str) -> tuple[dict, dict[str, np.ndarray]]:
    """Minimal GGUF v3 reader for control vectors (F32 tensors only).

    Returns (metadata dict, {tensor_name: F32 numpy array}). Only what the
    control-vector format needs: metadata scalars/strings and direction.<N>
    tensor payloads.
    """
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"GGUF":
        raise ValueError(f"{path}: bad magic, not a GGUF file")
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
    if ver != 3:
        raise ValueError(f"{path}: GGUF version {ver}, expected 3")
    off = 24

    def rd_string(o):
        (n,) = struct.unpack_from("<Q", data, o)
        o += 8
        return data[o:o + n].decode("utf-8"), o + n

    meta = {}
    for _ in range(n_kv):
        key, off = rd_string(off)
        (vtype,) = struct.unpack_from("<I", data, off)
        off += 4
        if vtype == 8:  # string
            val, off = rd_string(off)
        elif vtype == 9:  # array
            etype, cnt = struct.unpack_from("<IQ", data, off)
            off += 12
            if etype == 8:
                arr = []
                for _ in range(cnt):
                    s, off = rd_string(off)
                    arr.append(s)
                val = arr
            else:
                val = struct.unpack_from(f"<{cnt}{_FM[etype][1]}", data, off)
                off += _SZ[etype] * cnt
        else:
            (val,) = struct.unpack_from(_FM[vtype], data, off)
            off += _SZ[vtype]
        meta[key] = val

    infos = []
    for _ in range(n_tensors):
        name, off = rd_string(off)
        (nd,) = struct.unpack_from("<I", data, off)
        off += 4
        dims = struct.unpack_from(f"<{nd}Q", data, off)
        off += 8 * nd
        (tt,) = struct.unpack_from("<I", data, off)
        off += 4
        (toff,) = struct.unpack_from("<Q", data, off)
        off += 8
        infos.append((name, dims, tt, toff))

    align = meta.get("general.alignment", 32)
    base = (off + align - 1) // align * align
    tensors = {}
    for name, dims, tt, toff in infos:
        if tt != 0:
            raise ValueError(f"{path}: {name} is not F32 (ggml type {tt})")
        n = 1
        for d in dims:
            n *= d
        tensors[name] = np.frombuffer(
            data, dtype="<f4", count=n, offset=base + toff
        ).copy()
    return meta, tensors


def load_control_vector(
    path: str,
    hook: str = "residual_stream_post_layer",
) -> tuple[dict, dict[int, torch.Tensor]]:
    """Load a projective GLP control vector into (metadata, {layer: tensor}).

    Enforces the reader-conformance gates of docs/spec/GLP.md that this runtime
    can check: mode is present and "project", hook_point matches `hook`
    exactly, direction.0 is rejected, tensor names resolve to integer layer
    ids, widths are uniform, glp.spec_version is one this reader implements,
    and glp.layer_ids_zero_based — when present — agrees with the tensor
    names. A rank-k (subspace) file additionally must carry directions
    0..k-1 at every layer, a matching glp.rank, and a verified orthonormal
    basis; its layers come back as (k, n_embd) tensors. A transferred
    vector (derived_at != hook_point) is legal but logged loudly;
    alpha_default belongs to the apply site.
    """
    meta, tensors = read_gguf_cvec(path)

    mode = meta.get("glp.mode")
    if mode is None:
        raise ValueError(
            f"{path}: no glp.mode. Refusing to guess: an additive "
            f"control vector and a projective one are different operations."
        )
    if mode != "project":
        raise ValueError(
            f"{path}: glp.mode={mode!r}, but this runtime only "
            f"implements projective ablation (h -= alpha*(h.d)d). "
            f"Refusing to apply."
        )

    file_hook = meta.get("glp.hook_point")
    if file_hook != hook:
        raise ValueError(
            f"{path}: glp.hook_point={file_hook!r} does not match this hook "
            f"({hook}). Refusing to apply at the wrong site."
        )

    # The version gate: rank > 1 and the alpha-scaling keys change what a
    # reader computes, so they are only valid under spec_version 2; hc fold
    # sites change where and how a reader applies (multi-copy stream, fold
    # mapping, companion writer), so they are only valid under spec_version 3.
    # A reader that ignores the keys it doesn't know would apply the file
    # wrong — silently. Refuse instead. Note the hook match above runs first:
    # this runtime implements no hc fold site today, so a version-3 file fails
    # closed there before reaching this gate.
    version = _int_meta(meta, "glp.spec_version", 1)
    if version not in (1, 2, 3):
        raise ValueError(
            f"{path}: glp.spec_version={meta.get('glp.spec_version')!r} is "
            f"not implemented by this reader (1, 2 and 3 are). Refusing."
        )
    if file_hook in GLP_HOOKS_V3 and version < 3:
        raise ValueError(
            f"{path}: glp.hook_point={file_hook!r} is an hc fold site and "
            f"requires glp.spec_version 3 (this file declares {version}). "
            f"Refusing."
        )
    rank_declared = _int_meta(meta, "glp.rank", 1)
    if version == 1 and (rank_declared != 1
                         or "glp.dir_scales" in meta
                         or "glp.layer_scales" in meta):
        raise ValueError(
            f"{path}: glp.rank={rank_declared} / alpha-scaling keys require "
            f"glp.spec_version 2 (this file declares 1). Refusing."
        )

    # A transferred vector (captured at one site, calibrated for another) is
    # legal but must not be silent: derived_at != hook_point means the
    # direction was estimated on a different distribution than the one it is
    # about to edit. Warning, never a refusal (GLP.md); alpha_default belongs
    # to the apply site.
    derived_at = meta.get("glp.derived_at")
    if derived_at and derived_at != file_hook:
        logger.warning(
            "%s: transferred vector -- glp.derived_at=%r, apply hook %r",
            path, derived_at, file_hook,
        )

    logger.info(
        "weightless GLP vector: mode=%s spec_version=%s base_model=%s rev=%s "
        "alpha_default=%s",
        mode,
        meta.get("glp.spec_version", "?"),
        meta.get("general.base_model.0.name") or meta.get("glp.base_model"),
        str(meta.get("general.base_model.0.version")
            or meta.get("glp.base_revision") or "?")[:12],
        meta.get("glp.alpha_default", "?"),
    )

    grouped = {}
    for name, arr in tensors.items():
        m = _DIRECTION_RE.fullmatch(name)
        if m is None:
            if name.startswith("direction."):
                raise ValueError(
                    f"{path}: malformed tensor name {name!r} — 'direction.' "
                    f"must be followed by an integer layer id"
                )
            continue
        idx, j = int(m.group(1)), int(m.group(2) or 0)
        if idx < 1:
            raise ValueError(
                f"{path}: {name} is invalid; direction.0 is rejected "
                f"upstream and layer 0 cannot be expressed in this "
                f"container"
            )
        arr = np.asarray(arr, dtype=np.float32).reshape(-1)
        if not np.isfinite(arr).all() or not np.any(arr):
            raise ValueError(f"{path}: {name} must be finite and nonzero")
        grouped.setdefault(idx, {})[j] = torch.from_numpy(arr.copy())
    if not grouped:
        raise ValueError(f"{path}: no direction.<N> tensors found")

    # A layer's directions must run 0..k-1: a gap is a partial subspace, and
    # applying that steers a different subspace than the file describes.
    out = {}
    for idx, js in grouped.items():
        if sorted(js) != list(range(len(js))):
            raise ValueError(
                f"{path}: layer {idx}: direction indices {sorted(js)} are "
                f"not 0..k-1 — refusing to apply a partial subspace"
            )
        stack = torch.stack([js[j] for j in sorted(js)])
        out[idx] = stack[0] if len(js) == 1 else stack  # 1-D for rank 1
    widths = {v.shape[-1] for v in out.values()}
    if len(widths) != 1:
        raise ValueError(
            f"{path}: inconsistent n_embd across directions: {widths}"
        )

    ks = {(v.shape[0] if v.dim() > 1 else 1) for v in out.values()}
    if len(ks) != 1:
        raise ValueError(
            f"{path}: direction count differs across layers: {sorted(ks)}"
        )
    k = ks.pop()
    if k != rank_declared:
        raise ValueError(
            f"{path}: glp.rank declares {rank_declared} but the tensors "
            f"carry {k} direction(s) per layer. Refusing."
        )
    if k > 1:
        # Per-direction alphas only commute on an orthonormal basis; the
        # producer orthogonalises at write time, and this is where the claim
        # is checked. |G - I| catches non-unit rows as well as cross terms.
        if str(meta.get("glp.orthonormal")).lower() not in ("true", "1"):
            raise ValueError(
                f"{path}: rank-{k} vector without glp.orthonormal=true — "
                f"per-direction alphas only commute on an orthonormal "
                f"basis. Refusing."
            )
        for idx, v in sorted(out.items()):
            off = float((v @ v.T - torch.eye(k)).abs().max())
            if off > 1e-3:
                raise ValueError(
                    f"{path}: layer {idx}: basis is not orthonormal "
                    f"(max |G-I| {off:.4f}) despite glp.orthonormal. "
                    f"Refusing."
                )

    # Cross-check the tensor names against the informational layer list.
    # These are written from the same source, so a disagreement means the
    # file was produced by a broken exporter. The names are what execute;
    # a one-layer shift degrades rather than fails (adjacent-layer refusal
    # directions are highly correlated), so this check is load-bearing.
    declared = meta.get("glp.layer_ids_zero_based")
    if declared:
        try:
            want = sorted(int(x) for x in declared.split(",") if x.strip())
        except ValueError:
            raise ValueError(
                f"{path}: glp.layer_ids_zero_based is not a comma list of "
                f"integers: {declared!r}"
            ) from None
        if want and want != sorted(out):
            raise ValueError(
                f"{path}: glp.layer_ids_zero_based declares layers "
                f"{want[0]}..{want[-1]} ({len(want)} entries) but the "
                f"direction tensors resolve to {sorted(out)[0]}.."
                f"{sorted(out)[-1]} ({len(out)} entries). The tensor names "
                f"are what get applied, so this file would steer the wrong "
                f"layers. Re-export it."
            )
    logger.info(
        "weightless GLP vector: %d steered layers, n_embd=%d, rank=%d, "
        "layers %s",
        len(out), next(iter(widths)), k, sorted(out),
    )
    return meta, out
# ---------------------------------------------------------------------------
# v5 reference reader
# ---------------------------------------------------------------------------
_V5_TARGET_RE = re.compile(r"target\.(pos|neg)\.(\d+)(?:\.(\d+))?")
_V5_BASIS_Q_RE = re.compile(r"basis\.Q\.(\d+)\.(\d+)")
_V5_BASIS_V_RE = re.compile(r"basis\.V\.(\d+)")
_V5_BASIS_MIX_RE = re.compile(r"basis\.mix\.(\d+)")
_V5_BASIS_TARGET_RE = re.compile(
    r"basis\.target\.(pos|neg)\.(\d+)")
_V5_GATE_W_RE = re.compile(r"gate\.w\.(\d+)(?:\.(\d+))?")
_V5_GATE_B_RE = re.compile(r"gate\.b\.(\d+)(?:\.(\d+))?")

_V5_KEYS = frozenset({
    "glp.enabled", "glp.gate", "glp.gate.activation",
})


@dataclass
class GLPVector:
    """One fully validated GLP file.

    directions values are always ``(k, H)`` tensors.  For ``basis`` they are
    ``basis.Q``; for ``set``/``project``/``add`` they are the direction stack.
    ``targets_pos``/``targets_neg`` are ``(k,)`` for ``set`` and ``basis``.
    ``basis_v`` is ``(k, k)``, ``basis_mix`` is ``(k,)``.
    """
    meta: dict
    mode: str
    enabled: bool
    directions: dict[int, torch.Tensor]
    targets_pos: dict[int, torch.Tensor] | None = None
    targets_neg: dict[int, torch.Tensor] | None = None
    basis_v: dict[int, torch.Tensor] | None = None
    basis_mix: dict[int, torch.Tensor] | None = None
    gate_w: dict[int, torch.Tensor] | None = None
    gate_b: dict[int, torch.Tensor] | None = None
    gate_activation: str = "identity"
    version: int = 5

    @property
    def rank(self) -> int:
        first = next(iter(self.directions.values()))
        return int(first.shape[0])

    def alphas(self, layer: int, alpha=None) -> torch.Tensor:
        """Effective per-direction strength at ``layer``.

        ``project``/``add`` keep the v1-v4 alpha model (alpha_default,
        dir_scales, layer_scales).  ``set``/``basis`` use the v5 rule: one
        scalar alpha, broadcast to every direction, and no scale keys.
        """
        if self.mode in ("set", "basis"):
            base = (self.meta.get("glp.alpha_default", 1.0)
                    if alpha is None else alpha)
            if isinstance(base, (list, tuple, torch.Tensor)):
                vals = torch.as_tensor(base, dtype=torch.float32).reshape(-1)
                if vals.numel() != self.rank:
                    raise ValueError(
                        f"alpha has {vals.numel()} entries, rank is {self.rank}")
            else:
                vals = torch.full((self.rank,), float(base),
                                  dtype=torch.float32)
            if not torch.isfinite(vals).all():
                raise ValueError("alpha is not finite")
            if float(vals.abs().max()) > 1.0 + 1e-6:
                raise ValueError(
                    "v5 set/basis alpha must be in [-1, 1]; use "
                    "glp.enabled=false for a no-op")
            return vals
        base = float(alpha if alpha is not None
                     else self.meta.get("glp.alpha_default", 1.0))
        raw = self.meta.get("glp.dir_scales")
        scales = ([float(x) for x in raw.split(",")] if raw
                  else [1.0] * self.rank)
        if len(scales) != self.rank:
            raise ValueError("glp.dir_scales does not match glp.rank")
        raw = self.meta.get("glp.layer_scales")
        lm = 1.0
        if raw:
            for pair in raw.split(","):
                L, _, m = pair.partition(":")
                if int(L) == layer:
                    lm = float(m)
        return torch.tensor([base * s * lm for s in scales],
                            dtype=torch.float32)


def _bool_meta(meta: dict, key: str, default: bool) -> bool:
    v = meta.get(key)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise ValueError(f"{key}={v!r} is not a boolean")


def _finite_tensor(path: str, name: str, arr: np.ndarray) -> torch.Tensor:
    a = np.asarray(arr, dtype=np.float32).reshape(-1)
    if not np.isfinite(a).all():
        raise ValueError(f"{path}: {name} must be finite (NaN/Inf is fatal)")
    if a.size == 0:
        raise ValueError(f"{path}: {name} is empty")
    return torch.from_numpy(a.copy())


def _v5_group_tensors(path: str, tensors: dict[str, np.ndarray]):
    directions: dict[int, dict[int, np.ndarray]] = {}
    basis_q: dict[int, dict[int, np.ndarray]] = {}
    basis_v: dict[int, np.ndarray] = {}
    basis_mix: dict[int, np.ndarray] = {}
    basis_tp: dict[int, np.ndarray] = {}
    basis_tn: dict[int, np.ndarray] = {}
    target_p: dict[int, dict[int, np.ndarray]] = {}
    target_n: dict[int, dict[int, np.ndarray]] = {}
    gate_w: dict[int, dict[int, np.ndarray]] = {}
    gate_b: dict[int, dict[int, np.ndarray]] = {}

    for name, arr in tensors.items():
        m = _DIRECTION_RE.fullmatch(name)
        if m:
            L, j = int(m.group(1)), int(m.group(2) or 0)
            directions.setdefault(L, {})[j] = arr
            continue
        m = _V5_TARGET_RE.fullmatch(name)
        if m:
            kind, L, j = m.group(1), int(m.group(2)), int(m.group(3) or 0)
            (target_p if kind == "pos" else target_n).setdefault(L, {})[j] = arr
            continue
        m = _V5_BASIS_Q_RE.fullmatch(name)
        if m:
            L, j = int(m.group(1)), int(m.group(2))
            basis_q.setdefault(L, {})[j] = arr
            continue
        m = _V5_BASIS_V_RE.fullmatch(name)
        if m:
            basis_v[int(m.group(1))] = arr
            continue
        m = _V5_BASIS_MIX_RE.fullmatch(name)
        if m:
            basis_mix[int(m.group(1))] = arr
            continue
        m = _V5_BASIS_TARGET_RE.fullmatch(name)
        if m:
            kind, L = m.group(1), int(m.group(2))
            (basis_tp if kind == "pos" else basis_tn)[L] = arr
            continue
        m = _V5_GATE_W_RE.fullmatch(name)
        if m:
            L, j = int(m.group(1)), int(m.group(2) or 0)
            gate_w.setdefault(L, {})[j] = arr
            continue
        m = _V5_GATE_B_RE.fullmatch(name)
        if m:
            L, j = int(m.group(1)), int(m.group(2) or 0)
            gate_b.setdefault(L, {})[j] = arr
            continue
        if name.startswith(("direction.", "target.", "basis.", "gate.",
                            "probe.")):
            raise ValueError(f"{path}: unexpected GLP tensor {name!r}")
    return (directions, basis_q, basis_v, basis_mix, basis_tp, basis_tn,
            target_p, target_n, gate_w, gate_b)


def _v5_orthonormal(path: str, layer: int, q: torch.Tensor) -> None:
    k = q.shape[0]
    off = q @ q.T - torch.eye(k, dtype=q.dtype)
    worst = float(off.abs().max())
    if worst > 1e-3:
        raise ValueError(
            f"{path}: layer {layer}: basis is not orthonormal "
            f"(max |Q^T Q - I| {worst:.2e}) -- refusing")


def _v5_alpha_default(meta: dict, mode: str) -> float:
    v = float(meta.get("glp.alpha_default", 1.0))
    if not math.isfinite(v):
        raise ValueError("glp.alpha_default must be finite")
    if mode in ("set", "basis") and abs(v) > 1.0 + 1e-6:
        raise ValueError(
            "v5 set/basis glp.alpha_default must be in [-1, 1]")
    return v


def _v5_canonical_hash(tensors: dict[str, np.ndarray]) -> str:
    """v5 grouped canonical order from docs/spec/GLP.md *Hashing*."""
    def parse(name: str):
        if name.startswith("basis."):
            m = re.fullmatch(r"basis\.(Q|V|mix|target\.pos|target\.neg)"
                             r"\.(\d+)(?:\.(\d+))?", name)
            if m is None:
                return (9, 0, 0, name)
            kind, L, j = m.group(1), int(m.group(2)), m.group(3)
            return (3, L, int(j) if j is not None else -1, name)
        for group, idx in (("direction", 0), ("probe", 1),
                           ("target", 2), ("gate", 4)):
            if name.startswith(group + "."):
                m = re.fullmatch(
                    rf"{group}\.(?:pos\.|neg\.|w\.|b\.)?(\d+)(?:\.(\d+))?",
                    name)
                if m is None:
                    return (9, 0, 0, name)
                return (idx, int(m.group(1)), int(m.group(2) or 0), name)
        return (9, 0, 0, name)

    h = hashlib.sha256()
    for name in sorted(tensors, key=parse):
        h.update(np.ascontiguousarray(
            np.asarray(tensors[name], dtype="<f4")).tobytes())
    return h.hexdigest()


def load_glp_vector(path: str,
                    hook: str = "residual_stream_post_layer") -> GLPVector:
    """Load and validate a v1-v7 GLP file as a :class:`GLPVector`.

    This is the canonical v5/v7 reader used by the reference Transformers
    lane. It is deliberately stricter than the legacy
    :func:`load_control_vector`: v5 and v7 modes return targets and basis
    matrices instead of only the direction stack, so an applier cannot
    silently apply v4 math to a v5/v7 file.
    """
    meta, tensors = read_gguf_cvec(path)
    mode = meta.get("glp.mode")
    if mode is None:
        raise ValueError(
            f"{path}: no glp.mode. Refusing to guess between add and project.")
    version = _int_meta(meta, "glp.spec_version", 1)
    if version < 1 or version > 7:
        raise ValueError(
            f"{path}: glp.spec_version={meta.get('glp.spec_version')!r} is "
            f"not implemented by this reader (1..7 are)")

    file_hook = meta.get("glp.hook_point")
    if file_hook != hook:
        raise ValueError(
            f"{path}: glp.hook_point={file_hook!r} does not match this hook "
            f"({hook}). Refusing to apply at the wrong site.")

    present_keys = {k for k in meta if k in _V5_KEYS}
    has_v5_tensors = any(
        n.startswith(("target.", "basis.", "gate.")) for n in tensors)
    if version < 5 and (mode in ("set", "basis") or present_keys
                        or has_v5_tensors):
        raise ValueError(
            f"{path}: v5 keys/tensors require glp.spec_version 5 "
            f"(file declares {version})")
    if mode not in ("project", "add", "set", "basis"):
        raise ValueError(f"{path}: glp.mode={mode!r} is not implemented")
    if version == 7 and mode not in ("set", "basis"):
        raise ValueError(
            f"{path}: v7 requires glp.mode set or basis (got {mode!r})")
    if version == 7 and any(n.startswith("gate.") for n in tensors):
        raise ValueError(
            f"{path}: v5 gate tensors are not valid in v7; use v6 "
            f"gate.<L> metadata only when the reader implements it")

    enabled = _bool_meta(meta, "glp.enabled", True)
    gate = str(meta.get("glp.gate", "none") or "none").lower()
    if gate not in ("none", "linear"):
        raise ValueError(f"{path}: glp.gate={gate!r} is not implemented")
    activation = str(meta.get("glp.gate.activation", "identity")
                     or "identity").lower()
    if activation not in ("identity", "sigmoid", "relu"):
        raise ValueError(
            f"{path}: glp.gate.activation={activation!r} is not implemented")
    if gate == "none" and "glp.gate.activation" in meta:
        raise ValueError(
            f"{path}: glp.gate.activation without glp.gate=linear is fatal")
    if version == 7 and gate != "none":
        raise ValueError(
            f"{path}: glp.gate is v5-only; v7 uses v6 gate.<L> keys")
    _V6_KEYS = {
        "glp.response_knee", "glp.layer_knees", "glp.gate_layer",
        "glp.gate_bias", "glp.gate_scope", "glp.gate_activation_default",
        "glp.mod_layer", "glp.mod_bias", "glp.mod_scope",
        "glp.apply_scope", "glp.preserve_norm",
    }
    if version == 7 and (_V6_KEYS & set(meta) or any(
            n.startswith(("gate.", "mod.")) for n in tensors)):
        raise ValueError(
            f"{path}: v6 gate/mod tensors are not implemented by this v7 "
            f"reference lane")
    if hook == "hc_fold_pre_engram":
        raise ValueError(f"{path}: v5 modes are not valid at an hc fold site")
    if meta.get("glp.clamp", "none") not in ("none", ""):
        raise ValueError(f"{path}: glp.clamp is not implemented by this lane")
    if "glp.layer_biases" in meta or any(
            n.startswith("probe.") for n in tensors):
        raise ValueError(f"{path}: probe./layer_biases are not implemented "
                         f"by this v5 reference lane")

    if mode in ("set", "basis"):
        if version not in (5, 7):
            raise ValueError(
                f"{path}: {mode} requires glp.spec_version 5 or 7 "
                f"(file declares {version})")
        if meta.get("glp.stream_convention") not in (None, "", "mean"):
            raise ValueError(
                f"{path}: {mode} requires stream_convention mean")
        if "glp.dir_scales" in meta or "glp.layer_scales" in meta:
            raise ValueError(
                f"{path}: glp.dir_scales/layer_scales are invalid with {mode}")

    (dirs_raw, q_raw, v_raw, mix_raw, btp_raw, btn_raw,
     tp_raw, tn_raw, gw_raw, gb_raw) = _v5_group_tensors(path, tensors)

    if mode == "basis":
        if not q_raw:
            raise ValueError(f"{path}: basis has no basis.Q tensors")
        if dirs_raw:
            raise ValueError(f"{path}: basis must use basis.Q, not direction.*")
        dir_src = q_raw
    else:
        dir_src = dirs_raw
        if q_raw:
            raise ValueError(f"{path}: basis.Q is only valid in mode=basis")
        if not dir_src:
            raise ValueError(f"{path}: no direction.* tensors found")

    direction_layers = sorted(dir_src)
    for L, js in dir_src.items():
        if sorted(js) != list(range(len(js))):
            raise ValueError(
                f"{path}: layer {L}: indices {sorted(js)} are not 0..k-1")
    k = len(dir_src[direction_layers[0]])
    if any(len(js) != k for js in dir_src.values()):
        raise ValueError(f"{path}: direction count differs across layers")

    rank_declared = _int_meta(meta, "glp.rank", k)
    if rank_declared != k:
        raise ValueError(
            f"{path}: glp.rank declares {rank_declared}, tensors carry {k}")
    if k > 1 and str(meta.get("glp.orthonormal")).lower() not in (
            "true", "1", "yes"):
        raise ValueError(
            f"{path}: rank-{k} requires glp.orthonormal=true")

    directions: dict[int, torch.Tensor] = {}
    for L in direction_layers:
        rows = [_finite_tensor(path, f"direction.{L}.{j}", dir_src[L][j])
                for j in sorted(dir_src[L])]
        d = torch.stack(rows)
        norms = d.norm(dim=1)
        if not torch.isfinite(norms).all() or float(norms.min()) <= 0:
            raise ValueError(f"{path}: zero/non-finite direction at layer {L}")
        if mode in ("set", "basis"):
            d = d / norms.unsqueeze(1)
        if k > 1:
            _v5_orthonormal(path, L, d)
        directions[L] = d

    widths = {int(d.shape[1]) for d in directions.values()}
    if len(widths) != 1:
        raise ValueError(f"{path}: inconsistent direction widths {widths}")
    width = widths.pop()

    targets_pos = targets_neg = None
    if mode in ("set", "basis"):
        src_p, src_n = (tp_raw, tn_raw) if mode == "set" else (btp_raw, btn_raw)
        if set(src_p) != set(direction_layers) or \
                set(src_n) != set(direction_layers):
            raise ValueError(
                f"{path}: {mode} requires target.pos/neg on every layer "
                f"{direction_layers}")
        targets_pos, targets_neg = {}, {}
        for L in direction_layers:
            if mode == "set":
                p = torch.stack([
                    _finite_tensor(path, f"target.pos.{L}.{j}", src_p[L][j])
                    for j in sorted(src_p[L])])
                n = torch.stack([
                    _finite_tensor(path, f"target.neg.{L}.{j}", src_n[L][j])
                    for j in sorted(src_n[L])])
            else:
                p = _finite_tensor(path, f"basis.target.pos.{L}", src_p[L])
                n = _finite_tensor(path, f"basis.target.neg.{L}", src_n[L])
            if p.numel() != k or n.numel() != k:
                raise ValueError(
                    f"{path}: layer {L}: target must have {k} values")
            targets_pos[L], targets_neg[L] = p, n

    basis_v = basis_mix = None
    if mode == "basis":
        if set(v_raw) - set(direction_layers):
            raise ValueError(f"{path}: basis.V on a layer without basis.Q")
        if set(mix_raw) - set(direction_layers):
            raise ValueError(f"{path}: basis.mix on a layer without basis.Q")
        for L in direction_layers:
            if L in v_raw:
                v = _finite_tensor(path, f"basis.V.{L}", v_raw[L])
                if v.numel() != k * k:
                    raise ValueError(f"{path}: basis.V.{L} must be {k}x{k}")
                v = v.reshape(k, k)
                try:
                    cond = float(np.linalg.cond(v.numpy(), np.inf))
                except np.linalg.LinAlgError:
                    cond = math.inf
                if not math.isfinite(cond) or cond > 1e4:
                    raise ValueError(
                        f"{path}: basis.V.{L} is not invertible with "
                        f"cond_inf <= 1e4 (got {cond})")
                basis_v = basis_v or {}
                basis_v[L] = v
            if L in mix_raw:
                m = _finite_tensor(path, f"basis.mix.{L}", mix_raw[L])
                if m.numel() != k or float(m.min()) < -1e-6 \
                        or float(m.max()) > 1.0 + 1e-6:
                    raise ValueError(
                        f"{path}: basis.mix.{L} must be {k} values in [0,1]")
                basis_mix = basis_mix or {}
                basis_mix[L] = m.clamp(0.0, 1.0)
        basis_v = basis_v or {L: torch.eye(k, dtype=torch.float32)
                              for L in direction_layers}
        basis_mix = basis_mix or {L: torch.ones(k, dtype=torch.float32)
                                  for L in direction_layers}

    gate_w = gate_b = None
    if gate == "linear":
        if set(gw_raw) != set(direction_layers) or \
                set(gb_raw) != set(direction_layers):
            raise ValueError(
                f"{path}: glp.gate=linear requires gate.w and gate.b on "
                f"every steered layer")
        gate_w, gate_b = {}, {}
        for L in direction_layers:
            if sorted(gw_raw[L]) != list(range(k)) or \
                    sorted(gb_raw[L]) != list(range(k)):
                raise ValueError(
                    f"{path}: layer {L}: gate.w/gate.b must cover 0..k-1")
            w = torch.stack([
                _finite_tensor(path, f"gate.w.{L}.{j}", gw_raw[L][j])
                for j in range(k)])
            b = torch.stack([
                _finite_tensor(path, f"gate.b.{L}.{j}", gb_raw[L][j])
                for j in range(k)]).reshape(k)
            if w.shape[1] != width or b.numel() != k:
                raise ValueError(
                    f"{path}: layer {L}: gate width/shape does not match")
            gate_w[L], gate_b[L] = w, b

    sha = meta.get("glp.content_sha256")
    if sha:
        actual = _v5_canonical_hash(tensors)
        if actual != sha:
            raise ValueError(
                f"{path}: glp.content_sha256 {str(sha)[:16]}… does not "
                f"recompute over the tensor bytes ({actual[:16]}…)")

    declared = meta.get("glp.layer_ids_zero_based")
    if declared:
        want = sorted(int(x) for x in declared.split(",") if x.strip())
        if want and want != direction_layers:
            raise ValueError(
                f"{path}: glp.layer_ids_zero_based {want} != tensor layers "
                f"{direction_layers}")

    _v5_alpha_default(meta, mode)
    return GLPVector(
        meta=meta, mode=mode, enabled=enabled, directions=directions,
        targets_pos=targets_pos, targets_neg=targets_neg,
        basis_v=basis_v, basis_mix=basis_mix,
        gate_w=gate_w, gate_b=gate_b, gate_activation=activation,
        version=version)
