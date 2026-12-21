#!/usr/bin/env python3
"""Fail-closed GLP candidate loader for the Muse Glimmer 1.5 runtime."""

import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, "/work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import captain_vector as cv  # noqa: E402
import apply_transformers as at  # noqa: E402
import vllm.model_executor.models.muse_glimmer as mg  # noqa: E402

MODEL = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"
NUM_LAYERS = 52
HIDDEN = 6656
HOOK = "residual_stream_post_layer"
MARKER = "muse glimmer 1.5 glp post-layer"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _srcdoc_ok():
    path = mg.__file__
    src = open(path).read()
    if MARKER not in src:
        raise RuntimeError(f"vllm muse_glimmer.py at {path} is not GLP-patched")
    return path


def _check_meta(meta):
    expected = {
        "glp.mode": "project",
        "glp.hook_point": HOOK,
        "glp.derived_at": HOOK,
        "glp.base_model": MODEL,
        "glp.base_revision": REVISION,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise RuntimeError(
                f"GGUF metadata {key}={meta.get(key)!r}, expected {value!r}")
    version = int(meta.get("glp.spec_version", 0))
    if version == 3:
        if "glp.stream_convention" in meta:
            raise RuntimeError("regular v3 file unexpectedly carries stream_convention")
    elif version == 4:
        if meta.get("glp.stream_convention") != "single":
            raise RuntimeError("v4 file requires stream_convention=single")
    else:
        raise RuntimeError(
            f"GGUF spec_version={meta.get('glp.spec_version')!r}, expected 3 or 4")
    if meta.get("glp.clamp", "none") != "none":
        raise RuntimeError("clamping GLP vectors are not supported by this runtime")
    if int(meta.get("glp.rank", 0)) not in (1, 2):
        raise RuntimeError(f"unsupported GLP rank {meta.get('glp.rank')!r}")


def _normalise_dirs(directions, rank_hint=None):
    out = {}
    if not isinstance(directions, dict) or not directions:
        raise RuntimeError("candidate direction mapping is empty or not a dict")
    for layer_key, value in directions.items():
        layer = int(layer_key)
        if not 0 <= layer < NUM_LAYERS:
            raise RuntimeError(
                f"direction layer {layer} out of range (0..{NUM_LAYERS - 1})")
        value = torch.as_tensor(value).detach().float()
        if value.dim() == 1:
            value = value.unsqueeze(0)
        if value.dim() != 2 or value.shape[1] != HIDDEN or value.shape[0] > 2:
            raise RuntimeError(
                f"layer {layer}: invalid direction shape {tuple(value.shape)}")
        if rank_hint is not None and value.shape[0] != rank_hint:
            raise RuntimeError(
                f"layer {layer}: rank {value.shape[0]} != declared {rank_hint}")
        if not torch.isfinite(value).all():
            raise RuntimeError(f"layer {layer}: non-finite direction")
        rows = []
        for row in value:
            norm = row.double().norm()
            if not torch.isfinite(norm) or norm <= 0:
                raise RuntimeError(f"layer {layer}: zero/non-finite direction")
            rows.append((row.double() / norm).float())
        if len(rows) == 2:
            if abs(float(torch.dot(rows[0].double(), rows[1].double()))) > 1e-3:
                raise RuntimeError(f"layer {layer}: rank-2 basis not orthogonal")
        out[layer] = torch.stack(rows)
    return out


def reset():
    _srcdoc_ok()
    mg.muse_glp_reset()
    return {"reset": True, "models": len(mg.MUSE_GLP_MODELS)}


def load_candidate(path, alpha=None, layers=None, dir_scales=None):
    """Load and apply a .gguf or .pt candidate; fail closed on any violation."""
    vllm_file = _srcdoc_ok()
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    file_sha = _sha256_file(path)
    if path.endswith(".gguf"):
        issues = []
        rc = cv.validate_gguf(path, out=issues.append)
        if rc != 0 or any(i.strip().startswith(("[FAIL]", "[WARN]"))
                          for i in issues):
            raise RuntimeError(
                f"canonical GLP validation failed rc={rc}: "
                f"{[i for i in issues if i.strip().startswith(('[FAIL]', '[WARN]'))]}")
        meta, loaded, alphas = at.load_glp(path)
        _check_meta(meta)
        rank = int(meta["glp.rank"])
        directions = _normalise_dirs(loaded, rank_hint=rank)
        if alpha is None:
            alpha = float(meta["glp.alpha_default"])
        if dir_scales is None:
            raw_scales = meta.get("glp.dir_scales")
            if raw_scales:
                dir_scales = [float(x) for x in raw_scales.split(",")]
            else:
                dir_scales = [1.0] * rank
        if len(dir_scales) != rank:
            raise RuntimeError(
                f"dir_scales length {len(dir_scales)} != rank {rank}")
        info = {
            "path": path,
            "file_sha256": file_sha,
            "content_sha256": meta.get("glp.content_sha256"),
            "rank": rank,
            "alpha_default": float(meta["glp.alpha_default"]),
            "layers_declared": meta.get("glp.layer_ids_zero_based"),
            "meta_spec_version": int(meta["glp.spec_version"]),
            "stream_convention": meta.get("glp.stream_convention"),
        }
    elif path.endswith(".pt"):
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(raw, dict) and isinstance(raw.get("per_layer"), dict):
            raw = raw["per_layer"]
        directions = _normalise_dirs(raw)
        ranks = {v.shape[0] for v in directions.values()}
        if len(ranks) != 1:
            raise RuntimeError(f"mixed ranks in {path}: {sorted(ranks)}")
        rank = ranks.pop()
        if alpha is None:
            alpha = 1.0
        if dir_scales is None:
            dir_scales = [1.0] * rank
        if len(dir_scales) != rank:
            raise RuntimeError(
                f"dir_scales length {len(dir_scales)} != rank {rank}")
        info = {"path": path, "file_sha256": file_sha, "rank": rank}
    else:
        raise RuntimeError(f"unsupported candidate extension: {path}")

    result = mg.muse_glp_set(
        directions, float(alpha), dir_scales=dir_scales, layers=layers)
    info.update(result)
    info["vllm_file"] = vllm_file
    info["models"] = len(mg.MUSE_GLP_MODELS)
    info["layer_ids"] = sorted(directions)
    return info
