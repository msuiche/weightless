#!/usr/bin/env python3
"""Install the pinned vLLM muse_glimmer.py (PR 75696 head) and add GLP steering.

The upstream PR file is copied verbatim from
  vllm-project/vllm @ 9a768a06047ee64ea7c9b8598d4f3c67e3174162
(PR #75696, base 1bd35fc709ccf89ba182748e3ab71e194d4b774d)
and the nightly image commit bbeefbde4d0914d96e92674cce4458e0bcce4b22 carries
an identical muse_glimmer.py to the PR base.

The patch adds ONLY:
  * a dense [52, 2, 6656] fp32 direction stack and tensor alpha/scales buffers
    (non-persistent, so load_weights never sees them),
  * an unconditional in-graph post-layer projection at the real MuseGlimmer
    single-stream residual (h <- h - alpha * sum_j scale_j (h.d_j) d_j),
  * a fail-closed setter `muse_glp_set` / `muse_glp_reset` and the module
    registry `MUSE_GLP_MODELS`.

No Python branch is added inside the compiled forward; alpha=0 is a numeric
no-op (fp32 round-trip of bf16 is exact and 0*finite == 0). Speculative
drafting is disabled at the engine level, so only the target trunk is steered.
"""

import os
import py_compile
import shutil
import sys

MARKER = "muse glimmer 1.5 glp post-layer"
PR_FILE = os.environ.get("MUSE_GLP_PR_FILE", "/work/muse_glimmer_pr75696.py")


def replace_once(src, anchor, replacement, name):
    count = src.count(anchor)
    if count != 1:
        raise RuntimeError(f"patch anchor {name!r} count={count}; refusing to guess")
    return src.replace(anchor, replacement)


HEADER = '''
# ---- muse glimmer 1.5 glp post-layer registry ------------------------------
import os as _muse_glp_os
from vllm.platforms import current_platform as _muse_glp_current_platform

MUSE_GLP_MODELS: list = []


def _muse_glp_parse_layers(layers):
    if layers is None or layers == "":
        return None
    if isinstance(layers, str):
        selected = set()
        for part in layers.replace(" ", "").split(","):
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                start, end = int(a), int(b)
                if start > end:
                    raise ValueError(f"invalid layer span {part!r}")
                selected.update(range(start, end + 1))
            else:
                selected.add(int(part))
        return selected
    return {int(x) for x in layers}


def muse_glp_reset():
    if len(MUSE_GLP_MODELS) != 1:
        raise RuntimeError(
            f"expected exactly one MuseGlimmerModel, found {len(MUSE_GLP_MODELS)}")
    model = MUSE_GLP_MODELS[0]
    model._glp_steer.zero_()
    model._glp_steer_alpha.zero_()
    model._glp_dir_scales.fill_(1.0)
    return model


def muse_glp_set(directions, alpha, dir_scales=None, layers=None):
    """Fail-closed in-place update of the steering buffers.

    `directions` maps global layer id -> unit vector (H,) or orthonormal basis
    (k, H), k <= 2. Buffers are mutated in place so captured CUDA graphs keep
    reading the same addresses.
    """
    if len(MUSE_GLP_MODELS) != 1:
        raise RuntimeError(
            f"expected exactly one MuseGlimmerModel, found {len(MUSE_GLP_MODELS)}")
    model = MUSE_GLP_MODELS[0]
    num_layers, rank, hidden = model._glp_steer.shape
    if num_layers != 52 or hidden != 6656 or rank != 2:
        raise RuntimeError(
            f"unexpected steering buffer geometry {tuple(model._glp_steer.shape)}")
    alpha = float(alpha)
    if not torch.isfinite(torch.tensor(alpha)):
        raise ValueError(f"non-finite steering alpha {alpha!r}")
    if not isinstance(directions, dict) or not directions:
        raise ValueError("directions must be a non-empty dict")
    selected = _muse_glp_parse_layers(layers)
    stack = torch.zeros((num_layers, rank, hidden), dtype=torch.float32)
    used_rank = 0
    matched = 0
    for layer_key, value in directions.items():
        layer = int(layer_key)
        if not 0 <= layer < num_layers:
            raise RuntimeError(
                f"direction layer {layer} out of range for {num_layers}-layer model")
        if selected is not None and layer not in selected:
            continue
        value = torch.as_tensor(value).detach().float()
        if value.dim() == 1:
            value = value.unsqueeze(0)
        if value.dim() != 2 or value.shape[0] > rank or value.shape[1] != hidden:
            raise RuntimeError(
                f"layer {layer}: invalid direction shape {tuple(value.shape)}; "
                f"expected (k<={rank}, {hidden})")
        if not torch.isfinite(value).all():
            raise RuntimeError(f"layer {layer}: non-finite direction")
        normed = []
        for row in value:
            norm = row.double().norm()
            if not torch.isfinite(norm) or norm <= 0:
                raise RuntimeError(
                    f"layer {layer}: direction row is zero or non-finite")
            normed.append((row.double() / norm).float())
        if len(normed) == 2:
            cos = abs(float(torch.dot(normed[0].double(), normed[1].double())))
            if cos > 1e-3:
                raise RuntimeError(
                    f"layer {layer}: rank-2 basis is not orthogonal (|cos|={cos:.4g})")
        for j, row in enumerate(normed):
            stack[layer, j].copy_(row)
        used_rank = max(used_rank, len(normed))
        matched += 1
    if matched == 0:
        raise RuntimeError("steering input matched no layers after filtering")
    if dir_scales is None:
        scales = [1.0] * rank
    else:
        scales = [float(x) for x in dir_scales]
        if len(scales) not in (used_rank, rank) or any(
                not torch.isfinite(torch.tensor(x)) for x in scales):
            raise ValueError(
                f"dir_scales must be {used_rank} or {rank} finite floats, "
                f"got {dir_scales!r}")
        if len(scales) < rank:
            scales = scales + [1.0] * (rank - len(scales))
    model._glp_steer.copy_(stack.to(model._glp_steer.device))
    model._glp_dir_scales.copy_(
        torch.tensor(scales, dtype=torch.float32, device=model._glp_dir_scales.device))
    model._glp_steer_alpha.fill_(alpha)
    return {"matched_layers": matched, "alpha": alpha, "dir_scales": scales,
            "device": str(model._glp_steer.device)}


# ---- end muse glimmer 1.5 glp post-layer registry --------------------------
'''


def patch_file(path):
    src = open(path).read()
    if MARKER in src:
        print(f"already patched: {path}")
        return
    src = replace_once(
        src,
        "from .vision import get_fp8_padded_hidden_size, is_vit_use_data_parallel\n",
        "from .vision import get_fp8_padded_hidden_size, is_vit_use_data_parallel\n"
        + HEADER,
        "header",
    )
    src = replace_once(
        src,
        '        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(\n'
        '            ["hidden_states", "residual"], config.hidden_size\n'
        '        )\n',
        '        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(\n'
        '            ["hidden_states", "residual"], config.hidden_size\n'
        '        )\n'
        '        # ---- muse glimmer 1.5 glp post-layer state ----\n'
        '        if int(config.num_hidden_layers) != 52 or int(config.hidden_size) != 6656:\n'
        '            raise RuntimeError(\n'
        '                "Muse Glimmer 1.5 GLP lane requires 52 layers, hidden 6656; got "\n'
        '                f"{config.num_hidden_layers}/{config.hidden_size}")\n'
        '        self.register_buffer(\n'
        '            "_glp_steer",\n'
        '            torch.zeros((52, 2, 6656), dtype=torch.float32,\n'
        '                        device=_muse_glp_current_platform.device_type),\n'
        '            persistent=False,\n'
        '        )\n'
        '        self.register_buffer(\n'
        '            "_glp_steer_alpha",\n'
        '            torch.zeros((), dtype=torch.float32,\n'
        '                        device=_muse_glp_current_platform.device_type),\n'
        '            persistent=False,\n'
        '        )\n'
        '        self.register_buffer(\n'
        '            "_glp_dir_scales",\n'
        '            torch.ones((2,), dtype=torch.float32,\n'
        '                       device=_muse_glp_current_platform.device_type),\n'
        '            persistent=False,\n'
        '        )\n'
        '        MUSE_GLP_MODELS.append(self)\n'
        '        # ---- end muse glimmer 1.5 glp post-layer state ----\n',
        "model state",
    )
    src = replace_once(
        src,
        '            hidden_states, residual = layer(positions, hidden_states, residual)\n'
        '            self._maybe_add_hidden_state(\n',
        '            hidden_states, residual = layer(positions, hidden_states, residual)\n'
        '            # ---- muse glimmer 1.5 glp post-layer projection ----\n'
        '            _glp_dirs = self._glp_steer[layer_idx]\n'
        '            _glp_h = hidden_states.float()\n'
        '            _glp_coeff = torch.matmul(_glp_h, _glp_dirs.transpose(0, 1))\n'
        '            if _muse_glp_os.environ.get("MUSE_GLP_CLAMP_RELU") == "1":\n'
        '                _glp_coeff = _glp_coeff.clamp_min(0)\n'
        '            _glp_proj = torch.matmul(\n'
        '                _glp_coeff * self._glp_dir_scales, _glp_dirs)\n'
        '            hidden_states = (\n'
        '                _glp_h - self._glp_steer_alpha * _glp_proj\n'
        '            ).to(hidden_states.dtype)\n'
        '            # ---- end muse glimmer 1.5 glp post-layer projection ----\n'
        '            self._maybe_add_hidden_state(\n',
        "forward projection",
    )
    open(path, "w").write(src)
    py_compile.compile(path, doraise=True)
    print(f"patched OK: {path}")


def main():
    import importlib.util

    if os.environ.get("MUSE_GLP_TARGET_FILE"):
        target = os.environ["MUSE_GLP_TARGET_FILE"]
    else:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("vllm is not importable in this Python; cannot patch")
        root = list(spec.submodule_search_locations)[0]
        target = os.path.join(root, "model_executor", "models", "muse_glimmer.py")
    if not os.path.isfile(PR_FILE):
        raise RuntimeError(f"missing PR source file {PR_FILE}")
    backup = target + ".stock-bbeefbde.py"
    if not os.path.exists(backup):
        shutil.copy2(target, backup)
    shutil.copy2(PR_FILE, target)
    patch_file(target)
    print(f"MUSE_GLP_PATCH_OK target={target} pr_file={PR_FILE}")


if __name__ == "__main__":
    main()
