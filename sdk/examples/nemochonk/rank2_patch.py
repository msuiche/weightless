#!/usr/bin/env python3
"""Add backward-compatible rank-2 per-stream GLP projection to NemoChonk."""

import os
import py_compile

MODEL_FILE = os.environ.get(
    "NEMOCHONK_MODEL_PY",
    "/opt/vllm/vllm/models/mistral/mistral_large5/nvidia/model.py",
)
MARKER = "nemochonk glp rank 2"


def replace_once(src, anchor, replacement, name):
    count = src.count(anchor)
    if count != 1:
        raise RuntimeError(f"{name} anchor count={count}")
    return src.replace(anchor, replacement)


def main():
    src = open(MODEL_FILE).read()
    if MARKER in src:
        return
    old_project = '''def _nemochonk_glp_project(value, direction, alpha):
    hidden = direction.numel()
    wide = value.shape[-1] == 3 * hidden
    if not wide and value.shape[-1] != hidden:
        raise RuntimeError(f"projection width {value.shape[-1]} != {hidden}")
    streams = value.unflatten(-1, (3, hidden)) if wide else value
    stream_fp32 = streams.float()
    coefficient = stream_fp32 @ direction
    projected = (stream_fp32 - alpha * coefficient.unsqueeze(-1) * direction
                 ).to(streams.dtype)
    return projected.flatten(-2) if wide else projected'''
    new_project = '''def _nemochonk_glp_project(value, direction, alpha):
    # ---- nemochonk glp rank 2: sequential per-stream projections ----
    hidden = direction.shape[-1]
    wide = value.shape[-1] == 3 * hidden
    if not wide and value.shape[-1] != hidden:
        raise RuntimeError(f"projection width {value.shape[-1]} != {hidden}")
    projected = value.unflatten(-1, (3, hidden)) if wide else value
    working = projected.float()
    for row in range(direction.shape[0]):
        unit = direction[row]
        strength = alpha if alpha.ndim == 0 else alpha[row]
        coefficient = working @ unit
        if os.environ.get("NEMOCHONK_CLAMP_RELU") == "1":
            coefficient = coefficient.clamp_min(0)
        working = working - strength * coefficient.unsqueeze(-1) * unit
    projected = working.to(projected.dtype)
    return projected.flatten(-2) if wide else projected'''
    src = replace_once(
        src,
        "raw = {layer: value[0] for layer, value in grouped.items()}",
        "raw = {layer: value for layer, value in grouped.items()}",
        "GGUF full rank",
    )
    src = replace_once(src, old_project, new_project, "project")
    src = replace_once(
        src,
        "        self.register_buffer('_glp_steer_alpha', torch.zeros(\n"
        "            (), dtype=torch.float32, device=current_platform.device_type),\n"
        "            persistent=False)\n",
        "        self.register_buffer('_glp_steer_alpha', torch.zeros(\n"
        "            (), dtype=torch.float32, device=current_platform.device_type),\n"
        "            persistent=False)\n"
        "        self.register_buffer('_glp_steer_dir_scales', torch.ones(\n"
        "            (len(self.layer_specs), 3), dtype=torch.float32,\n"
        "            device=current_platform.device_type), persistent=False)\n",
        "direction scale buffer",
    )
    src = replace_once(
        src,
        "            self.layers[layer_idx].register_buffer(\n"
        "                '_glp_steer_alpha', self._glp_steer_alpha, persistent=False)\n",
        "            self.layers[layer_idx].register_buffer(\n"
        "                '_glp_steer_alpha', self._glp_steer_alpha, persistent=False)\n"
        "            self.layers[layer_idx].register_buffer(\n"
        "                '_glp_steer_dir_scales', self._glp_steer_dir_scales,\n"
        "                persistent=False)\n",
        "direction scale registration",
    )
    src = replace_once(
        src,
        "(len(self.layer_specs), config.hidden_size), dtype=torch.float32,",
        "(len(self.layer_specs), 3, config.hidden_size), dtype=torch.float32,",
        "rank buffer",
    )
    src = replace_once(
        src,
        '        if int(meta.get("glp.rank", 1)) != 1:\n'
        '            raise RuntimeError("NemoChonk runtime is rank-1 only")\n',
        '        if int(meta.get("glp.rank", 1)) not in (1, 2, 3):\n'
        '            raise RuntimeError("NemoChonk runtime supports rank 1, 2, or 3")\n',
        "GGUF rank",
    )
    src = replace_once(
        src,
        "meta, grouped, _ = at.load_glp(path)",
        "meta, grouped, gguf_alphas = at.load_glp(path)",
        "GGUF alphas",
    )
    src = replace_once(
        src,
        "    owner._glp_content_sha256 = None\n",
        "    owner._glp_content_sha256 = None\n    owner._glp_steer_dir_scales.fill_(1.0)\n",
        "direction scale reset",
    )
    src = replace_once(
        src,
        "        owner._glp_content_sha256 = meta[\"glp.content_sha256\"]\n",
        "        owner._glp_content_sha256 = meta[\"glp.content_sha256\"]\n"
        "        for layer, values in gguf_alphas.items():\n"
        "            if len(values) != grouped[layer].shape[0]:\n"
        "                raise RuntimeError(f\"layer {layer} alpha/rank mismatch\")\n"
        "            owner._glp_steer_dir_scales[layer, :len(values)] = torch.tensor(\n"
        "                values, dtype=torch.float32, device=owner._glp_steer.device)\n",
        "GGUF alpha application",
    )
    for value_name in ("residual_streams", "update", "extra_update"):
        indent = "                " if value_name == "extra_update" else "            "
        src = replace_once(
            src,
            f"\n{indent}{value_name}, direction, self._glp_steer_alpha)",
            f"\n{indent}{value_name}, direction, self._glp_steer_alpha * "
            "self._glp_steer_dir_scales[self.layer_idx])",
            f"{value_name} scale",
        )
    src = replace_once(
        src,
        "        if spec.get(\"alpha\") is not None:\n",
        "        if spec.get(\"dir_scales\") is not None:\n"
        "            values = [float(value) for value in spec[\"dir_scales\"]]\n"
        "            if not 1 <= len(values) <= owner._glp_steer_dir_scales.shape[1] or any(value < 0 for value in values):\n"
        "                raise RuntimeError(\"dir_scales must contain one nonnegative value per direction\")\n"
        "            owner._glp_steer_dir_scales.fill_(1.0)\n"
        "            for row, value in enumerate(values):\n"
        "                owner._glp_steer_dir_scales[:, row].fill_(value)\n"
        "            ack[\"dir_scales\"] = values\n"
        "        if spec.get(\"alpha\") is not None:\n",
        "direction scale control",
    )
    old_load = '''        value = value.detach().float().reshape(-1)
        if value.numel() != owner._glp_steer.shape[1]:
            raise RuntimeError(f"layer {layer} width {value.numel()} != "
                               f"{owner._glp_steer.shape[1]}")
        norm = value.norm()
        if not torch.isfinite(norm) or norm <= 0:
            raise RuntimeError(f"layer {layer} has invalid direction norm")
        directions[layer] = value / norm'''
    new_load = '''        value = value.detach().float()
        if value.ndim == 1:
            value = value.unsqueeze(0)
        if value.ndim != 2 or value.shape[-1] != owner._glp_steer.shape[-1]:
            raise RuntimeError(f"layer {layer} has invalid direction shape {value.shape}")
        if not 1 <= value.shape[0] <= owner._glp_steer.shape[1]:
            raise RuntimeError(f"layer {layer} rank {value.shape[0]} is unsupported")
        norms = value.norm(dim=-1)
        if not torch.isfinite(norms).all() or torch.any(norms <= 0):
            raise RuntimeError(f"layer {layer} has invalid direction norm")
        value = value / norms.unsqueeze(-1)
        if value.shape[0] > 1:
            gram = value @ value.T
            off_diagonal = gram - torch.diag(torch.diag(gram))
            if off_diagonal.abs().max() > 1e-3:
                raise RuntimeError(f"layer {layer} basis is not orthonormal")
        directions[layer] = value'''
    src = replace_once(src, old_load, new_load, "direction load")
    src = replace_once(
        src,
        "        owner._glp_steer[layer] = value.to(owner._glp_steer.device)",
        "        owner._glp_steer[layer, :value.shape[0]] = value.to(owner._glp_steer.device)",
        "direction assignment",
    )
    open(MODEL_FILE, "w").write(src)
    py_compile.compile(MODEL_FILE, doraise=True)
    print("NEMOCHONK_RANK2_PATCH_OK")


if __name__ == "__main__":
    main()
