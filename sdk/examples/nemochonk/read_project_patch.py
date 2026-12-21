#!/usr/bin/env python3
"""Project NemoChonk's learned wide-residual read at the capture site."""

import os
import py_compile

MODEL = os.environ.get(
    "NEMOCHONK_MODEL_PY",
    "/opt/vllm/vllm/models/mistral/mistral_large5/nvidia/model.py",
)
WIDE = os.environ.get(
    "NEMOCHONK_WIDE_PY",
    "/opt/vllm/vllm/models/mistral/mistral_large5/nvidia/wide_residual.py",
)
MARKER = "nemochonk glp learned-read projection"


def replace_once(src, anchor, replacement, name):
    count = src.count(anchor)
    if count != 1:
        raise RuntimeError(f"{name} anchor count={count}")
    return src.replace(anchor, replacement)


def main():
    src = open(MODEL).read()
    if MARKER not in src:
        old = '''        direction = self._glp_steer[self.layer_idx]
        residual_streams = _nemochonk_glp_project(
            residual_streams, direction, self._glp_steer_alpha * self._glp_steer_dir_scales[self.layer_idx])
        update = _nemochonk_glp_project(
            update, direction, self._glp_steer_alpha * self._glp_steer_dir_scales[self.layer_idx])
        if extra_update is not None:
            extra_update = _nemochonk_glp_project(
                extra_update, direction, self._glp_steer_alpha * self._glp_steer_dir_scales[self.layer_idx])
'''
        new = '''        if os.environ.get("NEMOCHONK_READ_PROJECT") != "1":
            direction = self._glp_steer[self.layer_idx]
            residual_streams = _nemochonk_glp_project(
                residual_streams, direction, self._glp_steer_alpha * self._glp_steer_dir_scales[self.layer_idx])
            update = _nemochonk_glp_project(
                update, direction, self._glp_steer_alpha * self._glp_steer_dir_scales[self.layer_idx])
            if extra_update is not None:
                extra_update = _nemochonk_glp_project(
                    extra_update, direction, self._glp_steer_alpha * self._glp_steer_dir_scales[self.layer_idx])
'''
        src = replace_once(src, old, new, "disable hyperstream projection")
        src = replace_once(
            src,
            "            reads_for(self.next_wide_reads()),\n            reduce_update=reduce_update,\n",
            "            reads_for(self.next_wide_reads()),\n"
            "            reduce_update=reduce_update,\n"
            "            glp_direction=self._glp_steer[self.layer_idx],\n"
            "            glp_alpha=(self._glp_steer_alpha *\n"
            "                       self._glp_steer_dir_scales[self.layer_idx]),\n"
            "            glp_probe=(self._glp_read_probe[self.layer_idx]\n"
            "                       if self._glp_oblique else None),\n"
            "            glp_bias=(self._glp_layer_bias[self.layer_idx]\n"
            "                      if self._glp_oblique else None),\n",
            "read projection arguments",
        )
        src = replace_once(
            src,
            "        for layer_idx in range(self.start_layer, self.end_layer):\n",
            "        self.register_buffer('_glp_read_probe', torch.zeros(\n"
            "            (len(self.layer_specs), 3, config.hidden_size), dtype=torch.float32,\n"
            "            device=current_platform.device_type), persistent=False)\n"
            "        self.register_buffer('_glp_layer_bias', torch.zeros(\n"
            "            (len(self.layer_specs), 3), dtype=torch.float32,\n"
            "            device=current_platform.device_type), persistent=False)\n"
            "        self._glp_oblique_layers = set()\n"
            "        probe_path = os.environ.get('NEMOCHONK_PROBE_PATH', '')\n"
            "        bias_path = os.environ.get('NEMOCHONK_BIAS_PATH', '')\n"
            "        self._glp_oblique = bool(probe_path or bias_path)\n"
            "        if self._glp_oblique:\n"
            "            if not probe_path or not bias_path:\n"
            "                raise RuntimeError('oblique projection requires probe and bias files')\n"
            "            probes = torch.load(probe_path, map_location='cpu', weights_only=True)\n"
            "            biases = torch.load(bias_path, map_location='cpu', weights_only=True)\n"
            "            if set(probes) != set(biases):\n"
            "                raise RuntimeError('oblique probe/bias layer mismatch')\n"
            "            self._glp_oblique_layers = set(probes)\n"
            "            for layer, value in probes.items():\n"
            "                if value.ndim != 2 or value.shape[0] > 3 or value.shape[1] != config.hidden_size:\n"
            "                    raise RuntimeError(f'invalid oblique probe shape at {layer}')\n"
            "                if not torch.isfinite(value).all() or not torch.isfinite(biases[layer]).all():\n"
            "                    raise RuntimeError(f'non-finite oblique data at {layer}')\n"
            "                self._glp_read_probe[layer, :value.shape[0]].copy_(value)\n"
            "                self._glp_layer_bias[layer, :value.shape[0]].copy_(biases[layer])\n"
            "        for layer_idx in range(self.start_layer, self.end_layer):\n",
            "oblique buffers",
        )
        src = replace_once(
            src,
            "            self.layers[layer_idx].register_buffer(\n"
            "                '_glp_steer_dir_scales', self._glp_steer_dir_scales,\n"
            "                persistent=False)\n",
            "            self.layers[layer_idx].register_buffer(\n"
            "                '_glp_steer_dir_scales', self._glp_steer_dir_scales,\n"
            "                persistent=False)\n"
            "            self.layers[layer_idx].register_buffer(\n"
            "                '_glp_read_probe', self._glp_read_probe, persistent=False)\n"
            "            self.layers[layer_idx].register_buffer(\n"
            "                '_glp_layer_bias', self._glp_layer_bias, persistent=False)\n"
            "            self.layers[layer_idx]._glp_oblique = self._glp_oblique\n",
            "oblique layer buffers",
        )
        src = replace_once(
            src,
            "        for key, value in expected.items():\n",
            "        if os.environ.get(\"NEMOCHONK_READ_PROJECT\") == \"1\":\n"
            "            expected.pop(\"glp.stream_convention\")\n"
            "        for key, value in expected.items():\n",
            "learned-read stream metadata",
        )
        src = replace_once(
            src,
            "        if int(meta.get(\"glp.spec_version\", 0)) != 4:\n"
            "            raise RuntimeError(\"NemoChonk requires GLP spec_version 4\")\n",
            "        required_spec = 3 if os.environ.get(\"NEMOCHONK_READ_PROJECT\") == \"1\" else 4\n"
            "        if int(meta.get(\"glp.spec_version\", 0)) != required_spec:\n"
            "            raise RuntimeError(f\"NemoChonk requires GLP spec_version {required_spec}\")\n",
            "learned-read spec version",
        )
        src = replace_once(
            src,
            "        raw = {layer: value for layer, value in grouped.items()}\n",
            "        if owner._glp_oblique and set(grouped) != owner._glp_oblique_layers:\n"
            "            raise RuntimeError('oblique probe/direction layer mismatch')\n"
            "        raw = {layer: value for layer, value in grouped.items()}\n",
            "oblique coverage",
        )
        src = replace_once(
            src,
            "def _nemochonk_glp_project(value, direction, alpha):\n",
            "def _nemochonk_glp_project(value, direction, alpha, probe=None, bias=None):\n",
            "oblique project signature",
        )
        src = replace_once(
            src,
            "        coefficient = working @ unit\n"
            "        if os.environ.get(\"NEMOCHONK_CLAMP_RELU\") == \"1\":\n",
            "        read_unit = unit if probe is None else probe[row]\n"
            "        coefficient = working @ read_unit\n"
            "        if bias is not None:\n"
            "            coefficient = coefficient - bias[row]\n"
            "        if os.environ.get(\"NEMOCHONK_CLAMP_RELU\") == \"1\":\n",
            "oblique project coefficient",
        )
        src = replace_once(
            src,
            "        return self.wide_residual_readout.read_normed(residual_streams, self.norm)\n",
            "        if os.environ.get(\"NEMOCHONK_READ_PROJECT\") == \"1\":\n"
            "            value = self.wide_residual_readout.read(residual_streams)\n"
            "            direction = self._glp_steer[self.end_layer - 1]\n"
            "            alpha = (self._glp_steer_alpha *\n"
            "                     self._glp_steer_dir_scales[self.end_layer - 1])\n"
            "            probe = self._glp_read_probe[self.end_layer - 1] if self._glp_oblique else None\n"
            "            bias = self._glp_layer_bias[self.end_layer - 1] if self._glp_oblique else None\n"
            "            return self.norm(_nemochonk_glp_project(value, direction, alpha, probe, bias))\n"
            "        return self.wide_residual_readout.read_normed(residual_streams, self.norm)\n",
            "final read projection",
        )
        src = src.replace(
            "# ---- nemochonk glp post-layer registry",
            f"# ---- {MARKER} ----\n# ---- nemochonk glp post-layer registry",
            1,
        )
        open(MODEL, "w").write(src)

    src = open(WIDE).read()
    if MARKER not in src:
        src = replace_once(src, "from typing import NamedTuple, Protocol\n", "import os\nfrom typing import NamedTuple, Protocol\n", "os import")
        src = replace_once(
            src,
            "        reduce_update: bool = False,\n    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:\n",
            "        reduce_update: bool = False,\n"
            "        glp_direction: torch.Tensor | None = None,\n"
            "        glp_alpha: torch.Tensor | None = None,\n"
            "        glp_probe: torch.Tensor | None = None,\n"
            "        glp_bias: torch.Tensor | None = None,\n"
            "    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:\n",
            "write_and_read signature",
        )
        src = replace_once(
            src,
            "            (self, update, extra_update),\n            reduce_update=reduce_update,\n",
            "            (self, update, extra_update),\n"
            "            reduce_update=reduce_update,\n"
            "            glp_direction=glp_direction,\n"
            "            glp_alpha=glp_alpha,\n"
            "            glp_probe=glp_probe,\n"
            "            glp_bias=glp_bias,\n",
            "write_and_read call",
        )
        src = replace_once(
            src,
            "    reduce_update: bool = False,\n) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:\n",
            "    reduce_update: bool = False,\n"
            "    glp_direction: torch.Tensor | None = None,\n"
            "    glp_alpha: torch.Tensor | None = None,\n"
            "    glp_probe: torch.Tensor | None = None,\n"
            "    glp_bias: torch.Tensor | None = None,\n"
            ") -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:\n",
            "wide_reads signature",
        )
        src = replace_once(
            src,
            "        and streams.dtype in (torch.float32, weight.dtype)\n    ):\n",
            "        and streams.dtype in (torch.float32, weight.dtype)\n"
            "        and os.environ.get(\"NEMOCHONK_READ_PROJECT\") != \"1\"\n"
            "    ):\n",
            "fused read gate",
        )
        old_read = '''        normed = [read.readout.read_normed(streams, read.norm) for read in reads]
        return streams, tuple((x, x) for x in normed)
'''
        new_read = '''        normed = []
        for read in reads:
            value = read.readout.read(streams)
            if glp_direction is not None:
                # ---- nemochonk glp learned-read projection ----
                direction = glp_direction
                if direction.ndim == 1:
                    direction = direction.unsqueeze(0)
                working = value.float()
                for row in range(direction.shape[0]):
                    unit = direction[row]
                    strength = glp_alpha if glp_alpha.ndim == 0 else glp_alpha[row]
                    read_unit = unit if glp_probe is None else glp_probe[row]
                    coefficient = working @ read_unit
                    if glp_bias is not None:
                        coefficient = coefficient - glp_bias[row]
                    working = working - strength * coefficient.unsqueeze(-1) * unit
                value = working.to(value.dtype)
            normed.append(read.norm(value))
        return streams, tuple((x, x) for x in normed)
'''
        src = replace_once(src, old_read, new_read, "pre-norm projection")
        open(WIDE, "w").write(src)

    py_compile.compile(MODEL, doraise=True)
    py_compile.compile(WIDE, doraise=True)
    print("NemoChonk learned-read projection patch OK")


if __name__ == "__main__":
    main()
