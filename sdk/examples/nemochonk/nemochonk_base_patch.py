#!/usr/bin/env python3
"""Fail-closed NemoChonk post-layer capture and GLP-per-stream steering patch.

Capture writes raw [tokens, 3*hidden] rows inside compiled execution and pools
its learned pre-norm read after the step, outside CUDA graphs. Symmetric
projection of the incoming streams and pending writes before the block-final
fused write/read is algebraically identical to post-write per-stream projection.
The MTP draft has a separate model and is not steered.
"""

import os
import py_compile

MODEL_FILE = os.environ.get(
    "NEMOCHONK_MODEL_PY",
    "/opt/vllm/vllm/models/mistral/mistral_large5/nvidia/model.py",
)
RUNNER_FILE = os.environ.get(
    "NEMOCHONK_RUNNER_PY",
    "/opt/vllm/vllm/v1/worker/gpu/model_runner.py",
)
MARKER = "nemochonk glp post-layer"


def replace_once(src: str, anchor: str, replacement: str, name: str, path: str) -> str:
    count = src.count(anchor)
    if count != 1:
        raise RuntimeError(
            f"patch anchor {name!r} occurs {count} times in {path}; refusing to guess"
        )
    return src.replace(anchor, replacement)


def patch_model(path: str) -> None:
    src = open(path).read()
    if MARKER in src:
        print(f"already patched: {path}")
        return

    src = replace_once(
        src,
        'logger = init_logger(__name__)\n',
        'import os\n'
        'logger = init_logger(__name__)\n\n'
        '# ---- nemochonk glp post-layer registry -------------------------\n'
        'NEMOCHONK_GLP_REGISTRY: list = []\n\n\n'
        'def _nemochonk_glp_read_weights(owner) -> torch.Tensor:\n'
        '    weights, shortcut_weights, shortcut_mask = [], [], []\n'
        '    for layer in range(owner.start_layer, owner.end_layer):\n'
        '        if layer + 1 < owner.end_layer:\n'
        '            readouts = tuple(read.readout for read in owner.layers[layer + 1].input_reads())\n'
        '        else:\n'
        '            readouts = (owner.wide_residual_readout,)\n'
        '        weights.append(torch.sigmoid(readouts[0].read_logit.float()))\n'
        '        if len(readouts) > 1:\n'
        '            shortcut_weights.append(torch.sigmoid(readouts[1].read_logit.float()))\n'
        '            shortcut_mask.append(True)\n'
        '        else:\n'
        '            shortcut_weights.append(torch.zeros_like(weights[-1]))\n'
        '            shortcut_mask.append(False)\n'
        '    return (torch.stack(weights).cpu(), torch.stack(shortcut_weights).cpu(),\n'
        '            torch.tensor(shortcut_mask, dtype=torch.bool))\n\n\n'
        'def _nemochonk_glp_project(value, direction, alpha):\n'
        '    hidden = direction.numel()\n'
        '    wide = value.shape[-1] == 3 * hidden\n'
        '    if not wide and value.shape[-1] != hidden:\n'
        '        raise RuntimeError(f"projection width {value.shape[-1]} != {hidden}")\n'
        '    streams = value.unflatten(-1, (3, hidden)) if wide else value\n'
        '    stream_fp32 = streams.float()\n'
        '    coefficient = stream_fp32 @ direction\n'
        '    projected = (stream_fp32 - alpha * coefficient.unsqueeze(-1) * direction\n'
        '                 ).to(streams.dtype)\n'
        '    return projected.flatten(-2) if wide else projected\n\n\n'
        'def _nemochonk_glp_flush(owner, n_tokens: int) -> None:\n'
        '    rows = owner._glp_probe_buf[:, :n_tokens].detach().float().cpu()\n'
        '    if rows.shape[1] != n_tokens or n_tokens <= 0:\n'
        '        raise RuntimeError(f"invalid probe rows {rows.shape} for {n_tokens}")\n'
        '    if not torch.isfinite(rows).all():\n'
        '        raise RuntimeError("non-finite activation in capture")\n'
        '    streams = rows.unflatten(-1, (owner.num_residual_streams,\n'
        '                                  owner.config.hidden_size))\n'
        '    weights, shortcut_weights, shortcut_mask = _nemochonk_glp_read_weights(owner)\n'
        '    weights = weights.to(rows.dtype)\n'
        '    shortcut_weights = shortcut_weights.to(rows.dtype)\n'
        '    mixed = (streams * weights[:, None, :, None]).sum(dim=2)\n'
        '    shortcut_mixed = (streams * shortcut_weights[:, None, :, None]).sum(dim=2)\n'
        '    os.makedirs(owner._glp_probe_dump_dir, exist_ok=True)\n'
        '    torch.save({\n'
        '        "act_mean": mixed.mean(dim=1).contiguous(),\n'
        '        "act_last": mixed[:, -1].contiguous(),\n'
        '        "act_mean_shortcut": shortcut_mixed.mean(dim=1).contiguous(),\n'
        '        "act_last_shortcut": shortcut_mixed[:, -1].contiguous(),\n'
        '        "shortcut_mask": shortcut_mask,\n'
        '        "read_weights_shortcut": shortcut_weights,\n'
        '        "layers": list(range(owner.start_layer, owner.end_layer)),\n'
        '        "n_tokens": n_tokens,\n'
        '        "width": owner.config.hidden_size,\n'
        '        "source_width": owner.config.hidden_size * owner.num_residual_streams,\n'
        '        "hidden_size": owner.config.hidden_size,\n'
        '        "num_streams": owner.num_residual_streams,\n'
        '        "stream_convention": "per_stream",\n'
        '        "read_weights": weights,\n'
        '    }, os.path.join(owner._glp_probe_dump_dir,\n'
        '                    f"probe_{owner._glp_probe_seq:06d}.pt"))\n'
        '    owner._glp_probe_seq += 1\n\n\n'
        'def _nemochonk_glp_load(owner, path: str, layers_spec: str = "") -> int:\n'
        '    owner._glp_expected_alpha = None\n'
        '    owner._glp_content_sha256 = None\n'
        '    if path.endswith(".gguf"):\n'
        '        import sys\n'
        '        sys.path.insert(0, "/work")\n'
        '        import apply_transformers as at\n'
        '        import captain_vector as cv\n'
        '        meta, grouped, _ = at.load_glp(path)\n'
        '        issues = []\n'
        '        if cv.validate_gguf(path, out=issues.append) or any(\n'
        '                "[FAIL]" in issue or "[WARN]" in issue for issue in issues):\n'
        '            raise RuntimeError(f"invalid GLP: {issues}")\n'
        '        expected = {\n'
        '            "glp.mode": "project",\n'
        '            "glp.hook_point": "residual_stream_post_layer",\n'
        '            "glp.derived_at": "residual_stream_post_layer",\n'
        '            "glp.stream_convention": "per_stream",\n'
        '            "glp.base_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",\n'
        '            "glp.base_revision": "734979ee6f2e51b194a223139ce58b00f7a6dde2",\n'
        '        }\n'
        '        for key, value in expected.items():\n'
        '            if meta.get(key) != value:\n'
        '                raise RuntimeError(f"{key}={meta.get(key)!r}, expected {value!r}")\n'
        '        if int(meta.get("glp.spec_version", 0)) != 4:\n'
        '            raise RuntimeError("NemoChonk requires GLP spec_version 4")\n'
        '        if int(meta.get("glp.rank", 1)) != 1:\n'
        '            raise RuntimeError("NemoChonk runtime is rank-1 only")\n'
        '        if meta.get("glp.clamp", "none") != "none":\n'
        '            raise RuntimeError("pre-write projection does not support clamping")\n'
        '        owner._glp_expected_alpha = float(meta["glp.alpha_default"])\n'
        '        owner._glp_content_sha256 = meta["glp.content_sha256"]\n'
        '        raw = {layer: value[0] for layer, value in grouped.items()}\n'
        '    else:\n'
        '        raw = torch.load(path, map_location="cpu", weights_only=True)\n'
        '    if isinstance(raw, dict) and isinstance(raw.get("per_layer"), dict):\n'
        '        raw = raw["per_layer"]\n'
        '    if not isinstance(raw, dict):\n'
        '        raise RuntimeError("steering input must be {layer: tensor}")\n'
        '    selected = None\n'
        '    if layers_spec.strip():\n'
        '        selected = set()\n'
        '        for part in layers_spec.replace(" ", "").split(","):\n'
        '            if not part:\n'
        '                continue\n'
        '            if "-" in part:\n'
        '                start, end = (int(x) for x in part.split("-", 1))\n'
        '                if start > end:\n'
        '                    raise RuntimeError(f"invalid layer span {part}")\n'
        '                selected.update(range(start, end + 1))\n'
        '            else:\n'
        '                selected.add(int(part))\n'
        '    directions = {}\n'
        '    for layer, value in raw.items():\n'
        '        layer = int(layer)\n'
        '        if not owner.start_layer <= layer < owner.end_layer:\n'
        '            continue\n'
        '        if selected is not None and layer not in selected:\n'
        '            continue\n'
        '        value = value.detach().float().reshape(-1)\n'
        '        if value.numel() != owner._glp_steer.shape[1]:\n'
        '            raise RuntimeError(f"layer {layer} width {value.numel()} != "\n'
        '                               f"{owner._glp_steer.shape[1]}")\n'
        '        norm = value.norm()\n'
        '        if not torch.isfinite(norm) or norm <= 0:\n'
        '            raise RuntimeError(f"layer {layer} has invalid direction norm")\n'
        '        directions[layer] = value / norm\n'
        '    if not directions:\n'
        '        raise RuntimeError("steering input matched no layers")\n'
        '    owner._glp_steer.zero_()\n'
        '    for layer, value in directions.items():\n'
        '        owner._glp_steer[layer] = value.to(owner._glp_steer.device)\n'
        '    return len(directions)\n\n\n'
        'def _nemochonk_glp_apply_ctrl(owner) -> None:\n'
        '    import json\n'
        '    ctrl = os.environ.get("NEMOCHONK_STEER_CTRL", "").strip()\n'
        '    if not ctrl:\n'
        '        return\n'
        '    try:\n'
        '        mtime = os.path.getmtime(ctrl)\n'
        '    except OSError:\n'
        '        return\n'
        '    if mtime == owner._glp_ctrl_mtime:\n'
        '        return\n'
        '    owner._glp_ctrl_mtime = mtime\n'
        '    ack = {"mtime": mtime, "ok": True, "error": ""}\n'
        '    try:\n'
        '        spec = json.load(open(ctrl))\n'
        '        if spec.get("steer_path"):\n'
        '            ack["layers"] = _nemochonk_glp_load(\n'
        '                owner, spec["steer_path"], spec.get("steer_layers") or "")\n'
        '        if "probe_dump_dir" in spec:\n'
        '            owner._glp_probe_dump_dir = str(spec["probe_dump_dir"] or "")\n'
        '            ack["probe_dump_dir"] = owner._glp_probe_dump_dir\n'
        '        if spec.get("alpha") is not None:\n'
        '            owner._glp_steer_alpha.fill_(float(spec["alpha"]))\n'
        '        ack["alpha"] = float(owner._glp_steer_alpha)\n'
        '        ack["file_alpha_default"] = owner._glp_expected_alpha\n'
        '        ack["content_sha256"] = owner._glp_content_sha256\n'
        '    except Exception as exc:\n'
        '        ack.update(ok=False, error=str(exc)[:400])\n'
        '    ack_path = os.environ.get("NEMOCHONK_STEER_ACK", "").strip()\n'
        '    if ack_path:\n'
        '        with open(ack_path, "w") as handle:\n'
        '            json.dump(ack, handle)\n'
        '    if not ack["ok"]:\n'
        '        raise RuntimeError(f"steering control failed: {ack[\'error\']}")\n',
        "registry",
        path,
    )

    src = replace_once(
        src,
        "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n"
        "        return self.embed_tokens(input_ids)\n",
        "    def _glp_after_layer(\n"
        "        self, residual_streams: torch.Tensor, layer_idx: int\n"
        "    ) -> torch.Tensor:\n"
        "        rows = residual_streams[: self._glp_probe_tmax]\n"
        "        self._glp_probe_buf[layer_idx].index_copy_(\n"
        "            0,\n"
        "            self._glp_probe_arange[: rows.shape[0]],\n"
        "            rows * self._glp_probe_gate.to(rows.dtype),\n"
        "        )\n"
        "        return residual_streams\n\n"
        "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n"
        "        return self.embed_tokens(input_ids)\n",
        "helper",
        path,
    )

    src = replace_once(
        src,
        "        self.make_empty_intermediate_tensors = (\n"
        "            _make_empty_wide_residual_intermediate_tensors_factory(\n"
        "                config.hidden_size,\n"
        "                self.num_residual_streams,\n"
        "                self.residual_in_fp32,\n"
        "            )\n"
        "        )\n",
        "        self.make_empty_intermediate_tensors = (\n"
        "            _make_empty_wide_residual_intermediate_tensors_factory(\n"
        "                config.hidden_size,\n"
        "                self.num_residual_streams,\n"
        "                self.residual_in_fp32,\n"
        "            )\n"
        "        )\n"
        "        # ---- nemochonk glp post-layer state ----------------------\n"
        "        if (len(self.layer_specs) != 40 or config.hidden_size != 3072\n"
        "                or self.num_residual_streams != 3):\n"
        "            raise RuntimeError('NemoChonk GLP requires 40 blocks, H=3072, S=3')\n"
        "        width = config.hidden_size * self.num_residual_streams\n"
        "        self._glp_probe_tmax = int(os.environ.get(\n"
        "            'NEMOCHONK_PROBE_MAX_TOKENS', '2048'))\n"
        "        self._glp_probe_min_tokens = int(os.environ.get(\n"
        "            'NEMOCHONK_PROBE_MIN_TOKENS', '1'))\n"
        "        self._glp_probe_dump_dir = os.environ.get(\n"
        "            'NEMOCHONK_PROBE_DUMP_DIR', '')\n"
        "        self.register_buffer('_glp_probe_buf', torch.empty(\n"
        "            (len(self.layer_specs), self._glp_probe_tmax, width),\n"
        "            dtype=vllm_config.model_config.dtype,\n"
        "            device=current_platform.device_type), persistent=False)\n"
        "        self.register_buffer('_glp_probe_arange', torch.arange(\n"
        "            self._glp_probe_tmax, device=current_platform.device_type),\n"
        "            persistent=False)\n"
        "        self.register_buffer('_glp_probe_gate', torch.zeros(\n"
        "            (), dtype=torch.float32, device=current_platform.device_type),\n"
        "            persistent=False)\n"
        "        self._glp_probe_seq = 0\n"
        "        self.register_buffer('_glp_steer', torch.zeros(\n"
        "            (len(self.layer_specs), config.hidden_size), dtype=torch.float32,\n"
        "            device=current_platform.device_type), persistent=False)\n"
        "        self.register_buffer('_glp_steer_alpha', torch.zeros(\n"
        "            (), dtype=torch.float32, device=current_platform.device_type),\n"
        "            persistent=False)\n"
        "        for layer_idx in range(self.start_layer, self.end_layer):\n"
        "            self.layers[layer_idx].register_buffer(\n"
        "                '_glp_steer', self._glp_steer, persistent=False)\n"
        "            self.layers[layer_idx].register_buffer(\n"
        "                '_glp_steer_alpha', self._glp_steer_alpha, persistent=False)\n"
        "        self._glp_ctrl_mtime = None\n"
        "        self._glp_expected_alpha = None\n"
        "        self._glp_content_sha256 = None\n"
        "        initial_steer = os.environ.get('WEIGHTLESS_STEER_PATH', '')\n"
        "        if initial_steer:\n"
        "            _nemochonk_glp_load(self, initial_steer,\n"
        "                                os.environ.get('WEIGHTLESS_STEER_LAYERS', ''))\n"
        "            self._glp_steer_alpha.fill_(float(os.environ.get(\n"
        "                'WEIGHTLESS_STEER_ALPHA', '1.0')))\n"
        "        NEMOCHONK_GLP_REGISTRY.append(self)\n",
        "state",
        path,
    )

    src = replace_once(
        src,
        "        if self.next_wide_reads is None:\n",
        "        # Project before the block-final fused write/read. For symmetric\n"
        "        # per-stream projection this is exactly the post-write projection,\n"
        "        # and the next read cannot consume a stale unsteered stream.\n"
        "        direction = self._glp_steer[self.layer_idx]\n"
        "        residual_streams = _nemochonk_glp_project(\n"
        "            residual_streams, direction, self._glp_steer_alpha)\n"
        "        update = _nemochonk_glp_project(\n"
        "            update, direction, self._glp_steer_alpha)\n"
        "        if extra_update is not None:\n"
        "            extra_update = _nemochonk_glp_project(\n"
        "                extra_update, direction, self._glp_steer_alpha)\n"
        "        if self.next_wide_reads is None:\n",
        "pre-final-write",
        path,
    )

    src = replace_once(
        src,
        "                    residual_streams, block_input = layer(\n"
        "                        positions, residual_streams, block_input, sp_residual=True\n"
        "                    )\n",
        "                    residual_streams, block_input = layer(\n"
        "                        positions, residual_streams, block_input, sp_residual=True\n"
        "                    )\n"
        "                    residual_streams = self._glp_after_layer(residual_streams, idx)\n",
        "sp-loop",
        path,
    )
    src = replace_once(
        src,
        "            residual_streams, block_input = layer(\n"
        "                positions, residual_streams, block_input\n"
        "            )\n",
        "            residual_streams, block_input = layer(\n"
        "                positions, residual_streams, block_input\n"
        "            )\n"
        "            residual_streams = self._glp_after_layer(residual_streams, idx)\n",
        "main-loop",
        path,
    )
    open(path, "w").write(src)
    py_compile.compile(path, doraise=True)
    print(f"patched OK: {path}")


def patch_runner(path: str) -> None:
    src = open(path).read()
    if MARKER in src:
        print(f"already patched: {path}")
        return
    src = replace_once(
        src,
        "        # Run model.\n"
        "        if batch_desc.cg_mode == CUDAGraphMode.FULL:",
        "        # ---- nemochonk glp post-layer gate, outside CUDA graphs ---\n"
        "        from vllm.models.mistral.mistral_large5.nvidia import model as _nemo_m\n"
        "        if len(_nemo_m.NEMOCHONK_GLP_REGISTRY) != 1:\n"
        "            raise RuntimeError('expected one NemoChonk trunk; refusing probe')\n"
        "        _nemo_owner = _nemo_m.NEMOCHONK_GLP_REGISTRY[0]\n"
        "        _nemo_m._nemochonk_glp_apply_ctrl(_nemo_owner)\n"
        "        _nemo_cap = False\n"
        "        if _nemo_owner._glp_probe_dump_dir and batch_req_state is not None:\n"
        "            _nemo_n = int(num_toks)\n"
        "            _nemo_cap = (\n"
        "                not dummy_run\n"
        "                and num_reqs == 1\n"
        "                and (_nemo_owner.sp_residual is None\n"
        "                     or not _nemo_owner.sp_residual.applies(_nemo_n))\n"
        "                and bool(batch_req_state.is_prefilling_np[0])\n"
        "                and int(batch_req_state.num_computed_prefill_tokens_np[0]) == 0\n"
        "                and _nemo_n == int(batch_req_state.num_scheduled_tokens[0])\n"
        "                and _nemo_owner._glp_probe_min_tokens <= _nemo_n\n"
        "                <= _nemo_owner._glp_probe_tmax\n"
        "            )\n"
        "        _nemo_owner._glp_probe_gate.fill_(1.0 if _nemo_cap else 0.0)\n\n"
        "        # Run model.\n"
        "        if batch_desc.cg_mode == CUDAGraphMode.FULL:",
        "gate",
        path,
    )
    src = replace_once(
        src,
        "        if self.is_last_pp_rank:\n"
        "            if self.use_aux_hidden_state_outputs:\n",
        "        # ---- nemochonk glp post-layer flush, outside CUDA graphs --\n"
        "        if _nemo_cap:\n"
        "            _nemo_m._nemochonk_glp_flush(_nemo_owner, int(num_toks))\n\n"
        "        if self.is_last_pp_rank:\n"
        "            if self.use_aux_hidden_state_outputs:\n",
        "flush",
        path,
    )
    open(path, "w").write(src)
    py_compile.compile(path, doraise=True)
    print(f"patched OK: {path}")


def main() -> None:
    patch_model(MODEL_FILE)
    patch_runner(RUNNER_FILE)
    print("NEMOCHONK_PATCH_OK")


if __name__ == "__main__":
    main()
