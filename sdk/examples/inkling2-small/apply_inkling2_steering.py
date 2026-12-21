"""Install research capture/projection at Inkling2's normalized MLP input."""
from __future__ import annotations

import importlib
import py_compile

ANCHOR = "register_lora()\n"
CLASS = r'''

class _ResearchInkling2Model(Inkling2Model):
    """Non-eager research hooks on the exact tensor consumed by each MoE."""

    def __init__(self, *args, **kwargs):
        import os
        super().__init__(*args, **kwargs)
        self._research_capture = os.environ.get("INKLING2_CAPTURE", "0") == "1"
        self._research_capture_dir = os.environ.get("INKLING2_CAPTURE_DIR", "")
        self._research_min_tokens = int(os.environ.get("INKLING2_MIN_TOKENS", "8"))
        self._research_max_tokens = int(os.environ.get("INKLING2_MAX_TOKENS", "8192"))
        self._research_seq = 0
        self._research_rank = 0
        try:
            from vllm.distributed import get_tensor_model_parallel_rank
            self._research_rank = get_tensor_model_parallel_rank()
        except Exception:
            pass
        self._research_alpha = float(os.environ.get("INKLING2_ALPHA", "0"))
        self._research_dirs = torch.zeros(
            (len(self.layers), self.config.hidden_size), dtype=torch.float32)
        self._research_selected = set()
        path = os.environ.get("INKLING2_VECTOR", "")
        if path and path.endswith(".gguf"):
            import gguf
            reader = gguf.GGUFReader(path)
            def field(name):
                item = reader.get_field(name)
                if item is None:
                    raise ValueError(f"missing GGUF field {name}")
                if name in ("glp.hook_point", "glp.mode"):
                    return bytes(item.parts[item.data[0]]).decode()
                return item.parts[item.data[0]][0]
            if field("glp.hook_point") != "attn_res_mlp_input":
                raise ValueError("GGUF hook is not attn_res_mlp_input")
            if int(field("glp.spec_version")) != 3:
                raise ValueError("expected GLP v3")
            if field("glp.mode") != "project":
                raise ValueError("expected regular projection")
            if int(field("glp.rank")) != 1:
                raise ValueError("research loader expects rank 1")
            raw = {}
            for tensor in reader.tensors:
                if tensor.name.startswith("direction.") and tensor.name.count(".") == 1:
                    raw[int(tensor.name.split(".")[1])] = torch.from_numpy(tensor.data.copy())
            import hashlib
            print("INKLING2_GGUF_SHA256", hashlib.sha256(open(path, "rb").read()).hexdigest(), flush=True)
        elif path:
            raw = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(raw, dict) and "per_layer" in raw:
                raw = raw["per_layer"]
        if path:
            for key, value in raw.items():
                layer = int(key)
                if not 0 <= layer < len(self.layers):
                    continue
                direction = value.detach().float().reshape(-1)
                if direction.numel() != self.config.hidden_size:
                    raise ValueError(f"layer {layer}: width {direction.numel()}")
                norm = direction.norm()
                if not torch.isfinite(norm) or norm == 0:
                    raise ValueError(f"layer {layer}: invalid norm")
                self._research_dirs[layer] = direction / norm
                self._research_selected.add(layer)
            if not self._research_selected:
                raise ValueError("INKLING2_VECTOR selected no layers")
        self._research_dirs = self._research_dirs.to(self.embed_tokens.weight.device)
        print("INKLING2_RESEARCH_INIT", {
            "capture": self._research_capture, "alpha": self._research_alpha,
            "layers": len(self._research_selected), "vector": path,
            "rank": self._research_rank,
        }, flush=True)
        for index, layer in enumerate(self.layers):
            original = layer.mlp.forward
            def wrapped(x, *args, _original=original, _index=index, **kwargs):
                if self._research_capture and x.shape[0] >= self._research_min_tokens:
                    if _index not in self._research_rows:
                        self._research_rows[_index] = [
                            x.detach().float().sum(dim=0), x.detach().float()[-1].clone(),
                            x.shape[0],
                        ]
                    else:
                        raise RuntimeError("multiple prefill MLP calls in one model forward")
                if _index in self._research_selected and self._research_alpha != 0:
                    direction = self._research_dirs[_index].to(x.device)
                    projected = (x.float() * direction).sum(dim=-1, keepdim=True)
                    x = (x.float() - self._research_alpha * projected * direction).to(x.dtype)
                return _original(x, *args, **kwargs)
            layer.mlp.forward = wrapped

    def forward(self, positions, inputs_embeds):
        self._research_rows = {}
        out = super().forward(positions, inputs_embeds)
        n_tokens = inputs_embeds.shape[0]
        if (
            self._research_capture
            and self._research_rank == 0
            and not torch.cuda.is_current_stream_capturing()
            and self._research_min_tokens <= n_tokens <= self._research_max_tokens
        ):
            if len(self._research_rows) != len(self.layers):
                raise RuntimeError(f"captured {len(self._research_rows)}/{len(self.layers)} layers")
            means = torch.stack([
                self._research_rows[i][0] / self._research_rows[i][2]
                for i in range(len(self.layers))
            ])
            lasts = torch.stack([self._research_rows[i][1] for i in range(len(self.layers))])
            import os
            os.makedirs(self._research_capture_dir, exist_ok=True)
            torch.save(
                {"act_mean": means.cpu(), "act_last": lasts.cpu(), "n_tokens": n_tokens},
                os.path.join(self._research_capture_dir, f"probe_{self._research_seq:06d}.pt"),
            )
            self._research_seq += 1
        return out

'''

module = importlib.import_module("vllm.models.inkling2.nvidia.model")
path = module.__file__
source = open(path).read()
if "_ResearchInkling2Model" not in source:
    if source.count(ANCHOR) != 1:
        raise RuntimeError("Inkling2 register_lora anchor mismatch")
    source = source.replace(ANCHOR, CLASS + "\n" + ANCHOR, 1)
creation = "        self.model = model_cls(text_config, quant_config, f\"{prefix}model\")"
replacement = (
    "        if text_config.loop_config is None:\n"
    "            model_cls = _ResearchInkling2Model\n"
    + creation
)
if replacement not in source:
    if creation not in source:
        raise RuntimeError("Inkling2 model construction anchor mismatch")
    source = source.replace(creation, replacement, 1)
open(path, "w").write(source)
py_compile.compile(path, doraise=True)
print("INKLING2_RESEARCH_PATCH_OK", path)
