#!/usr/bin/env python3
"""apply_transformers -- project GLP control vectors onto any HF decoder model.

Experiment-time use: hook the residual stream of a transformers model and
apply  h <- h - sum_j alpha_j*(h.d_j)d_j  at exactly the layers a GLP GGUF
lists -- a single direction per layer (rank 1) or an orthonormal subspace
basis (rank k, directions direction.N plus direction.N.j). The production
serving path stays the patches/ hotfixes; this module exists for
measuring what a vector does on a checkpoint you have loaded in transformers
anyway.

    from apply_transformers import glp_steered
    with glp_steered(model, "v.gguf"):
        model.generate(**enc)

The GGUF is read with captain_vector's STDLIB reader -- no gguf package, and
the bytes are parsed exactly once, here, so this file and the validator can
never disagree about the format. torch is required (import guard fails loud);
transformers is NOT imported by this module -- anything exposing the standard
decoder-layer attribute paths works.
"""
from __future__ import annotations

import importlib.util
import os
import sys

try:
    import torch
except ImportError as e:
    raise ImportError(
        "apply_transformers needs torch; the stdlib commands "
        "(validate/inspect/export) do not -- run captain_vector.py directly") from e

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import captain_vector as _cv  # the stdlib GGUF reader lives there


def _load(gguf_path):
    """Parse once: (metadata dict, {layer: (k, n_embd) F32 tensor}).

    direction.N is direction 0 of layer N; direction.N.j (j >= 1) stacks the
    rest of a rank-k subspace basis on top. The indices must run 0..k-1 per
    layer -- a gap is a partial subspace, and applying that steers a
    different subspace than the file describes.
    """
    meta, tensors = _cv._read_gguf(gguf_path)
    grouped = {}
    for name, dims, dtype, raw in tensors:
        pj = _cv._parse_direction_name(name)
        if pj is None:
            continue
        vals = _cv._tensor_floats(dims, dtype, raw)
        if vals is None or dtype != 0 or len(dims) != 1:
            raise ValueError(f"{name}: GLP directions are F32 1-D; got dtype "
                             f"{dtype}, shape {dims} -- refusing to reinterpret")
        grouped.setdefault(pj[0], {})[pj[1]] = torch.tensor(
            vals, dtype=torch.float32)
    if not grouped:
        raise ValueError("not a GLP control vector: no direction.N tensors")
    dirs = {}
    for L, js in grouped.items():
        if sorted(js) != list(range(len(js))):
            raise ValueError(f"layer {L}: direction indices {sorted(js)} are "
                             "not 0..k-1 -- refusing to apply a partial "
                             "subspace")
        dirs[L] = torch.stack([js[j] for j in sorted(js)])
    return meta, dirs


def _load_canonical(gguf_path):
    """Load through the canonical v5 reader, not the legacy v4 parser."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    path = os.path.join(root, "plugins", "vllm", "weightless_steer",
                        "container.py")
    spec = importlib.util.spec_from_file_location("_glp_container_v5", path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot locate the canonical GLP container reader")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_glp_container_v5"] = mod
    spec.loader.exec_module(mod)
    return mod.load_glp_vector(gguf_path)


def load_directions(gguf_path):
    """Read a rank-1 GLP GGUF's directions as {layer: torch.Tensor} (F32, 1-D).

    Layer ids are zero-based, per glp.layer_ids_zero_based. Unit norm is the
    writer's contract and is not re-checked here -- run the `validate` command
    for that; anything not F32 1-D is refused rather than reinterpreted.
    Rank-k (subspace) files are refused: returning only direction 0 would
    silently drop the rest of the basis. Use load_glp for those.
    """
    meta, dirs = _load(gguf_path)
    if any(d.shape[0] != 1 for d in dirs.values()):
        raise ValueError("rank-k (subspace) vector: load_directions returns "
                         "single directions only -- use load_glp")
    return {L: d[0] for L, d in dirs.items()}


def load_glp(gguf_path):
    """Read a GLP GGUF fully: (metadata, {layer: (k, n_embd) tensor}, alphas).

    alphas is {layer: [a_0..a_{k-1}]}, the effective per-direction strength
    at each layer (glp.alpha_default x glp.dir_scales x glp.layer_scales).
    Rank-1 files come back with k=1 -- the pre-subspace format is the k=1
    special case, not a separate path.
    """
    meta, dirs = _load(gguf_path)
    alphas, _ = _cv.glp_alphas(meta, sorted(dirs))
    return meta, dirs, alphas


def _find_layers(model):
    """Locate the decoder layer list across HF architectures.

    Same candidate paths as captain_vector's Adapter, but any non-empty list
    qualifies (a 4-layer test model is legitimate). On failure, say what each
    path actually held -- "no layers" with no evidence has cost debugging time
    before.
    """
    found = []
    for path in _cv.Adapter.LAYER_PATHS:
        o = model
        try:
            for p in path:
                o = getattr(o, p)
        except AttributeError:
            continue
        n = len(o) if hasattr(o, "__len__") else None
        found.append(f"{'.'.join(path)} ({type(o).__name__}, len={n})")
        if hasattr(o, "__len__") and hasattr(o, "__getitem__") and n and n >= 1:
            return o
    detail = "; found: " + ", ".join(found) if found else \
        "; none of them exist on this object"
    raise RuntimeError(
        "could not locate the decoder layer list -- this model's architecture "
        "is not one apply_transformers knows; tried "
        + ", ".join(".".join(p) for p in _cv.Adapter.LAYER_PATHS) + detail)


def _hidden_size(model):
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise RuntimeError("model has no .config; cannot check the hidden size")
    return int(getattr(getattr(cfg, "text_config", cfg), "hidden_size"))


def _v5_gate_values(t, vector, layer):
    """Per-token gate scores for one steered layer, or None."""
    if vector.gate_w is None:
        return None
    W = vector.gate_w[layer].to(device=t.device, dtype=t.dtype)
    b = vector.gate_b[layer].to(device=t.device, dtype=t.dtype)
    z = t @ W.T + b
    if vector.gate_activation == "sigmoid":
        return torch.sigmoid(z)
    if vector.gate_activation == "relu":
        return torch.relu(z)
    return z


def _v5_targets(vector, layer, alpha):
    a = (alpha if isinstance(alpha, torch.Tensor)
         else torch.as_tensor(alpha, dtype=torch.float32))
    a = a.to(dtype=torch.float32)
    p = vector.targets_pos[layer].to(device=a.device, dtype=torch.float32)
    n = vector.targets_neg[layer].to(device=a.device, dtype=torch.float32)
    return ((1.0 + a) / 2.0) * p + ((1.0 - a) / 2.0) * n


def _apply_v5(t, vector, layer, alpha):
    """Apply one v5 layer operation in FP32; return t in its original dtype."""
    out_dtype = t.dtype
    out_shape = t.shape
    h = t.float()
    if h.dim() > 2:
        h = h.reshape(-1, out_shape[-1])
    D = vector.directions[layer].to(device=t.device, dtype=torch.float32)
    a = vector.alphas(layer, alpha).to(device=t.device)
    g = _v5_gate_values(h, vector, layer)

    if vector.mode == "project":
        c = h @ D.T
        if g is not None:
            c = c * g
        h = h - (c * a.unsqueeze(0)) @ D
        return h.reshape(out_shape).to(out_dtype)

    if vector.mode == "add":
        # v1-v4 add is alpha * layer_scale * d; v5 keeps the same arithmetic
        # when alpha_default is present, and g multiplies it when gated.
        scale = a.unsqueeze(0)
        if g is not None:
            scale = scale * g
        h = h + scale @ D
        return h.reshape(out_shape).to(out_dtype)

    if vector.mode == "set":
        target = _v5_targets(vector, layer, a).to(device=t.device)
        q = h @ D.T
        coeff = target.unsqueeze(0) - q
        if g is not None:
            coeff = coeff * g.clamp(0.0, 1.0)
        G = D @ D.T
        coeff = torch.linalg.solve(G, coeff.transpose(-1, -2)).transpose(-1, -2)
        h = h + coeff @ D
        return h.reshape(out_shape).to(out_dtype)

    if vector.mode == "basis":
        Q = D
        V = vector.basis_v[layer].to(device=t.device, dtype=torch.float32)
        mix = vector.basis_mix[layer].to(device=t.device,
                                         dtype=torch.float32)
        target = _v5_targets(vector, layer, a).to(device=t.device)
        q = h @ Q.T
        z = torch.linalg.solve(V, q.transpose(-1, -2)).transpose(-1, -2)
        z2 = (1.0 - mix).unsqueeze(0) * z + mix.unsqueeze(0) * target.unsqueeze(0)
        dz = z2 - z
        if g is not None:
            dz = dz * g.clamp(0.0, 1.0)
        G = Q @ Q.T
        coeff = torch.linalg.solve(G, (V @ dz.transpose(-1, -2))).transpose(-1, -2)
        h = h + coeff @ Q
        return h.reshape(out_shape).to(out_dtype)

    raise ValueError(f"unsupported v5 mode {vector.mode!r}")


def _make_v5_hook(vector, layer, alpha, runtime_gate=None):
    def hook(mod, args, out):
        if runtime_gate is not None and not runtime_gate.fired:
            return out
        t, was_tuple = _cv.Adapter.unwrap(out)
        return _cv.Adapter.rewrap(
            _apply_v5(t, vector, layer, alpha), out, was_tuple)
    return hook


def _make_hook(D, alphas, gate=None):
    """h <- h - sum_j alpha_j*(h.d_j)d_j on the layer output.

    D is the layer's (k, n_embd) basis, alphas the k effective strengths.
    With an orthonormal basis (glp.orthonormal, required for rank > 1) the
    per-direction terms commute, so the plain sum IS the projection and no
    apply order exists to get wrong; at k=1 this is the original one-line
    edit h <- h - alpha*(h.d)d.

    When a gate is attached the hook is a pass-through until the gate has
    fired for this request, so an unsteered request is bit-identical to
    stock -- not "close to stock", the same tensor.

    Why the layer output IS the residual stream here: a forward hook on a
    decoder *layer* module fires after that layer's forward returns, and
    for standard HF decoder layers the returned hidden_states already has
    attention + MLP folded into the residual -- exactly the tensor the GLP
    spec calls residual_stream_post_layer. The hook's return value replaces
    the module's output, so returning the projected tensor IS the edit; no
    surgery on the model file. Archs whose layer output is not the plain
    stream (widened hyper-connection streams, exotic fused norms) would
    need their own hook-site adapter -- same lesson as the vLLM lanes.
    Output convention varies by arch (bare tensor vs tuple with
    hidden_states first), hence unwrap/rewrap.
    """
    def hook(mod, args, out):
        if gate is not None and not gate.fired:
            return out
        t, was_tuple = _cv.Adapter.unwrap(out)
        Dv = D.to(device=t.device, dtype=t.dtype)
        av = alphas.to(device=t.device, dtype=t.dtype)
        t = t - ((t @ Dv.T) * av) @ Dv
        return _cv.Adapter.rewrap(t, out, was_tuple)
    return hook


def _make_probe_hook(gate, layer, d):
    """Score one early layer for the gate; never edits the stream."""
    def hook(mod, args, out):
        t, _ = _cv.Adapter.unwrap(out)
        gate.observe(layer, t, d)
        return out
    return hook


class GLPSteering:
    """A live set of steering hooks. Context manager; detach() removes them.

    A leaked hook silently contaminates every later run in the process, so the
    handle tracks whether it is attached and detach() is idempotent.
    """

    def __init__(self, model, source, alpha, dirs, handles, alphas=None,
                 gate=None):
        self.model, self.source, self.alpha = model, source, alpha
        self.layers = sorted(dirs)
        first = dirs[self.layers[0]]
        self.rank = first.shape[0] if first.dim() > 1 else 1
        self.alphas = alphas or {}
        self.gate = gate
        self._handles = handles

    @property
    def attached(self):
        return bool(self._handles)

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()
        return False


def _attach_vector(model, source, vector, alpha, gate=None):
    """Register the v5 reference hooks."""
    resolved_alpha = (alpha if alpha is not None
                      else vector.meta.get("glp.alpha_default", 1.0))
    if not isinstance(resolved_alpha, (list, tuple)):
        resolved_alpha = float(resolved_alpha)
    if not vector.enabled:
        return GLPSteering(model, source, resolved_alpha,
                           vector.directions, [], gate=gate)
    hidden = _hidden_size(model)
    for i, d in sorted(vector.directions.items()):
        if d.shape[-1] != hidden:
            raise ValueError(
                f"direction.{i} has width {d.shape[-1]}, model hidden size "
                f"is {hidden} -- this vector was not derived for this "
                "checkpoint; refusing")
    layers = _find_layers(model)
    deep = max(vector.directions)
    if deep >= len(layers):
        raise ValueError(
            f"direction.{deep} but the model has {len(layers)} decoder "
            "layers -- refusing")
    # v4 rule 10: alpha=0 is a no-op for add/project. For set/basis it is the
    # target midpoint, not a no-op; only enabled=false is the no-op there.
    if vector.mode in ("project", "add"):
        base = (vector.meta.get("glp.alpha_default", 1.0)
                if alpha is None else alpha)
        if float(base) == 0.0:
            return GLPSteering(model, source, 0.0, vector.directions, [],
                               gate=gate)
    handles = []
    if gate is not None:
        # Probe first, steer later. The probe hooks read the unsteered
        # stream and set gate.fired for this pass.
        for i in sorted(gate.probe_layers):
            if i in vector.directions and i < gate.steer_from:
                handles.append(layers[i].register_forward_hook(
                    _make_probe_hook(gate, i, vector.directions[i][0])))
        steer = {L: d for L, d in vector.directions.items()
                 if L >= gate.steer_from}
    else:
        steer = vector.directions
    handles += [
        layers[L].register_forward_hook(
            _make_v5_hook(vector, L, resolved_alpha, runtime_gate=gate))
        for L in sorted(steer)]
    return GLPSteering(model, source, resolved_alpha, vector.directions,
                       handles, gate=gate)


def _attach(model, source, meta, dirs, alpha, gate=None, vector=None):
    """Validate (meta, dirs) against the model and register the hooks.

    Split from attach_glp_steering so the safetensors lane (glp.py at the
    repo root) shares exactly one implementation of the checks and the
    hook registration -- the two loaders can never drift apart. dirs values
    may be a 1-D direction or a (k, n_embd) stacked basis; 1-D is treated
    as k=1. Metadata values may be strings (safetensors __metadata__ is a
    string map), so numbers are coerced. Refuses (ValueError) anything whose
    mode is not project -- an additive consumer applying a projective
    vector, or vice versa, is silently wrong, and silent is the failure
    mode this file exists to avoid. Also refuses a hook_point other than
    residual_stream_post_layer, a direction width that is not the model's
    hidden size, layer ids past the model's depth, and rank > 1 without a
    verified orthonormal basis (per-direction alphas only commute on one).
    """
    if vector is not None:
        return _attach_vector(model, source, vector, alpha, gate=gate)
    mode = meta.get("glp.mode")
    if mode != "project":
        raise ValueError(
            f"glp.mode is {mode!r}, not 'project'"
            + (" (no glp.* metadata: legacy additive llama.cpp vector -- "
               "adding it would apply the wrong intervention)" if mode is None
               else " -- refusing to apply"))
    hook = meta.get("glp.hook_point")
    if hook is not None and hook != "residual_stream_post_layer":
        raise ValueError(f"glp.hook_point is {hook!r}; this helper applies at "
                         "residual_stream_post_layer only -- refusing")

    dirs = {L: (d.unsqueeze(0) if d.dim() == 1 else d.float())
            for L, d in dirs.items()}
    ks = {d.shape[0] for d in dirs.values()}
    if len(ks) != 1:
        raise ValueError(f"direction count differs across layers: "
                         f"{sorted(ks)} -- refusing")
    k = ks.pop()
    declared = int(meta.get("glp.rank") or 1)
    if declared != k:
        raise ValueError(f"glp.rank declares {declared} but the tensors "
                         f"carry {k} direction(s) per layer -- refusing")
    if k > 1:
        if meta.get("glp.orthonormal") not in (True, 1, "true", "True", "1"):
            raise ValueError("rank-k vector without glp.orthonormal=true: "
                             "per-direction alphas only commute on an "
                             "orthonormal basis -- refusing")
        for L, d in sorted(dirs.items()):
            off = d @ d.T - torch.eye(k)
            if float(off.abs().max()) > 1e-3:
                raise ValueError(
                    f"layer {L}: basis is not orthonormal (max |G-I| "
                    f"{float(off.abs().max()):.4f}) despite glp.orthonormal "
                    "-- refusing")
    # alpha overrides the base (glp.alpha_default); per-direction and
    # per-layer scales from the metadata still apply on top of it.
    alphas, _ = _cv.glp_alphas(meta, sorted(dirs), alpha)
    alpha = float(alpha if alpha is not None
                  else meta.get("glp.alpha_default", 1.0))

    hidden = _hidden_size(model)
    for i, d in sorted(dirs.items()):
        if d.shape[-1] != hidden:
            raise ValueError(f"direction.{i} has width {d.shape[-1]}, model "
                             f"hidden size is {hidden} -- this vector was not "
                             "derived for this checkpoint; refusing")
    layers = _find_layers(model)
    deep = max(dirs)
    if deep >= len(layers):
        raise ValueError(f"direction.{deep} but the model has {len(layers)} "
                         "decoder layers -- refusing")

    # alpha=0 is a no-op by contract: register nothing, so the output is
    # bit-identical to the unsteered model. Cheapest correctness check a
    # reader can run, and the spec requires it.
    if float(alpha) == 0.0:
        return GLPSteering(model, source, 0.0, dirs, [], alphas=alphas,
                           gate=gate)

    # register_forward_hook fires after each listed layer's forward, on every
    # call -- prefill and every decode step of generate(), KV cache or not, so
    # every token that passes through a steered layer gets projected. This is
    # the easy lane precisely because transformers runs eager: no CUDA graphs
    # or torch.compile capture, so none of the vLLM hotfix discipline (dense
    # zero-padded stacks, tensor alpha buffers, unconditional apply inside the
    # traced region) is needed here.
    handles = []
    if gate is not None:
        # Probe first, steer later. A probe hook on a layer that also steers
        # would read a stream the steering already edited -- the failure mode
        # that makes a gate fire on almost nothing.
        for i in sorted(gate.probe_layers):
            if i in dirs and i < gate.steer_from:
                handles.append(layers[i].register_forward_hook(
                    _make_probe_hook(gate, i, dirs[i])))
        steer = {i: d for i, d in dirs.items() if i >= gate.steer_from}
    else:
        steer = dirs
    handles += [
        layers[i].register_forward_hook(
            _make_hook(steer[i], torch.tensor(alphas[i], dtype=torch.float32),
                       gate=gate))
        for i in sorted(steer)]
    return GLPSteering(model, source, alpha, dirs, handles, alphas=alphas,
                       gate=gate)


def attach_glp_steering(model, gguf_path, alpha=None, gate=None, span=None):
    """Register projection hooks on the decoder layers a GLP GGUF lists.

    alpha defaults to glp.alpha_default. gate is None (always on), "off",
    "auto" or a GLPGate -- see glp.apply_glp. span is an optional inclusive
    (lo, hi) layer range; automatic and custom gates need the unfiltered
    vector for their probe layers and cannot be combined with it. See _attach
    for what is refused and why.
    """
    if span is not None and gate not in (None, "on", "off"):
        raise ValueError("span cannot be combined with automatic or custom gates")
    import dataclasses
    try:
        vector = _load_canonical(gguf_path)
    except ValueError:
        vector = None
    if vector is not None and vector.version >= 5:
        if span is not None:
            raise ValueError("span is not implemented for v5 files")
        if gate == "off":
            vector = dataclasses.replace(vector, enabled=False)
            gate = None
        elif gate == "auto":
            gate = _gate_from_dirs(
                {L: d[0] for L, d in vector.directions.items()})
        elif gate in (None, "on"):
            gate = None
        return _attach(model, gguf_path, vector.meta,
                       vector.directions, alpha, gate=gate, vector=vector)
    meta, dirs = _load(gguf_path)
    if span is not None:
        lo, hi = span
        dirs = {L: d for L, d in dirs.items() if lo <= L <= hi}
        if not dirs:
            raise ValueError(
                f"span {lo}-{hi} excludes every layer in {gguf_path}")
    if gate == "off":
        return _attach(model, gguf_path, meta, dirs, 0.0)
    if gate == "auto":
        gate = _gate_from_dirs(dirs)
    elif gate in (None, "on"):
        gate = None
    return _attach(model, gguf_path, meta, dirs, alpha, gate=gate)


def _gate_from_dirs(dirs, **kw):
    """Build the default gate for a vector (imported lazily: glp.py imports us)."""
    try:
        import glp as _glp  # repo root on sys.path (the normal case)
    except ImportError:
        import importlib.util as _ilu
        import os as _os
        root = _os.path.dirname(_os.path.dirname(_os.path.dirname(
            _os.path.abspath(__file__))))
        spec = _ilu.spec_from_file_location(
            "_glp_root", _os.path.join(root, "glp.py"))
        if spec is None or spec.loader is None:
            raise ImportError("cannot locate glp.py for gate='auto'")
        _glp = _ilu.module_from_spec(spec)
        spec.loader.exec_module(_glp)
    return _glp.GLPGate.from_dirs(dirs, **kw)


def glp_steered(model, gguf_path, alpha=None, gate=None):
    """Context-manager form: `with glp_steered(model, path): ...`.

    Hooks come off on exit, exception or not. Identical to attach_glp_steering;
    the handle also works without `with` (call .detach() yourself).
    """
    return attach_glp_steering(model, gguf_path, alpha, gate=gate)
