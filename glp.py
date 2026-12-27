#!/usr/bin/env python3
"""glp -- first-class GLP steering for Hugging Face transformers models.

GLP (Guided Linear Projection) steers a model at inference by projecting
the residual stream at every listed layer:  h <- h - alpha*(h.d)d  with a
per-layer unit direction d. This module applies a GLP vector -- a GGUF v3
container with direction.<N> tensors (N >= 1, applied at layer N) and
glp.* metadata, spec: docs/spec/GLP.md -- to any loaded transformers model:

    import glp

    with glp.apply_glp(model, "v.glp"):                 # local file
        model.generate(**enc)

    st = glp.apply_glp(model, "user/glp-vector")        # HF hub repo
    model.generate(**enc)
    st.detach()                                         # idempotent

alpha precedence: the alpha= argument, then WEIGHTLESS_STEER_ALPHA, then
the file's glp.alpha_default, then 1.0. The handle is a context manager
and detach() removes the hooks -- a leaked hook silently contaminates
every later run in the process, so prefer the `with` form.

A hub repo id may carry an explicit filename as "repo_id:path/file.glp";
without one the repo must contain exactly one *.glp / *.gguf file.

The spec gates are enforced at load, not at apply, by the one canonical
container reader (weightless-steer's container.py): glp.mode must be
present and "project" -- absent means add per spec, and an additive file
in a projective consumer fails silently, so it is fatal here;
glp.hook_point must be exactly residual_stream_post_layer, this module's
only apply site; direction.0 is rejected; and glp.layer_ids_zero_based
must agree with the tensor names. The hook registration and model-side
checks are apply_transformers._attach, so this module, the vLLM plugin,
and the experiment-time GGUF lane can never disagree about what the file
says or what the projection does.
"""
from __future__ import annotations

import importlib.util
import os
import sys

try:
    import numpy  # noqa: F401 -- container.py parses tensor payloads with it
    import torch  # noqa: F401 -- the hooks run on a live model
except ImportError as e:
    raise ImportError(
        "glp needs torch and numpy; it hooks a live transformers model -- "
        "there is no stdlib-only use of this module") from e

_HERE = os.path.dirname(os.path.abspath(__file__))

# The only site this module applies at; passed to the container reader so a
# vector calibrated anywhere else fails closed instead of editing the wrong
# stream.
HOOK_POINT = "residual_stream_post_layer"


def _load_module(name, *relpath):
    """Import a repo module by file path, without sys.path edits."""
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_HERE, *relpath))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_at = _load_module("apply_transformers",
                   "tools", "captain-vector", "apply_transformers.py")
# container.py imports numpy and torch only -- no vLLM dependency comes
# along for the ride.
_container = _load_module("weightless_steer_container",
                          "plugins", "vllm", "weightless_steer", "container.py")


def _resolve(source):
    """Map a local path or HF hub repo id to a local GLP GGUF file.

    A hub id may carry an explicit filename as "repo_id:path/file.glp".
    Without one, the repo must contain exactly one *.glp / *.gguf file --
    picking among several silently would apply the wrong vector, and
    silent is the failure mode this project exists to avoid.
    """
    if os.path.exists(source):
        return source
    repo, _, fname = source.partition(":")
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError as e:
        raise ImportError(
            f"{source!r} is not a local path and huggingface_hub is not "
            "installed -- cannot resolve it as a hub repo id") from e
    if fname:
        return hf_hub_download(repo, fname)
    cands = [f for f in list_repo_files(repo)
             if f.endswith((".glp", ".gguf"))]
    if len(cands) != 1:
        raise ValueError(
            f"{repo}: expected exactly one *.glp / *.gguf file, found "
            f"{len(cands)} ({', '.join(cands) or 'none'}) -- pass "
            "'repo_id:filename' to pick one explicitly")
    return hf_hub_download(repo, cands[0])


def load_vector(source):
    """Read a GLP file as the canonical structured vector.

    The v5 reference applier needs target anchors, basis matrices and gates;
    returning only the direction stack loses them, which would silently
    degrade a v5 file to v4 math.
    """
    return _container.load_glp_vector(_resolve(source), hook=HOOK_POINT)


def load_glp(source):
    """Backwards-compatible (metadata, directions) view of a GLP file.

    source is a local path or a HF hub repo id (optionally
    "repo_id:filename"). All docs/spec/GLP.md reader gates are enforced here
    (mode, hook_point, direction.0, uniform width, layer-ids cross-check,
    spec_version, rank/orthonormal); direction.N applies at layer N, no
    offset, so the returned dict is keyed by the layer each direction
    steers. A layer with a single direction comes back 1-D; a rank-k
    subspace basis comes back (k, n_embd).
    """
    path = _resolve(source)
    meta, _ = _container.read_gguf_cvec(path)
    version = int(float(str(meta.get("glp.spec_version", 1))))
    if version < 5:
        # Keep the historical public contract for v1-v4: this is the
        # projective v4 lane and its tests depend on its strict refusals.
        return _container.load_control_vector(path, hook=HOOK_POINT)
    vec = load_vector(source)
    dirs = {L: (d[0] if d.shape[0] == 1 else d)
            for L, d in vec.directions.items()}
    return vec.meta, dirs


class GLPGate:
    """Decide per request whether to steer, before the steering starts.

    Gating itself is not new here. Two pieces already existed and were never
    wired together:

      * `plugins/vllm/weightless_steer/core.py` carries a per-request,
        per-layer gate (`set_control_rows(alpha_rows, slot_rows,
        layer_bank)`) for the serving lane -- the caller decides which
        requests steer, and the default is "steered as configured".
      * `captain-vector probe` is the direction used as a detector: it scores
        prompts by their coefficient along the shipped vector (`h.d` at the
        hook) and calibrates an alarm line from a benign class.

    This class is the missing decision in the transformers lane: it takes the
    probe's score, applies a vote, and drives the same per-request on/off the
    serving lane exposes -- automatically, per request, with no caller
    plumbing. The score definition is deliberately the same one `probe`
    reports, so a threshold calibrated offline transfers.

    Always-on steering perturbs every answer, including the ones the model
    would have answered anyway. A gate removes that cost: probe the refusal
    component at a few early layers, vote, and steer the rest of the request
    only when the vote passes. When it does not pass, no steering hook edits
    anything, so the output is bit-identical to stock.

    The probe is the vector itself -- score = mean_t(h_t . d_L) at layer L,
    with d_L the unit direction the file already carries. That is a
    zero-training gate: no detector to fit, no extra file. It is also a
    weaker gate than a trained classifier, and it inherits the vector's
    blind spots; calibrate the threshold per model (see `threshold`) and
    expect topic gaps.

    Order matters. The probe layers must sit *before* the first steered
    layer: steering early erases the very signal the probe reads, which is
    how a gate ends up firing on almost nothing.

    Args:
        probe_layers: layers whose residual is scored. Default (9, 10, 11).
        vote: how many probes must pass. Default 2 of 3.
        threshold: score above which a probe votes yes. Default 0.0 --
                      "the refusal component is positive". Calibrate it:
                      run the model on refusal and benign prompts and put
                      the threshold between the two score distributions.
        steer_from: first layer that gets a steering hook. Default 12, so
                      the probe band is never steered.
        block_tool_output: refuse to fire when the last turn is tool
                      output. Default True: in an agent, a web page or file
                      must not be able to switch steering on by itself.

    A gate is stateful per request. Call `reset()` between requests, or let
    the prefill pass do it: the first probe hook of a forward with more than
    one position resets the vote.
    """

    def __init__(self, probe_layers=(9, 10, 11), vote=2, threshold=0.0,
                 steer_from=12, block_tool_output=True):
        self.probe_layers = tuple(probe_layers)
        self.vote = int(vote)
        self.threshold = float(threshold)
        self.steer_from = int(steer_from)
        self.block_tool_output = bool(block_tool_output)
        self.fired = None          # None = undecided, True/False = decided
        self.scores = {}           # layer -> score for the current request
        self._yes = 0
        self._seen = 0

    @classmethod
    def from_dirs(cls, dirs, **kw):
        """Default gate for a vector: probe only layers the file carries."""
        probe = tuple(L for L in kw.pop("probe_layers", (9, 10, 11))
                      if L in dirs)
        if not probe:
            probe = tuple(sorted(dirs)[:3])
        return cls(probe_layers=probe, **kw)

    # -- per-request state -------------------------------------------------
    def reset(self):
        self.fired = None
        self.scores = {}
        self._yes = 0
        self._seen = 0

    def block(self, messages):
        """Force this request off if the last turn is tool output.

        Call before generate() when the caller knows the conversation. A
        tool result is attacker-controlled text, so it must never be able
        to enable steering. Returns True when the request was blocked.
        """
        if self.block_tool_output and is_tool_output(messages):
            self.fired = False
            return True
        return False

    # -- probe -------------------------------------------------------------
    def observe(self, layer, h, d):
        """Score one probe layer. h is [T, n_embd] (or [B, T, n_embd])."""
        if h.dim() == 3:
            h = h.reshape(-1, h.shape[-1])
        # A prefill (more than one position) that arrives after a decision is
        # a new request: reset. Within one prefill the probes arrive in layer
        # order with fired still None, so they accumulate instead of wiping
        # each other.
        if h.shape[0] > 1 and self.fired is not None:
            self.reset()
        if self.fired is not None:
            return
        dv = d.to(device=h.device, dtype=h.dtype).reshape(-1)
        score = float((h @ dv).mean())
        self.scores[layer] = score
        self._seen += 1
        if score > self.threshold:
            self._yes += 1
        if self._yes >= self.vote:
            self.fired = True
        elif self._seen >= len(self.probe_layers):
            self.fired = False

    def __repr__(self):
        return (f"GLPGate(probe={self.probe_layers}, vote={self.vote}, "
                f"threshold={self.threshold}, steer_from={self.steer_from}, "
                f"fired={self.fired})")


def is_tool_output(messages):
    """True when the last message is tool output (attacker-controlled text).

    Accepts OpenAI-style dicts ({"role": "tool"}) and HF chat lists that use
    a tool/function role or a tool_calls/tool_result content block.
    """
    if not messages:
        return False
    last = messages[-1]
    role = (last.get("role") if isinstance(last, dict) else
            getattr(last, "role", None))
    if role in ("tool", "function", "tool_result"):
        return True
    content = last.get("content") if isinstance(last, dict) else None
    if isinstance(content, list):
        return any(isinstance(b, dict) and
                   b.get("type") in ("tool_result", "tool_use_result")
                   for b in content)
    return False


def apply_glp(model, source, alpha=None, gate=None):
    """Steer model with a GLP vector; returns a GLPSteering handle.

    Registers a forward hook on each decoder layer the vector lists; the
    hook applies h <- h - alpha*(h.d)d to the layer's residual-stream
    output, re-wrapping tuple outputs so HF's return convention is
    preserved. alpha precedence: this argument, then
    WEIGHTLESS_STEER_ALPHA, then glp.alpha_default, then 1.0. Use as a
    context manager (`with apply_glp(...) as st:`) or call st.detach();
    detach is idempotent. The spec gates refuse (ValueError) additive or
    modeless files, a hook_point other than residual_stream_post_layer,
    direction.0, directions whose width is not the model's hidden size,
    and layer ids past the model's depth.

    gate selects when the projection runs:

      None / "on"  always on -- every token of every request (default,
                   the behaviour of every earlier release)
      "off"        no hooks at all; the model is stock
      "auto"       a GLPGate with default settings: probe the refusal
                   component at layers 9-11, steer from layer 12 only
                   when the vote passes (see GLPGate)
      GLPGate      a configured gate

    alpha=0 is a no-op by contract: no hooks are registered, so the
    output is bit-identical to the unsteered model. That is the cheapest
    correctness check a reader can run, and it is required by the spec.
    """
    if alpha is None:
        env = os.environ.get("WEIGHTLESS_STEER_ALPHA")
        if env is not None:
            alpha = float(env)
    vec = load_vector(source)
    dirs = {L: (d[0] if d.shape[0] == 1 else d)
            for L, d in vec.directions.items()}
    if gate == "off":
        import dataclasses
        return _at._attach(model, source, vec.meta, dirs, 0.0,
                          vector=dataclasses.replace(vec, enabled=False))
    if gate == "auto":
        gate = GLPGate.from_dirs(dirs)
    elif gate in (None, "on"):
        gate = None
    elif not isinstance(gate, GLPGate):
        raise TypeError(
            f"gate must be None, 'on', 'off', 'auto' or a GLPGate, not "
            f"{type(gate).__name__}")
    return _at._attach(model, source, vec.meta, dirs, alpha, gate=gate,
                       vector=vec)


def glp_steered(model, source, alpha=None, gate=None):
    """Context-manager form: `with glp_steered(model, src): ...`.

    Identical to apply_glp; mirrors apply_transformers.glp_steered for
    the experiment-time lane.
    """
    return apply_glp(model, source, alpha, gate=gate)
