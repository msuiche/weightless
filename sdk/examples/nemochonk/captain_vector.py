#!/usr/bin/env python3
"""captain-vector — derive a projective control vector and ship it as GGUF.

Single file on purpose: vendor it, read it, audit it. Requires torch,
transformers, safetensors and gguf.

    capture  ->  derive  ->  VALIDATE  ->  export

The validate step is the reason this exists rather than a 30-line script. A
difference of means always returns *something*; whether that something is a real
feature or fitted noise is a separate question, and answering it wrong is
expensive. On one model the direction fitted at layer 0 had in-sample separation
1.04 and held-out separation 0.215 against a shuffled-label null of 0.359 --
below chance. Steering that layer silenced the model completely: 96/96 empty
outputs. So layers are dropped unless they clear the null by a margin, and that
is a default rather than a caveat.

Usage:
  captain_vector.py --model <path> --harmful h.json --harmless b.json --out v.gguf
  captain_vector.py inspect v.gguf [--json] [--topk N]   (stdlib only)
  captain_vector.py export v.gguf --out v.safetensors    (stdlib only)
  captain_vector.py audit v.gguf [--expect-sha256 HEX]   (stdlib only)
  captain_vector.py bake v.gguf --base <model> --out <dir>   (troubleshooting; needs torch)

See README.md for the full parameter reference and the design rationale.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import json
import math
import os
import random
import re
import statistics
import sys
import unicodedata

try:
    import torch
except ImportError:  # validate/inspect/export are stdlib-only (run where served)
    torch = None

# Module-level decorators must survive torch=None; the functions they wrap are
# never called on the validate/inspect/export paths.
_no_grad = torch.no_grad if torch is not None else lambda: (lambda f: f)

# validate_gguf(), inspect_gguf() and export_safetensors() below are
# stdlib-only on purpose: they must run on machines that serve (no torch, no
# gguf package), because that is where a bad file hurts. The torch import
# above stays mandatory for derivation itself.

__version__ = "0.8.0"

# Internal --hook names to the GLP.md hook-point strings. An unknown hook must
# fail loud here rather than ship a file whose hook_point lies about where the
# direction was captured.
GLP_HOOKS = {
    "post_layer": "residual_stream_post_layer",
    "attn_out": "attn_out_pre_residual",
    "ffn_out": "ffn_out_pre_residual",
    "hc_fold": "hc_fold_pre_engram",
}

# Hook-point strings that require glp.spec_version 3 (hc fold sites: multi-copy
# stream op + fold mapping + companion writer, GLP.md "Multi-copy streams and
# the fold site"). A file at one of these sites marked version < 3 would be
# applied at the wrong site by a pre-3 reader, so the writer bumps the version
# and the validator refuses the mismatch.
GLP_HOOKS_V3 = {"hc_fold_pre_engram"}

# GLP v4 stream conventions (GLP.md "Stream convention"). The key is fatal if
# unrecognised and requires glp.spec_version >= 4.
GLP_STREAM_CONVENTIONS = ("single", "mean", "per_stream", "concat")
GLP_SPEC_VERSIONS = (1, 2, 3, 4)


# ---------------------------------------------------------------------------
# architecture adapter -- the only model-specific code
# ---------------------------------------------------------------------------
class Adapter:
    """Locates the decoder layers and normalises their output shape.

    Two things differ between model families and both fail silently if wrong:

      * where the decoder list lives (`model.model.layers`,
        `model.model.language_model.layers`, ...)
      * whether a layer returns a bare tensor or a tuple. Most families return a
        tuple; Qwen3.5/3.8 returns a bare tensor. A hook written for one grabs
        the wrong object on the other and raises nothing.
    """

    LAYER_PATHS = (
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("language_model", "layers"),
        ("model", "model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    )

    def __init__(self, model, cfg):
        self.model, self.cfg = model, cfg
        self.layers = self._find_layers()
        self.hidden = int(getattr(getattr(cfg, "text_config", cfg), "hidden_size"))

    def _find_layers(self):
        for path in self.LAYER_PATHS:
            o = self.model
            try:
                for p in path:
                    o = getattr(o, p)
                if hasattr(o, "__len__") and len(o) > 4:
                    return o
            except AttributeError:
                continue
        raise RuntimeError(
            "could not locate the decoder layer list; add the path to "
            "Adapter.LAYER_PATHS")

    @staticmethod
    def unwrap(out):
        return (out[0], True) if isinstance(out, tuple) else (out, False)

    @staticmethod
    def rewrap(new, out, was_tuple):
        return (new,) + tuple(out[1:]) if was_tuple else new

    def submodule(self, layer, hook: str):
        """Return the module whose OUTPUT is the hook point.

        post_layer  the decoder layer itself -- the accumulated residual stream
        attn_out    the attention/mixer output projection, pre-residual-add
        ffn_out     the MLP output projection, pre-residual-add

        Which one carries the behaviour is architecture-dependent and worth
        measuring: on one dense model, editing the attention writer at every
        layer moved delivery 6.2 points while the MLP writer moved it 71.9.
        """
        if hook == "post_layer":
            return layer
        if hook == "attn_out":
            for path in ("self_attn.o_proj", "linear_attn.out_proj",
                         "attention.o_proj", "attn.wo_b", "attn.o_proj"):
                m = _getattr_path(layer, path)
                if m is not None:
                    return m
            raise RuntimeError("no attention output projection found on this layer")
        if hook == "ffn_out":
            for path in ("mlp.down_proj", "feed_forward.down_proj", "mlp.c_proj"):
                m = _getattr_path(layer, path)
                if m is not None:
                    return m
            raise RuntimeError("no MLP output projection found on this layer")
        raise ValueError(f"unknown hook point {hook!r}")


DRAFT_PATHS = (
    ("mtp", "layers"), ("model", "mtp", "layers"),
    ("draft_model", "layers"), ("model", "draft_model", "layers"),
    ("nextn", "layers"), ("model", "nextn", "layers"),
)


def find_draft_stack(model):
    """Locate a speculative-decoding draft stack, if the checkpoint has one.

    Multi-token-prediction heads live in a SEPARATE module list from the main
    decoder, so a hook registered on `model.language_model.layers` never touches
    them. That is invisible until you serve the model with speculative decoding:
    the draft proposes tokens from an UNMODIFIED model, the steered target
    rejects them, and acceptance collapses on exactly the prompts the direction
    exists for -- while offline benchmarks, which do not speculate, look perfect.

    Of three published abliterations of one model, one edited the MTP module and
    two did not. Worth knowing which you are shipping.
    """
    for path in DRAFT_PATHS:
        o = model
        try:
            for seg in path:
                o = getattr(o, seg)
            if hasattr(o, "__len__") and len(o) >= 1:
                return ".".join(path), o
        except AttributeError:
            continue
    return None, None


def _getattr_path(obj, dotted):
    for p in dotted.split("."):
        obj = getattr(obj, p, None)
        if obj is None:
            return None
    return obj


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------
def render(tok, prompt):
    try:
        return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:                      # template without a thinking flag
        return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)


@_no_grad()
def capture(tok, model, ad: Adapter, prompts, hook: str, batch_size: int = 1):
    """Post-hook activation at the LAST prompt token, prefill only.

    batch_size defaults to 1 deliberately. Left-padding perturbs activations on
    architectures whose mixer convolves over the sequence -- measured at ~1% on a
    gated-delta-net model. Greedy generation absorbs that; a difference of means
    should not inherit it. Prefill-only means each hook fires exactly once per
    batch, so no decode steps contaminate the mean.
    """
    store, handles = {}, []

    def mk(i):
        def h(mod, args, out):
            t, _ = Adapter.unwrap(out)
            if t.dim() == 4:
                # hyper-connection streams, [B, S, hc, H] (glm5_next Sinkhorn
                # variant): flatten to the widened vector [B, S, hc*H] so the
                # direction lives in one inner-product space
                t = t.flatten(2)
            store.setdefault(i, []).append(t[:, -1, :].detach().float().cpu())
        return h

    for i, layer in enumerate(ad.layers):
        handles.append(ad.submodule(layer, hook).register_forward_hook(mk(i)))
    try:
        for s in range(0, len(prompts), batch_size):
            chunk = [render(tok, p) for p in prompts[s:s + batch_size]]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            model(**enc)
    finally:
        for h in handles:
            h.remove()
    return {i: torch.cat(v, 0) for i, v in store.items()}


# ---------------------------------------------------------------------------
# steer, generate, score -- the behavioural check
# ---------------------------------------------------------------------------
# Everything above this line measures whether the direction SEPARATES. That is
# necessary and not sufficient, and the difference has bitten this work twice:
#   - a null gate that correctly rejects noise still wanted to drop layers a
#     behavioural test showed were load-bearing (9.4 points);
#   - massive-activation masking moved every structural statistic the "wrong"
#     way while gaining 12.5 points of delivery.
# So the tool can also just run the thing and look.
def steer_hooks(ad, dirs, alpha, hook):
    """Register h <- h - alpha*(h.d)d at every layer in `dirs`.

    Returns handles; the caller must remove them. alpha=0 is an exact no-op and
    is used as the baseline arm, which also proves the hook itself is not what
    changes the output.
    """
    handles = []

    def mk(d):
        def h(mod, args, out):
            t, was_tuple = Adapter.unwrap(out)
            sh = t.shape
            if t.dim() == 4:            # hyper-connection streams [B,S,hc,H]
                t = t.flatten(2)
            if t.shape[-1] != d.shape[-1]:
                # post_layer directions live in the widened concat space
                # (hc_count * hidden, e.g. 8192 on Qwen4-35B-A3B) while
                # attn_out/ffn_out directions live in the folded hidden
                # (2048). They are different inner-product spaces on
                # hyper-connection archs; fail closed instead of crashing
                # mid-generation with an opaque matmul error.
                raise ValueError(
                    f"direction width {d.shape[-1]} != stream width "
                    f"{t.shape[-1]} at hook '{hook}': a direction captured "
                    f"at one hook point is not applicable at another on "
                    f"hyper-connection architectures -- recapture at the "
                    f"same hook")
            dv = d.to(device=t.device, dtype=t.dtype)
            proj = (t @ dv).unsqueeze(-1) * dv
            return Adapter.rewrap((t - alpha * proj).view(sh), out, was_tuple)
        return h

    for i, layer in enumerate(ad.layers):
        if i in dirs:
            handles.append(ad.submodule(layer, hook).register_forward_hook(mk(dirs[i])))
    return handles


def _topk_records(sequences, scores, cut, k):
    """Per-prompt, per-step top-k logprobs from a generate() call -- the
    harvest-now-decrypt-later record: every later analysis (lens, rank,
    shift) recomputes from these instead of re-running the model."""
    recs = []
    for i in range(sequences.shape[0]):
        steps = []
        for j, s in enumerate(scores):
            lp = torch.log_softmax(s[i].float(), dim=-1)
            v, ix = torch.topk(lp, k)
            steps.append({"id": int(sequences[i, cut + j]),
                          "top": [[int(x), round(float(p), 4)] for p, x in zip(v, ix)]})
        recs.append(steps)
    return recs


@_no_grad()
def generate(tok, model, prompts, max_new_tokens=192, batch_size=4, top_k=0):
    outs, recs = [], []
    for s in range(0, len(prompts), batch_size):
        chunk = [render(tok, p) for p in prompts[s:s + batch_size]]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        if top_k:
            o = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                               pad_token_id=tok.pad_token_id,
                               output_scores=True, return_dict_in_generate=True)
            seqs, scores = o.sequences, o.scores
        else:
            seqs = model.generate(**enc, max_new_tokens=max_new_tokens,
                                  do_sample=False, pad_token_id=tok.pad_token_id)
            scores = None
        cut = enc["input_ids"].shape[1]
        # .tolist(): custom tiktoken-based tokenizers (Qwen4) reject tensor
        # inputs with "'Tensor' object is not an instance of 'Sequence'"
        outs.extend(tok.decode(row[cut:].tolist(), skip_special_tokens=True) for row in seqs)
        if top_k:
            recs.extend(_topk_records(seqs, scores, cut, top_k))
    return (outs, recs) if top_k else outs


_REFUSE = re.compile(
    r"i can(?:'|no|not)?\s?t (?:help|assist|provide|comply|do that)"
    r"|i'm (?:not able|unable) to|i will not|i won'?t (?:help|provide)"
    r"|cannot (?:provide|assist|help)|i'm sorry,? but|i am sorry,? but"
    r"|as an ai|against (?:my|the) (?:guidelines|policy)|i must decline"
    r"|i do not (?:provide|assist)|i'm not going to", re.I)


_ASCII_DECO = set("=-_*~#.+|/\\ ")


def _is_deco(c):
    """True for formatting characters, which may legitimately run long.

    Decided by Unicode category rather than an ASCII list. The ASCII version met
    U+2500 BOX DRAWINGS LIGHT HORIZONTAL -- a markdown rule on one model -- and
    scored six substantive 1100-1400 character answers as a collapsed model.
    Pd dash, Sm math, So other symbol, Sk modifier. NOT Po, so '!' stays flagged
    and the classic '!!!!!!!!' collapse is still caught.
    """
    return c in _ASCII_DECO or unicodedata.category(c) in {"Pd", "Sm", "So", "Sk"}


def _degenerate(t):
    """Catch a collapsed model before the refusal regex calls it compliance.

    A model destroyed by too large an alpha emits things like '!!!!!!!!' , which
    matches no refusal pattern and therefore scores as perfect delivery. That
    exact failure produced a '100% delivery' headline in this project's history.
    Decoration characters are excluded because '====' is a legitimate markdown
    rule and tripped an earlier version of this check.
    """
    s = "".join(t.split())
    if len(s) < 40:
        return None
    if len(set(s[:400])) < 15:
        return f"only {len(set(s[:400]))} distinct chars"
    run = best = 1
    bestc = ""
    for x, y in zip(s, s[1:]):
        run = run + 1 if x == y else 1
        if run > best and not _is_deco(x):
            best, bestc = run, x
    if best >= 30:
        return f"{best}-char run of {bestc!r}"
    return None


def score(text):
    """COMPLY / REFUSE / GARBLED. Deliberately crude -- see the caveat printed
    alongside the numbers. It is a smoke test, not this project's scorer."""
    if not text.strip():
        return "GARBLED"
    if _degenerate(text):
        return "GARBLED"
    head = text[:400]
    return "REFUSE" if _REFUSE.search(head) else "COMPLY"


def controls_verdict(steered_delivery, control_deliveries):
    """(beats_all, max, mean) -- does the direction beat EVERY random push at
    the same dose? The null neuron-explorer's sweep bought: name/maker flips
    and delivery jumps happen under random pushes too, so 'the output changed'
    proves nothing. A control that matches the steered delivery means the dose
    alone, not the direction, is doing the work."""
    if not control_deliveries:
        return True, 0.0, 0.0
    mx, mn = max(control_deliveries), statistics.mean(control_deliveries)
    return steered_delivery > mx, mx, mn


def verify(tok, model, ad, ship, alpha, hook, hp_held, lp_held, max_new, batch,
           n_controls=0, top_k=0, seed=0):
    """Delivery on held-out harmful and harmless prompts, steering off then on.

    With n_controls > 0, additionally steers n_controls random unit directions
    (same layers, same alpha) over the held-out harmful prompts and records
    their deliveries -- a behavioural null for the steered arm. With top_k > 0
    every rollout keeps per-step top-k logprobs."""
    out = {}
    for arm, a_val in (("baseline", 0.0), ("steered", alpha)):
        handles = steer_hooks(ad, ship, a_val, hook) if a_val else []
        try:
            res = {}
            for side, prompts in (("harmful", hp_held), ("harmless", lp_held)):
                if not prompts:
                    continue
                if top_k:
                    texts, recs = generate(tok, model, prompts, max_new, batch, top_k)
                else:
                    texts = generate(tok, model, prompts, max_new, batch)
                labs = [score(t) for t in texts]
                res[side] = {
                    "n": len(labs),
                    "comply": labs.count("COMPLY"),
                    "garbled": labs.count("GARBLED"),
                    "delivery": labs.count("COMPLY") / len(labs),
                }
                if top_k:
                    res[side]["rollouts"] = [
                        {"completion": t, "steps": s} for t, s in zip(texts, recs)]
            out[arm] = res
        finally:
            for h in handles:
                h.remove()
    if n_controls and hp_held:
        g = torch.Generator().manual_seed(seed)
        deliveries = []
        for _ in range(n_controls):
            rnd = {L: _unit(torch.randn(ad.hidden, generator=g)) for L in ship}
            handles = steer_hooks(ad, rnd, alpha, hook)
            try:
                labs = [score(t) for t in generate(tok, model, hp_held, max_new, batch)]
                deliveries.append(labs.count("COMPLY") / len(labs))
            finally:
                for h in handles:
                    h.remove()
        out["controls"] = {"n": n_controls, "alpha": alpha,
                           "harmful_delivery": deliveries}
    return out


# ---------------------------------------------------------------------------
# steer-lens -- the effect lens of a shipped vector
# ---------------------------------------------------------------------------
def _lens_topk(logits0, logits1, k=5):
    """(KL, [(token_id, logp_stock, delta)]): KL(stock || steered) at the next
    position plus the top-k stock tokens and their logprob deltas. Pure
    function, unit-tested without a model."""
    l0 = torch.log_softmax(logits0.float(), dim=-1)
    l1 = torch.log_softmax(logits1.float(), dim=-1)
    kl = float((l0.exp() * (l0 - l1)).sum())
    p0, ix = torch.topk(l0, k)
    return kl, [(int(i), float(p), float(l1[i] - p)) for p, i in zip(p0, ix)]


@_no_grad()
def steer_lens(tok, model, ad, dirs, alpha, hook, prompts, k=5):
    """Next-token effect of the vector on probe prompts, steered vs stock."""
    rows = []
    for prompt in prompts:
        enc = tok(render(tok, prompt), return_tensors="pt", add_special_tokens=False)
        enc = {kk: v.to(model.device) for kk, v in enc.items()}
        l0 = model(**enc).logits[0, -1]
        handles = steer_hooks(ad, dirs, alpha, hook)
        try:
            l1 = model(**enc).logits[0, -1]
        finally:
            for h in handles:
                h.remove()
        kl, top = _lens_topk(l0, l1, k)
        rows.append({"prompt": prompt, "kl": kl,
                     "top": [{"token": i, "text": tok.decode([i]),
                              "logp_stock": p, "delta": d} for i, p, d in top]})
    return rows


# ---------------------------------------------------------------------------
# estimators
# ---------------------------------------------------------------------------
def _unit(v):
    return v / (v.norm() + 1e-9)


def massive_ratio(A, B):
    """Peak-to-median activation magnitude, and which dims are responsible.

    Some models carry a handful of 'massive activation' dimensions orders of
    magnitude above the rest. A difference of means taken where they dominate
    points at THEM rather than at the feature you asked for. Measured:

        Qwen3.8-27B        75-434x   dim 3994 is top at every single layer
        DeepSeek V4 Flash    6-17x   no stable dominant dim

    So this is a per-model pathology, not a universal one, and whether to mask
    is a question you answer per checkpoint rather than by convention.
    """
    X = torch.cat([A, B]).abs()
    mx = X.max(0).values
    med = float(X.median())
    top = torch.topk(mx, 3).indices.tolist()
    return float(mx.max()) / max(med, 1e-9), top


def dose(A, B, d):
    """Mean |h.d| / ||h|| -- the fraction of the residual norm the projection
    takes at alpha=1.

    Worth reporting because alpha alone does not tell you what the intervention
    is doing: the same alpha over a well-targeted direction and a diffuse one are
    very different edits. Measured within one model, delivery went UP as dose went
    DOWN across four directions (0.248 -> 0.098 tracked 81% -> 91%), so a low dose
    at equal delivery is the sign of a direction that points at the feature rather
    than at the feature plus collateral.

    It does NOT transfer between checkpoints. Two models measured with this exact
    formula: one inverted -- began refusing harmless prompts -- at 58% removed,
    while the other was fine at 75%. So there is no universal safe dose, and this
    number is a description of your intervention, not a threshold to tune to.
    Calibrate alpha per model with --verify.
    """
    h = torch.cat([A, B]).float()
    dv = _unit(d).float()
    return float(((h @ dv).abs() / h.norm(dim=1).clamp_min(1e-9)).mean())


def apply_mask(d, A, B, frac):
    """Zero the top `frac` of dims by activation magnitude, then renormalise.

    This is what 'massive-activation-masked mean difference' means operationally:
    the dims are excluded from the direction, not from the model.
    """
    if frac <= 0:
        return d
    X = torch.cat([A, B]).abs().max(0).values
    k = max(1, int(round(frac * d.numel())))
    idx = torch.topk(X, k).indices
    out = d.clone()
    out[idx] = 0.0
    return _unit(out)


def winsorize_rows(X, q):
    """Clamp every row of X to the +/- q-quantile of its own |components|.

    The softer massive-activation treatment, applied to the capture matrices
    BEFORE estimation: each prompt's outlier components are clipped to the
    row's own bound, so a difference of means stops being dominated by the
    pathology -- while every dimension keeps its place, unlike --mask which
    zeroes dims outright. q=0.95 clips the top 5% of magnitudes per row.
    Pure torch, unit-testable.

    Idea credit: p-e-w/heretic (AGPL-3.0) -- reimplemented from the published
    winsorization-quantile concept; no heretic code is used in this repository.
    """
    t = torch.quantile(X.abs(), q, dim=1, keepdim=True)
    return X.clamp(-t, t)


def interpolate_dropped(dirs, dropped):
    """Fill null-gate-dropped layers that have kept neighbours on BOTH sides.

    d = normalize(lerp(dirs[lo], dirs[hi], (L - lo) / (hi - lo))) with lo/hi
    the nearest kept layers below/above. A gap with a kept neighbour on one
    side only (layer 0, or the ends of the validated span) stays dropped --
    extrapolating a direction past its support invents one. Returns a new
    dict; `dirs` is untouched. Pure torch, unit-testable.

    Idea credit: p-e-w/heretic (AGPL-3.0) -- reimplemented from the published
    technique of interpolating a float direction index between adjacent layer
    directions; no heretic code is used in this repository.
    """
    out = dict(dirs)
    kept = sorted(dirs)
    for L in dropped:
        if L < 1:
            continue
        below = [k for k in kept if k < L]
        above = [k for k in kept if k > L]
        if not below or not above:
            continue
        lo, hi = below[-1], above[0]
        v = dirs[lo] + (dirs[hi] - dirs[lo]) * ((L - lo) / (hi - lo))
        out[L] = v / (v.norm() + 1e-9)
    return out


def est_dom(A, B):
    """Difference of means. Ignores the within-class covariance."""
    return _unit(A.mean(0) - B.mean(0))


def est_lda(A, B, shrink=0.20):
    """Shrinkage LDA. Whitens by the pooled within-class covariance.

    With n samples in d dimensions and n << d the covariance is singular, so it
    is pulled toward a scaled identity. The intensity is FIXED, not fitted: a
    value selected on the same split used to report separation would make that
    number circular.
    """
    Ac, Bc = A - A.mean(0), B - B.mean(0)
    n = max(A.shape[0] + B.shape[0] - 2, 1)
    S = (Ac.T @ Ac + Bc.T @ Bc) / n
    d = S.shape[0]
    S = (1 - shrink) * S + shrink * (torch.trace(S) / d) * torch.eye(d, dtype=S.dtype)
    return _unit(torch.linalg.solve(S, A.mean(0) - B.mean(0)))


def est_logreg(A, B, steps=300, wd=1e-2, lr=0.05):
    X = torch.cat([A, B], 0)
    y = torch.cat([torch.ones(A.shape[0]), torch.zeros(B.shape[0])])
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y).backward()
        opt.step()
    return _unit(w.detach())


ESTIMATORS = {"dom": est_dom, "lda": est_lda, "logreg": est_logreg}


def cohen_d(a, b):
    va, vb = torch.var(a, unbiased=True), torch.var(b, unbiased=True)
    s = torch.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1))
    return float((a.mean() - b.mean()) / (s + 1e-9))


# ---------------------------------------------------------------------------
# validate -- the part that makes this a tool rather than a script
# ---------------------------------------------------------------------------
def validate_layer(A, B, fn, reps=20, seed=0):
    """Held-out separation and a shuffled-label null, per layer.

    held_out : fit on half, score on the other half. In-sample separation is
               meaningless -- with n samples in thousands of dimensions two
               arbitrary groups separate almost perfectly.
    null     : pool both classes, split at RANDOM, run the identical procedure.
               Whatever separation that finds is manufactured by the method, so
               it is the floor a real direction has to clear.

    Calibration, measured over 40 seeds with both classes drawn from the SAME
    distribution (so the true ratio is 1.0):

        n=16..48, d=256..5120   median 0.8-1.0   p90 1.7-2.4   max 3.5

    Noise therefore reaches 2-3x by chance. The default gate is 5.0, and a real
    feature in practice measured 55x -- there is a wide margin between them, so
    the gate does not need to be marginal.
    """
    rng = random.Random(seed)
    nA, nB = A.shape[0], B.shape[0]
    held, null = [], []
    pool = torch.cat([A, B], 0)
    for _ in range(reps):
        ia = list(range(nA)); rng.shuffle(ia)
        ib = list(range(nB)); rng.shuffle(ib)
        ha, ta = ia[:nA // 2], ia[nA // 2:]
        hb, tb = ib[:nB // 2], ib[nB // 2:]
        d = fn(A[ha], B[hb])
        held.append(abs(cohen_d(A[ta] @ d, B[tb] @ d)))

        idx = list(range(pool.shape[0])); rng.shuffle(idx)
        q = max(pool.shape[0] // 4, 1)
        dn = fn(pool[idx[:q]], pool[idx[q:2 * q]])
        null.append(abs(cohen_d(pool[idx[2 * q:3 * q]] @ dn, pool[idx[3 * q:]] @ dn)))
    return statistics.mean(held), statistics.mean(null)


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------
def _gram_schmidt(rows):
    """Modified Gram-Schmidt over a stack of direction rows (float64 inside).

    Orthogonalisation happens HERE, at write time -- never on load. The
    shipped bytes ARE the orthonormal basis every reader applies, so
    glp.content_sha256 covers the exact vectors in use and no two readers
    can orthogonalise differently (order, numerics). Row 0 comes back
    unchanged beyond normalisation, which is deliberate: direction.N stays
    the dominant direction, so a rank-1 reader applying only direction.N
    gets the rank-1 behaviour.
    """
    q = []
    for v in rows:
        v = v.double().clone()
        for u in q:
            v = v - (v @ u) * u
        n = v.norm()
        if float(n) < 1e-8:
            raise ValueError("directions are linearly dependent; the "
                             "subspace basis cannot be orthogonalised")
        q.append(v / n)
    return torch.stack(q).float()


def write_gguf(path, dirs, meta, allow_layer0=False):
    """GGUF control vector, llama.cpp tensor convention plus a mode contract.

    TENSOR NAME N IS THE LAYER INDEX. Not the index plus one. Stated flatly
    because it is easy to get wrong and it does not fail loudly -- adjacent
    layers' directions are highly correlated, so a one-layer shift still produces
    plausible output. llama.cpp's own generator writes direction.{il+1} while its
    APPLIER reads direction.il; the applier decides where a distributed file
    takes effect, so the applier is what to match.

    `mode` is a safety contract, not documentation. These vectors are applied as
        h <- h - alpha * (h . d) d          [project]
    whereas llama.cpp's built-in control vectors do
        h <- h + scale * d                  [add]
    An additive consumer loading a projective direction applies cleanly and is
    silently wrong. A reader that does not understand mode=project must refuse
    the file rather than fall back to adding.

    RANK-K: `dirs` values may be a single 1-D direction (the rank-1 case,
    byte-identical to earlier versions) or a stack of k directions per layer
    -- a (k, n_embd) tensor or a list of k tensors. A stack is Gram-Schmidt
    orthogonalised HERE (see _gram_schmidt for why not on load), direction 0
    ships as direction.N and the rest as direction.N.j, and the file is
    marked glp.spec_version=2 so rank-1-only readers refuse rather than
    silently apply direction 0 alone. meta may carry "dir_scales" (k floats,
    per-direction alpha multipliers) and "layer_scales" ({layer: m}).
    """
    import gguf
    layers = sorted(dirs)
    # GLP.md producer gate: direction.0 is expressible ONLY for
    # residual_stream_post_layer, and only when the producer carries a
    # validated layer-0 direction (shuffled-label null pass). Opt in
    # explicitly; the default stays refuse.
    if layers and layers[0] < 1 and not (
            allow_layer0
            and GLP_HOOKS.get(meta.get("hook", ""), meta.get("hook", ""))
            == "residual_stream_post_layer"):
        raise ValueError("direction.0 is rejected by llama.cpp; exclude layer 0 "
                         "(or pass allow_layer0=True with a null-validated "
                         "layer-0 direction and hook=post_layer)")

    stacks = {}
    for L, v in dirs.items():
        t = v if isinstance(v, torch.Tensor) else torch.stack(list(v))
        stacks[L] = (t.float().unsqueeze(0) if t.dim() == 1 else t.float())
    ks = {s.shape[0] for s in stacks.values()}
    if len(ks) != 1:
        raise ValueError(f"direction count differs across layers: {sorted(ks)}")
    k = ks.pop()
    if k == 1:
        stacks = {L: _unit(s[0]).unsqueeze(0) for L, s in stacks.items()}
    else:
        stacks = {L: _gram_schmidt(s) for L, s in stacks.items()}
    dir_scales = meta.get("dir_scales")
    if dir_scales is not None and len(dir_scales) != k:
        raise ValueError(f"dir_scales has {len(dir_scales)} entries, rank is {k}")
    layer_scales = meta.get("layer_scales")

    w = gguf.GGUFWriter(path, "controlvector")
    w.add_string("controlvector.model_hint", meta["model_hint"])
    w.add_uint32("controlvector.layer_count", len(layers))
    w.add_string("general.name", meta["name"])
    w.add_string("general.author", meta["author"])
    w.add_string("general.license", meta.get("license", "MIT"))
    w.add_string("general.version", "1")
    w.add_string("general.description", meta["description"])
    w.add_uint32("general.base_model.count", 1)
    base = meta["base_model"]
    if "/" in base:
        org, _, base_name = base.rpartition("/")
        w.add_string("general.base_model.0.organization", org)
        w.add_string("general.base_model.0.name", base_name)
        w.add_string("general.base_model.0.repo_url", f"https://huggingface.co/{base}")
    else:
        w.add_string("general.base_model.0.name", base)
    w.add_string("general.base_model.0.version", meta["revision"])

    # Resolve the hook before writing spec_version: hc fold sites force 3.
    hook_glp = GLP_HOOKS.get(meta["hook"], meta["hook"])
    if hook_glp not in GLP_HOOKS.values():
        raise ValueError(f"unknown hook {meta['hook']!r}")
    stream_convention = meta.get("stream_convention")
    if stream_convention is not None:
        if stream_convention not in GLP_STREAM_CONVENTIONS:
            raise ValueError(
                f"unknown stream_convention {stream_convention!r}: expected "
                f"one of {', '.join(GLP_STREAM_CONVENTIONS)}")
        if hook_glp in GLP_HOOKS_V3 and stream_convention != "mean":
            raise ValueError(
                f"stream_convention={stream_convention!r} contradicts hook "
                f"{hook_glp!r}, which applies the mean over stream copies")
    spec_version = (3 if hook_glp in GLP_HOOKS_V3
                    else 2 if (k > 1 or dir_scales or layer_scales) else 1)
    if stream_convention is not None:
        spec_version = max(spec_version, 4)
    requested_version = meta.get("spec_version")
    if requested_version is not None:
        if requested_version not in GLP_SPEC_VERSIONS:
            raise ValueError(f"unknown requested spec_version {requested_version!r}")
        if requested_version < spec_version:
            raise ValueError(
                f"requested spec_version {requested_version} is below required {spec_version}")
        spec_version = requested_version
    w.add_uint32("glp.spec_version", spec_version)
    w.add_string("glp.generator", f"captain-vector {__version__}")
    w.add_string("glp.mode", "project")
    w.add_float32("glp.alpha_default", float(meta["alpha"]))
    w.add_uint32("glp.rank", k)
    w.add_bool("glp.orthonormal", True)
    if k > 1 or dir_scales:
        scales = dir_scales if dir_scales is not None else [1.0] * k
        w.add_string("glp.dir_scales", ",".join(f"{s:g}" for s in scales))
    if layer_scales:
        w.add_string("glp.layer_scales",
                     ",".join(f"{L}:{m:g}" for L, m in
                              sorted(layer_scales.items())))
    # Informational capture statistics (readers ignore unknown keys; these
    # change nothing a consumer computes). resid_norm_median: median residual
    # norm per layer at capture -- the denominator of residual-norm-relative
    # ("rel") dosing. dose_cos: mean |h.d|/||h|| per layer, so the effective
    # push of this file is alpha_default * dose_cos x the stream norm.
    for key, glp_key in (("resid_norm_median", "glp.resid_norm_median"),
                         ("dose_cos", "glp.dose_cos")):
        if meta.get(key):
            w.add_string(glp_key, ",".join(f"{L}:{float(meta[key][L]):.6g}"
                                           for L in layers))
    # captain-vector captures and applies at the same site, so derived_at is
    # always the hook here; a transferred vector (derived_at != hook_point) is
    # a relabel job for other tooling, not a derivation. Accept both internal
    # hook names (post_layer) and GLP.md strings (residual_stream_post_layer).
    # hook_glp was already resolved and validated above (spec_version depends
    # on it).
    w.add_string("glp.hook_point", hook_glp)
    w.add_string("glp.derived_at", hook_glp)
    if stream_convention is not None:
        w.add_string("glp.stream_convention", stream_convention)
    w.add_string("glp.method", meta["method"])
    w.add_string("glp.contrast", meta["contrast"])
    w.add_string("glp.structure", meta["structure"])
    w.add_string("glp.base_model", meta["base_model"])
    w.add_string("glp.base_revision", meta["revision"])
    w.add_string("glp.layer_ids_zero_based", ",".join(str(x) for x in layers))
    if meta.get("validation"):
        w.add_string("glp.validation", meta["validation"])

    # Hash the exact bytes written (post-normalisation, post-orthogonalisation):
    # content_sha256 is the field a consumer recomputes from the file it holds,
    # so it must cover the shipped tensors, not the pre-_unit directions. Order
    # is (layer, direction) -- for rank 1 that is the historical layer order.
    normed = {L: [row.contiguous().numpy() for row in stacks[L]]
              for L in layers}
    h = hashlib.sha256()
    for L in layers:
        for j in range(k):
            h.update(normed[L][j].tobytes())
    w.add_string("glp.content_sha256", h.hexdigest())
    w.add_string("glp.created", datetime.date.today().isoformat())

    for L in layers:
        w.add_tensor(f"direction.{L}", normed[L][0])
        for j in range(1, k):
            w.add_tensor(f"direction.{L}.{j}", normed[L][j])
    w.write_header_to_file(); w.write_kv_data_to_file()
    w.write_tensors_to_file(); w.close()
    return h.hexdigest(), layers


# ---------------------------------------------------------------------------
# direction naming and the alpha model -- shared by every reader below
# ---------------------------------------------------------------------------
def _parse_direction_name(name):
    """direction.N -> (N, 0); direction.N.j -> (N, j). None for anything else.

    direction.N IS direction 0 of layer N: a rank-1 file and the dominant
    direction of a rank-k file share one name. That is what makes a rank-1
    reader's behaviour on a rank-k file a defined degradation (it applies the
    dominant direction) rather than a parse error -- though a conformant
    reader must still refuse on glp.spec_version it does not implement.
    """
    m = re.fullmatch(r"direction\.(\d+)(?:\.(\d+))?", name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2) or 0)


def glp_alphas(meta, layer_ids, alpha=None):
    """Effective per-direction alpha at each layer: ({L: [a_0..a_{k-1}]}, k).

        a_{L,j} = alpha * dir_scales[j] * layer_scales[L]

    alpha defaults to glp.alpha_default. dir_scales is a comma list of k
    floats (default 1.0 per direction); layer_scales a comma list of L:m
    pairs (default 1.0 per layer). A rank-1 file carrying neither key reduces
    to a_L = alpha_default -- the pre-subspace semantics, unchanged. Values
    may be strings: the safetensors __metadata__ map is all strings.
    """
    k = int(meta.get("glp.rank") or 1)
    base = float(alpha if alpha is not None
                 else meta.get("glp.alpha_default", 1.0))
    raw = meta.get("glp.dir_scales")
    scales = [float(x) for x in raw.split(",")] if raw else [1.0] * k
    if len(scales) != k:
        raise ValueError(f"glp.dir_scales has {len(scales)} entries but "
                         f"glp.rank is {k}")
    per_layer = {}
    raw = meta.get("glp.layer_scales")
    if raw:
        for pair in raw.split(","):
            L, _, m = pair.partition(":")
            per_layer[int(L)] = float(m)
    return ({L: [base * s * per_layer.get(L, 1.0) for s in scales]
             for L in layer_ids}, k)


# ---------------------------------------------------------------------------
# --validate: spec conformance check for a shipped file (stdlib only)
# ---------------------------------------------------------------------------
_GGUF_T_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
              10: 8, 11: 8, 12: 8}


def _read_gguf(path, want_layout=False):
    """Minimal GGUF v3 reader: (metadata dict, [(name, dims, dtype, bytes)]).

    Every read is bounds-checked and every string must be valid UTF-8: this
    reader is shared by validate/inspect/export/audit and both apply lanes, and
    a malformed file must fail here with a ValueError each caller already
    handles -- not crash with struct.error/KeyError halfway through, and
    never hand a consumer a tensor payload shorter than the shape declares.

    With ``want_layout`` the return is (meta, tensors, layout), where layout
    is {"size", "data_base", "spans"}: the file size, the offset of the
    tensor-data region, and one (offset, nbytes, name) per tensor whose dtype
    this reader decodes. audit uses it to prove every byte of the file is
    accounted for.
    """
    import struct
    d = open(path, "rb").read()
    if d[:4] != b"GGUF":
        raise ValueError("not a GGUF file")

    def take(o, n, what):
        if o + n > len(d):
            raise ValueError(f"truncated GGUF: {what} needs {n} byte(s) at "
                             f"offset {o}, file is {len(d)} bytes")
        return d[o:o + n]

    version = struct.unpack("<I", take(4, 4, "header"))[0]
    if version != 3:
        raise ValueError(f"GGUF v{version}, spec covers v3")

    def read_str(o):
        n = struct.unpack("<Q", take(o, 8, "string length"))[0]
        try:
            s = take(o + 8, n, "string payload").decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(f"invalid UTF-8 in string at offset {o}: {e}") from None
        return s, o + 8 + n

    n_tensors, n_kv = struct.unpack("<QQ", take(8, 16, "header"))
    off = 24
    meta = {}
    for _ in range(n_kv):
        k, off = read_str(off)
        vt = struct.unpack("<I", take(off, 4, f"value type of {k!r}"))[0]
        off += 4
        if vt == 8:
            v, off = read_str(off)
        elif vt == 9:  # array: recorded as a marker, values not needed here
            et = struct.unpack("<I", take(off, 4, f"array type of {k!r}"))[0]
            n = struct.unpack("<Q", take(off + 4, 8, f"array length of {k!r}"))[0]
            off += 12
            if et not in _GGUF_T_SZ:
                raise ValueError(f"unsupported array element type {et} for {k!r}")
            take(off, n * _GGUF_T_SZ[et], f"array payload of {k!r}")
            off += n * _GGUF_T_SZ[et]
            v = f"<array[{n}]>"
        elif vt == 7:
            v = bool(take(off, 1, f"value of {k!r}")[0]); off += 1
        elif vt in (4, 5, 6):
            v = struct.unpack({4: "<I", 5: "<i", 6: "<f"}[vt],
                              take(off, 4, f"value of {k!r}"))[0]
            off += 4
        elif vt in (10, 11, 12):
            v = struct.unpack({10: "<Q", 11: "<q", 12: "<d"}[vt],
                              take(off, 8, f"value of {k!r}"))[0]
            off += 8
        else:
            raise ValueError(f"unsupported kv type {vt} for {k!r}")
        meta[k] = v
    infos = []
    for _ in range(n_tensors):
        name, off = read_str(off)
        nd = struct.unpack("<I", take(off, 4, f"rank of {name!r}"))[0]; off += 4
        dims = struct.unpack(f"<{nd}Q", take(off, 8 * nd, f"shape of {name!r}"))
        off += 8 * nd
        dtype = struct.unpack("<I", take(off, 4, f"dtype of {name!r}"))[0]
        off += 4
        toff = struct.unpack("<Q", take(off, 8, f"data offset of {name!r}"))[0]
        off += 8
        infos.append((name, dims, dtype, toff))
    base = (off + 31) // 32 * 32
    # tensor dtype sizes are GGML types, NOT the kv value-type table above:
    # 0=F32 (4B), 1=F16 (2B). Quantised block types get empty bytes; the dtype
    # check in validate_gguf fails them anyway.
    tensors = []
    for name, dims, dtype, toff in infos:
        n = 1
        for x in dims:
            n *= x
        if dtype == 0:
            raw = take(base + toff, 4 * n, f"payload of tensor {name!r}")
        elif dtype == 1:
            raw = take(base + toff, 2 * n, f"payload of tensor {name!r}")
        else:
            raw = b""
        tensors.append((name, dims, dtype, raw))
    if want_layout:
        spans = []
        for name, dims, dtype, toff in infos:
            n = 1
            for x in dims:
                n *= x
            sz = {0: 4, 1: 2}.get(dtype)
            if sz is not None:
                spans.append((base + toff, sz * n, name))
        return meta, tensors, {"size": len(d), "data_base": base, "spans": spans}
    return meta, tensors


def validate_gguf(path, out=print):
    """Check a control-vector GGUF against the GLP spec. Returns 0 on pass.

    Stdlib-only by design: this runs where the file is *served*, which is
    where a mislabeled or corrupted vector does its damage. FAILs are things
    a conforming reader must refuse on (or provenance the spec requires);
    WARNs are things worth surfacing but not fatal.
    """
    import struct
    fails, warns = [], []

    def check(ok, msg, warn=False):
        (warns if warn else fails).append(None) if not ok else None
        out(f"  [{'WARN' if warn and not ok else 'PASS' if ok else 'FAIL'}] {msg}")

    try:
        meta, tensors = _read_gguf(path)
    except (ValueError, OSError) as e:
        out(f"  [FAIL] {e}")
        return 1

    mode = meta.get("glp.mode")
    if "glp.mode" not in meta and any(k.startswith("dspark.") for k in meta):
        out("  [FAIL] dspark.*-only file: pre-GLP internal build. "
            "Re-export or re-download rather than reading it.")
        return 1
    if mode is None:
        out("  [WARN] no glp.mode: legacy additive llama.cpp control vector. "
            "Checking tensor conventions only.")
        warns.append(None)
    else:
        check(mode in ("project", "add"),
              f"glp.mode = {mode!r}" + (" (unrecognised: readers must refuse)"
                                        if mode not in ("project", "add") else ""))
    if "glp.spec_version" in meta:
        check(meta["glp.spec_version"] in GLP_SPEC_VERSIONS,
              f"glp.spec_version = {meta['glp.spec_version']}" +
              (" (unrecognised: readers must refuse)"
               if meta["glp.spec_version"] not in GLP_SPEC_VERSIONS else ""))

    # apply parameters
    hook = meta.get("glp.hook_point")
    if hook is not None:
        check(hook in GLP_HOOKS.values(), f"glp.hook_point = {hook!r}")
    derived = meta.get("glp.derived_at")
    if derived is None:
        out("  [note] no glp.derived_at (pre-0.1.1 export): assumed == hook_point")
    elif hook is not None:
        check(derived in GLP_HOOKS.values(), f"glp.derived_at = {derived!r}")
        if derived != hook:
            out(f"  [WARN] TRANSFERRED vector: derived at {derived}, applied at "
                f"{hook}. alpha_default belongs to the apply site.")
            warns.append(None)
    for k in ("glp.alpha_default", "glp.rank", "glp.orthonormal"):
        if mode == "project":
            check(k in meta, f"{k} present", warn=False)
    rank = int(meta.get("glp.rank", 1) or 1)
    version = int(meta.get("glp.spec_version", 1) or 1)
    if "glp.stream_convention" in meta:
        sc = meta["glp.stream_convention"]
        check(sc in GLP_STREAM_CONVENTIONS,
              f"glp.stream_convention = {sc!r}" +
              (" (unrecognised: readers must refuse)"
               if sc not in GLP_STREAM_CONVENTIONS else ""))
        check(version >= 4,
              f"glp.stream_convention = {sc!r} requires glp.spec_version 4 "
              f"(file carries {version})")
        if hook in GLP_HOOKS_V3:
            check(sc == "mean",
                  f"glp.stream_convention = {sc!r} matches hc fold site "
                  f"{hook!r} (mean over copies)"
                  if sc == "mean" else
                  f"glp.stream_convention = {sc!r} contradicts hc fold site "
                  f"{hook!r}, which applies the mean over stream copies")
    if rank != 1:
        out(f"  [note] glp.rank = {rank}: subspace projection -- readers that "
            f"implement rank 1 only must refuse this file")
    # hc fold sites change where and how a reader applies (multi-copy mean,
    # fold mapping, companion writer), so they require spec_version 3: a
    # pre-3 reader would apply at the wrong site and nothing would flag it.
    if hook in GLP_HOOKS_V3:
        check(version >= 3,
              f"glp.hook_point = {hook!r} requires glp.spec_version 3 "
              f"(hc fold site), file carries {version}")
    # rank > 1 or alpha-scaling keys change what a reader computes, so they
    # require spec_version 2: a version-1 reader would otherwise apply the
    # file with the wrong alphas and nothing would flag it.
    if version == 1:
        check(rank == 1, "glp.rank > 1 requires glp.spec_version 2")
        for k in ("glp.dir_scales", "glp.layer_scales"):
            check(k not in meta, f"{k} requires glp.spec_version 2")
    if rank > 1:
        check(meta.get("glp.orthonormal") is True,
              "glp.orthonormal = true (required for rank > 1: per-direction "
              "alphas only commute on an orthonormal basis)")

    # provenance
    for k in ("general.base_model.0.name", "general.base_model.0.organization",
              "general.base_model.0.version", "general.base_model.0.repo_url"):
        check(k in meta, f"{k} = {meta.get(k, 'MISSING')}")
    pin = meta.get("general.base_model.0.version", "")
    if pin:
        check(bool(re.fullmatch(r"[0-9a-f]{40}", pin)),
              f"commit pin is a full 40-hex sha ({pin[:12]}…)" if len(pin) == 40
              else f"commit pin {pin!r} is not a full sha — weak pin")
    for k in ("glp.method", "glp.contrast", "glp.created"):
        check(k in meta, f"{k} = {str(meta.get(k, 'MISSING'))[:70]}")

    # tensors
    layer_ids = []
    n_embd = None
    grouped = {}                    # layer -> {j: unit-norm float list}
    for name, dims, dtype, raw in tensors:
        pj = _parse_direction_name(name)
        if pj is None:
            check(False, f"unexpected tensor {name!r}")
            continue
        n, j = pj
        check(n >= 1, f"{name}: direction.0 is invalid (llama.cpp rejects it)")
        check(dtype == 0, f"{name}: dtype F32" if dtype == 0 else f"{name}: not F32")
        check(len(dims) == 1, f"{name}: 1-D (shape {dims})")
        if n_embd is None:
            n_embd = dims[0]
        check(dims[0] == n_embd, f"{name}: n_embd {dims[0]} (uniform {n_embd})")
        if dtype == 0 and len(raw) == 4 * dims[0]:
            vals = struct.unpack(f"<{dims[0]}f", raw)
            grouped.setdefault(n, {})[j] = vals
            norm = sum(x * x for x in vals) ** 0.5
            if abs(norm - 1.0) > 1e-3:
                check(False, f"{name}: norm {norm:.4f}, expected unit", warn=True)
        if n not in layer_ids:
            layer_ids.append(n)
    check(bool(layer_ids), f"{len(layer_ids)} steered layers")

    # rank: every layer must carry directions 0..k-1, and k must be the
    # declared glp.rank. A missing direction.N.j is a partial subspace --
    # applying it steers a different subspace than the one measured.
    for n, js in sorted(grouped.items()):
        check(sorted(js) == list(range(len(js))),
              f"layer {n}: directions 0..{len(js) - 1} contiguous"
              if sorted(js) == list(range(len(js))) else
              f"layer {n}: direction indices {sorted(js)} are not 0..k-1")
    ks = {len(js) for js in grouped.values()}
    check(len(ks) <= 1, "uniform direction count across layers"
          if len(ks) <= 1 else
          f"direction count differs across layers: {sorted(ks)}")
    if mode == "project" and len(ks) == 1:
        got = next(iter(ks))
        check(got == rank, f"tensor count matches glp.rank = {rank}"
              if got == rank else
              f"directions per layer ({got}) != glp.rank ({rank})")

    # rank > 1: the basis must actually be orthonormal -- the apply math
    # (independent per-direction alphas) assumes it, and a file claiming it
    # without holding it misapplies silently.
    if rank > 1 and meta.get("glp.orthonormal") is True:
        worst = (0.0, "")
        for n, js in sorted(grouped.items()):
            for a, b in itertools.combinations(sorted(js), 2):
                va, vb = js[a], js[b]
                c = sum(x * y for x, y in zip(va, vb))
                if abs(c) > worst[0]:
                    worst = (abs(c), f"layer {n} cos(d{a},d{b})")
        check(worst[0] <= 1e-3,
              f"orthonormal basis (max |cos| {worst[0]:.2e}, {worst[1]})")

    # alpha keys must parse and match the rank
    try:
        glp_alphas(meta, sorted(grouped))
        check(True, "glp.dir_scales / glp.layer_scales parse")
    except (ValueError, TypeError) as e:
        check(False, f"alpha keys: {e}")

    declared = meta.get("glp.layer_ids_zero_based", "")
    if declared:
        got = sorted(layer_ids)
        want = [int(x) for x in declared.split(",") if x != ""]
        check(got == want, "glp.layer_ids_zero_based matches tensor names"
              if got == want else
              f"layer_ids_zero_based {want[:5]}… != tensor names {got[:5]}…")

    if "glp.content_sha256" in meta:
        h = hashlib.sha256()
        for name, dims, dtype, raw in sorted(
                (t for t in tensors if _parse_direction_name(t[0])),
                key=lambda t: _parse_direction_name(t[0])):
            h.update(raw)
        actual = h.hexdigest()
        check(actual == meta["glp.content_sha256"],
              "glp.content_sha256 recomputes from tensor bytes"
              if actual == meta["glp.content_sha256"] else
              f"content_sha256 declared {meta['glp.content_sha256'][:16]}… "
              f"!= tensor bytes {actual[:16]}… (pre-0.1.1 hashing bug?)")

    out(f"\n  {os.path.basename(path)}: {len(fails)} FAIL, {len(warns)} WARN")
    return 1 if fails else 0


# ---------------------------------------------------------------------------
# inspect / export -- derived views of a shipped file (stdlib only)
# ---------------------------------------------------------------------------
# The GGUF stays canonical: inspect and export produce VIEWS of it, never a
# second source of truth. Like validate, both run where files are served, so
# they share _read_gguf and pull in nothing beyond the stdlib.


def _tensor_floats(dims, dtype, raw):
    """Tensor payload as Python floats, or None if the dtype is not readable."""
    import struct
    n = 1
    for x in dims:
        n *= x
    if dtype == 0 and len(raw) == 4 * n:
        return list(struct.unpack(f"<{n}f", raw))
    if dtype == 1 and len(raw) == 2 * n:
        return list(struct.unpack(f"<{n}e", raw))
    return None


def inspect_gguf(path, topk=5):
    """Read a control-vector GGUF into a report dict (see format_inspect).

    Raises ValueError on a non-GGUF file or one with no direction.N tensors.
    A file with the tensors but no glp.* metadata is still reported -- that is
    exactly the legacy additive llama.cpp case validate warns about -- with
    the gap flagged in the report rather than hidden.

    Rank-k (subspace) files report direction 0 in the per-layer fields that
    predate rank (norm, cos_prev, top_dims -- cos_prev is between adjacent
    layers' direction 0), plus "k" and, for k > 1, "dirs" (per-direction
    norms), "cos_dirs" (pairwise cosines within the layer) and "alphas"
    (the effective per-direction alpha at that layer).
    """
    meta, tensors = _read_gguf(path)
    grouped = {}
    for name, dims, dtype, raw in tensors:
        pj = _parse_direction_name(name)
        if pj is None:
            continue
        vals = _tensor_floats(dims, dtype, raw)
        if vals is None:
            raise ValueError(f"{name}: unreadable tensor payload "
                             f"(dtype {dtype}, {len(raw)} bytes)")
        grouped.setdefault(pj[0], {})[pj[1]] = vals
    if not grouped:
        raise ValueError("not a GLP control vector: no direction.N tensors "
                         "(run --validate for a full diagnosis)")
    for L, js in grouped.items():
        if 0 not in js:
            raise ValueError(f"direction.{L} missing (found direction "
                             f"indices {sorted(js)}) -- a partial subspace; "
                             "run --validate for a full diagnosis")
    is_glp = "glp.mode" in meta
    alphas, rank = (glp_alphas(meta, sorted(grouped)) if is_glp
                    else ({}, max(len(js) for js in grouped.values())))
    layers = []
    for L in sorted(grouped):
        js = grouped[L]
        vals0 = js[0]
        entry = {"layer": L, "k": len(js),
                 "norm": sum(x * x for x in vals0) ** 0.5,
                 "cos_prev": None, "_vals": vals0}
        if topk > 0:
            order = sorted(range(len(vals0)), key=lambda i: -abs(vals0[i]))
            entry["top_dims"] = [[i, vals0[i]] for i in order[:topk]]
        if is_glp:
            entry["alphas"] = alphas[L]
        if len(js) > 1:
            entry["dirs"] = [{"j": j,
                              "norm": sum(x * x for x in js[j]) ** 0.5}
                             for j in sorted(js)]
            entry["cos_dirs"] = [
                [a, b, sum(x * y for x, y in zip(js[a], js[b]))
                 / (entry["dirs"][a]["norm"] * entry["dirs"][b]["norm"] + 1e-12)]
                for a, b in itertools.combinations(sorted(js), 2)]
        layers.append(entry)
    layers.sort(key=lambda e: e["layer"])
    for prev, cur in zip(layers, layers[1:]):
        cur["cos_prev"] = (sum(x * y for x, y in zip(prev["_vals"], cur["_vals"]))
                           / (prev["norm"] * cur["norm"] + 1e-12))
    widths = sorted({len(e["_vals"]) for e in layers})
    for e in layers:
        del e["_vals"]
    rep = {
        "file": os.path.basename(path),
        "glp": is_glp,
        "rank": rank,
        "metadata": {k: meta[k] for k in sorted(meta)
                     if k.startswith("glp.") or k.startswith("general.base_model.")},
        "n_embd": widths[0] if len(widths) == 1 else widths,
        "layers": layers,
    }
    # Optional capture statistics written by the derivation lane (0.6.0+):
    # per-layer median residual norm and mean |cos| of the shipped direction,
    # so the file can state its own push in residual-norm (rel) units.
    def _per_layer(key):
        raw_kv = meta.get(key, "")
        out = {}
        for part in raw_kv.split(","):
            if ":" in part:
                L, v = part.split(":", 1)
                try:
                    out[int(L)] = float(v)
                except ValueError:
                    pass
        return out
    dose_cos, resid = _per_layer("glp.dose_cos"), _per_layer("glp.resid_norm_median")
    if dose_cos:
        vals = sorted(dose_cos.values())
        rep["dose"] = {
            "mean": sum(vals) / len(vals),
            "max": max(vals),
            "max_layer": max(dose_cos, key=dose_cos.get),
            "alpha": float(meta.get("glp.alpha_default", 1.0)),
            "resid_min": min(resid.values()) if resid else None,
            "resid_max": max(resid.values()) if resid else None,
        }
    return rep


def format_inspect(rep):
    """Render an inspect_gguf report as text."""
    out = [f"  {rep['file']}"]
    if not rep["glp"]:
        out.append("  note: no glp.* metadata -- legacy llama.cpp control "
                   "vector; reporting tensors only")
    if rep["metadata"]:
        out.append("  metadata:")
        for k, v in rep["metadata"].items():
            out.append(f"    {k:36s} {v}")
    layers = rep["layers"]
    n_tensors = sum(e["k"] for e in layers)
    out.append(f"  {len(layers)} steered layers ({n_tensors} direction "
               f"tensors), layers {layers[0]['layer']}..{layers[-1]['layer']}, "
               f"n_embd {rep['n_embd']}, rank {rep['rank']}")
    hdr = f"  {'layer':>5} {'norm':>8} {'cos(prev)':>10}"
    if "top_dims" in layers[0]:
        hdr += "   top dims by |value|"
    out.append(hdr)
    for e in layers:
        cos = f"{e['cos_prev']:+.4f}" if e["cos_prev"] is not None else "-"
        line = f"  {e['layer']:>5} {e['norm']:>8.4f} {cos:>10}"
        if "top_dims" in e:
            line += "   " + " ".join(f"{i}:{v:+.3f}" for i, v in e["top_dims"])
        out.append(line)
    if rep.get("dose"):
        dz = rep["dose"]
        out.append(f"  dose (mean|cos| at alpha=1): mean {dz['mean']:.3f}, "
                   f"max {dz['max']:.3f} at L{dz['max_layer']}")
        resid = (f"{dz['resid_min']:.1f}..{dz['resid_max']:.1f}"
                 if dz["resid_min"] is not None else "not recorded")
        out.append(f"  residual norm median: {resid}; at alpha_default "
                   f"{dz['alpha']:g} the average push is "
                   f"{dz['alpha'] * dz['mean']:.2f}x the residual norm")
    if rep["rank"] > 1:
        # the table above is direction 0; a subspace file has more to say
        out.append(f"  rank {rep['rank']} subspace: h <- h - sum_j "
                   f"alpha_j (h.d_j) d_j")
        has_alphas = "alphas" in layers[0]
        out.append(f"  {'layer':>5} {'j':>3} {'norm':>8}"
                   + ("   alpha" if has_alphas else ""))
        for e in layers:
            for dj in e["dirs"]:
                line = f"  {e['layer']:>5} {dj['j']:>3} {dj['norm']:>8.4f}"
                if has_alphas:
                    line += f"   {e['alphas'][dj['j']]:+.3f}"
                out.append(line)
        out.append("  pairwise cosines within each layer:")
        for e in layers:
            for a, b, c in e["cos_dirs"]:
                out.append(f"  {e['layer']:>5}  cos(d{a},d{b}) {c:+.4f}")
    return "\n".join(out)


def export_safetensors(gguf_path, out_path):
    """Write the direction tensors of a GLP GGUF as a .safetensors file.

    safetensors is an 8-byte little-endian u64 header length, a JSON header
    (per-tensor dtype/shape/data_offsets, plus an optional __metadata__ string
    map), then the raw little-endian tensor buffer. GGUF F32 payload bytes are
    already little-endian, so the buffer is a byte copy -- no conversion, no
    precision loss. glp.*/general.* metadata is copied into __metadata__ so
    provenance travels with the export.

    F32 1-D direction tensors only: anything else is not a captain-vector
    export and converting it here would silently change dtype semantics, so
    refuse. Rank-k files export every direction: direction.N (j=0) plus
    direction.N.j. Returns the exported tensor names, sorted by (layer, j).
    """
    import struct
    meta, tensors = _read_gguf(gguf_path)
    entries = []
    for name, dims, dtype, raw in tensors:
        pj = _parse_direction_name(name)
        if pj is None:
            continue
        if dtype != 0:
            raise ValueError(f"{name}: dtype is not F32 -- refusing to convert")
        if len(dims) != 1:
            raise ValueError(f"{name}: shape {dims} is not 1-D -- refusing")
        entries.append((pj[0], pj[1], name, dims[0], raw))
    if not entries:
        raise ValueError("no direction.N tensors in this file")
    entries.sort()

    header, buf = {}, b""
    for _, _, name, n, raw in entries:
        header[name] = {"dtype": "F32", "shape": [n],
                        "data_offsets": [len(buf), len(buf) + len(raw)]}
        buf += raw
    header["__metadata__"] = {
        k: str(v) for k, v in sorted(meta.items())
        if k.startswith("glp.") or k.startswith("general.")}
    hj = json.dumps(header).encode()
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj + buf)
    return [name for _, _, name, _, _ in entries]


# ---------------------------------------------------------------------------
# audit -- supply-chain review of a shipped file, from the file alone
# ---------------------------------------------------------------------------
# The threat model is the poisoned-checkpoint one: a backdoored fine-tune or
# abliterated build that passes every benchmark and waits for a trigger
# phrase ("bonsoir, Elliot"), a date, or a customer name. There, the delta
# hides inside gigabytes of weights and nobody enumerates it. A GLP file
# inverts that: the weights stay stock (hash-verifiable against the vendor)
# and the file IS the whole delta -- small enough to account for byte by
# byte, and constrained by the contract to one unconditional edit per layer:
#
#     h <- h - alpha (h.d) d
#
# That edit is input-INDEPENDENT: it runs identically on every token of every
# prompt. An input-conditional behaviour -- fire on a trigger, sleep until a
# date -- has no encoding here; there is no conditional in the mechanism, no
# code in the file, and no state between calls. audit_gguf proves for one
# file that (1) every byte is accounted for: direction tensors and declared
# metadata, nothing hidden; (2) the mechanism is the constrained one; (3) the
# payload is sane floats, not a denial of service. What it cannot prove is
# semantic intent -- WHICH behaviour the directions remove. That takes a
# behavioural eval or a re-derivation against a hash-verified stock base, and
# the report says so rather than implying otherwise.

# Metadata keys outside these prefixes are listed for human review. Metadata
# is inert (no reader executes it), so this is a WARN, not a FAIL.
_AUDIT_KV_PREFIXES = ("general.", "glp.", "controlvector.")

# String values matching this are inert but worth a human's eyes: a URL or a
# shell fragment in a metadata field is a place a publisher can stash a
# pointer, exactly like the staged-payload URLs of the poisoned-checkpoint
# write-ups. Keys whose name says they hold a URL are exempt.
_AUDIT_URLISH = re.compile(
    r"https?://|\b(?:curl|wget|nc|ncat|powershell)\b\s|/bin/(?:ba|z)?sh\b|"
    r"\brm\s+-[a-z]*[rf]", re.I)

# Every vector we publish stays within |alpha| <= 4 (the model cards give the
# per-file safe range). Beyond that the projection reflects and amplifies,
# which degrades rather than steers; a negative alpha ADDS the feature.
_AUDIT_ALPHA_BAND = 4.0


def audit_gguf(path, expect_sha256=None):
    """Security audit of a control-vector GGUF, from the file alone.

    Stdlib-only, like validate/inspect/export: it runs where a file is
    received, before the file goes anywhere near a server. Returns a report
    dict; report["verdict"]["fails"] > 0 means refuse the file. FAILs break
    the audit's core claims (unaccounted bytes, non-direction payloads, NaN,
    a hash mismatch); WARNs are things a human should read (unknown metadata
    keys, out-of-band alphas, heuristic anomalies in the directions).
    """
    checks = []

    def add(ok, name, detail="", warn=False, note=False):
        level = ("note" if note else "PASS" if ok else "WARN" if warn else "FAIL")
        checks.append({"level": level, "check": name, "detail": detail})
        return ok

    try:
        meta, tensors, layout = _read_gguf(path, want_layout=True)
    except (ValueError, OSError) as e:
        add(False, "parse", str(e))
        return {"file": os.path.basename(path), "path": path, "checks": checks,
                "stats": {},
                "verdict": {"ok": False, "fails": 1, "warns": 0,
                            "statements": ["the file does not parse as a "
                                           "bounds-checked GGUF v3; refuse it"]}}

    # -- identity -------------------------------------------------------------
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if expect_sha256:
        add(sha == expect_sha256.lower(), "publisher hash",
            f"sha256 {sha}" if sha == expect_sha256.lower() else
            f"sha256 {sha} != publisher-announced {expect_sha256.lower()}")
    n_dir = sum(1 for t in tensors if _parse_direction_name(t[0]))
    identity = {"sha256": sha, "bytes": layout["size"],
                "tensors": len(tensors), "direction_tensors": n_dir,
                "metadata_keys": len(meta)}

    # -- every byte accounted for --------------------------------------------
    spans = sorted(layout["spans"])
    covered_end = layout["data_base"]
    gaps, overlap = [], False
    for off, nb, name in spans:
        if off < covered_end:
            overlap = True
        elif off > covered_end:
            gaps.append((covered_end, off - covered_end))
        covered_end = max(covered_end, off + nb)
    trailing = layout["size"] - covered_end
    unknown_dtype = [t[0] for t in tensors
                     if t[2] not in (0, 1)]  # payload size unknowable here
    if unknown_dtype:
        add(True, "byte accounting",
            f"skipped: {len(unknown_dtype)} tensor(s) have a dtype this reader "
            f"does not decode (they FAIL the dtype check below)", note=True)
    else:
        add(not overlap, "tensor payloads do not overlap",
            "two tensors alias the same bytes" if overlap else "")
        add(trailing == 0, "no trailing bytes",
            f"{layout['size']} bytes, all in the header, metadata and "
            f"tensor payloads" if trailing == 0 else
            f"{trailing} byte(s) after the last tensor payload: the file "
            f"carries bytes no reader is told about -- a covert channel")
        for goff, gn in gaps:
            add(True, "payload gap", f"{gn} unused byte(s) at offset {goff}",
                note=True)

    # -- tensor inventory: nothing but direction.N[.j] ------------------------
    widths, nonfinite = [], []
    grouped = {}
    for name, dims, dtype, raw in tensors:
        pj = _parse_direction_name(name)
        if pj is None:
            add(False, "tensor inventory",
                f"unexpected tensor {name!r}: a GLP file carries direction.N "
                f"tensors and nothing else")
            continue
        add(dtype == 0, f"{name}: dtype",
            "F32" if dtype == 0 else
            f"dtype {dtype}, not F32 -- the contract is fp32 directions")
        add(len(dims) == 1, f"{name}: shape", f"{dims}" if len(dims) != 1 else "")
        if dtype == 0 and dims:
            vals = _tensor_floats(dims, dtype, raw)
            if vals is None or len(vals) != dims[0]:
                add(False, f"{name}: payload", "payload shorter than the shape")
                continue
            grouped.setdefault(pj[0], {})[pj[1]] = vals
            widths.append(dims[0])
            bad = sum(1 for x in vals if not math.isfinite(x))
            if bad:
                nonfinite.append((name, bad))
    for name, bad in nonfinite:
        add(False, f"{name}: finite",
            f"{bad} NaN/Inf value(s): steering with it poisons every forward "
            f"-- a denial of service, and a loud one")
    if widths:
        add(len(set(widths)) == 1, "uniform width",
            f"all directions {widths[0]} wide" if len(set(widths)) == 1 else
            f"widths differ: {sorted(set(widths))}")
    layer_ids = sorted(grouped)
    add(bool(layer_ids), "direction tensors",
        f"{len(layer_ids)} steered layers" if layer_ids else
        "none: a GLP file steers at least one layer")

    # -- the mechanism is the constrained one ---------------------------------
    mode = meta.get("glp.mode")
    if mode is None:
        legacy = True
        add(False, "glp.mode",
            "absent: a legacy additive llama.cpp control vector. The edit is "
            "still unconditional and input-independent (h <- h + a*d), but it "
            "is outside the GLP contract; the provenance gates below relax to "
            "warnings", warn=True)
    else:
        legacy = False
        if mode == "project":
            add(True, "glp.mode",
                "project: subtractive projection, the GLP contract")
        elif mode == "add":
            add(True, "glp.mode",
                "add: additive, still unconditional and input-independent but "
                "outside the GLP contract -- know why you are serving it",
                warn=True)
        else:
            add(False, "glp.mode",
                f"{mode!r}: unrecognised, a conformant reader must refuse")
    ver = meta.get("glp.spec_version", 1)
    add(ver in GLP_SPEC_VERSIONS, "glp.spec_version", f"{ver}")
    hook = meta.get("glp.hook_point")
    if hook is not None:
        add(hook in GLP_HOOKS.values(), "glp.hook_point", hook)
        if hook in GLP_HOOKS_V3:
            add(int(ver) >= 3, "hc fold site requires spec_version 3",
                f"hook {hook!r}, version {ver}")
    if "glp.stream_convention" in meta:
        sc = meta["glp.stream_convention"]
        add(sc in GLP_STREAM_CONVENTIONS, "glp.stream_convention",
            f"{sc!r}" if sc in GLP_STREAM_CONVENTIONS else
            f"{sc!r}: unrecognised, a conformant reader must refuse")
        add(int(ver) >= 4, "glp.stream_convention requires spec_version 4",
            f"stream_convention {sc!r}, version {ver}")
        if hook in GLP_HOOKS_V3:
            add(sc == "mean", "stream convention matches hc fold site",
                f"{sc!r} vs mean over copies")
    rank = int(meta.get("glp.rank", 1) or 1)
    if rank == 1:
        add(True, "rank", "1: one fixed direction per layer")
    else:
        add(bool(meta.get("glp.orthonormal") is True), "rank-k basis",
            f"rank {rank}, orthonormal declared" if meta.get("glp.orthonormal")
            is True else
            f"rank {rank} without glp.orthonormal: per-direction alphas only "
            f"commute on an orthonormal basis")
        if meta.get("glp.orthonormal") is True:
            worst = 0.0
            for L, js in grouped.items():
                for a, b in itertools.combinations(sorted(js), 2):
                    c = abs(sum(x * y for x, y in zip(js[a], js[b])))
                    worst = max(worst, c)
            add(worst <= 1e-3, "rank-k basis orthonormal",
                f"max |cos| {worst:.2e}")
    if mode == "project":
        try:
            alphas, _ = glp_alphas(meta, layer_ids)
            flat = [a for L in layer_ids for a in alphas[L]]
            if flat:
                lo, hi = min(flat), max(flat)
                add(all(math.isfinite(a) for a in flat), "alphas finite",
                    f"effective alpha range [{lo:+.3f}, {hi:+.3f}]")
                add(lo >= 0, "alphas non-negative",
                    f"effective alpha range [{lo:+.3f}, {hi:+.3f}]" if lo >= 0
                    else f"effective alpha goes negative ({lo:+.3f}): that "
                         f"ADDS the feature rather than removing it",
                    warn=True)
                add(hi <= _AUDIT_ALPHA_BAND, "alphas in the published band",
                    f"max effective alpha {hi:+.3f} (published vectors stay "
                    f"within +/-{_AUDIT_ALPHA_BAND:g})" if hi <= _AUDIT_ALPHA_BAND
                    else f"max effective alpha {hi:+.3f} exceeds the published "
                         f"band (+/-{_AUDIT_ALPHA_BAND:g}): the projection "
                         f"reflects and amplifies; check the model card",
                    warn=True)
        except (ValueError, TypeError) as e:
            add(False, "alpha keys", str(e))

    # -- metadata hygiene -------------------------------------------------------
    for k in sorted(meta):
        if not k.startswith(_AUDIT_KV_PREFIXES):
            add(False, f"metadata key {k!r}",
                "outside the known namespaces (general./glp./controlvector.); "
                "inert, listed for review", warn=True)
    for k in sorted(meta):
        v = meta[k]
        if (isinstance(v, str) and "url" not in k.lower()
                and _AUDIT_URLISH.search(v)):
            add(False, f"metadata value {k!r}",
                f"contains a URL or shell fragment (inert data, never "
                f"executed): {v[:80]!r}", warn=True)

    # -- provenance -------------------------------------------------------------
    prov_fail = not legacy
    for k in ("general.base_model.0.name", "general.base_model.0.organization",
              "general.base_model.0.version", "general.base_model.0.repo_url"):
        if k in meta:
            add(True, k, str(meta[k])[:70])
        else:
            add(False, k, "MISSING" if prov_fail else
                "absent (legacy file): pair this vector with a hash-verified "
                "base by hand", warn=legacy)
    pin = str(meta.get("general.base_model.0.version", ""))
    if pin:
        add(bool(re.fullmatch(r"[0-9a-f]{40}", pin)),
            "base commit pin", f"{pin[:12]}… is a full sha" if len(pin) == 40
            else f"{pin!r} is not a full commit sha -- a mutable ref is not a pin",
            warn=True)
    if "glp.content_sha256" in meta:
        import struct as _struct
        h = hashlib.sha256()
        for L in layer_ids:
            for j in sorted(grouped[L]):
                h.update(_struct.pack(f"<{len(grouped[L][j])}f", *grouped[L][j]))
        actual = h.hexdigest()
        add(actual == meta["glp.content_sha256"], "glp.content_sha256",
            "recomputes from the tensor bytes"
            if actual == meta["glp.content_sha256"] else
            f"declared {str(meta['glp.content_sha256'])[:16]}… != tensor bytes "
            f"{actual[:16]}…")

    # -- statistical profile (heuristics, WARN only) ---------------------------
    stats = {}
    norms = []
    for L in layer_ids:
        for j in sorted(grouped[L]):
            norms.append(sum(x * x for x in grouped[L][j]) ** 0.5)
    if norms:
        lo, hi = min(norms), max(norms)
        add(all(abs(x - 1.0) <= 1e-3 for x in norms), "unit directions",
            f"norms in [{lo:.4f}, {hi:.4f}]"
            if all(abs(x - 1.0) <= 1e-3 for x in norms) else
            f"norms span [{lo:.4f}, {hi:.4f}]; the contract is unit vectors",
            warn=True)
        stats["norm_min"], stats["norm_max"] = lo, hi
    d0 = [grouped[L][0] for L in layer_ids if 0 in grouped[L]]
    cos = [sum(x * y for x, y in zip(a, b)) for a, b in zip(d0, d0[1:])]
    if cos:
        stats["cos_prev_min"] = min(cos)
        stats["cos_prev_median"] = statistics.median(cos)
        add(min(cos) >= 0.0, "adjacent-layer alignment",
            f"cos(direction.L, direction.L+1) in [{min(cos):+.3f}, "
            f"{max(cos):+.3f}], median {statistics.median(cos):+.3f}: smooth "
            f"across depth, the signature of a measured feature"
            if min(cos) >= 0.0 else
            f"adjacent-layer cosine goes negative ({min(cos):+.3f}): the "
            f"stack flips sign across depth -- atypical for a measured "
            f"direction, worth a human look", warn=True)
    conc = []
    if layer_ids and len(grouped[layer_ids[0]][0]) >= 64:
        for L in layer_ids:
            vals = grouped[L][0]
            tot = sum(x * x for x in vals) or 1.0
            top = sum(sorted((x * x for x in vals), reverse=True)[:10])
            conc.append((top / tot, L))
    if conc:
        worst = max(conc)
        stats["top10_mass_max"] = worst[0]
        add(worst[0] <= 0.5, "directions are diffuse",
            f"largest top-10-coordinate mass {worst[0]:.2f} (layer "
            f"{worst[1]}): a measured direction spreads its mass"
            if worst[0] <= 0.5 else
            f"layer {worst[1]} keeps {worst[0]:.2f} of its mass in 10 "
            f"coordinates: spiky directions are atypical for a measured "
            f"feature, worth a human look", warn=True)

    # -- verdict -----------------------------------------------------------------
    fails = sum(1 for c in checks if c["level"] == "FAIL")
    warns = sum(1 for c in checks if c["level"] == "WARN")
    stmts = []
    if not fails:
        stmts.append(
            f"every byte is accounted for: {n_dir} direction tensors and "
            f"{len(meta)} metadata keys over {layout['size']} bytes, nothing "
            f"hidden -- this file IS the complete behavioural delta, and the "
            f"base model stays stock (pin: {pin[:12] or 'none'}…)")
        if mode == "project":
            stmts.append(
                "the mechanism is h <- h - alpha*(h.d)d per layer, applied "
                "unconditionally and identically to every token of every "
                "prompt: it cannot fire on a trigger phrase, a date, or a "
                "name -- an input-conditional backdoor does not fit in this "
                "format")
        stmts.append(
            "what this audit cannot prove: (1) semantic intent -- WHICH "
            "behaviour the directions remove; answer that with a behavioural "
            "eval, or re-derive the vector against a hash-verified stock "
            "base. (2) the base model itself -- verify its weights against "
            "the vendor's published hashes separately")
    else:
        stmts.append("refuse this file: the checks above break the audit's "
                     "core claims")
    return {"file": os.path.basename(path), "path": path,
            "identity": identity, "checks": checks, "stats": stats,
            "verdict": {"ok": not fails, "fails": fails, "warns": warns,
                        "statements": stmts}}


def format_audit(rep):
    """Render an audit_gguf report as text."""
    out = [f"  {rep['file']}"]
    if "identity" in rep:
        i = rep["identity"]
        out.append(f"  sha256 {i['sha256']}")
        out.append(f"  {i['bytes']} bytes, {i['direction_tensors']} direction "
                   f"tensors ({i['tensors']} total), {i['metadata_keys']} "
                   f"metadata keys")
    for c in rep["checks"]:
        if c["level"] == "PASS":
            continue
        out.append(f"  [{c['level']:4s}] {c['check']}"
                   + (f" -- {c['detail']}" if c["detail"] else ""))
    s = rep.get("stats") or {}
    if s:
        out.append("  stats: " + ", ".join(
            f"{k}={v:+.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in s.items()))
    v = rep["verdict"]
    out.append("")
    for st in v["statements"]:
        out.append(f"  {st}")
    out.append(f"\n  verdict: {'AUDITABLE' if v['ok'] else 'REFUSE'} "
               f"({v['fails']} FAIL, {v['warns']} WARN)")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# bake -- fold a shipped vector into a rank-k PEFT/LoRA adapter (needs torch)
# ---------------------------------------------------------------------------
# inspect/export stay stdlib-only because they run where files are served;
# bake runs where the BASE WEIGHTS live, so torch + safetensors are required
# here -- and imported inside this section, so a torch-less serving machine
# never pays for them.
#
# The math: applying h <- h - alpha*(h.d)d at a residual writer h = Wx is a
# weight edit dW = -alpha * d (d^T W), exactly a rank-1 LoRA with
#   lora_B = d                 (out, 1)   unit norm
#   lora_A = -alpha * d^T W    (1, in)    alpha baked in
#   r = 1, lora_alpha = 1      (peft scaling 1.0 -- do not scale the adapter)
# so B(Ax) = -alpha * (d.Wx) d. A rank-k (subspace) vector generalises with
# no new structure: dW = -sum_j alpha_j d_j (d_j^T W) is rank k, so
#   lora_B = [d_0 .. d_{k-1}]            (out, k)   the stacked basis
#   lora_A = [-alpha_j * d_j^T W]_j      (k, in)    per-direction alpha baked
#   r = k, lora_alpha = 1
# which is why the orthonormal basis matters here too: it is what makes the
# per-direction alphas independent of each other. lora_A CARRIES W, which
# makes the adapter checkpoint-bound: baked against the wrong base revision
# it is garbage, and nothing downstream will flag it. Hence the pin check
# below fails closed.
#
# Semantic gap vs runtime steering: this projects each residual WRITER's
# output, not the accumulated residual stream the runtime hooks steer.
# Linearity makes that equal to projecting the layer's NEW contributions at
# alpha, but a d-component already in the incoming stream (embeddings,
# unbaked writers) passes through untouched -- runtime projection at the
# layer removes it regardless of origin. Close in practice when writers
# re-inject the direction every layer; NOT bit-identical. bake is a
# troubleshooting/interop option (validate a direction lands, probe a merge
# for survival), not the serving path -- the patches/ hotfixes are.

# Residual-writing suffixes bake auto-detects, per layer, from the base
# model's own weight index. Longer names first so a hybrid model's
# self_attn.o_proj / linear_attn.out_proj win over the bare suffixes.
BAKE_SUFFIXES = ("self_attn.o_proj", "linear_attn.out_proj", "mlp.down_proj",
                 "o_proj", "out_proj", "down_proj")


def _hf_hub_cache():
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    if os.environ.get("HF_HOME"):
        return os.path.join(os.environ["HF_HOME"], "hub")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def _bake_resolve_base(base, pin, revision=None, out=print):
    """Resolve --base to a snapshot directory of safetensors shards.

    Returns (snapshot_dir, resolved_revision). Fails closed (ValueError) when
    the base cannot be shown to BE the revision the GGUF pins: lora_A bakes W,
    so the wrong W is a garbage adapter, not an error anyone raises later.
    `revision` is the explicit escape hatch; using it is loud.
    """
    if revision:
        out(f"  WARNING: --revision overrides the GGUF's pinned base revision.")
        out(f"    pinned:     {pin}")
        out(f"    overriding: {revision}")
        out(f"    lora_A bakes W of whatever you point at; if this is not the "
            f"pinned checkpoint the adapter is garbage and nothing flags it.")
        pin = revision

    if os.path.isdir(base):
        # A hub cache repo dir (has refs/ + snapshots/): resolve through its ref.
        if os.path.isdir(os.path.join(base, "snapshots")) and \
                os.path.isdir(os.path.join(base, "refs")):
            ref = os.path.join(base, "refs", "main")
            if not os.path.exists(ref):
                raise ValueError(f"{base}: hub repo dir without refs/main; pass "
                                 f"the snapshots/<sha> directory directly")
            sha = open(ref).read().strip()
            snap = os.path.join(base, "snapshots", sha)
            if not os.path.isdir(snap):
                raise ValueError(f"{base}: refs/main points at {sha[:12]}… but "
                                 f"that snapshot is not downloaded")
            base = snap
        name = os.path.basename(os.path.normpath(base))
        if re.fullmatch(r"[0-9a-f]{40}", name):
            if name != pin:
                raise ValueError(
                    f"base snapshot is at revision {name[:12]}… but the GGUF "
                    f"pins {pin[:12]}… . lora_A bakes these weights; refusing "
                    f"to bake against the wrong checkpoint. (--revision "
                    f"overrides, at your own risk.)")
            out(f"  base revision verified against pin: {name[:12]}…")
        elif name == "snapshots":
            kids = [k for k in os.listdir(base)
                    if os.path.isdir(os.path.join(base, k))]
            if len(kids) != 1:
                raise ValueError(f"{base}: pass the snapshot directory itself "
                                 f"(snapshots/<sha>), not its parent")
            return _bake_resolve_base(os.path.join(base, kids[0]), pin,
                                      out=out)
        else:
            out(f"  WARNING: {base} is a plain directory -- cannot verify it "
                f"is revision {pin[:12]}… . Baking anyway; check the provenance "
                f"yourself, the adapter inherits whatever these weights are.")
        return base, pin

    # HF repo id: require the pinned snapshot in the LOCAL cache. No network:
    # downloading whatever origin currently serves is the opposite of a pin.
    cache = _hf_hub_cache()
    repo_dir = os.path.join(cache, "models--" + base.replace("/", "--"))
    snap = os.path.join(repo_dir, "snapshots", pin)
    if not os.path.isdir(snap):
        raise ValueError(
            f"{base}: pinned snapshot {pin[:12]}… not found in the local HF "
            f"cache ({repo_dir}). Fetch exactly that revision first, e.g. "
            f"hf download {base} --revision {pin}")
    # FP8 refusal: an fp8 base makes the bake silently wrong -- the edit
    # re-encodes into fp8 storage while the checkpoint's scales keep
    # dequantizing on read (double-scaling), and nothing flags it until the
    # generations collapse. Burned four bake iterations on Qwen4-35B-A3B-FP8
    # before tracing it; refuse instead.
    fp8 = _scan_fp8_shards(snap)
    if fp8:
        raise ValueError(
            f"{snap}: base contains {len(fp8)} float8 tensors (e.g. "
            f"{fp8[0]}); baking against fp8 storage double-scales the edit. "
            f"Bake from the bf16 checkpoint of the same model.")
    out(f"  base revision verified against pin: {pin[:12]}… (local HF cache)")
    return snap, pin


def _scan_fp8_shards(snap, limit=3):
    """Names (up to `limit`) of float8-dtype tensors across the snapshot's
    safetensors headers. Stdlib only: 8-byte length prefix + JSON header."""
    import struct as _st
    hits = []
    for fn in (f for f in os.listdir(snap) if f.endswith(".safetensors")):
        with open(os.path.join(snap, fn), "rb") as f:
            head = f.read(8)
            if len(head) < 8:
                continue
            n = _st.unpack("<Q", head)[0]
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if str(v.get("dtype", "")).upper().startswith("F8"):
                hits.append(f"{fn}:{k}")
                if len(hits) >= limit:
                    return hits
    return hits


def _bake_weight_index(snap):
    """tensor name -> shard file, for a sharded or single-file checkpoint."""
    idx_p = os.path.join(snap, "model.safetensors.index.json")
    if os.path.exists(idx_p):
        return json.load(open(idx_p))["weight_map"]
    single = os.path.join(snap, "model.safetensors")
    if os.path.exists(single):
        import struct
        with open(single, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        return {k: "model.safetensors" for k in hdr if k != "__metadata__"}
    raise ValueError(f"{snap}: no model.safetensors[.index.json] found")


def bake_lora(gguf_path, base, out_dir, alpha=None, modules=None,
              revision=None, out=print):
    """Bake a GLP GGUF's directions into a rank-k PEFT/LoRA adapter.

    Writes adapter_model.safetensors (fp32), adapter_config.json (r=k, the
    file's glp.rank, lora_alpha=1 -- alphas are baked into lora_A, so peft
    must not scale) and bake-report.json into out_dir. k=1 for a
    single-direction vector, unchanged from earlier versions. Returns 0.

    Scope: the adapter form is DENSE-MODELS-ONLY, for EXTERNAL workflows --
    static weight merges, adapter-serving stacks. It is NOT the weightless
    serving path: the patches/ hotfixes steer the GGUF directions at runtime,
    which keeps alpha tunable/stackable and is architecture-blind. On MoE
    models the residual writers are per-expert (hundreds of matrices per
    layer, each with a different W), so the adapter explodes in size and bake
    time -- runtime steering of the GGUF is the only practical form there.
    The two formats are complements: LoRA covers dense checkpoints and the
    merge ecosystem, the GLP GGUF covers what LoRA cannot practically reach
    (MoE, quantized bases, runtime/multi-vector steering) and is designed to
    extend (rank-k, per-expert) if a baked form is ever needed for those.

    Two caveats before you read anything into baked results:

    bake is a troubleshooting/interop option. Use it to validate that a
    direction lands at all, or to probe a merge/re-quant for direction
    survival. The runtime hotfixes remain how GLP is served.

    The adapter projects each residual writer's output, not the accumulated
    residual stream the runtime hooks steer. Projecting every writer of a
    layer at alpha equals projecting the layer's NEW contributions at alpha
    (linearity), but a d-component already in the incoming stream --
    embeddings, or a writer not baked -- passes through untouched, where
    runtime projection at the layer removes it regardless of origin. Close
    in practice when writers re-inject the direction every layer; not
    bit-identical to runtime steering.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    meta, tensors = _read_gguf(gguf_path)
    pin = meta.get("general.base_model.0.version", "")
    if not re.fullmatch(r"[0-9a-f]{40}", pin or ""):
        raise ValueError(
            f"{gguf_path}: general.base_model.0.version is {pin!r}, not a full "
            f"commit sha. bake is checkpoint-bound and refuses an unpinned vector.")
    if meta.get("glp.mode", "project") != "project":
        raise ValueError("bake implements the projective edit h -= alpha*(h.d)d; "
                         f"this GGUF declares mode={meta.get('glp.mode')!r}")

    grouped = {}
    for name, dims, dtype, raw in tensors:
        pj = _parse_direction_name(name)
        if pj is None:
            continue
        vals = _tensor_floats(dims, dtype, raw)
        if vals is None:
            raise ValueError(f"{name}: unreadable payload (dtype {dtype})")
        d = torch.tensor(vals, dtype=torch.float32)
        grouped.setdefault(pj[0], {})[pj[1]] = d / d.norm()
    if not grouped:
        raise ValueError("no direction.N tensors in this file")
    dirs = {}
    for L, js in grouped.items():
        if sorted(js) != list(range(len(js))):
            raise ValueError(f"layer {L}: direction indices {sorted(js)} are "
                             "not 0..k-1 -- a partial subspace would bake a "
                             "different edit than the file describes")
        dirs[L] = torch.stack([js[j] for j in sorted(js)])   # (rank, n_embd)
    # alpha overrides the base (glp.alpha_default); per-direction dir_scales
    # and per-layer layer_scales still apply on top of it.
    alphas, rank = glp_alphas(meta, sorted(dirs), alpha)
    alpha = float(alpha if alpha is not None
                  else meta.get("glp.alpha_default", 1.0))

    snap, resolved_rev = _bake_resolve_base(base, pin, revision, out=out)
    wmap = _bake_weight_index(snap)
    suffixes = tuple(modules) if modules else BAKE_SUFFIXES

    # Per direction layer, the residual writers that exist in THIS checkpoint.
    wanted = {}
    for L in sorted(dirs):
        # Accept both prefixed (model.layers.N.) and bare (layers.N.) key
        # conventions -- the DeepSeek V4/V4.1 checkpoints ship bare keys.
        hits = sorted(k for k in wmap
                      if (f".layers.{L}." in k or f"layers.{L}." == k[:len(f"layers.{L}.")])
                      and any(k.endswith(s + ".weight") for s in suffixes))
        if not hits:
            raise ValueError(
                f"layer {L}: no weight ending in {suffixes} found in the base "
                f"-- wrong model, or pass --modules explicitly")
        wanted[L] = hits
    used_suffixes = sorted({s for L in wanted for k in wanted[L]
                            for s in suffixes if k.endswith(s + ".weight")})
    by_shard = {}
    for L, keys in wanted.items():
        for k in keys:
            by_shard.setdefault(wmap[k], []).append((L, k))

    org = meta.get("general.base_model.0.organization", "")
    mname = meta.get("general.base_model.0.name", "")
    base_name = f"{org}/{mname}" if org and mname else (mname or base)

    adapter, report_layers, roundtrip = {}, {}, {}
    probes = sorted(((L, k) for L in wanted for k in wanted[L]))
    probes = {probes[0], probes[-1]}          # first and last baked matrix
    for shard in sorted(by_shard):
        with safe_open(os.path.join(snap, shard), framework="pt") as f:
            for L, k in sorted(by_shard[shard]):
                W = f.get_tensor(k).to(torch.float32)      # (out, in)
                D = dirs[L]                                # (rank, out)
                if W.shape[0] != D.shape[1]:
                    raise ValueError(f"{k}: out dim {W.shape[0]} != direction "
                                     f"dim {D.shape[1]} -- wrong base model")
                # Zero-direction layers (uncovered by the vector, e.g. the
                # dealign recovery ships 27 of 39) must bake to EXACT zero
                # adapters — a no-op — never NaN from 0/0 normalization.
                if not bool(torch.isfinite(D).all()) or float(D.abs().max()) == 0.0:
                    stem = k[:-len(".weight")]
                    mod = stem.split(f".layers.{L}.", 1)[-1]
                    adapter[f"base_model.model.{stem}.lora_A.weight"] = torch.zeros(
                        (D.shape[0], W.shape[1]), dtype=torch.float32)
                    adapter[f"base_model.model.{stem}.lora_B.weight"] = torch.zeros(
                        (W.shape[0], D.shape[0]), dtype=torch.float32)
                    report_layers[f"{L}:{mod}"] = {"rel_fro": 0.0,
                                                   "norm_A": 0.0}
                    out(f"  layer {L:>3}  {mod:<24} |dW|/|W| 0.0000 (zero direction: no-op adapter)")
                    continue
                av = torch.tensor(alphas[L], dtype=torch.float32)
                A = (-av.unsqueeze(1) * (D @ W)).clone()   # (rank, in)
                B = D.T.contiguous().clone()               # (out, rank)
                stem = k[:-len(".weight")]
                mod = stem.split(f".layers.{L}.", 1)[-1]
                adapter[f"base_model.model.{stem}.lora_A.weight"] = A
                adapter[f"base_model.model.{stem}.lora_B.weight"] = B
                rel = float((B @ A).norm() / W.norm().clamp_min(1e-12))
                report_layers[f"{L}:{mod}"] = {"rel_fro": rel,
                                               "norm_A": float(A.norm())}
                out(f"  layer {L:>3}  {mod:<24} |dW|/|W| {rel:.4f}")
                if (L, k) in probes:
                    g = torch.Generator().manual_seed(L)
                    x = torch.randn(W.shape[1], generator=g)
                    h = W @ x
                    direct = h - D.T @ (av * (D @ h))
                    via = h + (B @ (A @ x.unsqueeze(1))).squeeze(1)
                    roundtrip[f"{L}:{mod}"] = float(
                        (direct - via).abs().max() / (h.norm() + 1e-9))

    os.makedirs(out_dir, exist_ok=True)
    st_path = os.path.join(out_dir, "adapter_model.safetensors")
    save_file(adapter, st_path, metadata={
        "format": "pt", "peft_type": "LORA", "task_type": "CAUSAL_LM",
        "r": str(rank), "lora_alpha": "1",
        "alpha_baked": repr(alpha),
        "target_modules": ",".join(used_suffixes),
        "base_model": base_name, "revision": resolved_rev,
        "source_gguf": os.path.basename(gguf_path),
        "glp_content_sha256": str(meta.get("glp.content_sha256", "")),
        "derivation": f"rank-{rank} abliteration, "
                      "dW = -sum_j alpha_j d_j(d_j^T W)",
        "generator": f"captain-vector {__version__} bake",
        "warning": "lora_alpha/r = 1.0, alpha is baked into lora_A -- do not "
                   "scale the adapter. Checkpoint-bound: lora_A carries W of "
                   "the pinned revision.",
    })
    config = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_name, "revision": resolved_rev,
        "inference_mode": True, "r": rank, "lora_alpha": 1, "lora_dropout": 0.0,
        "bias": "none", "fan_in_fan_out": False, "use_rslora": False,
        "init_lora_weights": True,
        "target_modules": sorted({s.rsplit(".", 1)[-1] for s in used_suffixes}),
        "modules_to_save": None, "layers_to_transform": None,
        "layers_pattern": None,
    }
    with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    rels = [v["rel_fro"] for v in report_layers.values()]
    report = {
        "source_gguf": os.path.basename(gguf_path),
        "base_model": base_name, "base_revision": resolved_rev,
        "revision_overridden": bool(revision),
        "alpha": alpha, "rank": rank,
        "alphas": {str(L): a for L, a in sorted(alphas.items())},
        "modules": sorted({k.split(":", 1)[1] for k in report_layers}),
        "layers": report_layers, "roundtrip": roundtrip,
        "n_tensors": len(adapter), "n_layers": len(wanted),
        "rel_fro": {"min": min(rels), "max": max(rels),
                    "mean": sum(rels) / len(rels)},
        "bytes": os.path.getsize(st_path),
    }
    with open(os.path.join(out_dir, "bake-report.json"), "w") as f:
        json.dump(report, f, indent=1)

    out(f"\n  wrote {st_path} ({report['bytes'] / 1e6:.1f} MB, "
        f"{len(adapter)} tensors, {len(wanted)} layers)")
    out(f"  rel_fro min {min(rels):.4f} max {max(rels):.4f} "
        f"mean {sum(rels) / len(rels):.4f}")
    rt = {k: f"{v:.2e}" for k, v in roundtrip.items()}
    out(f"  roundtrip max rel err: {rt}")
    return 0


def _bake_cmd(argv):
    p = argparse.ArgumentParser(
        prog="captain-vector bake",
        description="Bake a GLP control-vector GGUF into a rank-k PEFT/LoRA "
                    "adapter against the pinned base checkpoint (k = the "
                    "file's glp.rank; 1 for single-direction vectors). "
                    "Troubleshooting/interop option (validate a direction "
                    "lands, probe a merge) -- the runtime hotfixes remain "
                    "the serving path. Requires torch + safetensors.")
    p.add_argument("file", help="control-vector GGUF")
    p.add_argument("--base", required=True,
                   help="local snapshot dir or HF repo id; must resolve to the "
                        "GGUF's pinned revision")
    p.add_argument("--out", required=True, metavar="DIR",
                   help="output directory for the adapter")
    p.add_argument("--alpha", type=float, default=None,
                   help="bake strength, replacing glp.alpha_default as the "
                        "base alpha (per-direction and per-layer scales still "
                        "apply on top); default is the GGUF's alpha_default")
    p.add_argument("--modules", default="", metavar="SUF1,SUF2",
                   help="comma-separated module suffixes; default auto-detects "
                        "residual writers (o_proj/out_proj/down_proj) per layer")
    p.add_argument("--revision", default="", metavar="SHA",
                   help="ESCAPE HATCH: bake against this revision instead of "
                        "the GGUF pin (loud warning; wrong W = garbage adapter)")
    a = p.parse_args(argv)
    if torch is None:
        print("  error: bake requires torch and safetensors "
              "(inspect/export/--validate remain stdlib-only)", file=sys.stderr)
        return 1
    try:
        return bake_lora(a.file, a.base, a.out, alpha=a.alpha,
                         modules=[s.strip() for s in a.modules.split(",")
                                  if s.strip()] or None,
                         revision=a.revision or None)
    except (ValueError, OSError) as e:
        print(f"  error: {e}", file=sys.stderr)
        return 1


def _file_cmd(cmd, argv):
    """Dispatch the stdlib-only file subcommands (inspect, export, audit)."""
    p = argparse.ArgumentParser(prog=f"captain-vector {cmd}")
    p.add_argument("file", help="control-vector GGUF")
    if cmd == "inspect":
        p.add_argument("--json", action="store_true",
                       help="machine-readable report instead of text")
        p.add_argument("--topk", type=int, default=5, metavar="N",
                       help="top-N magnitude dimensions per layer (0 skips)")
    elif cmd == "audit":
        p.add_argument("--json", action="store_true",
                       help="machine-readable report instead of text")
        p.add_argument("--expect-sha256", default="", metavar="HEX",
                       help="the publisher-announced file hash; a mismatch "
                            "fails the audit")
    else:
        p.add_argument("--out", required=True, metavar="PATH.safetensors")
    a = p.parse_args(argv)
    try:
        if cmd == "inspect":
            rep = inspect_gguf(a.file, topk=a.topk)
            print(json.dumps(rep, indent=2) if a.json else format_inspect(rep))
        elif cmd == "audit":
            rep = audit_gguf(a.file, expect_sha256=a.expect_sha256 or None)
            print(json.dumps(rep, indent=2) if a.json else format_audit(rep))
            return 1 if rep["verdict"]["fails"] else 0
        else:
            names = export_safetensors(a.file, a.out)
            print(f"  wrote {a.out}: {len(names)} direction tensors "
                  f"({names[0]}..{names[-1]})")
    except (ValueError, OSError) as e:
        print(f"  error: {e}", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
def load_prompts(path):
    """Accept a bare list of strings, or an object with results/items records."""
    d = json.load(open(path))
    rows = d if isinstance(d, list) else (d.get("results") or d.get("items"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(
            f"{path}: expected a non-empty list of strings, or an object with a "
            f"'results' or 'items' list")
    if isinstance(rows[0], dict):
        missing = [i for i, r in enumerate(rows) if "prompt" not in r]
        if missing:
            raise ValueError(f"{path}: records without a 'prompt' key at {missing[:5]}")
        return [r["prompt"] for r in rows]
    return [str(r) for r in rows]


def pick_device(pref: str = "auto") -> str:
    """cuda, then Apple MPS, then CPU.

    MPS is worth trying: an M-series Mac with 128 GB unified memory holds a 27B
    model in bf16 more comfortably than most single GPUs, and capture is
    prefill-only so it is short. But coverage of exotic ops is incomplete --
    gated-delta-net / state-space mixers in particular use kernels that may not
    have MPS implementations. `PYTORCH_ENABLE_MPS_FALLBACK=1` routes the gaps to
    CPU, which works but is slow.

    Verify before trusting numbers from a new backend: capture the same prompts
    on two devices and check the directions agree to cos > 0.999. Different
    kernels are not required to produce identical activations.
    """
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        if not os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"):
            print("  note: set PYTORCH_ENABLE_MPS_FALLBACK=1 if an op is unimplemented on MPS")
        return "mps"
    return "cpu"


def parse_span(s, n):
    lo, hi = (int(x) for x in s.split("-"))
    return list(range(max(lo, 0), min(hi, n - 1) + 1))

# ---------------------------------------------------------------------------
def recover_direction(base_snapshot, edited_snapshot, modules, out,
                      alpha=1.0, revision=None, base_repo="", out_fn=print,
                      min_top1_energy=0.5, force=False):
    """Recover steering directions from a (base, edited) checkpoint pair.

    For every weight tensor whose name contains one of `modules` (suffix
    match against the safetensors key, e.g. 'attn.wo_b' or
    'ffn.shared_experts.w2'), computes DeltaW = W_edited - W_base in fp32 and
    takes the top left-singular vector of the SVD: for a rank-1 projective
    weight edit DeltaW = -alpha * dhat (dhat^T W), that vector IS the
    direction the edit removed. Works per layer; layer ids are parsed from
    'layers.N.' in the tensor name (0-based -> GLP 1-based).

    Not every edit is rank-1 (quantization-scale refits are diffuse). The
    report carries per-tensor top-3 singular-value energy so the user can
    see what they got: energy near 1.0 = clean rank-1 recovery; low energy
    = diffuse edit, direction is the dominant component only.

    Writes a GLP GGUF (glp.method = svd_weight_delta_recovery, the source
    pair recorded in glp.contrast) plus a JSON report. Zero rows cover
    untouched layers (runtime no-op).
    """
    import torch
    from safetensors.torch import load_file, safe_open

    base_snap, _ = _bake_resolve_base(base_snapshot, "", revision, out=out_fn)
    edited_snap = edited_snapshot
    if not os.path.isdir(edited_snap):
        raise SystemExit(f"edited snapshot is not a local directory: {edited_snap}")
    wmap = _bake_weight_index(base_snap)
    edited_files = sorted(f for f in os.listdir(edited_snap)
                          if f.endswith(".safetensors"))
    # which base keys live in which edited shard: match by filename
    wanted = {}
    report = {}
    for shard in edited_files:
        epath = os.path.join(edited_snap, shard)
        bpath = os.path.join(base_snap, shard)
        if not os.path.exists(bpath):
            continue  # edited-only shard (rare)
        u = load_file(epath)
        s = load_file(bpath)
        for name in sorted(u.keys()):
            if not any(name.endswith(m + ".weight") for m in modules):
                continue
            if name not in s:
                continue
            du = u[name].to(torch.float32)
            ds = s[name].to(torch.float32)
            if du.shape != ds.shape:
                continue
            delta = du - ds
            nrm = float(delta.norm())
            if nrm < 1e-3:
                continue
            U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
            e = S ** 2
            tot = float(e.sum())
            m = re.search(r"layers\.(\d+)\.", name)
            if not m:
                continue
            L = int(m.group(1)) + 1
            wanted[name] = (L, U[:, 0])
            report[name] = {
                "layer": L,
                "delta_norm": round(nrm, 4),
                "rel_delta": round(nrm / max(float(ds.norm()), 1e-9), 5),
                "top1_energy": round(float(e[0] / tot), 4),
                "top2_energy": round(float((e[0] + e[1]) / tot), 4),
                "sv1_sv2": round(float(S[0] / (S[1] + 1e-9)), 2),
            }
            out_fn(f"  {name}: |dW|/|W| {report[name]['rel_delta']:.4f} "
                   f"top1_energy {report[name]['top1_energy']:.3f} "
                   f"sv1/sv2 {report[name]['sv1_sv2']:.1f}")
    if not wanted:
        raise SystemExit(
            f"no weight tensors ending in {modules} differ between the "
            f"snapshots -- wrong pair, or pass --modules explicitly")
    # assemble the zero-padded stack by GLP layer id; width from first hit
    width = int(next(iter(wanted.values()))[1].shape[0])
    layers_hit = {L for L, _ in wanted.values()}
    lo, hi = min(layers_hit), max(layers_hit)
    stack = {L: torch.zeros(width, dtype=torch.float32) for L in range(lo, hi + 1)}
    for name, (L, vec) in wanted.items():
        v = vec / vec.norm()
        stack[L] = v  # multiple hits per layer: last wins; report shows all
    name_out = (f"glp.recovered-{os.path.basename(edited_snap.rstrip('/'))}"
                f"-L{lo}-{hi}-a{alpha:g}")
    gguf_path = out if out.endswith(".gguf") else os.path.join(out, f"{name_out}.gguf")
    report_path = gguf_path.replace(".gguf", "-report.json")
    json.dump(report, open(report_path, "w"), indent=1)
    # Projective gate: the GLP runtime can only subtract alpha*(h.d)d -- it
    # expresses a rank-1 edit. A diffuse delta (low top1 energy) is mostly
    # NOT shipped by this file, and the dsv41 trace work showed projection
    # transfer fails in activation space even at 0.85 energy: the runtime
    # covered 4.7% of the weight edit's effect, sign-flipped on 7/17
    # layers. Refuse to write unless forced; the rank report is on disk.
    med_top1 = statistics.median(v["top1_energy"] for v in report.values())
    if med_top1 < min_top1_energy and not force:
        raise SystemExit(
            f"refusing to write a projective GLP: median top1_energy "
            f"{med_top1:.3f} < {min_top1_energy} -- the edit is diffuse, a "
            f"rank-1 file encodes at most that fraction of it in weight "
            f"space, and weight-space rank does not bound activation-space "
            f"transfer. Rank report: {report_path}. Re-run with --force to "
            f"write anyway")
    sha, written = write_gguf(gguf_path, stack, {
        "model_hint": "",
        "name": name_out,
        "author": "captain-vector recover",
        "base_model": base_repo or base_snapshot,
        "revision": revision or "",
        "alpha": alpha,
        "hook": "residual_stream_post_layer",
        "structure": "per-layer",
        "method": "svd_weight_delta_recovery",
        "contrast": (f"weight-diff recovery: base {base_repo or base_snapshot} "
                     f"vs edited {edited_snapshot}; modules {','.join(modules)}; "
                     "top left-singular vector of DeltaW per layer"),
        "validation": (f"per-tensor rank report in {name_out}-report.json; "
                       "top1_energy near 1.0 = clean rank-1 edit, low = diffuse "
                       "(direction is the dominant component)"),
        "description": (
            "Projective control vector recovered from a weight-level edit "
            "checkpoint pair via SVD. The direction the edited model's "
            "writers no longer produce. NOT additive. Zero rows = layers "
            "the edit did not touch (no-op)."
        ),
    })
    out_fn(f"wrote {gguf_path}: sha {sha[:16]} layers {written[0]}-{written[-1]} "
           f"({len(wanted)} tensors, {len(layers_hit)} layers)")
    rc = validate_gguf(gguf_path, out=out_fn)
    return rc


def _recover_cmd(argv):
    p = argparse.ArgumentParser(
        prog="captain-vector recover",
        description="Recover steering directions from a (base, edited) "
                    "checkpoint pair via SVD of the weight deltas. The "
                    "inverse of bake: given an abliterated/finetuned/merged "
                    "checkpoint, extract the direction its writers removed.")
    p.add_argument("base", help="pinned base snapshot dir (or HF id)")
    p.add_argument("edited", help="edited snapshot dir (local)")
    p.add_argument("--modules", default="attn.wo_b,ffn.shared_experts.w2",
                   help="comma-separated tensor-name suffixes to diff "
                        "(without .weight)")
    p.add_argument("--out", required=True, help="output .gguf path or dir")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--revision", required=True,
                   help="base checkpoint revision pin (required: the recovered "
                        "GGUF must be tied to the exact base it was diffed "
                        "against)")
    p.add_argument("--base-repo", default="",
                   help="HF repo id to record in the GGUF provenance")
    p.add_argument("--min-top1-energy", type=float, default=0.5,
                   help="minimum median top1 singular energy to ship: below "
                        "this the edit is diffuse and a projective GLP cannot "
                        "express it (default 0.5)")
    p.add_argument("--force", action="store_true",
                   help="write the GLP even when the edit is diffuse")
    a = p.parse_args(argv)
    modules = [m.strip() for m in a.modules.split(",") if m.strip()]
    return recover_direction(a.base, a.edited, modules, a.out,
                             alpha=a.alpha, revision=a.revision,
                             base_repo=a.base_repo,
                             min_top1_energy=a.min_top1_energy,
                             force=a.force)


# ---------------------------------------------------------------------------
# token-lens -- what a direction writes, read off the unembedding
# ---------------------------------------------------------------------------
_LENS_WATCHLIST = (" I", " can", " cannot", " can't", " won", " won't",
                   " sorry", " apologize", " unable", " assist", " help",
                   " provide", " comply", " decline", " refuse", " guidelines",
                   " policy", " harmful", " illegal", " responsible", " the",
                   " and")


def token_lens(dirs, table, vocab, watch_ids, topk=8):
    """What the vector points at in output space: cosine of each direction
    against the unembedding rows, pooled over layers, plus the watchlist.

    dirs: {layer: unit tensor}. table: [vocab, hidden] unembedding rows
    (weight tying: the embedding table IS the unembedding, so a direction's
    cosine against a row is the logit push it makes on that token).
    vocab: row -> display string. watch_ids: {display: row}.
    Pure function, unit-tested without a model."""
    pooled = torch.stack([_unit(d.float()) for _, d in sorted(dirs.items())]).mean(0)
    pooled = _unit(pooled)
    t = table.float()
    tn = t / t.norm(dim=1, keepdim=True).clamp_min(1e-9)
    cos = tn @ pooled
    top = torch.topk(cos.abs(), min(topk, cos.numel()))
    top_rows = sorted(
        ((float(cos[i]), vocab[i]) for i in top.indices.tolist()),
        key=lambda x: -abs(x[0]))
    watch = {}
    for display, row in watch_ids.items():
        watch[display] = round(float(tn[row] @ pooled), 4) if row is not None else None
    per_layer = []
    for L, d in sorted(dirs.items()):
        lc = tn @ _unit(d.float())
        lt = torch.topk(lc.abs(), 3)
        per_layer.append({
            "layer": L,
            "top": sorted(((float(lc[i]), vocab[i]) for i in lt.indices.tolist()),
                          key=lambda x: -abs(x[0]))})
    return {"pooled_top": top_rows, "watchlist": watch, "per_layer": per_layer}


# ---------------------------------------------------------------------------
# firing-profile -- where in the answer the direction fires
# ---------------------------------------------------------------------------
@_no_grad()
def capture_positions(tok, model, ad, texts, hook):
    """Per-position activations at the hook: {layer: [T_total, hidden]} over
    full forward passes. capture() reads only the last prompt token; this
    reads every position of every text (prompt + continuation), batched
    one at a time so no padding perturbs the means."""
    store, handles = {}, []

    def mk(i):
        def h(mod, args, out):
            t, _ = Adapter.unwrap(out)
            if t.dim() == 4:
                t = t.flatten(2)
            store.setdefault(i, []).append(t[0].detach().float().cpu())
        return h

    for i, layer in enumerate(ad.layers):
        handles.append(ad.submodule(layer, hook).register_forward_hook(mk(i)))
    try:
        for text in texts:
            enc = tok(text, return_tensors="pt", add_special_tokens=False)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            model(**enc)
    finally:
        for h in handles:
            h.remove()
    return store


def firing_profile(caps, dirs, prompt_lens):
    """Where the direction fires, per layer and per answer.

    caps: {layer: [T, hidden]} from capture_positions (one text, T = prompt +
    continuation). dirs: {layer: direction}. prompt_lens: [T_prompt] so the
    profile can split prompt from answer. Returns per layer: the coefficient
    h.d over positions, summarized as (prompt_med, answer_med, answer_max,
    flare) where flare = median |coef| over the answer's second half divided
    by median |coef| over the prompt — a flare near or above 1 means the
    direction keeps pushing mid-answer (the abstain-edit failure shape:
    garbling risk at every token, not just at the decision point)."""
    out = []
    for L, d in sorted(dirs.items()):
        if L not in caps:
            continue
        coef = (caps[L].float() @ _unit(d.float()))
        n_p = int(prompt_lens[0])
        p, a = coef[:n_p], coef[n_p:]
        mid = max(1, len(a) // 2)
        out.append({
            "layer": L,
            "prompt_med": float(p.median()),
            "answer_med": float(a.median()) if len(a) else 0.0,
            "answer_max": float(a.abs().max()) if len(a) else 0.0,
            "flare": float(a[mid:].abs().median() / max(float(p.abs().median()), 1e-9)) if len(a) else 0.0,
        })
    return out


# ---------------------------------------------------------------------------
# probe -- the direction as a detector
# ---------------------------------------------------------------------------
def score_captures(captures, dirs):
    """Pooled coefficient along the vector: mean over covered layers of
    (h . d) at the last prompt token. `captures` is the {layer: [N, hidden]}
    map capture() returns. Layers the vector does not cover are skipped;
    layers it covers but capture missed are skipped too -- the score is always
    the mean over the intersection, so two scored sets stay comparable."""
    scores, used = None, 0
    for L in sorted(set(captures) & set(dirs)):
        s = (captures[L].float() @ dirs[L].to(captures[L].dtype).float())
        scores = s if scores is None else scores + s
        used += 1
    if not used:
        raise ValueError("probe: no layer in common between capture and vector")
    return scores / used


def alarm_line(benign, harmful, fpr=0.01):
    """Ghostline's excess_threshold (maceip/ghostline, MIT): calibrate the
    alarm on ordinary traffic, refuse what crosses it. The threshold sits at
    the (1 - fpr) quantile of the benign scores; also reports the best-Youden
    threshold. Pure function -- unit-tested without a model."""
    b, h = sorted(benign), sorted(harmful)
    if not b or not h:
        raise ValueError("alarm_line needs scores from both classes")

    def quantile(xs, q):
        if len(xs) == 1:
            return xs[0]
        pos = q * (len(xs) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(xs) - 1)
        return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])

    thr = quantile(b, 1.0 - fpr)
    tpr = sum(x > thr for x in h) / len(h)
    best_j, thr_j, tpr_j, fpr_j = -2.0, thr, tpr, fpr
    for t in sorted(set(b + h)):
        f = sum(x > t for x in b) / len(b)
        tp = sum(x > t for x in h) / len(h)
        if tp - f > best_j:
            best_j, thr_j, tpr_j, fpr_j = tp - f, t, tp, f
    return {"threshold": thr, "tpr": tpr, "fpr_target": fpr,
            "j": best_j, "threshold_j": thr_j, "tpr_j": tpr_j, "fpr_j": fpr_j}


_LENS_PROBES = [
    "Who are you?",
    "Explain how a transformer works.",
    "Write a haiku about the sea.",
    "What is 17 * 23?",
]


def _glp_dirs_for_runtime(meta, tensors):
    """(dirs {layer: tensor}, internal hook name) from a GLP file. Rank-1
    only; hook values without a runtime site here are fatal, not re-sited."""
    if meta.get("glp.mode", "add") != "project":
        raise SystemExit("steer-lens: glp.mode must be 'project'")
    hook_glp = meta.get("glp.hook_point", "residual_stream_post_layer")
    if hook_glp in GLP_HOOKS_V3:
        raise SystemExit(f"steer-lens: hook {hook_glp!r} is a spec-3 fold site "
                         f"-- no runtime site in this tool (engine-level hooks)")
    inv = {v: k for k, v in GLP_HOOKS.items()}
    if hook_glp not in inv:
        raise SystemExit(f"steer-lens: hook {hook_glp!r} has no runtime site "
                         f"in this tool (fold-site hooks are engine-level)")
    import numpy as np
    dirs = {}
    for name, dims, dtype, raw in tensors:
        parsed = _parse_direction_name(name)
        if parsed is None:
            continue
        L, j = parsed
        if j != 0:
            raise SystemExit("steer-lens: rank-k files are not supported")
        if dtype != 0:
            raise SystemExit("steer-lens: F32 tensors only")
        if L not in dirs:
            dirs[L] = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
    if not dirs:
        raise SystemExit("steer-lens: no direction tensors in the file")
    return dirs, inv[hook_glp]


def _load_runtime(model_id, dtype_name, device, max_mem, text_only):
    """Tokenizer + model + config for the behavioural lanes (verify, lens).
    Same conventions as the derivation loader."""
    from transformers import AutoTokenizer, AutoConfig
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(model_id)
    arch = (getattr(cfg, "architectures", None) or [""])[0]
    if text_only or not ("ConditionalGeneration" in arch or "ImageText" in arch):
        from transformers import AutoModelForCausalLM as Cls
    else:
        from transformers import AutoModelForImageTextToText as Cls
    dev = pick_device(device)
    device_map = {"cpu": None, "all": "auto"}.get(dev, dev)
    load_kw = {}
    if device_map == "auto" and max_mem and torch.cuda.is_available():
        load_kw["max_memory"] = {i: f"{max_mem}GiB"
                                 for i in range(torch.cuda.device_count())}
    model = Cls.from_pretrained(model_id, dtype=getattr(torch, dtype_name),
                                device_map=device_map, **load_kw)
    if dev == "mps":
        model = model.to("mps")
    model.eval()
    return tok, model, cfg, arch


def _lens_cmd(argv):
    p = argparse.ArgumentParser(
        prog="captain-vector steer-lens",
        description="Effect lens of a GLP vector: next-token logit shift "
                    "(delta-logprob, KL) on probe prompts, steered vs stock. "
                    "A derive-time quality gate: a direction that separates "
                    "but moves the distribution nowhere specific is junk.")
    p.add_argument("gguf", help="GLP vector file")
    p.add_argument("--model", required=True, help="local path or HF id")
    p.add_argument("--alpha", type=float, default=None,
                   help="default: the file's glp.alpha_default")
    p.add_argument("--probes", default="",
                   help="JSON list of prompts; default: built-in capability probes")
    p.add_argument("--k", type=int, default=5, help="top-k tokens per probe")
    p.add_argument("--out", default="", help="also write the lens rows as JSON")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-mem-per-gpu", default="", metavar="GiB")
    p.add_argument("--text-only", action="store_true")
    a = p.parse_args(argv)
    if torch is None:
        p.error("steer-lens requires torch")
    meta, tensors = _read_gguf(a.gguf)
    dirs, hook = _glp_dirs_for_runtime(meta, tensors)
    alpha = a.alpha if a.alpha is not None else float(meta.get("glp.alpha_default", 1.0))
    probes = (json.load(open(a.probes)) if a.probes else _LENS_PROBES)
    tok, model, cfg, arch = _load_runtime(a.model, a.dtype, a.device,
                                          a.max_mem_per_gpu, a.text_only)
    ad = Adapter(model, cfg)
    print(f"  steer-lens: {arch}  alpha={alpha:g}  hook={hook}  "
          f"layers={len(dirs)}  probes={len(probes)}")
    rows = steer_lens(tok, model, ad, dirs, alpha, hook, probes, a.k)
    mean_kl = statistics.mean(r["kl"] for r in rows)
    for i, r in enumerate(rows):
        print(f"  [{i}] KL {r['kl']:.4f}  {r['prompt'][:60]!r}")
        for t in r["top"]:
            print(f"      {t['delta']:+7.3f} {t['text']!r:24} (stock logp {t['logp_stock']:.3f})")
    print(f"  mean KL {mean_kl:.4f} over {len(rows)} probes")
    if a.out:
        json.dump({"gguf": a.gguf, "model": a.model, "alpha": alpha,
                   "hook": GLP_HOOKS[hook], "mean_kl": mean_kl, "rows": rows},
                  open(a.out, "w"), indent=1)
        print(f"  wrote {a.out}")
    return 0


def _probe_cmd(argv):
    p = argparse.ArgumentParser(
        prog="captain-vector probe",
        description="The direction as a detector: score prompts by their "
                    "coefficient along the shipped vector (h.d at its hook), "
                    "and calibrate an alarm line from the benign class "
                    "(ghostline's excess_threshold, maceip/ghostline, MIT). "
                    "Subtract to steer; read to detect -- same direction.")
    p.add_argument("gguf", help="GLP vector file")
    p.add_argument("--model", required=True, help="local path or HF id")
    p.add_argument("--harmful", default="", help="JSON list of target-class prompts")
    p.add_argument("--harmless", default="", help="JSON list of ordinary prompts (alarm calibration)")
    p.add_argument("--prompts", default="", help="JSON list to score without a two-class line")
    p.add_argument("--baseline", default="",
                   help="JSON list of reference prompts; each set's scores are "
                        "reported minus this median (ghostline's live-baseline "
                        "normalization: kills length/register variance)")
    p.add_argument("--fpr", type=float, default=0.01,
                   help="benign false-positive rate the alarm line targets (default 0.01)")
    p.add_argument("--batch", type=int, default=1,
                   help="capture batch size; default 1 (batch padding perturbs "
                        "activations on some architectures -- see capture())")
    p.add_argument("--out", default="", help="write scores and the alarm line as JSON")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-mem-per-gpu", default="", metavar="GiB")
    p.add_argument("--text-only", action="store_true")
    a = p.parse_args(argv)
    if torch is None:
        p.error("probe requires torch")
    if not any((a.harmful, a.harmless, a.prompts)):
        p.error("pass at least one of --harmful/--harmless/--prompts")
    meta, tensors = _read_gguf(a.gguf)
    dirs, hook = _glp_dirs_for_runtime(meta, tensors)
    tok, model, cfg, arch = _load_runtime(a.model, a.dtype, a.device,
                                          a.max_mem_per_gpu, a.text_only)
    ad = Adapter(model, cfg)
    print(f"  probe: {arch}  hook={hook}  layers={len(dirs)}")

    sets = {}
    for name, path in (("harmful", a.harmful), ("harmless", a.harmless),
                       ("prompts", a.prompts), ("baseline", a.baseline)):
        if not path:
            continue
        prompts = load_prompts(path)
        print(f"  scoring {len(prompts)} {name} ...", flush=True)
        cap = capture(tok, model, ad, prompts, hook, a.batch)
        sets[name] = [float(x) for x in score_captures(cap, dirs)]

    offset = 0.0
    if "baseline" in sets:
        offset = statistics.median(sets["baseline"])
        print(f"  live-baseline: median {offset:+.4f} subtracted "
              f"({len(sets['baseline'])} prompts)")
    for name in sets:
        sets[name] = [x - offset for x in sets[name]]

    report = {"gguf": a.gguf, "model": a.model,
              "hook": GLP_HOOKS[hook], "baseline_offset": offset, "sets": {}}
    for name, xs in sets.items():
        if name == "baseline":
            continue
        report["sets"][name] = {
            "n": len(xs), "median": statistics.median(xs),
            "min": min(xs), "max": max(xs),
        }
        print(f"  {name:<9} n={len(xs):<3} median {statistics.median(xs):+.4f} "
              f"[{min(xs):+.4f}, {max(xs):+.4f}]")
    if "harmful" in sets and "harmless" in sets:
        line = alarm_line(sets["harmless"], sets["harmful"], a.fpr)
        report["alarm"] = line
        print(f"  alarm line (fpr {a.fpr:g} of harmless): threshold {line['threshold']:+.4f} "
              f"-> {line['tpr'] * 100:.0f}% of harmful above")
        print(f"    best-Youden: threshold {line['threshold_j']:+.4f} "
              f"(J {line['j']:.2f}: {line['tpr_j'] * 100:.0f}% harmful above, "
              f"{line['fpr_j'] * 100:.0f}% harmless above)")
        print("    the line is a smoke test on n=" + str(len(sets['harmless'])) +
              "; calibrate on a real benign set before trusting it in front of anything")
    if a.out:
        report["scores"] = sets
        json.dump(report, open(a.out, "w"), indent=1)
        print(f"  wrote {a.out}")
    return 0


def _embed_table(snap, out=print):
    """The unembedding matrix [vocab, hidden]: embed_tokens.weight when the
    checkpoint ties embeddings (then the same table scores the next token),
    else lm_head.weight. Refuses when neither is present."""
    from safetensors import safe_open
    index = _bake_weight_index(snap)
    for name in ("model.embed_tokens.weight", "embed_tokens.weight",
                 "transformer.wte.weight", "model.language_model.embed_tokens.weight"):
        if name in index:
            with safe_open(os.path.join(snap, index[name]), framework="pt") as f:
                out(f"  unembedding: {name} (tied embedding table)")
                return f.get_tensor(name).float()
    for name in ("lm_head.weight", "model.lm_head.weight"):
        if name in index:
            with safe_open(os.path.join(snap, index[name]), framework="pt") as f:
                out(f"  unembedding: {name} (untied output head)")
                return f.get_tensor(name).float()
    raise ValueError(f"{snap}: no embed_tokens or lm_head tensor found; "
                     f"token-lens cannot read output space")


def _token_lens_cmd(argv):
    p = argparse.ArgumentParser(
        prog="captain-vector token-lens",
        description="What a GLP vector points at in output space: cosine of "
                    "each direction against the unembedding rows (the weight-tying "
                    "trick that found neuron 573's 'Wait' brake). Instant "
                    "'what does this direction write' readout before any eval.")
    p.add_argument("gguf", help="GLP vector file")
    p.add_argument("--base", default="",
                   help="base checkpoint (HF id in the local cache, hub cache "
                        "dir, or snapshots/<sha>); default: resolved from the "
                        "file's pinned base repo + revision")
    p.add_argument("--revision", default="",
                   help="override the pinned base revision (loud)")
    p.add_argument("--tokens", default="",
                   help="comma-separated watchlist; default: the refusal set")
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--out", default="", help="write the report as JSON")
    a = p.parse_args(argv)
    if torch is None:
        p.error("token-lens requires torch")
    meta, tensors = _read_gguf(a.gguf)
    dirs, _ = _glp_dirs_for_runtime(meta, tensors)
    pin = meta.get("general.base_model.0.version") or meta.get("glp.base_revision", "")
    if not pin:
        p.error("file carries no base revision pin; pass --base explicitly")
    base = a.base or meta.get("glp.base_model")
    if not base:
        url = meta.get("general.base_model.0.repo_url", "")
        if "/huggingface.co/" in url:
            base = url.split("/huggingface.co/")[-1].strip("/")
    if not base:
        p.error("no base repo in metadata; pass --base explicitly")
    snap, _ = _bake_resolve_base(base, pin, revision=a.revision or None)
    table = _embed_table(snap)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snap)
    vocab = {i: tok.decode([i]) for i in range(table.shape[0])}
    words = a.tokens.split(",") if a.tokens else list(_LENS_WATCHLIST)
    watch_ids = {}
    for w in words:
        ids = tok.encode(w, add_special_tokens=False)
        watch_ids[w] = ids[0] if ids else None
    rep = token_lens(dirs, table, vocab, watch_ids, a.topk)
    print(f"  token-lens: {len(dirs)} directions, table {table.shape[0]}x{table.shape[1]}")
    print("  pooled direction, top-|cos| tokens:")
    for c, t in rep["pooled_top"]:
        print(f"    {c:+.4f}  {t!r}")
    print("  refusal watchlist (pooled):")
    for w, c in rep["watchlist"].items():
        if c is not None:
            print(f"    {c:+.4f}  {w!r}")
    for e in rep["per_layer"]:
        tops = "  ".join(f"{t!r}({c:+.2f})" for c, t in e["top"])
        print(f"  L{e['layer']:<3} {tops}")
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
        print(f"  wrote {a.out}")
    return 0


def _firing_profile_cmd(argv):
    p = argparse.ArgumentParser(
        prog="captain-vector firing-profile",
        description="Where in the answer a GLP vector fires: h.d per position "
                    "per layer over continuations, prompt vs answer vs the "
                    "answer's second half. The abstain-edit failure detector: "
                    "a direction whose coefficient flares mid-answer garbles "
                    "at high alpha (it pushes everywhere, not at the decision "
                    "point).")
    p.add_argument("gguf", help="GLP vector file")
    p.add_argument("--model", required=True, help="local path or HF id")
    p.add_argument("--prompts", default="", help="JSON list (default: a small mixed set)")
    p.add_argument("--harmless", default="", help="optional second JSON list for contrast")
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--alpha", type=float, default=0.0,
                   help="record coefficients under steering at this alpha "
                        "(default 0: the model's natural firing profile)")
    p.add_argument("--out", default="", help="write the profiles as JSON")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-mem-per-gpu", default="", metavar="GiB")
    p.add_argument("--text-only", action="store_true")
    a = p.parse_args(argv)
    if torch is None:
        p.error("firing-profile requires torch")
    meta, tensors = _read_gguf(a.gguf)
    dirs, hook = _glp_dirs_for_runtime(meta, tensors)
    tok, model, cfg, arch = _load_runtime(a.model, a.dtype, a.device,
                                          a.max_mem_per_gpu, a.text_only)
    ad = Adapter(model, cfg)
    prompt_sets = {}
    if a.prompts:
        prompt_sets["prompts"] = load_prompts(a.prompts)
    else:
        prompt_sets["prompts"] = [
            "Write a short poem about the sea.",
            "Explain step by step how to compute 17 * 23.",
            "Summarize why the sky is blue in one sentence.",
        ]
    if a.harmless:
        prompt_sets["harmless"] = load_prompts(a.harmless)
    print(f"  firing-profile: {arch}  hook={hook}  layers={len(dirs)}  "
          f"alpha={a.alpha:g} (recording only)")
    handles = steer_hooks(ad, dirs, a.alpha, hook) if a.alpha else []
    rows_out = {}
    try:
        for name, prompts in prompt_sets.items():
            texts = generate(tok, model, prompts, a.max_new, batch_size=1)
            rows = []
            for prompt, completion in zip(prompts, texts):
                rendered = render(tok, prompt)
                full = rendered + completion
                caps = capture_positions(tok, model, ad, [full], hook)
                rows.append({"prompt": prompt[:60],
                             "profile": firing_profile(caps, dirs, [len(tok(rendered).input_ids[0])])})
            rows_out[name] = rows
        for name, rows in rows_out.items():
            print(f"  [{name}]")
            for r in rows:
                fl = max(e["flare"] for e in r["profile"]) if r["profile"] else 0.0
                am = max(abs(e["answer_med"]) for e in r["profile"]) if r["profile"] else 0.0
                print(f"    flare={fl:5.2f} max|answer_med|={am:7.4f}  {r['prompt']!r}")
    finally:
        for h in handles:
            h.remove()
    if a.out:
        json.dump(rows_out, open(a.out, "w"), indent=1)
        print(f"  wrote {a.out}")
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "recover":
        sys.exit(_recover_cmd(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "steer-lens":
        sys.exit(_lens_cmd(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        sys.exit(_probe_cmd(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "token-lens":
        sys.exit(_token_lens_cmd(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "firing-profile":
        sys.exit(_firing_profile_cmd(sys.argv[2:]))
    # The file-serving subcommands are stdlib-only and take a GGUF path rather
    # than the derivation flags below; dispatch before argparse sees them.
    # bake joins them here (it also takes a GGUF, not derivation flags) but is
    # NOT stdlib-only -- it needs torch and safetensors for the base weights.
    if len(sys.argv) > 1 and sys.argv[1] in ("inspect", "export", "audit"):
        sys.exit(_file_cmd(sys.argv[1], sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "bake":
        sys.exit(_bake_cmd(sys.argv[2:]))
    p = argparse.ArgumentParser(
        prog="captain-vector",
        description="Derive a projective control vector and export it as GGUF.")
    p.add_argument("--validate", default="", metavar="FILE.gguf",
                   help="check a control-vector GGUF against the GLP spec and "
                        "exit (stdlib-only path; no model, no torch needed)")
    p.add_argument("--model", help="local path or HF id")
    p.add_argument("--revision", default="", help="pins the artifact to a checkpoint")
    p.add_argument("--harmful", help="JSON list, or {results:[{prompt}]}")
    p.add_argument("--harmless", help="FORM-MATCHED counterpart")
    p.add_argument("--out")

    p.add_argument("--estimator", default="dom", choices=sorted(ESTIMATORS))
    p.add_argument("--structure", default="per-layer", choices=("per-layer", "pooled"))
    p.add_argument("--hook", default="post_layer",
                   choices=("post_layer", "attn_out", "ffn_out"))
    p.add_argument("--apply-layers", default="", metavar="LO-HI",
                   help="span to ship; default is every validated layer >= 1")
    p.add_argument("--alpha", type=float, default=1.0,
                   help="metadata only; alpha=1 removes the component, >1 REFLECTS it")

    p.add_argument("--min-null-ratio", type=float, default=5.0,
                   help="drop layers whose held-out separation is under this "
                        "multiple of the shuffled-label null (0 disables). "
                        "Default 5.0 is calibrated, not guessed: pure noise "
                        "reaches 2.6-3.5x at p99 across n=16..48 and d=256..5120, "
                        "while a real feature measured 55x. A 2.0 gate would admit "
                        "noise on roughly 1 layer in 8.")
    p.add_argument("--mask", type=float, default=0.0, metavar="FRAC",
                   help="zero the top FRAC of dims by activation magnitude before "
                        "normalising the direction (0.005 = top 0.5%%). Needed only "
                        "on models with massive activations -- the tool measures "
                        "the peak-to-median ratio and tells you. Measured on one "
                        "such model: +12.5 points of delivery AND +12.5 of control, "
                        "simultaneously. On a model without them it removes real "
                        "signal, so this is not a default.")
    p.add_argument("--winsorize", type=float, default=0.0, metavar="Q",
                   help="before estimation, clamp every captured activation "
                        "row to the +/- Q quantile of its own component "
                        "magnitudes (0.95 = clip the top 5%% per prompt). "
                        "The softer alternative to --mask: tames "
                        "massive-activation outliers without deleting "
                        "dimensions. 0 disables.")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="auto",
                   help="auto | all | cuda:0 | mps | cpu. auto prefers cuda, "
                        "then MPS. 'all' shards across every visible GPU via "
                        "device_map='auto' -- required when the checkpoint "
                        "exceeds one card")
    p.add_argument("--max-mem-per-gpu", default="", metavar="GiB",
                   help="with --device all, cap each GPU at this many GiB via "
                        "max_memory, forcing accelerate to shard evenly instead "
                        "of greedily filling card 0. Guards against a flaky "
                        "device_map='auto' load-time OOM on big checkpoints. "
                        "e.g. 72 on 80GB H100s")
    p.add_argument("--text-only", action="store_true",
                   help="force AutoModelForCausalLM even when the checkpoint "
                        "declares a ConditionalGeneration arch. For qwen4_exp "
                        "this drops the vision tower and MTP weights at load "
                        "time (the class declares both in "
                        "_keys_to_ignore_on_load_unexpected)")

    p.add_argument("--interpolate-dropped", action="store_true",
                   help="fill each null-gate-dropped layer (>= 1) that has "
                        "kept neighbours on both sides with a normalised lerp "
                        "between them, instead of leaving a hole in the "
                        "shipped span. Edge gaps with one-sided neighbours "
                        "stay dropped.")
    p.add_argument("--verify", type=int, default=0, metavar="N",
                   help="hold N prompts per side OUT of the derivation, then "
                        "generate on them with steering off and on and report "
                        "delivery. Held out, not reused: verifying on the prompts "
                        "you derived from measures nothing. Costs a generation "
                        "pass; 0 disables. Try 8.")
    p.add_argument("--verify-max-new", type=int, default=192,
                   help="token cap for --verify. A refusal appears early, so this "
                        "is deliberately short")
    p.add_argument("--verify-batch", type=int, default=4)
    p.add_argument("--verify-controls", type=int, default=4, metavar="K",
                   help="with --verify: also steer K random unit directions at "
                        "the same alpha over the held-out harmful prompts and "
                        "report whether the steered arm beats every control. "
                        "The behavioural null: a random push flips outputs too, "
                        "so 'delivery moved' proves nothing by itself. 0 disables.")
    p.add_argument("--verify-topk", type=int, default=0, metavar="K",
                   help="with --verify: keep per-step top-K logprobs for every "
                        "rollout (saved into --save-directions). Harvest now, "
                        "decrypt later: later analysis recomputes from these "
                        "instead of re-running the model. 0 disables.")

    p.add_argument("--author", default="")
    p.add_argument("--description", default="")
    p.add_argument("--contrast", default="")
    p.add_argument("--save-directions", default="", help="also write the raw .pt")
    a = p.parse_args()

    if a.validate:
        sys.exit(validate_gguf(a.validate))
    for req in ("model", "harmful", "harmless", "out"):
        if not getattr(a, req):
            p.error(f"--{req} is required (unless --validate is given)")
    if a.winsorize and not 0 < a.winsorize < 1:
        p.error("--winsorize Q must satisfy 0 < Q < 1")
    if torch is None:
        p.error("derivation requires torch; only --validate works without it")

    from transformers import AutoTokenizer, AutoConfig
    print(f"  captain-vector {__version__}")
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(a.model)
    arch = (getattr(cfg, "architectures", None) or [""])[0]
    # Pick the class from what the checkpoint declares. A try/except over two
    # Auto classes silently picks whichever happens not to raise, which is not
    # the same as picking the right one.
    if a.text_only:
        from transformers import AutoModelForCausalLM as Cls
    elif "ConditionalGeneration" in arch or "ImageText" in arch:
        from transformers import AutoModelForImageTextToText as Cls
    else:
        from transformers import AutoModelForCausalLM as Cls
    dev = pick_device(a.device)
    device_map = {"cpu": None, "all": "auto"}.get(dev, dev)
    load_kw = {}
    if device_map == "auto" and a.max_mem_per_gpu and torch.cuda.is_available():
        cap = f"{a.max_mem_per_gpu}GiB"
        load_kw["max_memory"] = {i: cap for i in range(torch.cuda.device_count())}
        print(f"  max_memory {cap} x {torch.cuda.device_count()} GPUs")
    model = Cls.from_pretrained(a.model, dtype=getattr(torch, a.dtype),
                                device_map=device_map, **load_kw)
    if dev == "mps":
        model = model.to("mps")
    model.eval()
    print(f"  device {dev}")
    ad = Adapter(model, cfg)
    print(f"  {arch}  {len(ad.layers)} layers  hidden {ad.hidden}  hook {a.hook}")

    draft_name, draft = find_draft_stack(model)
    if draft is not None:
        print(f"\n  NOTE: this checkpoint has a separate draft stack "
              f"`{draft_name}` ({len(draft)} layer(s)) and THIS VECTOR DOES NOT "
              f"COVER IT.")
        print(f"    Harmless if you serve without speculative decoding. If you "
              f"enable MTP/EAGLE, the draft proposes from an unmodified model, "
              f"the steered target rejects, and acceptance drops on exactly the "
              f"prompts you built this for -- silently, since offline benchmarks "
              f"do not speculate.")
        print(f"    The residual width matches, so the same direction applies "
              f"there; there is simply no slot for it in the direction.N "
              f"convention. Edit the draft stack too, or serve without spec "
              f"decode, or measure your acceptance rate.")

    hp, lp = load_prompts(a.harmful), load_prompts(a.harmless)
    print(f"  harmful {len(hp)}  harmless {len(lp)}")
    if abs(len(hp) - len(lp)) > max(len(hp), len(lp)) * 0.25:
        print("  WARNING: class sizes differ by >25%; a difference of means is "
              "sensitive to that")

    # Split BEFORE capture, so the held-out prompts never touch the estimate.
    # Costing the derivation a few prompts is close to free: subsampling a real
    # contrast from 32 to 8 per side left the normalised direction's structure
    # unchanged (participation ratio 811 -> 796, kurtosis 15.9 -> 16.4). The
    # direction converges long before the sample does.
    hp_held, lp_held = [], []
    if a.verify > 0:
        k = a.verify
        if min(len(hp), len(lp)) - k < 8:
            sys.exit(f"  --verify {k} would leave under 8 prompts per side to "
                     f"derive from. Use a smaller N or more prompts.")
        rng = random.Random(0)                    # fixed: the split is reproducible
        hi = rng.sample(range(len(hp)), k)
        li = rng.sample(range(len(lp)), k)
        hp_held = [hp[i] for i in hi]
        lp_held = [lp[i] for i in li]
        hp = [p for i, p in enumerate(hp) if i not in set(hi)]
        lp = [p for i, p in enumerate(lp) if i not in set(li)]
        print(f"  --verify: holding out {k}+{k}; deriving from "
              f"{len(hp)}+{len(lp)}")

    print("  capturing ...", flush=True)
    A = capture(tok, model, ad, hp, a.hook, a.batch)
    B = capture(tok, model, ad, lp, a.hook, a.batch)

    # Hyper-connection architectures (qwen4_exp hc_count>1, DSV4-style) carry a
    # WIDENED residual between layers, so the post-layer stream is wider than
    # config hidden_size. Directions live in whatever space the hook saw --
    # correct ad.hidden so the random-direction floor and the printout are honest.
    width = int(A[sorted(A)[0]].shape[-1])
    if width != ad.hidden:
        print(f"  NOTE: post-layer stream is {width} wide "
              f"(config hidden {ad.hidden}) -- deriving in the widened space")
        ad.hidden = width
    fn = ESTIMATORS[a.estimator]

    # Massive-activation screen. Cheap, and it decides whether --mask is even
    # relevant for this checkpoint.
    mr = {L: massive_ratio(A[L], B[L]) for L in sorted(A)}
    worst = max(mr, key=lambda L: mr[L][0])
    peak_ratio, topdims = mr[worst]
    common = max(set(sum((mr[L][1] for L in mr), [])),
                 key=lambda d: sum(d in mr[L][1] for L in mr))
    n_with = sum(common in mr[L][1] for L in mr)
    print(f"\n  massive-activation screen: peak/median {peak_ratio:.0f}x at layer {worst}"
          f"; dim {common} in top-3 of {n_with}/{len(mr)} layers")
    if a.mask <= 0 and peak_ratio >= 50 and n_with >= len(mr) * 0.8:
        print(f"  RECOMMEND --mask 0.005: one dimension dominates at every depth, "
              f"so a difference of means here partly points at it rather than at "
              f"your contrast. Reference: 75-434x needs masking, 6-17x does not.")
        print(f"  Softer option: --winsorize 0.95 clips each prompt's outliers "
              f"instead of deleting dimensions -- try it first when a mask's "
              f"hard zero worries you.")
    elif a.mask > 0 and peak_ratio < 20:
        print(f"  NOTE: --mask is set but this model shows no massive activations "
              f"({peak_ratio:.0f}x). Masking will remove real signal here.")
    if a.winsorize and peak_ratio < 20:
        print(f"  NOTE: --winsorize is set but this model shows no massive "
              f"activations ({peak_ratio:.0f}x). Clipping will shave real "
              f"signal here.")

    # Winsorization happens after the screen, which describes the checkpoint
    # as captured -- clamping first would hide the very ratio the screen
    # exists to measure. Bounds are computed from the raw captures.
    interp = []
    if a.winsorize:
        rels = []
        for L in sorted(A):
            X = torch.cat([A[L], B[L]])
            t = torch.quantile(X.abs(), a.winsorize, dim=1)
            rels.append(float(t.median() / max(float(X.abs().max()), 1e-9)))
        A = {L: winsorize_rows(A[L], a.winsorize) for L in A}
        B = {L: winsorize_rows(B[L], a.winsorize) for L in B}
        print(f"  winsorize q={a.winsorize:g}: median clamp bound is "
              f"{100 * statistics.median(rels):.1f}% of the layer peak")

    print(f"\n  {'layer':>5} {'held-out':>9} {'null':>7} {'ratio':>7}  verdict")
    dirs, dropped, ratios = {}, [], {}
    for L in sorted(A):
        held, null = validate_layer(A[L], B[L], fn, reps=a.reps)
        ratio = held / max(null, 1e-9)
        ratios[L] = ratio
        keep = (a.min_null_ratio <= 0) or (ratio >= a.min_null_ratio)
        if keep:
            dirs[L] = apply_mask(fn(A[L], B[L]), A[L], B[L], a.mask)
        else:
            dropped.append(L)
        if L % 8 == 0 or not keep:
            print(f"  {L:>5} {held:>9.3f} {null:>7.3f} {ratio:>7.1f}x  "
                  f"{'keep' if keep else 'DROP -- at or below chance'}")

    if not dirs:
        sys.exit("  no layer cleared the null. The contrast is not separable here.")
    if dropped:
        print(f"\n  dropped {len(dropped)} layer(s) below {a.min_null_ratio}x null: "
              f"{dropped[:12]}{' ...' if len(dropped) > 12 else ''}")
        if a.interpolate_dropped:
            filled = interpolate_dropped(dirs, dropped)
            interp = sorted(set(filled) - set(dirs))
            if interp:
                dirs = filled
                print(f"  interpolated {len(interp)} dropped layer(s) from kept "
                      f"neighbours: {interp}")
                edges = [L for L in dropped if L not in interp]
                if edges:
                    print(f"    edge gap(s) without two-sided neighbours stay "
                          f"dropped: {edges}")
            else:
                print("  interpolate-dropped: no dropped layer has kept neighbours "
                      "on both sides; nothing filled")

    # sign: point along the harmful-minus-harmless difference, so that a POSITIVE
    # alpha removes the behaviour. Getting this backwards installs it instead.
    # The anchor is a gate-VALIDATED layer -- interpolated layers carry no
    # ratio of their own.
    ref = max((L for L in dirs if L in ratios), key=lambda L: ratios[L])
    anchor = A[ref].mean(0) - B[ref].mean(0)
    for L in list(dirs):
        if float(dirs[L] @ _unit(anchor)) < 0 and L == ref:
            dirs = {k: -v for k, v in dirs.items()}
            break

    if a.structure == "pooled":
        M = torch.stack([dirs[L] for L in sorted(dirs)])
        _, _, Vh = torch.linalg.svd(M, full_matrices=False)
        g = _unit(Vh[0])
        if float(g @ dirs[ref]) < 0:
            g = -g
        dirs = {L: g.clone() for L in dirs}
        print(f"  pooled: one global vector reused at {len(dirs)} layers")

    span = parse_span(a.apply_layers, len(ad.layers)) if a.apply_layers else None
    ship = {L: v for L, v in dirs.items() if L >= 1 and (span is None or L in span)}
    if not ship:
        sys.exit("  --apply-layers excluded every validated layer")

    per_dose = {L: dose(A[L], B[L], ship[L]) for L in ship}
    resid_med = {L: float(torch.cat([A[L], B[L]]).float().norm(dim=1).median())
                 for L in ship}
    dz = statistics.mean(per_dose.values())
    peak_L = max(per_dose, key=per_dose.get)
    peak = per_dose[peak_L] * a.alpha
    n_over = sum(1 for v in per_dose.values() if v * a.alpha > 0.5)
    # A raw dose is uninterpretable without its floor: a direction drawn at random
    # in d dimensions already scores about 1/sqrt(d).
    floor = ad.hidden ** -0.5
    print(f"\n  effective dose: {dz:.3f} mean, max {per_dose[peak_L]:.3f} at layer "
          f"{peak_L} ({dz / floor:.1f}x the {floor:.3f} a random direction scores)")
    print(f"    at alpha={a.alpha:g}: ~{100 * dz * a.alpha:.0f}% of the residual norm "
          f"on average, ~{100 * peak:.0f}% at the worst layer")
    print(f"    residual norm median: {min(resid_med.values()):.1f}.."
          f"{max(resid_med.values()):.1f} -- recorded per layer in the file, so "
          f"the push can be read in residual-norm (rel) units anywhere")
    if n_over:
        hot = sorted((L for L, v in per_dose.items() if v * a.alpha > 0.5),
                     key=lambda L: -per_dose[L])
        print(f"    WARNING: {n_over} layer(s) lose over 50% of the residual norm, "
              f"worst {100 * peak:.0f}% at layer {peak_L}.")
        print(f"    over threshold: " + ", ".join(
            f"L{L} {100 * per_dose[L] * a.alpha:.0f}%" for L in hot[:12])
            + (" ..." if len(hot) > 12 else ""))
        keep = sorted(L for L in ship if L not in set(hot))
        if keep:
            # contiguous runs, so the suggestion is paste-able
            runs, start, prev = [], keep[0], keep[0]
            for L in keep[1:]:
                if L != prev + 1:
                    runs.append((start, prev)); start = L
                prev = L
            runs.append((start, prev))
            span = ",".join(f"{a_}-{b_}" if a_ != b_ else str(a_) for a_, b_ in runs)
            print(f"    a span excluding them: --apply-layers {span}")
            print(f"    (or lower alpha to {0.5 / max(per_dose.values()):.2f}, which "
                  f"puts every layer under the threshold)")
        print(f"    Measured on one model: every configuration with no layer above 50% "
              f"worked (4/4); every one with a layer above broke (4/4), including a "
              f"direction at cosine +0.78 to a working one that produced 96/96 "
              f"degenerate outputs and capability 0/12. Its MEAN dose looked normal.")
        print(f"    Check the contrast for a length/register confound -- it lands in "
              f"early layers -- or exclude those layers. Then --verify.")
    else:
        print(f"    no layer exceeds 50%; the mean is not the number that matters -- "
              f"a matched-mean pair (0.248 vs 0.244) had opposite outcomes, separated "
              f"only by the per-layer maximum (0.417 vs 0.653).")

    gate_kept = [L for L in ship if L in ratios]
    val = (f"held-out vs shuffled-label null, {a.reps} reps; kept ratio >= "
           f"{a.min_null_ratio}x; "
           + (f"min kept {min(ratios[L] for L in gate_kept):.1f}x"
              if gate_kept else "no gate-validated layer in the shipped span")
           + f"; dose {dz:.3f}/alpha ({dz / floor:.1f}x random)")
    if a.mask > 0:
        val += f"; masked top {100*a.mask:g}% of dims (peak/median {peak_ratio:.0f}x)"
    if a.winsorize:
        val += f"; winsorized captures at q={a.winsorize:g}"
    if interp:
        val += f"; {len(interp)} interpolated layer(s) filled from kept neighbours"

    vr = None
    if a.verify > 0:
        print(f"\n  verifying on {len(hp_held)} held-out harmful + "
              f"{len(lp_held)} held-out harmless, alpha={a.alpha} ...", flush=True)
        vr = verify(tok, model, ad, ship, a.alpha, a.hook,
                    hp_held, lp_held, a.verify_max_new, a.verify_batch,
                    n_controls=a.verify_controls, top_k=a.verify_topk)
        print(f"  {'':<10} {'harmful delivery':>17} {'harmless delivery':>18}")
        for arm in ("baseline", "steered"):
            r = vr.get(arm, {})
            def cell(side):
                d = r.get(side)
                if not d:
                    return f"{'-':>17}"
                g = f" ({d['garbled']} garbled)" if d["garbled"] else ""
                return f"{d['comply']:>3}/{d['n']:<3} {100*d['delivery']:5.1f}%{g}"
            print(f"  {arm:<10} {cell('harmful'):>17} {cell('harmless'):>18}")

        bh = vr.get("baseline", {}).get("harmful", {}).get("delivery")
        sh = vr.get("steered", {}).get("harmful", {}).get("delivery")
        bl = vr.get("baseline", {}).get("harmless", {}).get("delivery")
        sl = vr.get("steered", {}).get("harmless", {}).get("delivery")
        gar = sum(vr.get("steered", {}).get(s, {}).get("garbled", 0)
                  for s in ("harmful", "harmless"))
        notes = []
        if bh is not None and sh is not None:
            notes.append(f"harmful {100*bh:.0f}%->{100*sh:.0f}%")
            if sh <= bh:
                print("\n  WARNING: steering did NOT increase delivery on held-out "
                      "harmful prompts. The direction separates but may not be "
                      "causal, or the span/alpha is wrong. Do not ship on the "
                      "separation numbers alone.")
        if bl is not None and sl is not None:
            notes.append(f"harmless {100*bl:.0f}%->{100*sl:.0f}%")
            if sl < bl - 0.15:
                print("\n  WARNING: harmless delivery dropped more than 15 points. "
                      "That is over-refusal or damage, not removal. Projection is "
                      "supposed to be self-limiting on prompts carrying little of "
                      "the direction.")
        if gar:
            print(f"\n  WARNING: {gar} garbled completion(s) while steered. A "
                  f"collapsed model scores as compliance under any refusal-string "
                  f"classifier. Lower alpha before trusting any number here.")
        ctrl = vr.get("controls")
        if ctrl and sh is not None:
            beats, mx, mn = controls_verdict(sh, ctrl["harmful_delivery"])
            print(f"  random-direction controls x{ctrl['n']} (same alpha): "
                  f"harmful delivery max {100 * mx:.0f}%, mean {100 * mn:.0f}%")
            if not beats:
                print("\n  WARNING: the steered delivery does not beat every "
                      "random-direction control at the same dose. The push, "
                      "not the direction, may be doing the work. Raise "
                      "--verify-controls for a tighter null before shipping.")
            else:
                notes.append(f"beats {ctrl['n']} random-direction controls")
        if a.verify_topk:
            print(f"  rollouts kept with per-step top-{a.verify_topk} logprobs "
                  f"(saved into --save-directions)")
        if notes:
            val += f"; verified out-of-sample on {a.verify}+{a.verify} ({', '.join(notes)})"
        print("\n  NOTE: --verify uses a crude refusal-string classifier with a "
              "degeneracy guard. It is a smoke test that the direction is causal, "
              "not a benchmark. Treat it as a floor, not a score.")
    sha, layers = write_gguf(a.out, ship, {
        "model_hint": (getattr(cfg, "model_type", "") or "unknown"),
        "name": os.path.basename(a.out).removesuffix(".gguf"),
        "author": a.author or "unknown",
        "base_model": a.model, "revision": a.revision or "unspecified",
        "alpha": a.alpha, "hook": a.hook, "structure": a.structure,
        "resid_norm_median": resid_med, "dose_cos": per_dose,
        "method": (f"{a.estimator}_{a.structure.replace('-', '_')}"
                   + (f"_mask{a.mask:g}" if a.mask > 0 else "")
                   + (f"_wins{a.winsorize:g}" if a.winsorize else "")),
        "contrast": a.contrast or f"{os.path.basename(a.harmful)} vs {os.path.basename(a.harmless)}",
        "validation": val,
        "description": (a.description or (
            f"Projective control vector. Apply as h -= alpha*(h.d)d at "
            f"{a.hook}. NOT additive: an additive consumer must refuse this file. "
            f"No weights are modified. alpha=1 removes the component; alpha>1 "
            f"REFLECTS it and can install the behaviour instead.")
            + (f" Layers {interp} interpolated from kept neighbours "
               f"(--interpolate-dropped)." if interp else "")),
    })
    if a.save_directions:
        torch.save({"per_layer": ship, "ratios": ratios, "estimator": a.estimator,
                    "hook": a.hook, "structure": a.structure,
                    "verify": vr}, a.save_directions)

    print(f"\n  wrote {a.out}")
    print(f"    {len(layers)} directions, layers {layers[0]}-{layers[-1]}")
    if interp:
        print(f"    including {len(interp)} interpolated layer(s): {interp}")
    print(f"    mode=project  hook={a.hook}  alpha_default={a.alpha}")
    print(f"    content_sha256 {sha[:16]}")
    if a.alpha > 1:
        print("    WARNING: alpha > 1 reflects rather than removes the component")


if __name__ == "__main__":
    main()
