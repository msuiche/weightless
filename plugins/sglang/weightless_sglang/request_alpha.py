"""Per-request alpha on an SGLang without engine-side support for it.

Upstream SGLang has no per-request steering strength, but it already carries
what one needs: each request's ``custom_params`` (the OpenAI chat and
completions routes, and ``sampling_params.custom_params`` on ``/generate``)
reach the scheduler, ``Req.extra_key`` namespaces the prefix cache, and a
general plugin may hook any engine function (``HookRegistry``). With
``WEIGHTLESS_STEER_PER_REQUEST=1`` on such an engine the plugin does the
engine's part itself, through three hooks:

- ``Scheduler._create_generation_req`` (after): reads
  ``custom_params["glp_alpha"]``, finishes a request whose value is invalid
  with a 400 (it is then run at 0), and puts a non-zero alpha into the
  request's prefix-cache namespace, so that KV computed under one strength
  is never reused under another;
- ``ForwardBatch.init_new`` (after, target model only): the forward's
  per-token alpha vector, in ``batch.reqs`` order, kept beside the batch
  (keyed by its ``rids`` list, which the engine's copies of the batch share).
  A forward whose rows cannot be matched to its requests runs unsteered,
  and its steered requests are finished with an error and kept out of the
  prefix cache;
- ``DecodeCudaGraphRunner.load_batch`` (after, target model only): copies
  that vector into the static buffer every decode CUDA-graph capture reads,
  with zeros past the batch's rows, before each replay.

In scalar mode only the first hook is registered, and it refuses a request
that carries ``glp_alpha``: the server steers every request at its launch
alpha, so the client would not get the strength it asked for.

An SGLang build that carries the engine-side support (``sglang.srt.glp_alpha``,
launched with ``--glp-alpha-per-request``) keeps using it, and none of these
hooks is registered there.
"""
from __future__ import annotations

import collections
import importlib.util
import logging
import math
import os
import secrets
import threading
from http import HTTPStatus

import torch

logger = logging.getLogger(__name__)

PARAM = "glp_alpha"
ALPHA_MAX = 4.0
STEP = 0.01
_TOL = 1e-6
STATIC_ROWS = 1 << 16  # decode-graph capture rows the static buffer can hold

REQ_TARGET = "sglang.srt.managers.scheduler.Scheduler._create_generation_req"
FB_TARGET = "sglang.srt.model_executor.forward_batch_info.ForwardBatch.init_new"
GRAPH_TARGET = ("sglang.srt.model_executor.runner.decode_cuda_graph_runner."
                "DecodeCudaGraphRunner.load_batch")
TARGETS = (REQ_TARGET, FB_TARGET, GRAPH_TARGET)


class _State:
    def __init__(self):
        self.mode = None  # None, "scalar" or "per_request"
        self.armed = False
        self.salt = secrets.token_hex(4)
        self.lock = threading.Lock()
        self.rows = collections.OrderedDict()  # id(rids) -> (rids, rows, any_steered)
        self.keep = 256
        self.static = None
        self.captured = 0
        self.zeros = None
        self.finish_abort = None  # SGLang's FINISH_ABORT, read at arming


STATE = _State()


def engine_has_own_support() -> bool:
    """True on an SGLang build that carries per-request GLP alpha itself."""
    try:
        return importlib.util.find_spec("sglang.srt.glp_alpha") is not None
    except Exception:
        return False


def active() -> bool:
    """True when this process registered the hooks for per-request mode."""
    return STATE.mode == "per_request"


def read_alpha(custom_params):
    """``(alpha, error)`` for one request's ``custom_params``.

    Absent or null: 0, the stock request. Otherwise a number in [0, 4.00]
    with at most two decimals; anything else is an error and reads as 0.
    """
    if not isinstance(custom_params, dict) or custom_params.get(PARAM) is None:
        return 0.0, None
    v = custom_params[PARAM]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 0.0, f"{PARAM} must be a number, got {type(v).__name__}"
    v = float(v)
    if not math.isfinite(v):
        return 0.0, f"{PARAM} must be finite, got {v!r}"
    if not 0.0 <= v <= ALPHA_MAX:
        return 0.0, f"{PARAM}={v!r} is outside [0, {ALPHA_MAX:.2f}]"
    hundredths = round(v * 100)
    if abs(v * 100 - hundredths) > _TOL:
        return 0.0, f"{PARAM}={v!r} has more than two decimals: send a multiple of {STEP}"
    return hundredths / 100, None


def namespace(alpha: float) -> str:
    """The ``extra_key`` suffix of one alpha's KV; empty at 0. The salt is
    random per process, so a client cannot name it with its own extra_key."""
    return "" if alpha == 0.0 else f"|glp:{STATE.salt}:{alpha:.2f}"


def after_create_req(req, scheduler, *args, **kwargs):
    """AFTER hook on ``Scheduler._create_generation_req``."""
    params = getattr(getattr(req, "sampling_params", None), "custom_params", None)
    alpha, err = read_alpha(params)
    asked = isinstance(params, dict) and PARAM in params
    if STATE.mode != "per_request":
        if asked:
            alpha, err = 0.0, (
                f"weightless: {PARAM} was sent, but this server steers every request at the "
                f"one alpha it was launched with (WEIGHTLESS_STEER_PER_REQUEST is not set)")
    elif err is None and alpha != 0.0:
        bidir = getattr(req, "bidir_prefix_len", None)  # -1 or None: causal
        if not STATE.armed:
            err = "weightless: per-request alpha is not armed in this process yet"
        elif getattr(req, "lora_id", None) is not None:
            err = f"weightless: {PARAM} with a LoRA adapter is not supported"
        elif bidir is not None and bidir >= 0:
            err = f"weightless: {PARAM} on a bidirectional-prefix request is not supported"
    if err is not None:
        alpha = 0.0
    req._weightless_glp_alpha = alpha
    if err is not None:
        req.set_finish_with_abort(err)
    elif alpha != 0.0:
        req.extra_key = (req.extra_key or "") + namespace(alpha)
    return None


def _tokens(fb):
    ids = getattr(fb, "input_ids", None)
    if isinstance(ids, torch.Tensor):
        return int(ids.shape[0])
    pos = getattr(fb, "positions", None)
    if isinstance(pos, torch.Tensor):
        return int(pos.shape[-1])
    return None


def _device(fb):
    for name in ("input_ids", "positions", "seq_lens"):
        t = getattr(fb, name, None)
        if isinstance(t, torch.Tensor):
            return t.device
    return None


def _row_counts(fb, batch, bs, n):
    """Token rows per request, in ``batch.reqs`` order, or None when the
    forward's rows cannot be matched to its requests.

    A decode forward has one row per request, and a speculative verify
    forward the same number of draft tokens per request (the static verify
    layout per-request mode requires). Neither reads ``batch.extend_lens``,
    which only an extend sets (a verify batch still carries the last
    extend's). An extend forward takes ``extend_lens``, which must cover its
    rows exactly; nothing is guessed from an even split.
    """
    if bs == 0:
        return [] if n == 0 else None
    mode = getattr(fb, "forward_mode", None)
    if mode is None:
        return None
    if mode.is_decode_or_idle():
        return [1] * bs if n == bs else None
    if getattr(mode, "is_target_verify", lambda: False)():
        return [n // bs] * bs if n % bs == 0 else None
    lens = getattr(batch, "extend_lens", None)
    if lens is not None and len(lens) == bs and sum(int(x) for x in lens) == n:
        return [int(x) for x in lens]
    return None


def _stop_steered(reqs, alphas, n):
    """A forward whose rows cannot be matched to its requests runs unsteered;
    each of its steered requests is finished with an error instead of being
    served at a strength it did not ask for, and its KV stays out of the
    prefix cache (this forward's part of it was computed unsteered, and it
    would be stored under the request's steered key). Raises nothing: this
    runs inside the engine's forward."""
    msg = (f"weightless: a forward of {n} token rows for {len(reqs)} requests could not be "
           f"split into per-request rows, so its steered requests were stopped")
    logger.error(msg)
    for req, alpha in zip(reqs, alphas):
        if alpha == 0.0:
            continue
        req.skip_radix_cache_insert = True
        reason = STATE.finish_abort(msg, HTTPStatus.INTERNAL_SERVER_ERROR)
        finish = getattr(req, "request_finish", None)
        if callable(finish):
            finish(reason)
        else:  # an SGLang whose Req keeps the reason in to_finish itself
            req.to_finish = reason


def _zeros(n, device):
    z = STATE.zeros
    if z is None or z.device != device or z.numel() < n:
        z = torch.zeros(max(n, 4096), dtype=torch.float32, device=device)
        STATE.zeros = z
    return z[:n]


def _remember(fb, rows, any_steered):
    rids = getattr(fb, "rids", None)
    if rids is None:
        fb.glp_alpha_rows, fb.glp_any_steered = rows, any_steered
        return
    with STATE.lock:
        STATE.rows[id(rids)] = (rids, rows, any_steered)
        while len(STATE.rows) > STATE.keep:
            STATE.rows.popitem(last=False)


def lookup(fb):
    """``(rows, any_steered)`` the init hook made for this batch (or a copy
    of it), or None."""
    if fb is None:
        return None
    rids = getattr(fb, "rids", None)
    if rids is not None:
        with STATE.lock:
            ent = STATE.rows.get(id(rids))
        if ent is not None and ent[0] is rids:
            return ent[1], ent[2]
    if hasattr(fb, "glp_alpha_rows"):
        return fb.glp_alpha_rows, bool(getattr(fb, "glp_any_steered", False))
    return None


def after_init_new(fb, cls, *args, **kwargs):
    """AFTER hook on ``ForwardBatch.init_new(batch, model_runner, ...)``: the
    target forward's rows."""
    batch = args[0] if args else kwargs.get("batch")
    model_runner = args[1] if len(args) > 1 else kwargs.get("model_runner")
    if STATE.mode != "per_request" or getattr(model_runner, "is_draft_worker", False):
        return None
    n = _tokens(fb)
    device = _device(fb)
    if n is None or device is None:
        return None
    reqs = list(getattr(batch, "reqs", None) or ())
    alphas = [float(getattr(r, "_weightless_glp_alpha", 0.0)) for r in reqs]
    if not any(a != 0.0 for a in alphas):
        _remember(fb, _zeros(n, device), False)
        return None
    counts = _row_counts(fb, batch, len(reqs), n)
    if counts is None:
        _stop_steered(reqs, alphas, n)
        _remember(fb, _zeros(n, device), False)
        return None
    rows = torch.repeat_interleave(torch.tensor(alphas, dtype=torch.float32),
                                   torch.tensor(counts, dtype=torch.long))
    _remember(fb, rows.to(device), True)
    return None


def static_rows(n, device):
    """The capture's rows: the first ``n`` of the static buffer."""
    if STATE.static is None or STATE.static.device != device:
        STATE.static = torch.zeros(STATIC_ROWS, dtype=torch.float32, device=device)
    if n > STATE.static.numel():
        raise RuntimeError(
            f"weightless: a CUDA-graph capture of {n} token rows exceeds the per-request "
            f"buffer ({STATE.static.numel()}). Failing closed.")
    STATE.captured = max(STATE.captured, n)
    return STATE.static[:n]


def after_load_batch(result, runner, *args, **kwargs):
    """AFTER hook on ``DecodeCudaGraphRunner.load_batch(forward_batch, ...)``:
    the replayed batch's rows into the static buffer, zero past them."""
    forward_batch = args[0] if args else kwargs.get("forward_batch")
    mr = getattr(runner, "model_runner", None)
    if STATE.mode != "per_request" or mr is None or getattr(mr, "is_draft_worker", False):
        return None
    buf, top = STATE.static, STATE.captured
    if buf is None or top == 0:
        return None
    raw = int(getattr(runner, "raw_num_token", 0) or 0)
    ent = lookup(forward_batch)
    if ent is None or not ent[1]:
        buf[:top].zero_()
        return None
    rows = ent[0]
    if rows.numel() != raw:
        raise RuntimeError(
            f"weightless: a decode replay of {raw} token rows found {rows.numel()} "
            f"per-request alphas. Failing closed.")
    buf[:raw].copy_(rows)
    if top > raw:
        buf[raw:top].zero_()
    return None


def per_request_env() -> bool:
    raw = os.environ.get("WEIGHTLESS_STEER_PER_REQUEST", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def register_hooks(registry, hook_type) -> str:
    """Register what this process needs; returns the mode it chose: "engine"
    (the SGLang build has its own support: nothing registered), "scalar" or
    "per_request"."""
    if engine_has_own_support():
        STATE.mode = None
        return "engine"
    if per_request_env():
        STATE.mode = "per_request"
        registry.register(REQ_TARGET, after_create_req, hook_type.AFTER)
        registry.register(FB_TARGET, after_init_new, hook_type.AFTER)
        registry.register(GRAPH_TARGET, after_load_batch, hook_type.AFTER)
        return "per_request"
    STATE.mode = "scalar"
    registry.register(REQ_TARGET, after_create_req, hook_type.AFTER, required=False)
    return "scalar"


def arm():
    """From now on this process serves a non-zero alpha. SGLang's
    FINISH_ABORT is read here, at boot, so that a forward never imports."""
    from sglang.srt.managers.schedule_batch import FINISH_ABORT

    STATE.finish_abort = FINISH_ABORT
    STATE.armed = True


def make_binding():
    """The per-forward binding the sites read, fed by this module's rows: a
    forward built by ``ForwardBatch.init_new`` gets its own rows, a decode
    CUDA-graph capture (and the warm-up runs of its capture) the static
    buffer, and any other forward none (the sites then decide)."""
    from . import core
    from .core import AlphaRowsBinding, SiteError

    class StockRowsBinding(AlphaRowsBinding):
        def bind(self, forward_batch):
            prev = (self.rows, self.any_steered)
            ent = lookup(forward_batch)
            if ent is not None:
                self.rows, self.any_steered = ent[0], bool(ent[1])
            elif core._capturing() or core._sglang_capture_mode():
                n, device = _tokens(forward_batch), _device(forward_batch)
                if n is None or device is None:
                    raise SiteError(
                        "weightless: a CUDA-graph capture batch has no token rows the "
                        "per-request buffer can be sized from. Failing closed.")
                self.rows, self.any_steered = static_rows(n, device), True
            else:
                self.rows, self.any_steered = None, False
            return prev

    return StockRowsBinding()
