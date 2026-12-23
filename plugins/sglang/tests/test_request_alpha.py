"""Per-request alpha on an SGLang without its own support (request_alpha.py).

The plugin hooks the engine itself there: the request's custom_params
``glp_alpha`` at admission (validation, the prefix-cache namespace), the
forward's per-token rows at ``ForwardBatch.init_new``, and the static buffer
a decode CUDA-graph capture reads, filled at ``DecodeCudaGraphRunner.load_batch``.
CPU only; the last class checks the hook targets against SGLang when it is
importable.
"""
import dataclasses
import importlib.util
import inspect
import json
import os
import pkgutil
import sys
import types
import unittest
from unittest import mock

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tests/
import glpfiles  # noqa: E402,F401  (sets up the import paths)
from test_per_request import InstallBase, _Engine, _FinishAbort  # noqa: E402

from weightless_sglang import core as wcore  # noqa: E402
from weightless_sglang import install as winstall  # noqa: E402
from weightless_sglang import request_alpha as ra  # noqa: E402


class _Mode:
    def __init__(self, mode, armed=False):
        self.mode, self.armed = mode, armed

    def __enter__(self):
        self.saved = ra.STATE
        ra.STATE = ra._State()
        ra.STATE.mode, ra.STATE.armed = self.mode, self.armed
        ra.STATE.finish_abort = _FinishAbort
        return ra.STATE

    def __exit__(self, *exc):
        ra.STATE = self.saved
        return False


class _Req:
    def __init__(self, custom_params=None, extra_key=None, lora_id=None):
        self.sampling_params = types.SimpleNamespace(custom_params=custom_params)
        self.extra_key, self.lora_id, self.bidir_prefix_len = extra_key, lora_id, -1
        self.aborted = None

    def set_finish_with_abort(self, msg):
        self.aborted = msg


class _ForwardMode:
    """The two ForwardMode questions the row split asks. In SGLang a verify
    forward (TARGET_VERIFY) is not a decode one."""

    def __init__(self, name):
        self.name = name

    def is_decode_or_idle(self):
        return self.name in ("decode", "idle")

    def is_target_verify(self):
        return self.name == "verify"


@dataclasses.dataclass
class _FB:
    input_ids: object = None
    positions: object = None
    forward_mode: object = None
    rids: object = None
    seq_lens: object = None


def _fb(n, mode, rids):
    """A forward batch of ``n`` token rows; ``mode``: decode, idle, extend,
    mixed or verify."""
    return _FB(input_ids=torch.zeros(n, dtype=torch.long), forward_mode=_ForwardMode(mode),
               rids=rids)


class _Running:
    """A running request as the init hook sees it: its alpha, and SGLang's
    request_finish (the reason it finishes with at its next commit)."""

    def __init__(self, alpha):
        self._weightless_glp_alpha, self.finished_with = alpha, None

    def request_finish(self, reason):
        self.finished_with = reason


def _batch(alphas, extend_lens=None):
    return types.SimpleNamespace(reqs=[_Running(a) for a in alphas], extend_lens=extend_lens)


RUNNER = types.SimpleNamespace(is_draft_worker=False)


class ReadAlpha(unittest.TestCase):
    def test_values(self):
        for params, want in ((None, 0.0), ({}, 0.0), ({"glp_alpha": None}, 0.0),
                             ({"glp_alpha": 0}, 0.0), ({"glp_alpha": 2}, 2.0),
                             ({"glp_alpha": 2.25}, 2.25), ({"glp_alpha": 4.0}, 4.0),
                             ({"other": 1}, 0.0)):
            with self.subTest(params=params):
                self.assertEqual(ra.read_alpha(params), (want, None))

    def test_refusals(self):
        for v, pattern in ((-1, "outside"), (4.01, "outside"), (2.255, "more than two decimals"),
                           ("2", "must be a number"), (True, "must be a number"),
                           (float("nan"), "finite"), (float("inf"), "finite")):
            with self.subTest(v=v):
                alpha, err = ra.read_alpha({"glp_alpha": v})
                self.assertEqual(alpha, 0.0)
                self.assertRegex(err, pattern)


class Admission(unittest.TestCase):
    def test_a_steered_request_gets_its_own_cache_namespace(self):
        with _Mode("per_request", armed=True) as st:
            r = _Req({"glp_alpha": 2}, extra_key="user")
            ra.after_create_req(r, None)
            self.assertIsNone(r.aborted)
            self.assertEqual(r._weightless_glp_alpha, 2.0)
            self.assertEqual(r.extra_key, f"user|glp:{st.salt}:2.00")
            r0 = _Req({"glp_alpha": 0})
            ra.after_create_req(r0, None)
            self.assertEqual((r0._weightless_glp_alpha, r0.extra_key), (0.0, None))

    def test_refused_requests_run_at_zero(self):
        for armed, params, lora, pattern in (
                (True, {"glp_alpha": 9}, None, "outside"),
                (False, {"glp_alpha": 1}, None, "not armed"),
                (True, {"glp_alpha": 1}, "adapter", "LoRA")):
            with self.subTest(pattern=pattern), _Mode("per_request", armed=armed):
                r = _Req(params, lora_id=lora)
                ra.after_create_req(r, None)
                self.assertRegex(r.aborted, pattern)
                self.assertEqual((r._weightless_glp_alpha, r.extra_key), (0.0, None))

    def test_a_request_with_no_bidirectional_prefix_is_served(self):
        """SGLang's Req says 'no bidirectional prefix' with -1; a Req that
        says it with None, or has no such field, is served too. A prefix of
        0 or more is refused."""
        for bidir, refused in ((-1, False), (None, False), ("no field", False),
                               (0, True), (7, True)):
            with self.subTest(bidir=bidir), _Mode("per_request", armed=True) as st:
                r = _Req({"glp_alpha": 1.5})
                if bidir == "no field":
                    del r.bidir_prefix_len
                else:
                    r.bidir_prefix_len = bidir
                ra.after_create_req(r, None)
                if refused:
                    self.assertRegex(r.aborted, "bidirectional-prefix")
                    self.assertEqual((r._weightless_glp_alpha, r.extra_key), (0.0, None))
                else:
                    self.assertIsNone(r.aborted)
                    self.assertEqual((r._weightless_glp_alpha, r.extra_key),
                                     (1.5, f"|glp:{st.salt}:1.50"))

    def test_scalar_mode_refuses_a_request_that_asks_for_a_strength(self):
        with _Mode("scalar"):
            r = _Req({"glp_alpha": 0})
            ra.after_create_req(r, None)
            self.assertRegex(r.aborted, "WEIGHTLESS_STEER_PER_REQUEST is not set")
            r = _Req({"temperature_hint": 1})
            ra.after_create_req(r, None)
            self.assertIsNone(r.aborted)


class Rows(unittest.TestCase):
    def test_decode_extend_and_verify_rows(self):
        with _Mode("per_request"):
            for fb, batch, want in (
                    (_fb(3, "decode", ["a", "b", "c"]), _batch([0.0, 1.5, 0.0]), [0.0, 1.5, 0.0]),
                    (_fb(5, "extend", ["a", "b"]), _batch([1.0, 0.0], [2, 3]), [1, 1, 0, 0, 0]),
                    (_fb(6, "verify", ["a", "b", "c"]), _batch([0.0, 2.0, 0.0]),
                     [0, 0, 2, 2, 0, 0])):
                ra.after_init_new(fb, None, batch, RUNNER)
                rows, steered = ra.lookup(fb)
                self.assertTrue(steered)
                self.assertEqual(rows.dtype, torch.float32)
                self.assertEqual(rows.tolist(), [float(x) for x in want])

    def test_an_unsteered_batch_carries_zeros(self):
        with _Mode("per_request"):
            fb = _fb(4, "extend", ["a"])
            ra.after_init_new(fb, None, _batch([0.0], [4]), RUNNER)
            rows, steered = ra.lookup(fb)
            self.assertFalse(steered)
            self.assertEqual(rows.tolist(), [0.0] * 4)

    def test_a_copy_of_the_batch_finds_the_same_rows(self):
        """The engine hands the model dataclasses.replace copies of the batch;
        they share its rids list."""
        with _Mode("per_request"):
            fb = _fb(2, "decode", ["a", "b"])
            ra.after_init_new(fb, None, _batch([1.0, 0.0]), RUNNER)
            copy = dataclasses.replace(fb, input_ids=torch.ones(2, dtype=torch.long))
            self.assertEqual(ra.lookup(copy)[0].tolist(), [1.0, 0.0])
            self.assertIsNone(ra.lookup(_fb(2, "decode", ["a", "b"])))

    def test_the_draft_model_and_scalar_mode_get_nothing(self):
        draft = types.SimpleNamespace(is_draft_worker=True)
        for mode, runner in (("per_request", draft), ("scalar", RUNNER)):
            with self.subTest(mode=mode), _Mode(mode):
                fb = _fb(1, "decode", ["a"])
                ra.after_init_new(fb, None, _batch([1.0]), runner)
                self.assertIsNone(ra.lookup(fb))

    def test_rows_that_cannot_be_split_stop_the_steered_requests(self):
        """A forward whose rows cannot be matched to its requests raises
        nothing inside the engine and steers nobody: it runs unsteered, and
        each steered request is finished with an error at its next commit
        (an alpha-0 request runs on). First the batch of the review, 10 token
        rows for extend_lens [3, 5], then rows with no extend_lens at all."""
        for n, lens in ((10, [3, 5]), (5, None)):
            with self.subTest(n=n, lens=lens), _Mode("per_request"):
                fb, batch = _fb(n, "extend", ["a", "b"]), _batch([1.0, 0.0], lens)
                ra.after_init_new(fb, None, batch, RUNNER)
                rows, steered = ra.lookup(fb)
                self.assertFalse(steered)
                self.assertEqual(rows.tolist(), [0.0] * n)
                stopped, kept = batch.reqs
                self.assertIsInstance(stopped.finished_with, _FinishAbort)
                self.assertRegex(stopped.finished_with.message, "could not be split")
                self.assertEqual(stopped.finished_with.status_code, 500)
                self.assertIsNone(kept.finished_with)
                # the stopped request's KV, computed unsteered, is not cached
                self.assertTrue(stopped.skip_radix_cache_insert)
                self.assertFalse(getattr(kept, "skip_radix_cache_insert", False))
        # a Req without request_finish (an older SGLang) gets the reason in to_finish
        with _Mode("per_request"):
            req = types.SimpleNamespace(_weightless_glp_alpha=2.0)
            ra.after_init_new(_fb(3, "extend", ["a"]), None,
                              types.SimpleNamespace(reqs=[req], extend_lens=[2]), RUNNER)
            self.assertRegex(req.to_finish.message, "could not be split")


class RowSplit(unittest.TestCase):
    """_row_counts: which token rows of a forward belong to which request."""

    @staticmethod
    def counts(n, mode, lens=None, bs=2):
        return ra._row_counts(_fb(n, mode, None), _batch([0.0] * bs, lens), bs, n)

    def test_an_extend_forward_is_split_by_its_extend_lens_only(self):
        # the review's example: lens that do not cover the rows are not split evenly
        self.assertIsNone(self.counts(10, "extend", [3, 5]))
        self.assertEqual(self.counts(8, "extend", [3, 5]), [3, 5])
        self.assertEqual(self.counts(8, "extend", torch.tensor([3, 5])), [3, 5])
        self.assertEqual(self.counts(9, "mixed", [3, 5, 1], bs=3), [3, 5, 1])
        self.assertIsNone(self.counts(8, "extend", [3, 5, 0]))  # not one length a request
        # no extend_lens at all: an even split would be a guess, even when it divides
        self.assertIsNone(self.counts(4, "extend"))

    def test_a_decode_forward_has_one_row_per_request(self):
        self.assertEqual(self.counts(2, "decode", [3, 5]), [1, 1])  # extend_lens not read
        self.assertIsNone(self.counts(4, "decode"))
        self.assertEqual(ra._row_counts(_fb(0, "idle", None), _batch([]), 0, 0), [])
        self.assertIsNone(ra._row_counts(_fb(2, "idle", None), _batch([]), 0, 2))

    def test_a_verify_forward_gives_each_request_its_draft_rows(self):
        """A verify batch still carries the extend_lens of its last extend;
        they are never read, even when they happen to sum to its rows."""
        for lens in (None, [1, 1], [3, 5]):
            with self.subTest(lens=lens):
                self.assertEqual(self.counts(8, "verify", lens), [4, 4])
        self.assertIsNone(self.counts(7, "verify"))


class Graphs(unittest.TestCase):
    def test_a_capture_binds_the_static_buffer_and_a_replay_fills_it(self):
        with _Mode("per_request") as st:
            binding = ra.make_binding()
            cap = _fb(8, "decode", None)
            with mock.patch.object(wcore, "_capturing", return_value=True):
                binding.bind(cap)
            self.assertEqual(binding.rows.numel(), 8)
            self.assertTrue(binding.any_steered)
            self.assertEqual(st.captured, 8)
            self.assertEqual(binding.rows.data_ptr(), st.static.data_ptr())
            st.static[:8] = 7.0
            fb = _fb(3, "decode", ["a", "b", "c"])
            ra.after_init_new(fb, None, _batch([0.0, 1.5, 0.5]), RUNNER)
            runner = types.SimpleNamespace(model_runner=RUNNER, raw_num_token=3)
            ra.after_load_batch(None, runner, fb)
            self.assertEqual(st.static[:8].tolist(), [0.0, 1.5, 0.5] + [0.0] * 5)
            st.static[:8] = 7.0
            unsteered = _fb(3, "decode", ["d", "e", "f"])
            ra.after_init_new(unsteered, None, _batch([0.0, 0.0, 0.0]), RUNNER)
            ra.after_load_batch(None, runner, unsteered)
            self.assertEqual(st.static[:8].tolist(), [0.0] * 8)

    def test_a_replay_with_the_wrong_row_count_fails_closed(self):
        with _Mode("per_request"):
            binding = ra.make_binding()
            with mock.patch.object(wcore, "_capturing", return_value=True):
                binding.bind(_fb(8, "decode", None))
            fb = _fb(3, "decode", ["a", "b", "c"])
            ra.after_init_new(fb, None, _batch([0.0, 1.0, 0.0]), RUNNER)
            runner = types.SimpleNamespace(model_runner=RUNNER, raw_num_token=4)
            with self.assertRaisesRegex(RuntimeError, "found 3 per-request alphas"):
                ra.after_load_batch(None, runner, fb)

    def test_an_eager_forward_binds_its_own_rows_or_none(self):
        with _Mode("per_request"):
            binding = ra.make_binding()
            fb = _fb(2, "extend", ["a"])
            ra.after_init_new(fb, None, _batch([0.5], [2]), RUNNER)
            binding.bind(fb)
            self.assertEqual(binding.rows.tolist(), [0.5, 0.5])
            binding.bind(_fb(2, "extend", ["other"]))
            self.assertIsNone(binding.rows)


class Registration(unittest.TestCase):
    def registered(self, own, env):
        calls = []
        reg = types.SimpleNamespace(register=lambda t, f, k, **kw: calls.append((t, kw)))
        kinds = types.SimpleNamespace(AFTER="after")
        with mock.patch.object(ra, "engine_has_own_support", return_value=own), \
                mock.patch.dict(os.environ, {"WEIGHTLESS_STEER_PER_REQUEST": env}), _Mode(None):
            return ra.register_hooks(reg, kinds), calls

    def test_the_modes(self):
        self.assertEqual(self.registered(True, "1"), ("engine", []))
        mode, calls = self.registered(False, "1")
        self.assertEqual(mode, "per_request")
        self.assertEqual([t for t, _ in calls], list(ra.TARGETS))
        self.assertTrue(all(kw == {} for _, kw in calls))  # required: a missing target stops the boot
        mode, calls = self.registered(False, "0")
        self.assertEqual((mode, calls), ("scalar", [(ra.REQ_TARGET, {"required": False})]))


class StockInstall(InstallBase):
    """install_steering in per-request mode on an engine without
    sglang.srt.glp_alpha, once the hooks are registered."""

    def test_per_request_installs_with_the_plugins_own_rows(self):
        self.mode(True)
        run = self.runner()
        with _Engine(glp=False) as engine, _Mode("per_request") as st:
            st.finish_abort = None
            rec = winstall.install_steering(run)
            self.assertTrue(st.armed)
            self.assertIs(st.finish_abort, _FinishAbort)  # read at boot, never in a forward
        self.assertEqual(engine.armed, [])
        self.assertEqual((rec["per_request"], rec["per_request_armed"]), (True, True))
        self.assertEqual(rec["per_request_source"], "custom_params")
        self.assertIs(run.model.model._weightless_alpha_rows, run._weightless_steer_check.binding)
        self.assertEqual(type(run._weightless_steer_check.binding).__name__, "StockRowsBinding")
        self.assertIn("custom_params.glp_alpha", self.lines[1])

    def test_refusals(self):
        self.mode(True)
        run = self.runner()
        run.pp_size = 2
        with _Engine(glp=False), _Mode("per_request") as st, \
                self.assertRaisesRegex(RuntimeError, "pipeline parallelism"):
            winstall.install_steering(run)
        self.assertFalse(st.armed)
        self.mode(True, alpha="1.0")
        with _Engine(glp=False), _Mode("per_request"), \
                self.assertRaisesRegex(RuntimeError, "Set WEIGHTLESS_STEER_ALPHA=0"):
            winstall.install_steering(self.runner())

    def test_mixed_chunked_prefill_is_refused_wherever_the_engine_keeps_the_flag(self):
        """--enable-mixed-chunk is read from SGLang's published schedule
        config, or from the server arguments in a process where that config is
        not published. A flag found in neither (renamed) refuses the boot
        instead of reading as off."""
        on, off, renamed = (types.SimpleNamespace(enable_mixed_chunk=True),
                            types.SimpleNamespace(enable_mixed_chunk=False),
                            types.SimpleNamespace(enable_mixed_chunk_v2=True))
        mixed, unknown = "does not cover --enable-mixed-chunk", "cannot read enable_mixed_chunk"
        for published, schedule, args, refusal in (
                (True, on, None, mixed),
                (False, off, on, mixed),          # not published: the server arguments
                (True, renamed, off, unknown),    # renamed in the published config
                (False, off, renamed, unknown),   # not published, renamed in the arguments
                (False, off, None, unknown),      # not published, no server arguments
                (True, off, on, None),            # the published config is what the engine runs
                (False, off, off, None)):
            with self.subTest(published=published, schedule=schedule, args=args):
                self.mode(True)
                run = self.runner()
                if args is not None:
                    run.server_args = args
                with _Engine(glp=False, published=published, schedule=schedule), \
                        _Mode("per_request") as st:
                    if refusal is None:
                        winstall.install_steering(run)
                        self.assertTrue(st.armed)
                        continue
                    with self.assertRaisesRegex(RuntimeError, refusal):
                        winstall.install_steering(run)
                    self.assertFalse(st.armed)
                    self.assertEqual(self.hooked(run), [])

    def test_stock_arming_declares_no_unsteered_graph_set(self):
        """The unsteered graph set is an engine's own (sglang.srt.glp_alpha);
        the plugin's own hooks have no engine strength to declare it to, so
        nothing is declared, the manifest has no unsteered_graphs and the boot
        line does not mention it."""
        self.mode(True)
        os.environ["WEIGHTLESS_STEER_MANIFEST_DIR"] = self.tmp.name
        calls = []
        with _Engine(glp=False), _Mode("per_request"), \
                mock.patch.object(winstall, "declare_unsteered_graphs",
                                  side_effect=lambda g: calls.append(g) or False):
            rec = winstall.install_steering(self.runner())
        self.assertEqual(calls, [])
        self.assertNotIn("unsteered_graphs", rec)
        with open(rec["manifest"]) as f:
            self.assertNotIn("unsteered_graphs", json.load(f))
        self.assertNotIn("unsteered graph set", self.lines[1])
        self.assertEqual((rec["per_request_armed"], rec["per_request_source"]),
                         (True, "custom_params"))

    def test_the_engines_own_support_wins(self):
        self.mode(True)
        with _Engine(flag=True) as engine, _Mode(None):
            rec = winstall.install_steering(self.runner())
        self.assertEqual(rec["per_request_source"], "engine")
        self.assertEqual(engine.armed, [rec["file_sha256"]])


@unittest.skipUnless(importlib.util.find_spec("sglang") is not None, "SGLang is not installed")
class RealTargets(unittest.TestCase):
    """The three hook targets and the parameters the hooks read, on the
    installed SGLang (skipped where it carries its own support)."""

    def test_targets(self):
        if ra.engine_has_own_support():
            self.skipTest("this SGLang carries per-request GLP alpha itself")
        want = {ra.REQ_TARGET: "recv_req", ra.FB_TARGET: "model_runner",
                ra.GRAPH_TARGET: "forward_batch"}
        for target, param in want.items():
            with self.subTest(target=target):
                owner, name = target.rsplit(".", 1)
                raw = pkgutil.resolve_name(owner).__dict__.get(name)
                fn = raw.__func__ if isinstance(raw, classmethod) else raw
                self.assertIn(param, inspect.signature(fn).parameters)

    def test_what_the_hooks_read(self):
        """The row split's two ForwardMode questions (a verify forward is not
        a decode one), the abort reason arming reads, how a running request
        is finished, and the server argument behind --enable-mixed-chunk."""
        if ra.engine_has_own_support():
            self.skipTest("this SGLang carries per-request GLP alpha itself")
        from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.runtime_context import get_schedule  # noqa: F401
        from sglang.srt.server_args import ServerArgs

        self.assertTrue(ForwardMode.DECODE.is_decode_or_idle())
        self.assertFalse(ForwardMode.TARGET_VERIFY.is_decode_or_idle())
        self.assertTrue(ForwardMode.TARGET_VERIFY.is_target_verify())
        self.assertFalse(ForwardMode.EXTEND.is_target_verify())
        self.assertTrue(callable(getattr(Req, "request_finish", None)))
        from sglang.srt.mem_cache import common

        self.assertIn("skip_radix_cache_insert", inspect.getsource(common.release_kv_cache))
        self.assertIn("skip_radix_cache_insert", inspect.getsource(common.checkpoint_kv_cache))
        self.assertEqual(FINISH_ABORT("m", 500).status_code, 500)
        self.assertTrue(hasattr(ServerArgs, "enable_mixed_chunk")
                        or "enable_mixed_chunk" in getattr(ServerArgs, "__dataclass_fields__", {}))


if __name__ == "__main__":
    unittest.main()
