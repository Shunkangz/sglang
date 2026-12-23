"""CPU coverage for selection, invalidation, verification and receipt lifetime."""

import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.live_update.cuda_graph import jit_provider as jit
from sglang.srt.live_update.cuda_graph import operator_replay as replay
from sglang.srt.live_update.cuda_graph.operator_update import OperatorTransaction
from sglang.srt.live_update.cuda_graph.operators import Operator
from sglang.srt.live_update.cuda_graph.recording import OpSite, TensorMeta
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphPlan,
    GraphUpdateRefused,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def negative(x):
    return x.neg()


def stage(x, dst, scale):
    torch.mul(x, scale, out=dst)


def negate(x, dst):
    torch.neg(x, out=dst)


def _entry(op, *sizes):
    sites = []
    for i, n in enumerate(sizes):
        x = TensorMeta(0x1000 + i * 0x1000, (n,), (1,), torch.float32, 0)
        y = TensorMeta(x.ptr + 0x800, x.shape, x.stride, x.dtype, x.device_index)
        if op.output is None:
            site = OpSite(op.key, (i,), (x,), {"out": (y,)}, region_signature=str(n))
        else:
            site = OpSite(op.key, (i,), (x, y, i + 1), {})
        sites.append(site)
    return SimpleNamespace(
        sites=sites, record_errors={}, observed_operators={op.key: op.observation()}
    )


def _scratch(layout, seed):
    return tuple(
        torch.arange(1, a.shape[0] + 1, dtype=a.dtype) / seed
        if isinstance(a, TensorMeta)
        else a
        for a in layout
    )


def _freeze(args):
    return tuple(
        TensorMeta(t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, 0)
        if isinstance(t, torch.Tensor)
        else t
        for t in args
    )


class _Owner:
    pass


class TestJITProvider(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.op = Operator.from_function(negative)
        self.builds = []
        self.owners = []
        for module in (jit, replay):
            self.enterContext(patch.object(module, "_scratch", _scratch))
        self.enterContext(patch.object(jit, "_freeze_value", _freeze))
        # The manual test covers CUDA capture/splice. Keep real CPU tensor
        # math and the two-seed prepare_operator warmup in these tests.
        self.verified = []

        def verify(swap, ref, launch, samples, **kwargs):
            self.verified.append(len(samples))
            for (x,) in samples:
                out = torch.empty_like(x)
                self.assertIsNone(launch(x, out=(out,)))
                torch.testing.assert_close(out, ref(x), atol=0, rtol=0)
            return SimpleNamespace(region=swap.region, verified=True, mismatches=())

        self.enterContext(patch.object(replay, "verify_region_swap", verify))

    def variant(self, name, fn=negate):
        def build(*args):
            owner = _Owner()
            self.owners.append(weakref.ref(owner))
            self.builds.append((name, args[0].numel()))
            return jit.JITKernel(fn, (owner,))

        return jit.JITVariant(name, build)

    def prepare(self, provider, *sizes, revision="a"):
        return provider.prepare(self.op, [_entry(self.op, *sizes)], revision=revision)

    def test_per_shape_frozen_dispatch_and_unknown_layout(self):
        def other(x, dst):
            dst.copy_(-x)

        def measure(launch, args):
            return 1 if (launch is negate) == (args[0].numel() == 4) else 2

        provider = jit.JITProvider(
            [self.variant("small"), self.variant("large", other)]
        )
        with patch.object(jit, "_measure", measure):
            p = self.prepare(provider, 4, 8, 4)
        self.assertEqual(list(p.launch.selections.values()), ["small", "large"])
        self.assertEqual(len(p.owners), 2)
        self.assertEqual(len(self.builds), 4)
        self.assertEqual(self.verified, [4])
        provider.invalidate()
        gc.collect()
        self.assertEqual(
            [r() is not None for r in self.owners], [True, False, False, True]
        )
        x = torch.ones(4)
        out = torch.empty_like(x)
        p.launch(x, out=(out,))
        self.assertTrue(torch.equal(out, -x))
        with self.assertRaisesRegex(GraphUpdateRefused, "unverified"):
            p.launch(torch.ones(5), out=(torch.empty(5),))
        with self.assertRaisesRegex(GraphUpdateRefused, "aliased"):
            p.launch(x, out=(x,))
        with self.assertRaises(TypeError):
            p.launch.selections["extra"] = "small"

    def test_cache_revision_eviction_and_reverification(self):
        provider = jit.JITProvider([self.variant("one")], max_entries=2)
        for size in (4, 8, 4, 16, 8):
            self.prepare(provider, size)
        self.assertEqual([n for _, n in self.builds], [4, 8, 16, 8])
        self.assertEqual(self.verified, [2] * 5)
        self.prepare(provider, 8, revision="b")
        provider.invalidate()
        self.prepare(provider, 8, revision="b")
        self.assertEqual(len(self.builds), 6)
        with patch.object(
            replay,
            "verify_region_swap",
            return_value=SimpleNamespace(verified={}, mismatches=("bad graph",)),
        ):
            with self.assertRaisesRegex(GraphUpdateRefused, "bad graph"):
                self.prepare(provider, 8, revision="b")
        self.prepare(provider, 8, revision="b")
        self.assertEqual(len(self.builds), 7)

    def test_stage_literals_are_distinct_and_exact(self):
        op = Operator.from_function(stage, output=1)
        provider = jit.JITProvider([self.variant("scale", stage)])
        entry = _entry(op, 4, 4)
        with (
            patch.object(
                replay,
                "verify_stage_swap",
                return_value=Mock(stage_refusal=lambda _: None),
            ),
            patch.object(replay, "stage_inventory", return_value={0: "a", 1: "b"}),
        ):
            p = provider.prepare(op, [entry], revision="a")
        self.assertEqual(len(p.launch.selections), 2)
        x = torch.ones(4)
        dst = torch.empty_like(x)
        p.launch(x, dst, 2)
        self.assertTrue(torch.equal(dst, 2 * x))
        with self.assertRaisesRegex(GraphUpdateRefused, "unverified"):
            p.launch(x, dst, True)
        with self.assertRaisesRegex(GraphUpdateRefused, "exact"):
            provider.prepare(op, [entry], revision="a", tolerance=(0, 0))

    def test_incomplete_inventory_and_wrong_candidate_never_publish(self):
        bad = _entry(self.op, 8)
        bad.record_errors[self.op.key] = "unobserved"
        provider = jit.JITProvider([self.variant("one")])
        with self.assertRaisesRegex(GraphUpdateRefused, "incomplete"):
            provider.prepare(self.op, [_entry(self.op, 4), bad], revision="a")
        self.assertFalse(self.builds)

        def partial(x, dst):
            dst[0] = -x[0]

        def writes(x, dst):
            dst.copy_(x.neg_())

        def wrong(x, dst):
            dst.copy_(x)

        for fn in (partial, writes, wrong):
            with self.subTest(fn=fn), self.assertRaises(GraphUpdateRefused):
                self.prepare(jit.JITProvider([self.variant("bad", fn)]), 4)
        with self.assertRaisesRegex(GraphUpdateRefused, "no eligible"):
            self.prepare(jit.JITProvider([jit.JITVariant("skip", lambda *a: None)]), 4)
        self.assertFalse(self.verified)

    def test_receipt_pins_compiler_owner_until_undo(self):
        class Updater:
            def plan(self, **kwargs):
                return GraphPlan(action=GraphAction.REINSTANTIATE)

            def apply(self, *args, **kwargs):
                return SimpleNamespace(_keep=[])

            def undo(self, receipt):
                pass

        provider = jit.JITProvider([self.variant("one")])
        step = GraphStep(Updater())
        tx = OperatorTransaction(step, Mock(), {self.op.key: self.prepare(provider, 8)})
        tx.commit()
        del tx
        provider.invalidate()
        gc.collect()
        self.assertIsNotNone(self.owners[0]())
        step.undo()
        gc.collect()
        self.assertIsNone(self.owners[0]())

    def test_flashinfer_binds_export_once_and_keeps_module(self):
        def export(dst, x, factor):
            torch.mul(x, factor, out=dst)

        module = SimpleNamespace(negate=export)
        load = Mock(return_value=module)
        variant = jit.flashinfer_variant(
            "ffi",
            SimpleNamespace(build_and_load=load),
            "negate",
            arguments=lambda a: (a[1], a[0], -1),
        )
        provider = jit.JITProvider([variant], max_entries=0)
        p = self.prepare(provider, 4, 4)
        self.assertIn(module, p.owners.values())
        self.assertIn(export, p.owners.values())
        module.negate = None
        x = torch.ones(4)
        out = torch.empty_like(x)
        p.launch(x, out=(out,))
        self.assertTrue(torch.equal(out, -x))
        load.assert_called_once_with()

    def test_cache_does_not_keep_failed_partial_generation(self):
        def build(x, dst):
            if x.numel() == 8:
                raise RuntimeError("build failed")
            return self.variant("first").build(x, dst)

        provider = jit.JITProvider([jit.JITVariant("partial", build)])
        with self.assertRaisesRegex(RuntimeError, "build failed"):
            self.prepare(provider, 4, 8)
        gc.collect()
        self.assertIsNone(self.owners[0]())
        self.prepare(provider, 4)
        self.assertEqual(self.builds, [("first", 4)] * 2)

    def test_invalid_contracts(self):
        with self.assertRaises(GraphUpdateRefused):
            jit.JITKernel(negate, ())
        with self.assertRaises(GraphUpdateRefused):
            jit.JITKernel(negate, (torch.ones(1),))
        with self.assertRaises(GraphUpdateRefused):
            jit.JITKernel(negate, (1234,))
        with self.assertRaises(GraphUpdateRefused):
            jit.JITProvider([self.variant("nccl")])
        with self.assertRaises(GraphUpdateRefused):
            jit.JITProvider([self.variant("same"), self.variant("same")])
        with self.assertRaises(ValueError):
            jit.JITProvider([self.variant("one")], max_entries=-1)


if __name__ == "__main__":
    unittest.main()
