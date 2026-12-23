"""Automatic forward regions: observe real calls; mock only CUDA for CPU CI."""

import ast
import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.live_update.cuda_graph import (
    forward,
)
from sglang.srt.live_update.cuda_graph import forward_expression as expr
from sglang.srt.live_update.cuda_graph import (
    forward_region,
    observer,
)
from sglang.srt.live_update.cuda_graph.recording import TensorMeta
from sglang.srt.live_update.cuda_graph.region_record import _frozen_region_site
from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

PATH = "srt/speculative/example.py"
KEY = PATH + "::Block.forward_decode"
OLD = """class Block:
    def forward_decode(self, x, residual):
        mid = x.mul(residual).add(x)
        return mid.mul(0.5)
"""
NEW = OLD.replace("x.mul(residual).add(x)", "x.addcmul(x, residual)").replace(
    "mid.mul(0.5)", "mid.sigmoid().mul(mid).add(-0.25)"
)
FIRST = expr._name(KEY, "mid", ("x", "residual"))
LAST = expr._name(KEY, "<return>", ("mid",))


def block(source):
    namespace = {}
    exec(compile(source, observer._ROOT + PATH, "exec"), namespace)
    return namespace["Block"]()


def entry(width=4):
    x, residual, mid, output = (
        TensorMeta(i * 256, (2, width), (width, 1), torch.float32, 0)
        for i in range(1, 5)
    )
    return SimpleNamespace(
        sites=[
            _frozen_region_site(FIRST, (1, 2), (x, residual), (mid,)),
            _frozen_region_site(LAST, (3,), (mid,), (output,)),
        ],
        record_errors={},
        forward_returns={
            forward.return_op(KEY): 1,
            FIRST + ":(('mul', ('residual',)), ('add', ('x',)))": 1,
            LAST + ":(('mul', (0.5,)),)": 1,
        },
    )


class TestForwardExpressions(CustomTestCase):
    @unittest.skipUnless(sys.version_info[:2] == (3, 12), "CPython 3.12 CALL")
    def test_observe_cold_cached_and_direct_return(self):
        layer = block(OLD)
        x, residual = torch.rand(2, 4), torch.rand(2, 4)
        events = []

        def observe(
            name, expected, count, actual, arg, slot=None, *, extra=(), evidence=None
        ):
            self.assertIs(expected, actual)
            if count:
                self.assertIn(evidence, entry().forward_returns)
            events.append((name, count, arg, extra, slot))

        def unexpected(*args):
            self.fail("overlapping legacy capture")

        sites = forward.ForwardSites(unexpected)
        with observer.observe_returns(
            sites.select,
            lambda key, value: events.append((key, 0, value, (), None)),
            calls=lambda key, code: forward_region.region_calls(
                key, code, unexpected, unexpected, observe
            ),
            roots=forward.FORWARD_ROOTS,
        ) as armed:
            self.assertTrue(armed)
            for _ in range(2):
                layer.forward_decode(x, residual)
        layer.forward_decode(x, residual)
        self.assertEqual(
            [(e[0], e[1]) for e in events],
            [(FIRST, 2), (FIRST, 0), (LAST, 1), (KEY, 0)] * 2,
        )
        for start, end, last, ret in (events[:4], events[4:]):
            self.assertIs(start[2], x)
            self.assertIs(start[3][0], residual)
            self.assertIs(end[2], last[2])
            self.assertEqual(last[4], forward.return_op(KEY))
            self.assertTrue(torch.equal(ret[2], (x * residual + x) * 0.5))

    @unittest.skipUnless(sys.version_info[:2] == (3, 12), "CPython 3.12 CALL")
    def test_no_ambiguous_windows_or_duplicate_legacy_owners(self):
        for body in (
            "mid = x.mul(residual)\n        mid = mid.exp()\n        return mid",
            "if residual is None: return x\n        return x.mul(residual)",
            "return x.add(residual, alpha=2)",
            "return x.mul(self.scale)",
            "return x.add(residual.neg())",
        ):
            source = OLD.split("mid =")[0] + body
            self.assertFalse(expr.has_expression(block(source).forward_decode.__code__))
        single = block(OLD.split("mid =")[0] + "mid = x.neg()\n        return mid")
        handlers = forward_region.region_calls(
            KEY, single.forward_decode.__code__, self.fail, self.fail, self.fail
        )
        self.assertEqual(len(handlers), 1)
        self.assertEqual(handlers.popitem()[1].func, self.fail)

    def test_fuse_split_canary_for_all_layouts_and_preserve_inputs(self):
        graphs = [entry(), entry(8), entry()]

        def verify(swap, reference, launch, samples):
            self.assertEqual(len(samples), 2)
            self.assertEqual(swap.expected_sites, 3)
            self.assertEqual(swap.covered_functions, (KEY,))
            for args in samples:
                saved = tuple(x.clone() for x in args)
                y = torch.empty_like(args[0])
                self.assertIsNone(launch(*args, out=(y,)))
                expected = (
                    saved[0].addcmul(*saved)
                    if swap.region == FIRST
                    else saved[0].sigmoid() * saved[0] - 0.25
                )
                self.assertTrue(torch.equal(y, expected))
                self.assertTrue(torch.equal(y, reference(*saved)))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(args, saved)))
            return msgspec.structs.replace(
                swap,
                verified={
                    s.region_signature: "checked"
                    for g in graphs
                    for s in g.sites
                    if s.op == swap.region
                },
            )

        with (
            patch.object(forward.driver, "node_kind", return_value="kernel"),
            patch.object(TensorMeta, "make_scratch", lambda m: torch.zeros(m.shape)),
            patch.object(
                forward_region, "verify_region_swap", side_effect=verify
            ) as check,
        ):
            mappings = forward.forward_swaps(KEY, OLD, NEW, graphs)
            self.assertEqual([swap.region for swap, _ in mappings], [FIRST, LAST])
            check.side_effect = [
                mappings[0][0],
                msgspec.structs.replace(mappings[1][0], mismatches=("bad replay",)),
            ]
            with self.assertRaisesRegex(GraphUpdateRefused, "canary failed"):
                forward.forward_swaps(KEY, OLD, NEW, graphs)

    def test_reject_partial_stale_alias_and_bad_handoffs_before_probe(self):
        g = entry()
        first, last = g.sites
        counts = g.forward_returns
        with patch.object(expr, "_verified_region") as verify:
            for sites, returns, errors in (
                ([first], counts, {}),
                ([last, first], counts, {}),
                ([first, replace(last, nodes=(2,))], counts, {}),
                ([first, replace(last, args=first.args[:1])], counts, {}),
                ([replace(first, args=first.args[:1] * 2), last], counts, {}),
                ([replace(first, nodes=(1,)), last], counts, {}),
                ([first, replace(last, region_signature="stale")], counts, {}),
                (g.sites, None, {}),
                (g.sites, {forward.return_op(KEY): 1}, {}),
                (g.sites, counts, {LAST: "missing"}),
                (g.sites, {**counts, forward.return_op(KEY): 2}, {}),
            ):
                bad = SimpleNamespace(
                    sites=sites, forward_returns=returns, record_errors=errors
                )
                with self.assertRaises(GraphUpdateRefused):
                    forward.forward_swaps(KEY, OLD, NEW, [g, bad])
            with self.assertRaises(GraphUpdateRefused):
                forward.forward_swaps(KEY, OLD.replace("0.5", "1.0"), NEW, [g])
            verify.assert_not_called()

    def test_nested_methods_and_reverse_after_splice(self):
        outer = PATH + "::Block.forward"
        old = (
            OLD
            + """
    def forward(self, x, residual):
        value = self.forward_decode(x, residual)
        return value.square().mul(0.5)
"""
        )
        new = old.replace(OLD, NEW).replace("value.square().mul(0.5)", "value.neg()")
        graph = entry()
        name = expr._name(outer, "<return>", ("value",))
        value = graph.sites[-1].kwargs["out"]
        graph.sites.append(
            _frozen_region_site(name, (4, 5), value, (replace(value[0], ptr=2048),))
        )
        graph.forward_returns[forward.return_op(outer)] = 1
        graph.forward_returns[name + ":(('square', ()), ('mul', (0.5,)))"] = 1
        keys = [KEY, outer]
        with patch.object(expr, "_verified_region", side_effect=lambda *a, **kw: a[3]):
            with self.assertRaises(GraphUpdateRefused):
                forward.source_swaps(keys[:1], old, new, [graph])
            self.assertEqual(
                forward.source_swaps(keys, old, new, [graph]), [FIRST, LAST, name]
            )
            for site, nodes in zip(graph.sites, [(6,), (7, 8, 9), (10,)]):
                site.nodes, site.replaced = nodes, True
            self.assertEqual(
                forward.source_swaps(keys, new, old, [graph]), [FIRST, LAST, name]
            )
            graph.sites[-1].nodes = (6,)
            with self.assertRaises(GraphUpdateRefused):
                forward.source_swaps(keys, new, old, [graph])

    def test_unknown_effects_and_unselected_edits_are_not_covered(self):
        for replacement in (
            "x.mul_(residual)",
            "x.mul(residual).normal_()",
            "x.add(residual, alpha=2)",
            "residual.mul(x)",
            "x.mul(self.scale)",
            "x.mul(residual).add(1e999)",
            "x.mul(residual).add(True)",
            "x.mul(residual)" + ".abs()" * 6,
            "self.all_reduce(x, residual)",
            "x.mul(residual)\n        self.other(mid)",
        ):
            with (
                self.subTest(replacement=replacement),
                self.assertRaises(GraphUpdateRefused),
            ):
                forward.forward_swaps(
                    KEY,
                    OLD,
                    NEW.replace("x.addcmul(x, residual)", replacement),
                    [entry()],
                )
        for new in (
            NEW + "\nraise AssertionError()\n",
            NEW.replace("x, residual):", "x, residual=None):"),
        ):
            with self.assertRaises(GraphUpdateRefused):
                forward.forward_swaps(KEY, OLD, new, [entry()])
        for path in ("srt/utils/a.py", "srt/models/../a.py", "srt/speculative//a.py"):
            self.assertFalse(forward.return_candidate(KEY.replace(PATH, path)))

    def test_legacy_pointwise_chain_unchanged(self):
        fn = ast.parse("def op(x, y): return (x - y).neg().abs()").body[0]
        self.assertEqual(forward_region.pointwise_chain(fn), ("sub", "neg", "abs"))


if __name__ == "__main__":
    unittest.main()
