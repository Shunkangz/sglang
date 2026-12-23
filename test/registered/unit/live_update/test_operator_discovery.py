"""CPU regression tests for source, launcher and template generation checks."""

import ast
import sys
from dataclasses import replace
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.live_update.cuda_graph import operator_discovery as discovery
from sglang.srt.live_update.cuda_graph import operator_mapping as mapping
from sglang.srt.live_update.cuda_graph import rank, source_update
from sglang.srt.live_update.cuda_graph.operators import TensorRegion
from sglang.srt.live_update.cuda_graph.pointwise import expression
from sglang.srt.live_update.cuda_graph.recording import TensorMeta
from sglang.srt.live_update.cuda_graph.spec import GraphAction, GraphUpdateRefused
from sglang.srt.live_update.cuda_graph.step import GraphStep
from sglang.srt.live_update.cuda_graph.triton_capture import TritonCapture
from sglang.srt.live_update.plan import FileChange, FunctionPlan, Level, Plan
from sglang.srt.live_update.recorder import Stage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

SRC = """\
def a(x): return x.neg().abs()
def b(x, y): return x.mul(y)
def mut(x): return x.neg_()
def optional(x, n=1): return x.abs()
def external(x): return unknown(x)
def indirect(x): return x.neg().view(-1)
"""
NEW = SRC.replace("x.neg().abs()", "x.neg()")


class TestOperatorDiscovery(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.module = ModuleType("sglang.example")
        exec(compile(SRC, "example.py", "exec", dont_inherit=True), vars(self.module))
        self.discovered = discovery.DiscoveredModule.scan(self.module, SRC)
        self.op, other = self.discovered.operators
        self.assertEqual((self.op.key, other.key), ("example.py::a", "example.py::b"))
        x = TensorMeta(256, (8,), (1,), torch.float32, 0)
        site = SimpleNamespace(
            op=self.op.key,
            args=(x,),
            kwargs={"out": (replace(x, ptr=512),)},
            nodes=(13, 11),
            region_signature="dense",
        )
        self.entry = SimpleNamespace(
            template=7,
            stale="",
            sites=[site],
            record_errors={},
            observed_operators={self.op.key: self.op.observation()},
        )
        self.nodes = [SimpleNamespace(node=n, func=42, launch=n) for n in (11, 12, 13)]
        scan = patch.object(mapping.driver, "kernel_nodes", return_value=self.nodes)
        scan.start()
        self.addCleanup(scan.stop)
        self.registry = Mock()
        self.registry.entries.return_value = [self.entry]
        level = Level.MODEL_FORWARD
        self.plan = Plan(
            level=level,
            rerun=(Stage.GRAPHS,),
            functions=(
                FunctionPlan(
                    function=self.op.key, level=level, stages={Stage.GRAPHS: ()}
                ),
            ),
        )

    def test_exact_sites_not_symbol_order(self):
        calls = mapping.map_operators([self.op], [self.entry])[self.op.key]
        self.assertEqual(calls[0].launches, ((13, 42, 13), (11, 42, 11)))
        self.entry.sites.append(SimpleNamespace(op="other", nodes=(11,)))
        with self.assertRaisesRegex(GraphUpdateRefused, "overlapping"):
            mapping.map_operators([self.op], [self.entry])
        self.entry.sites.pop()
        self.nodes.pop()
        with self.assertRaisesRegex(GraphUpdateRefused, "missing"):
            mapping.map_operators([self.op], [self.entry])

    def test_missing_observer_or_stale_generation(self):
        unobserved = SimpleNamespace(
            template=8, stale="", sites=[], observed_operators={}
        )
        with self.assertRaisesRegex(GraphUpdateRefused, "incomplete"):
            mapping.map_operators([self.op], [self.entry, unobserved])
        self.module.a.__code__ = self.module.mut.__code__
        with self.assertRaisesRegex(GraphUpdateRefused, "incomplete"):
            mapping.map_operators([self.op], [self.entry])
        self.assertNotIn(
            self.op, discovery.DiscoveredModule.scan(self.module, SRC).operators
        )

    def test_legacy_capture_does_not_prove_plain_tensors(self):
        self.entry.observed_operators[self.op.key] = self.op.observation()[:3]
        with self.assertRaisesRegex(GraphUpdateRefused, "incomplete"):
            mapping.map_operators([self.op], [self.entry])

    def test_triton_source_across_launch_configs_and_missing_observer(self):
        capture = self.entry.triton = TritonCapture()
        jit = SimpleNamespace(fn=self.module.a)
        compiled = SimpleNamespace(function=42)
        for _ in self.nodes:
            capture.record(jit, compiled, (), {})
        calls = mapping.map_triton_source(jit.fn, [self.entry])
        self.assertEqual([c.launch for c in calls], [11, 12, 13])
        foreign = SimpleNamespace(template=8, stale="", triton=TritonCapture())
        with self.assertRaisesRegex(GraphUpdateRefused, "unobserved"):
            mapping.map_triton_source(jit.fn, [self.entry, foreign])
        self.nodes.pop()
        with self.assertRaisesRegex(GraphUpdateRefused, "incomplete"):
            mapping.map_triton_source(jit.fn, [self.entry])
        capture.record(SimpleNamespace(fn=self.module.b), compiled, (), {})
        with self.assertRaisesRegex(GraphUpdateRefused, "ambiguous"):
            mapping.map_triton_source(jit.fn, [self.entry])

    def test_probe_is_not_a_live_source_call(self):
        # The recorder attributes calls by package-relative filename and
        # qualified name. A canary must not look like an eager invocation.
        self.module.__file__ = "/pkg/example.py"
        original = self.module.a.__code__
        with patch.object(discovery, "prepare_operator") as probe:
            _, activate, restore = self.discovered.prepare(
                self.plan, NEW, self.registry
            )
        reference = probe.call_args.kwargs["region_reference"]
        self.assertFalse(reference.__code__.co_filename.startswith("/pkg/"))
        self.assertEqual(reference(torch.tensor(2.0)).item(), -2.0)
        self.assertIs(self.module.a.__code__, original)
        activate()
        try:
            live = self.module.a.__code__
            self.assertEqual(live.co_filename, self.module.__file__)
            self.assertEqual(live.co_qualname, "a")
            self.assertIsNot(live, reference.__code__)
            self.assertEqual(self.module.a(torch.tensor(2.0)).item(), -2.0)
        finally:
            restore()
        self.assertIs(self.module.a.__code__, original)

    def test_validate_all_layouts_before_first_probe(self):
        plan = Plan(
            level=self.plan.level,
            rerun=self.plan.rerun,
            functions=tuple(
                FunctionPlan(
                    function=op.key, level=self.plan.level, stages={Stage.GRAPHS: ()}
                )
                for op in self.discovered.operators
            ),
        )
        calls = {
            "example.py::a": (SimpleNamespace(launches=(1, 2), layout=(1, 1)),),
            "example.py::b": (SimpleNamespace(launches=(3,), layout=(1, 2)),),
        }
        with (
            patch.object(discovery, "map_operators", return_value=calls),
            patch.object(discovery, "prepare_operator") as probe,
            self.assertRaisesRegex(GraphUpdateRefused, "layout"),
        ):
            self.discovered.prepare(
                plan, NEW.replace("x.mul(y)", "x.add(y)"), self.registry
            )
        probe.assert_not_called()

    def test_refuse_before_probe(self):
        for text in (
            SRC,
            NEW + "side_effect()\n",
            NEW.replace("x.mul(y)", "x.sub(y)"),
            NEW.replace("x.neg()", "x.abs_()"),
            NEW.replace("a(x)", "a(x=1)"),
            NEW.replace("x.neg()", "external(x)"),
            NEW.replace("x.neg()", "x"),
            NEW.replace("x.neg()", "x / 0"),
            NEW.replace("x.neg()", "x + True"),
            NEW.replace("x.neg()", "x + 1e99"),
            NEW.replace("x.neg()", "x + x.abs()"),
            NEW.replace("x.neg()", "x.abs("),
        ):
            with (
                self.subTest(text=text),
                patch.object(discovery, "prepare_operator") as probe,
            ):
                with self.assertRaises(GraphUpdateRefused):
                    self.discovered.prepare(self.plan, text, self.registry)
                probe.assert_not_called()

    def test_eager_reference_and_alias_compensation(self):
        alias = self.module.a
        x = torch.tensor([2.0, -3.0])
        with patch.object(discovery, "prepare_operator") as probe:
            _, activate, restore = self.discovered.prepare(
                self.plan, NEW, self.registry
            )
        y = torch.empty_like(x)
        probe.call_args.args[1](x, out=(y,))
        self.assertTrue(torch.equal(y, probe.call_args.kwargs["region_reference"](x)))
        self.assertTrue(torch.equal(alias(x), x.abs()))
        self.nodes[0].func = 99
        with self.assertRaisesRegex(GraphUpdateRefused, "graph changed"):
            activate()
        self.nodes[0].func = 42
        activate()
        self.assertTrue(torch.equal(alias(x), -x))
        restore()
        self.assertTrue(torch.equal(alias(x), x.abs()))
        self.module.a = self.module.b
        with self.assertRaisesRegex(GraphUpdateRefused, "binding"):
            activate()

    def test_straight_line_accumulator(self):
        x = torch.tensor([2.0, -3.0])
        y = torch.tensor([0.5, 0.25])
        expected = (x.sigmoid() * x + y).mul(0.25)
        for body in (
            "gate = x.sigmoid(); mid = gate * x; return (mid + y).mul(0.25)",
            "return x.sigmoid().mul(x).add(y) * 0.25",
        ):
            fn = ast.parse("def a(x,y): " + body).body[0]
            candidate = expression(fn)
            out = torch.empty_like(x)
            candidate.launch(x, y, out=(out,))
            self.assertTrue(torch.equal(out, expected))
        for body in (
            "tmp=x.neg(); return x.abs()",
            "x=y; return x.abs()",
            "return x.mul_(y)",
        ):
            self.assertIsNone(expression(ast.parse("def a(x,y): " + body).body[0]))

    def test_module_discovery_no_alias_or_import(self):
        module = ModuleType("sglang.srt.models.example")
        exec(compile(SRC, "example.py", "exec", dont_inherit=True), vars(module))
        module.alias = module.a
        module.foreign = self.module.a
        module.__getattr__ = Mock(side_effect=AssertionError("lazy import"))
        with patch.dict(sys.modules, {module.__name__: module}):
            ops = [
                op
                for op in discovery.loaded_operators()
                if op.fn.__globals__ is vars(module)
            ]
        self.assertEqual([op.fn for op in ops], [module.a, module.b])
        module.__getattr__.assert_not_called()

    def test_mixed_types_and_closure_identity(self):
        token = object()

        def op(x, indices):
            return token

        region = TensorRegion("indexed", op)
        site = self.entry.sites[0]
        site.op = region.key
        site.args += (replace(site.args[0], dtype=torch.int32, ptr=768),)
        self.entry.observed_operators = {region.key: region.observation()}
        calls = mapping.map_operators([region], [self.entry])
        self.assertEqual(calls[region.key][0].nodes, (13, 11))
        token = object()
        with self.assertRaisesRegex(GraphUpdateRefused, "closure"):
            mapping.map_operators([region], [self.entry])

    def test_source_vote_rejects_unaccounted_file(self):
        change = FileChange(path="example.py", old=SRC, new=NEW)
        step = GraphStep()
        self.assertIsNone(
            source_update.apply_changes(
                step, self.plan, [change, change], gather=rank.gather
            )
        )
        self.assertIs(step.graph_plan.action, GraphAction.RECAPTURE)
        self.assertFalse(step.pending)

    def test_bound_region_only_for_observed_static_values(self):
        def launch(module, x, *rest, out=None):
            return module(x, *rest, out=out)

        op = TensorRegion.bind("partial", partial(launch, self.module))
        sample = dict(module=self.module, x=object(), rest=(object(),), out=None)
        keys = op.bindings()
        self.assertEqual(
            op.inputs(sample, ("module", "x"), keys), (sample["x"], *sample["rest"])
        )
        for changed in (dict(module=object()), dict(out=object())):
            with self.assertRaises(GraphUpdateRefused):
                op.inputs(sample | changed, ("module", "x"), keys)
        with self.assertRaises(ValueError):
            TensorRegion.bind("kw", partial(launch, out=None))
        with self.assertRaises(ValueError):
            TensorRegion.bind("tensor", partial(launch, torch.zeros(1))).observation()

    def test_empty_cell_and_scalar_default(self):
        def region(x, eps=1e-6):
            return maybe(x) if x is None else x + eps

        op = TensorRegion("optional", region)
        keys = op.bindings()
        args = dict(x=object(), eps=region.__defaults__[0])
        self.assertEqual(op.inputs(args, ("x", "eps"), keys), (args["x"],))
        with self.assertRaises(GraphUpdateRefused):
            op.inputs(args | {"eps": 0.1}, ("x", "eps"), keys)
        maybe = abs
        self.assertIsNot(op.bindings()["maybe"], keys["maybe"])

    def test_second_file_failure_reverts_first_binding(self):
        other = ModuleType("sglang.other")
        exec(compile(SRC, "other.py", "exec", dont_inherit=True), vars(other))
        modules = [self.module, other]
        paths = ("example.py", "other.py")
        changes = [FileChange(path=p, old=SRC, new=NEW) for p in paths]
        plan = Plan(
            level=self.plan.level,
            rerun=self.plan.rerun,
            functions=tuple(
                FunctionPlan(
                    function=f"{p}::a", level=self.plan.level, stages={Stage.GRAPHS: ()}
                )
                for p in paths
            ),
        )
        second = discovery.DiscoveredModule.scan(other, SRC).operators[0]
        self.entry.observed_operators[second.key] = second.observation()
        self.entry.sites.append(
            SimpleNamespace(
                **(vars(self.entry.sites[0]) | dict(op=second.key, nodes=(14, 15)))
            )
        )
        self.nodes.extend(SimpleNamespace(node=n, func=42, launch=n) for n in (14, 15))
        old = self.module.a.__code__
        with (
            patch.dict(sys.modules, {m.__name__: m for m in modules}),
            patch.object(discovery, "prepare_operator"),
            patch.object(source_update, "OperatorTransaction") as transaction,
        ):
            step = SimpleNamespace(updater=SimpleNamespace(registry=self.registry))
            source_update.prepare_changes(step, plan, changes)
            other.a = other.b
            with self.assertRaisesRegex(GraphUpdateRefused, "binding"):
                transaction.call_args.kwargs["activate"]()
            self.assertIs(self.module.a.__code__, old)
            self.assertIs(self.entry.observed_operators[self.op.key][1], old)
            transaction.call_args.kwargs["restore"]()
