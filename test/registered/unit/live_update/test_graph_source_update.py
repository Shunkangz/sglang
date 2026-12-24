"""Regression checks for source coverage, publication and rollback."""

import sys
import unittest
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.srt.live_update import backend_reuse
from sglang.srt.live_update.cuda_graph import (
    driver,
    forward,
    jit_provider,
    operator_discovery,
    source_update,
)
from sglang.srt.live_update.cuda_graph.quantized_domain import InputDomain, TensorDomain
from sglang.srt.live_update.cuda_graph.recording import TensorMeta
from sglang.srt.live_update.cuda_graph.region_record import _frozen_region_site
from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused
from sglang.srt.live_update.plan import FileChange, FunctionPlan, Level, Plan
from sglang.srt.live_update.recorder import Stage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

OLD = "def run(x): return x.neg().abs()\n"


class TestGraphSourceUpdate(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.modules = [ModuleType(f"sglang.{name}") for name in ("a", "b")]
        self.enterContext(
            patch.dict(sys.modules, {m.__name__: m for m in self.modules})
        )
        self.changes, self.ops = [], []
        self.entry = SimpleNamespace(
            template=1, stale="", sites=[], record_errors={}, observed_operators={}
        )
        self.step = Mock()
        self.step.updater.registry.entries.return_value = [self.entry]
        nodes = []
        for module, path in zip(self.modules, ("a.py", "b.py")):
            module.__file__ = "/pkg/" + path
            src = OLD + OLD.replace("run", "other") if path == "a.py" else OLD
            exec(compile(src, module.__file__, "exec", dont_inherit=True), vars(module))
            self.ops.extend(
                operator_discovery.DiscoveredModule.scan(module, src).operators
            )
            self.changes.append(
                FileChange(path=path, old=src, new=src.replace(".abs()", ""))
            )
        for i, op in enumerate(self.ops):
            x = TensorMeta(256, (8,), (1,), torch.float32, 0)
            chain = (2 * i + 1, 2 * i + 2)
            nodes.extend(SimpleNamespace(node=n, func=42, launch=n) for n in chain)
            self.entry.sites.append(
                _frozen_region_site(op.key, chain, (x,), (replace(x, ptr=512),))
            )
            self.entry.observed_operators[op.key] = op.observation()
        self.enterContext(patch.object(driver, "kernel_nodes", return_value=nodes))
        self.probe = self.enterContext(
            patch.object(operator_discovery, "prepare_operator")
        )

    def prepare(self):
        functions = tuple(
            FunctionPlan(
                function=op.key, level=Level.MODEL_FORWARD, stages={Stage.GRAPHS: ()}
            )
            for op in self.ops
        )
        plan = Plan(
            level=Level.MODEL_FORWARD, rerun=(Stage.GRAPHS,), functions=functions
        )
        # Stop at the transaction boundary; use the real binding callbacks.
        with patch.object(source_update, "OperatorTransaction") as transaction:
            source_update.prepare_changes(self.step, plan, self.changes)
        return transaction.call_args.kwargs

    def test_probe_is_not_a_live_source_call(self):
        alias = self.modules[0].run
        original = alias.__code__
        tx = self.prepare()
        reference = self.probe.call_args_list[0].kwargs["region_reference"]
        self.assertFalse(reference.__code__.co_filename.startswith("/pkg/"))
        self.assertIs(alias.__code__, original)
        tx["activate"]()
        self.assertEqual(alias.__code__.co_filename, "/pkg/a.py")
        self.assertEqual(alias(torch.tensor(2)).item(), -2)
        tx["restore"]()
        self.assertIs(alias.__code__, original)

    def test_stale_second_graph_mapping_compensates_first_file(self):
        original = self.modules[0].run.__code__
        observed = self.entry.observed_operators
        tx = self.prepare()
        self.entry.sites[-1].nodes = tuple(reversed(self.entry.sites[-1].nodes))
        with self.assertRaisesRegex(GraphUpdateRefused, "graph changed"):
            tx["activate"]()
        self.assertIs(self.modules[0].run.__code__, original)
        self.assertIs(self.entry.observed_operators, observed)

    def test_validate_all_layouts_before_first_probe(self):
        last = self.entry.sites[1]
        last.kwargs["out"] = (replace(last.args[0], ptr=512, shape=(4,)),)
        with self.assertRaisesRegex(GraphUpdateRefused, "layout"):
            self.prepare()
        self.probe.assert_not_called()

    def test_uncovered_edit_refused_before_probe(self):
        change = self.changes[0]
        self.changes[0] = FileChange(
            path=change.path, old=change.old, new=change.new + "side_effect()\n"
        )
        with self.assertRaises(GraphUpdateRefused):
            self.prepare()
        self.probe.assert_not_called()

    def test_jit_revalidates_cached_kernel_and_drops_failed_generation(self):
        provider = jit_provider.JITProvider([jit_provider.JITVariant("neg", torch.neg)])
        choice = SimpleNamespace(
            name="neg", kernel=jit_provider.JITKernel(torch.neg, (object(),))
        )
        with (
            patch.object(provider, "_tune", return_value=choice) as tune,
            patch.object(jit_provider, "prepare_operator") as verify,
        ):
            verify.return_value = SimpleNamespace(owners={})
            provider.prepare(self.ops[0], [self.entry], revision="a")
            verify.side_effect = GraphUpdateRefused("stale")
            with self.assertRaises(GraphUpdateRefused):
                provider.prepare(self.ops[0], [self.entry], revision="a")
            verify.side_effect = None
            provider.prepare(self.ops[0], [self.entry], revision="a")
        self.assertEqual(tune.call_count, 2)
        self.assertEqual(verify.call_count, 3)


class TestGraphContracts(CustomTestCase):
    def test_forward_rejects_unselected_method_edit(self):
        old = """class Block:
    def forward(self, x): return x.abs()
    def forward_decode(self, x): return x.neg()
    def helper(self, x): return x
"""
        keys = [f"srt/models/a.py::Block.{m}" for m in ("forward", "forward_decode")]
        new = old.replace("abs()", "neg()").replace("return x\n", "return x.exp()\n")
        with self.assertRaisesRegex(GraphUpdateRefused, "uncovered"):
            forward.source_swaps(keys, old, new, [])

    def test_quantized_rows_require_matching_scales(self):
        weight = TensorDomain((4, 8), torch.int8, "quantized")
        scale = TensorDomain((4,), torch.float32, "scale", scale_for=0)
        _, values = InputDomain((weight, scale)).sample("cpu", 1)
        self.assertTrue((values > 0).all())
        with self.assertRaises(ValueError):
            InputDomain((weight, replace(scale, shape=(8,))))

    def test_failed_second_store_restores_both_owners(self):
        class Decode:
            def __setattr__(self, name, value):
                vars(self)[name] = value
                raise RuntimeError("second store")

        old = SimpleNamespace(req_to_token=SimpleNamespace(device="cuda"))
        decode = Decode()
        vars(decode)["attn_backend"] = old
        runner = SimpleNamespace(attn_backend=old, decode_cuda_graph_runner=decode)
        lease = backend_reuse.BackendLease((old,), ())
        update = backend_reuse.BackendReplacement(runner, lease, object(), None)
        with (
            patch.object(backend_reuse, "_decode_lease", return_value=lease),
            patch.object(torch.cuda, "synchronize"),
            self.assertRaisesRegex(RuntimeError, "second store"),
        ):
            update.activate()
        self.assertIs(runner.attn_backend, old)
        self.assertIs(decode.attn_backend, old)


if __name__ == "__main__":
    unittest.main()
