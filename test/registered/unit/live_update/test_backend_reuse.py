"""Factory equivalence must never authorize a backend or allocation change."""

import sys
from pathlib import Path
from types import CodeType, FunctionType, ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch

from sglang.srt.live_update import backend_reuse as reuse
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphPlan,
    GraphRollbackError,
    GraphUpdateRefused,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan
from sglang.srt.live_update.recorder import Stage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

SRC = (Path(reuse.__file__).parents[2] / reuse.FACTORY).read_text()
GUARD = 'if model_runner.device in ("cuda", "musa"):'
PLAN = Plan(
    level=Level.MODEL_FORWARD,
    rerun=(Stage.BACKENDS, Stage.GRAPHS),
    functions=(
        FunctionPlan(
            function=reuse.FACTORY + "::build_attention_backends",
            level=Level.MODEL_FORWARD,
            stages={Stage.BACKENDS: ()},
        ),
    ),
)


class TestBackendReuse(CustomTestCase):
    def test_factory_contract_in_both_directions(self):
        self.assertEqual(SRC.count(GUARD), 1)
        before = {reuse.FACTORY: SRC}
        for edit in (
            'if model_runner.device == "cuda":',
            'if model_runner.device != "musa":',
        ):
            after = {reuse.FACTORY: SRC.replace(GUARD, edit)}
            self.assertTrue(reuse.equivalent_factory(PLAN, before, after))
            self.assertTrue(reuse.equivalent_factory(PLAN, after, before))
            self.assertFalse(
                reuse.equivalent_factory(PLAN, before, {**after, "x": "y"})
            )
            mixed = msgspec.structs.replace(PLAN, kernel_paths=("kernel.cu",))
            self.assertFalse(reuse.equivalent_factory(mixed, before, after))
            for plan in (
                msgspec.structs.replace(PLAN, level=Level.WEIGHT),
                msgspec.structs.replace(PLAN, rerun=(Stage.BACKENDS,)),
                msgspec.structs.replace(PLAN, stale=("unresolved",)),
                msgspec.structs.replace(
                    PLAN,
                    functions=(
                        msgspec.structs.replace(
                            PLAN.functions[0],
                            stages={Stage.BACKENDS: (), Stage.GRAPHS: ()},
                        ),
                    ),
                ),
            ):
                self.assertFalse(reuse.equivalent_factory(plan, before, after))
        for edit in (
            'if model_runner.device == "musa":',
            "unused = 17\n    " + GUARD,
            "if (",
            "model_runner = 17\n    " + GUARD,
            "work = allocate()\n    " + GUARD,
            "model_runner.cache = 1\n    " + GUARD,
            "if model_runner.device in (choose(),):",
            "tmp = 2\n    print(tmp)\n    " + GUARD,
        ):
            self.assertFalse(
                reuse.equivalent_factory(
                    PLAN, before, {reuse.FACTORY: SRC.replace(GUARD, edit)}
                )
            )

    def runner(self):
        backend = type(
            "FlashAttentionBackend",
            (),
            {"__module__": "sglang.srt.layers.attention.flashattention_backend"},
        )()
        runner = SimpleNamespace(
            attn_backend=backend,
            device="cuda",
            is_draft_worker=False,
            decode_cuda_graph_runner=object(),
        )
        backend.use_mla = backend.has_swa = False
        backend.req_to_token_pool = runner.req_to_token_pool = SimpleNamespace()
        backend.token_to_kv_pool = runner.token_to_kv_pool = object()
        buf = Mock(
            spec=torch.Tensor,
            is_cuda=True,
            shape=(2, 4),
            dtype=torch.int32,
            device="cuda",
        )
        buf.data_ptr.return_value = 1024
        buf.stride.return_value = (4, 1)
        backend.req_to_token = runner.req_to_token_pool.req_to_token = buf
        meta = backend.decode_cuda_graph_metadata = dict.fromkeys(
            ("cache_seqlens", "cu_seqlens_q", "cu_seqlens_k", "page_table"), buf
        )
        meta[1] = SimpleNamespace(
            cache_seqlens_int32=buf, cu_seqlens_q=buf, cu_seqlens_k=buf, page_table=buf
        )
        return runner, backend, meta, buf

    def test_pin_identity_layout(self):
        runner, backend, meta, buf = self.runner()
        lease = reuse.BackendLease.capture(runner)
        self.assertTrue(lease.matches(runner))
        meta[1].page_table = None
        self.assertFalse(lease.matches(runner))
        meta[1].page_table = buf
        buf.stride.return_value = (1, 2)
        self.assertFalse(lease.matches(runner))
        buf.stride.return_value = (4, 1)
        self.assertTrue(lease.matches(runner))
        buf.data_ptr.return_value = 2048
        self.assertFalse(lease.matches(runner))
        buf.data_ptr.return_value = 1024
        backend.decode_cuda_graph_metadata = dict(meta)
        self.assertFalse(lease.matches(runner))
        backend.decode_cuda_graph_metadata = meta
        runner.token_to_kv_pool = object()
        self.assertFalse(lease.matches(runner))

    def test_factory_vote_and_receipt(self):
        runner, backend, meta, buf = self.runner()
        module = ModuleType("sglang." + reuse.FACTORY[:-3].replace("/", "."))
        after = SRC.replace(GUARD, 'if model_runner.device == "cuda":')

        def factory(source):
            return next(
                c
                for c in compile(
                    source, "factory.py", "exec", dont_inherit=True
                ).co_consts
                if isinstance(c, CodeType) and c.co_name == "build_attention_backends"
            )

        old, new = factory(SRC), factory(after)
        fn = module.build_attention_backends = FunctionType(old, vars(module))
        step = GraphStep()
        step.updater.apply = Mock(side_effect=lambda *a, **kw: SimpleNamespace())
        step.updater.undo = Mock()
        step.updater.retire = Mock()

        def decide():
            return step.decide_backend(
                runner=runner,
                plan=PLAN,
                old={reuse.FACTORY: SRC},
                new={reuse.FACTORY: after},
            ).action

        with patch.dict(sys.modules, {module.__name__: module}):
            self.assertIs(step.decide(plan=PLAN).action, GraphAction.RECAPTURE)
            self.assertIs(decide(), GraphAction.KEEP)
            step.agree([GraphPlan(action=GraphAction.RECAPTURE)])
            self.assertEqual(step.stage_rerun(PLAN), PLAN.rerun)
            backend.use_mla = True
            self.assertIs(decide(), GraphAction.RECAPTURE)
            backend.use_mla = False
            self.assertIs(decide(), GraphAction.KEEP)
            self.assertEqual(step.stage_rerun(PLAN), ())
            fn.__code__ = new
            meta[1].page_table = None
            with self.assertRaises(GraphUpdateRefused):
                step.rebuild()
            self.assertIs(step.graph_plan.action, GraphAction.RECAPTURE)
            self.assertFalse(step.pending)
            meta[1].page_table = buf
            self.assertIs(decide(), GraphAction.RECAPTURE)  # stale source
            for mode in ("undo", "retire", "drift"):
                fn.__code__ = old
                self.assertIs(decide(), GraphAction.KEEP)
                fn.__code__ = new
                receipt = step.rebuild()
                self.assertEqual(step.stage_rerun(PLAN), ())
                with self.assertRaises(GraphUpdateRefused):
                    step.rebuild()
                if mode == "retire":
                    self.assertEqual(step.retire(), 1)
                else:
                    fn.__code__ = old
                    if mode == "drift":
                        buf.data_ptr.return_value = 2048
                        with self.assertRaises(GraphRollbackError):
                            step.undo(expected=receipt)
                        self.assertIs(step.graph_plan.action, GraphAction.RECAPTURE)
                    else:
                        step.undo(expected=receipt)
                self.assertFalse(step._restore_bindings)
