"""Factory equivalence and reversible replacement of a full-decode FA instance."""

import gc
import sys
import unittest
import weakref
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import msgspec
import torch

from sglang.srt.live_update.backend_reuse import FACTORY, REFRESH, equivalent_factory
from sglang.srt.live_update.cuda_graph import rank
from sglang.srt.live_update.cuda_graph.planner import plan_graph_update
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphInventory,
    GraphPlan,
    GraphRollbackError,
    GraphUpdateRefused,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep
from sglang.srt.live_update.plan import FunctionPlan, Level
from sglang.srt.live_update.recorder import Stage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def tensor(ptr, rows=1):
    t = Mock(
        spec=torch.Tensor, is_cuda=True, shape=(rows,), dtype=torch.int32, device="cuda"
    )
    t.data_ptr.return_value = ptr
    t.stride.return_value = (1,)
    return t


class FlashAttentionBackend:
    __module__ = "sglang.srt.layers.attention.flashattention_backend"

    def __init__(self, runner, fa_impl_ver):
        if hasattr(runner, "attn_backend") or hasattr(
            runner, "decode_cuda_graph_runner"
        ):
            raise AssertionError("constructor received live runner")
        self.fa_impl_ver = fa_impl_ver
        self.runner_ids = runner.runner_ids
        self.use_mla = self.has_swa = self.is_encoder_decoder = False
        self.use_sliding_window_kv_pool = self.is_prefill_aware_swa = False
        self.attn_cp_size = 1
        self._kv_shard_pool = self.forward_metadata = None
        self.kv_cache_dtype = runner.kv_cache_dtype
        self.kv_cache_dtype_str = runner.kv_cache_dtype_str
        self.page_size = runner.page_size
        self.req_to_token_pool = runner.req_to_token_pool
        self.req_to_token = runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool = runner.token_to_kv_pool
        self._get_scheduler_metadata = len if fa_impl_ver == 3 else None
        self._fa_kernels = {fa_impl_ver: (min, max)}
        self.decode_num_splits = runner.model_config.splits
        self.decode_cuda_graph_metadata = {}


class DecodeRunner(NS):
    pass


class TestBackendReplacement(CustomTestCase):
    def setUp(self):
        super().setUp()
        modules = {
            FlashAttentionBackend.__module__: NS(
                FlashAttentionBackend=FlashAttentionBackend
            ),
            "sglang.srt.mem_cache.memory_pool": NS(MHATokenToKVPool=NS),
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner": NS(
                DecodeCudaGraphRunner=DecodeRunner
            ),
            "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend": NS(
                FullCudaGraphBackend=NS
            ),
        }
        self.enterContext(patch.dict(sys.modules, modules))
        self.sync = self.enterContext(patch.object(torch.cuda, "synchronize"))
        self.kv = NS(
            k_buffer=[tensor(100)],
            v_buffer=[tensor(200)],
            _kv_fused=None,
            k_data_ptrs=tensor(101),
            v_data_ptrs=tensor(102),
            data_ptrs=tensor(103),
            data_strides=tensor(104),
            k_scale_buffer=None,
            v_scale_buffer=None,
            layer_num=1,
            layer_router=object(),
            page_size=1,
            dtype=torch.bfloat16,
        )
        req = tensor(300)
        self.runner = NS(
            device="cuda",
            is_draft_worker=False,
            sliding_window_size=None,
            model_config=NS(splits=1),
            page_size=1,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_dtype_str="auto",
            token_to_kv_pool=self.kv,
            token_to_kv_pool_allocator=object(),
            req_to_token_pool=NS(req_to_token=req),
            runner_ids=NS(
                is_translating=False,
                req_to_token=req,
                bind_and_verify_backends=lambda _: None,
            ),
            prefill_attention_backend_str="fa3",
            decode_attention_backend_str="fa3",
            prefill_cuda_graph_runner=None,
        )
        backend = self.runner.attn_backend = FlashAttentionBackend(self.runner, 3)
        backend.prefill_attention_backend_str = backend.decode_attention_backend_str = (
            "fa3"
        )
        backend._sched_meta_buf = tensor(400, 8)
        backend.forward_metadata = object()
        self.meta = backend.decode_cuda_graph_metadata
        # Distinct view objects over the same graph-bound allocations.
        views = dict(cu_seqlens_q=(2, 2), cu_seqlens_k=(3, 2), page_table=(4,))
        self.meta.update({k: tensor(*v) for k, v in views.items()})
        self.meta["cache_seqlens"] = tensor(1)
        self.meta[1] = NS(
            cache_seqlens_int32=tensor(1),
            scheduler_metadata=tensor(400),
            **{k: tensor(*v) for k, v in views.items()},
        )
        self.graph = Mock()
        self.graph.raw_cuda_graph_exec.return_value = 1234
        key = Mock(size=1)
        self.decode = self.runner.decode_cuda_graph_runner = DecodeRunner(
            attn_backend=backend,
            model_runner=self.runner,
            _metadata_glue=None,
            capture_forward_mode=NS(is_decode=lambda: True),
            capture_bs=[1],
            buffers=NS(
                req_pool_indices=tensor(10),
                seq_lens=tensor(11),
                out_cache_loc=tensor(12),
                positions=tensor(13),
                input_ids=tensor(14),
            ),
        )
        self.decode.backend = NS(
            _cuda_graph_runner=self.decode,
            _pool=object(),
            _graphs={key: self.graph},
            _outputs={key: object()},
            _capture_inputs={key: None},
        )
        updater = Mock()
        updater.plan.side_effect = lambda plan, **kw: plan_graph_update(
            plan=plan, inventory=GraphInventory()
        )
        updater.apply.side_effect = lambda *args, **kw: NS()
        self.step = GraphStep(updater)

    def decide(self, plan=REFRESH, **kw):
        return self.step.decide_backend(
            plan=plan, runner=self.runner, replace_instance=True, **kw
        ).action

    def replace(self):
        self.assertIs(self.decide(), GraphAction.KEEP)
        self.assertEqual(self.step.stage_rerun(REFRESH), ())
        return self.step.rebuild()

    def test_factory_guard_and_live_binding(self):
        fn = FunctionPlan(
            function=FACTORY + "::build_attention_backends",
            level=Level.MODEL_FORWARD,
            stages={Stage.BACKENDS: ()},
        )
        plan = msgspec.structs.replace(REFRESH, functions=(fn,))
        src = """def build_attention_backends(*, model_runner):
    if model_runner.device in ("cuda", "musa"):
        return 1
"""
        old = {FACTORY: src}
        new = {FACTORY: src.replace('in ("cuda", "musa")', '== "cuda"')}
        self.assertTrue(equivalent_factory(plan, new, old))
        for invalid in (
            src.replace("cuda", "cpu"),
            src.replace("if ", "allocate()\n    if "),
            src.replace("if ", "model_runner = other\n    if "),
        ):
            self.assertFalse(equivalent_factory(plan, old, {FACTORY: invalid}))
        mixed = msgspec.structs.replace(plan, kernel_paths=("kernel.cu",))
        self.assertFalse(equivalent_factory(mixed, old, new))

        module = ModuleType("sglang." + FACTORY[:-3].replace("/", "."))
        self.enterContext(patch.dict(sys.modules, {module.__name__: module}))

        def load(source, namespace):
            exec(compile(source, FACTORY, "exec", dont_inherit=True), namespace)
            return namespace["build_attention_backends"]

        factory = load(src, vars(module))
        original = factory.__code__
        target = load(new[FACTORY], {}).__code__

        def decide():
            return self.step.decide_backend(
                runner=self.runner, plan=plan, old=old, new=new
            ).action

        self.assertIs(decide(), GraphAction.KEEP)
        factory.__code__ = target
        receipt = self.step.rebuild()
        factory.__code__ = original
        self.step.undo(expected=receipt)
        self.assertIs(decide(), GraphAction.KEEP)
        factory.__code__ = target
        self.meta[1].page_table.stride.return_value = (2,)
        with self.assertRaises(GraphUpdateRefused):
            self.step.rebuild()
        self.assertFalse(self.step.pending)
        self.assertIs(decide(), GraphAction.RECAPTURE)

    def test_refresh_undo_and_retire_lifetimes(self):
        old = weakref.ref(self.runner.attn_backend)
        first = self.replace()
        candidate = weakref.ref(self.runner.attn_backend)
        self.assertIsNot(old(), candidate())
        self.assertIs(candidate(), self.decode.attn_backend)
        self.assertIs(candidate().decode_cuda_graph_metadata, self.meta)
        self.assertIs(candidate()._sched_meta_buf, old()._sched_meta_buf)
        self.assertIsNot(candidate()._fa_kernels, old()._fa_kernels)
        self.assertIsNone(candidate().forward_metadata)
        self.sync.assert_called_once_with("cuda")
        with self.assertRaises(GraphUpdateRefused):
            self.step.rebuild()
        second = self.replace()
        latest = weakref.ref(self.runner.attn_backend)
        with self.assertRaises(GraphUpdateRefused):
            self.step.undo(expected=first)
        self.assertEqual(self.step.retire(keep=1), 1)
        gc.collect()
        self.assertIsNone(old())
        self.step.undo(expected=second)
        gc.collect()
        self.assertIsNone(latest())
        self.assertIs(self.runner.attn_backend, candidate())
        self.assertIs(self.decode.attn_backend, candidate())
        self.assertFalse(self.step.pending)
        self.assertFalse(self.step._backend_replacements)

    def test_reject_unsupported_and_unknown_owners(self):
        self.assertIs(self.step.decide(plan=REFRESH).action, GraphAction.RECAPTURE)
        self.assertIs(self.decide(old={}, new={}), GraphAction.RECAPTURE)
        self.assertIs(
            self.decide(msgspec.structs.replace(REFRESH, kernel_paths=("x",))),
            GraphAction.RECAPTURE,
        )
        for obj, field, change in (
            (self.runner, "is_draft_worker", True),
            (self.runner.model_config, "splits", 2),
            (self.runner, "prefill_cuda_graph_runner", object()),
            (self.runner.attn_backend, "unknown_workspace", tensor(123)),
            (self.decode, "_metadata_glue", object()),
            (self.decode, "attn_backend", object()),
            (self.kv, "v_buffer", []),
            (self.meta[1], "scheduler_metadata", tensor(901)),
            (self.meta[1], "page_table", tensor(4, 2)),
            (self.decode.backend, "_graphs", {}),
        ):
            with (
                self.subTest(field=field),
                patch.object(obj, field, change, create=True),
            ):
                self.assertIs(self.decide(), GraphAction.RECAPTURE)
        self.assertEqual(self.step.stage_rerun(REFRESH), REFRESH.rerun)

    def test_recheck_every_owner_before_publication(self):
        old = self.runner.attn_backend
        for obj, field, change in (
            (self.kv, "k_buffer", [tensor(100)]),
            (self.kv, "data_ptrs", tensor(103)),
            (self.runner, "token_to_kv_pool_allocator", object()),
            (self.decode.buffers, "seq_lens", tensor(11)),
            (self.meta[1], "page_table", tensor(4)),
            (old, "_sched_meta_buf", tensor(400, 8)),
            (old, "_fa_kernels", {3: (len, max)}),
            (self.graph, "raw_cuda_graph_exec", lambda: 4321),
        ):
            with self.subTest(field=field):
                self.assertIs(self.decide(), GraphAction.KEEP)
                with (
                    patch.object(obj, field, change),
                    self.assertRaises(GraphUpdateRefused),
                ):
                    self.step.rebuild()
                self.assertIs(self.step.graph_plan.action, GraphAction.RECAPTURE)
                self.assertIs(self.runner.attn_backend, old)
                self.assertIs(self.decode.attn_backend, old)
                self.assertFalse(self.step.pending)

    def test_peer_veto_and_compensation(self):
        old = self.runner.attn_backend
        self.assertIs(self.decide(), GraphAction.KEEP)
        candidate = weakref.ref(self.step._backend_reuse[1].candidate)
        self.step.agree([GraphPlan(action=GraphAction.RECAPTURE)])
        self.assertIsNone(candidate())
        self.assertIs(self.decide(), GraphAction.KEEP)
        votes = iter([[None, "peer failed"], [None, None]])
        with self.assertRaisesRegex(RuntimeError, "commit undone"):
            rank.agree_apply_results(
                self.step, self.step.rebuild, gather=lambda _: next(votes)
            )
        self.assertIs(self.runner.attn_backend, old)
        self.assertIs(self.decode.attn_backend, old)
        self.assertFalse(self.step.pending)

    def test_failed_apply_never_publishes(self):
        old = self.runner.attn_backend
        self.assertIs(self.decide(), GraphAction.KEEP)
        self.step.updater.apply.side_effect = RuntimeError("apply")
        with self.assertRaisesRegex(RuntimeError, "apply"):
            self.step.rebuild()
        self.assertIs(self.runner.attn_backend, old)
        self.assertIs(self.decode.attn_backend, old)
        self.assertFalse(self.step.pending)
        self.assertIsNone(self.step._backend_reuse)

    def test_partial_publication_compensated(self):
        old = self.runner.attn_backend
        self.assertIs(self.decide(), GraphAction.KEEP)

        def fail_after_store(decode, name, value):
            vars(decode)[name] = value
            raise RuntimeError("second binding")

        with patch.object(DecodeRunner, "__setattr__", fail_after_store):
            with self.assertRaisesRegex(RuntimeError, "second binding"):
                self.step.rebuild()
        self.assertIs(self.runner.attn_backend, old)
        self.assertIs(self.decode.attn_backend, old)
        self.assertFalse(self.step.pending)
        self.assertIs(self.step.graph_plan.action, GraphAction.RECAPTURE)

    def test_fa4_no_scheduler_and_retire_drift(self):
        fa = self.runner.attn_backend
        for obj in (self.runner, fa):
            obj.prefill_attention_backend_str = obj.decode_attention_backend_str = "fa4"
        fa.fa_impl_ver = 4
        fa._fa_kernels = {4: (min, max)}
        fa._get_scheduler_metadata = fa._sched_meta_buf = None
        self.meta[1].scheduler_metadata = None
        self.replace()
        self.assertIsNot(self.runner.attn_backend, fa)
        self.graph.raw_cuda_graph_exec.return_value = 0
        with self.assertRaises(GraphRollbackError):
            self.step.retire()
        self.assertIs(self.step.graph_plan.action, GraphAction.RECAPTURE)
        self.assertEqual(self.step.pending, 1)
        self.step.updater.retire.assert_not_called()

    def test_rollback_drift_pins_owners_and_blocks_retire(self):
        old = weakref.ref(self.runner.attn_backend)
        receipt = self.replace()
        self.kv.k_buffer[0].data_ptr.return_value = 777
        with self.assertRaises(GraphRollbackError):
            self.step.undo(expected=receipt)
        self.assertIs(self.step.graph_plan.action, GraphAction.RECAPTURE)
        with self.assertRaises(GraphRollbackError):
            self.step.retire()
        self.assertTrue(self.step.pending)
        self.assertIsNotNone(old())
        self.assertIsNot(self.runner.attn_backend, old())
        self.assertIs(self.decide(), GraphAction.RECAPTURE)


if __name__ == "__main__":
    unittest.main()
