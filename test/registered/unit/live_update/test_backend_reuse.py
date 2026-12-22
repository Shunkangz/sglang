"""Factory equivalence must never authorize a backend or allocation change."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import torch

from sglang.srt.live_update import backend_reuse as reuse
from sglang.srt.live_update.graph_lifecycle import GraphCohort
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
        for edit in ('if model_runner.device == "cuda":', "unused = 17\n    " + GUARD):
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

    def test_pin_identity_layout_and_retirement(self):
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
        cohort = GraphCohort("c", "epoch", 0, None)
        cohort.backend_leases["r"] = lease
        cohort.drop_receipt_pins(["r"])
        self.assertFalse(cohort.backend_leases)
