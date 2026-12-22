# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for end-to-end PR #57046 CUDA Graph reuse integration with LiveUpdateManager."""

from __future__ import annotations

import collections
import hashlib
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from unittest.mock import patch

import msgspec

from sglang.srt.live_update import cuda_jit_adapter as cj
from sglang.srt.live_update.cuda_graph import driver as cg_driver
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphDispatchRefused,
    GraphPlan,
    GraphRollbackError,
    GraphUpdateRefused,
)
from sglang.srt.live_update.graph_lifecycle import (
    GraphCommand,
    RankGraphState,
    enumerate_serving_graphs,
)
from sglang.srt.live_update.kernels import (
    KernelAdapter,
    KernelBuild,
    TritonKernelAdapter,
    observe_triton_compiled_kernel,
)
from sglang.srt.live_update.manager import (
    LiveUpdateManager,
    RankStep,
    RankStepReply,
    RankUpdater,
    decode_rank_step_replies,
    handle_scheduler_live_update_step,
)
from sglang.srt.live_update.plan import FileChange, Level, Plan
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@dataclass
class _FakeReceipt:
    action: GraphAction
    previous_builds: tuple[KernelBuild, ...] = ()
    retired: bool = False
    nodes: int = 16

    def summary(self) -> dict[str, Any]:
        return {"action": self.action.value, "graphs": 2, "nodes": self.nodes}


class _FakeFinalizeResult:
    def __init__(
        self,
        *,
        retired: int,
        pending: int,
        released: tuple[KernelBuild, ...] = (),
        restart_reasons: tuple[str, ...] = (),
    ) -> None:
        self.retired = retired
        self.pending = pending
        self.released = released
        self.restart_reasons = restart_reasons


class _FakeGraphStep:
    """Deterministic CPU stand-in for PR #57046's GraphStep."""

    def __init__(self, *, controller: dict[str, Any]) -> None:
        self._ctrl = controller
        self.graph_plan: Optional[GraphPlan] = None
        self.rollback_error: Optional[str] = None
        self._receipts: list[_FakeReceipt] = []
        self.events: list[str] = []

    @property
    def receipts(self) -> tuple[_FakeReceipt, ...]:
        return tuple(self._receipts)

    @property
    def pending(self) -> int:
        return len(self._receipts)

    def rollback_builds(self) -> set[KernelBuild]:
        return {b for r in self._receipts for b in r.previous_builds}

    def decide(
        self,
        *,
        plan: Plan,
        swaps: Optional[Sequence[Any]] = None,
        edits: Sequence[Any] = (),
        verified_unused_modules: Sequence[int] = (),
    ) -> GraphPlan:
        action = self._ctrl.get("next_action", GraphAction.PATCH)
        if callable(action):
            action = action(plan, swaps)
        self.graph_plan = GraphPlan(action=action, reasons=(f"fake:{action.value}",))
        self.events.append(f"decide:{action.value}")
        return self.graph_plan

    def rebuild(
        self,
        *,
        scheduler: Any = None,
        op_impls: Any = None,
        replay_checks: Any = None,
        previous_builds: Sequence[KernelBuild] = (),
    ) -> _FakeReceipt:
        fail = self._ctrl.pop("fail_next_rebuild", None)
        if fail is not None:
            self.events.append(f"rebuild_fail:{type(fail).__name__}")
            raise fail
        assert self.graph_plan is not None
        rec = _FakeReceipt(
            action=self.graph_plan.action, previous_builds=tuple(previous_builds)
        )
        self._receipts.append(rec)
        self.events.append(f"rebuild:{rec.action.value}")
        return rec

    def undo(self) -> _FakeReceipt:
        fail = self._ctrl.pop("fail_next_undo", None)
        if fail is not None:
            self.rollback_error = str(fail)
            self.events.append(f"undo_fail:{type(fail).__name__}")
            raise fail
        rec = self._receipts.pop()
        self.events.append(f"undo:{rec.action.value}")
        return rec

    def retire(self, *, keep: int = 0) -> int:
        n = max(len(self._receipts) - keep, 0)
        for r in self._receipts[:n]:
            r.retired = True
        del self._receipts[:n]
        if n:
            self.events.append(f"retire:{n}")
        return n

    def finalize(
        self,
        *,
        adapters: Sequence[KernelAdapter],
        loaded: Mapping[KernelBuild, Optional[int]],
        active: Sequence[KernelBuild],
        keep: int = 1,
        max_builds: Optional[int] = None,
        max_bytes: Optional[int] = None,
    ) -> _FakeFinalizeResult:
        retired = self.retire(keep=keep)
        pinned = set(active) | self.rollback_builds()
        released: list[KernelBuild] = []
        for kb in loaded:
            if kb.is_baseline or kb in pinned:
                continue
            for ad in adapters:
                if ad.family == kb.family:
                    released.extend(ad.release([kb]))
        self.events.append(f"finalize:keep={keep},retired={retired},released={len(released)}")
        return _FakeFinalizeResult(
            retired=retired, pending=self.pending, released=tuple(released)
        )

    def references(self) -> collections.Counter:
        return collections.Counter()


class _FakeScheduler:
    def __init__(self, *, allow_stash: bool = True) -> None:
        self.allow_stash = allow_stash
        self.current_graph_epoch = "boot"
        self.stashed: Optional[tuple[str, bytes]] = None
        self.sig = b"sig-v1"
        self.events: list[str] = []

    @property
    def stashed_graph_epoch(self) -> str:
        return self.stashed[0] if self.stashed is not None else ""

    def can_stash_cuda_graphs(self) -> bool:
        return self.allow_stash

    def check_graph_stash_ready(self, stash_op: str) -> bool:
        return True

    def evict_stashed_cuda_graphs(self) -> None:
        if self.stashed is not None:
            self.events.append(f"evict:{self.stashed[0]}")
            self.stashed = None

    def stash_cuda_graphs(self, epoch: str, baseline_sig: bytes) -> None:
        self.evict_stashed_cuda_graphs()
        self.stashed = (epoch, baseline_sig)
        self.events.append(f"stash:{epoch}")

    def restore_stashed_cuda_graphs(self, expected_epoch: str) -> bytes:
        if self.stashed is None or self.stashed[0] != expected_epoch:
            raise RuntimeError(f"epoch mismatch: expected {expected_epoch}")
        ep, sig = self.stashed
        self.stashed = None
        self.current_graph_epoch = ep
        self.events.append(f"restore:{ep}")
        return sig

    def release_cuda_graphs(self, *, evict_stash: bool = True) -> None:
        self.events.append(f"release:evict={evict_stash}")
        if evict_stash:
            self.evict_stashed_cuda_graphs()

    def is_fully_idle(self) -> bool:
        return True

    def set_live_update_gate(self, closed: bool) -> None:
        self.events.append(f"gate:{closed}")

    def flush_cache(self) -> bool:
        self.events.append("flush")
        return True

    def init_all_attention_backends(self) -> None:
        self.events.append("init_backends")

    def init_all_cuda_graphs(self) -> None:
        self.events.append("init_graphs")

    def invalidate_cuda_graph_archive(self) -> None:
        self.events.append("invalidate_archive")

    def capture_model_signature(self) -> bytes:
        return self.sig

    def verify_model_signature(self, baseline: bytes) -> None:
        if baseline != self.sig:
            raise RuntimeError("signature mismatch")
        self.events.append("verify_sig")


class _TP2GraphSupervisor:
    def __init__(self, updaters: Sequence[RankUpdater]) -> None:
        self.updaters = list(updaters)
        self.steps_seen: list[RankStep] = []
        self.restarts: list[str] = []
        self.http_rec = StageRecord(
            role=ProcessRole.HTTP, rank=0, pid=10, generation=1, coverage_complete=True
        )
        self.detok_rec = StageRecord(
            role=ProcessRole.DETOKENIZER,
            rank=0,
            pid=11,
            generation=1,
            coverage_complete=True,
        )

    def expected_processes(self) -> Sequence[tuple[ProcessRole, int, int, int]]:
        return [
            (ProcessRole.HTTP, 0, 10, 1),
            (ProcessRole.DETOKENIZER, 0, 11, 1),
            *((ProcessRole.RANK, u._rank, u._pid, u._generation) for u in self.updaters),
        ]

    def collect_records(self, *, deadline_s: float = 30.0) -> list[StageRecord]:
        return [
            self.http_rec,
            self.detok_rec,
            *(u._snapshot_fn() for u in self.updaters),
        ]

    def run_rank_step(
        self,
        *,
        tx_id: str,
        step: RankStep,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
        graph_command: Optional[GraphCommand] = None,
        deadline_s: float = 120.0,
    ) -> list[RankStepReply]:
        self.steps_seen.append(step)
        wire_req = LiveUpdateWorkerReqInput(
            tx_id=tx_id,
            step=step.value,
            old_files=dict(old_files or {}),
            files=dict(files or {}),
            plan_payload=msgspec.to_builtins(plan) if plan is not None else None,
            kernel_builds_payload=[msgspec.to_builtins(b) for b in kernel_builds],
            graph_payload=(
                msgspec.to_builtins(graph_command)
                if graph_command is not None
                else None
            ),
        )
        peers = [
            p
            for u in self.updaters[1:]
            for p in handle_scheduler_live_update_step(
                u, wire_req, tp_rank=u._rank
            ).replies
        ]
        tp0 = handle_scheduler_live_update_step(
            self.updaters[0],
            wire_req,
            tp_rank=0,
            all_gather=lambda loc: [loc, *peers],
        )
        return decode_rank_step_replies([tp0])

    def warm_restart(self, *, tree_digest: str, **kwargs: Any) -> None:
        self.restarts.append(tree_digest)


def _mf_planner(*, changes: Sequence[FileChange], **kwargs: Any) -> Plan:
    if not changes:
        return Plan(level=Level.SWAP_ONLY)
    return Plan(
        level=Level.MODEL_FORWARD,
        rerun=(Stage.GRAPHS,),
        invalidate_graph_archive=True,
    )


class TestCudaGraphIntegration(CustomTestCase):
    def _make_env(
        self,
        tmp: str,
        *,
        graph_enabled: bool = True,
        ctrl0: Optional[dict[str, Any]] = None,
        ctrl1: Optional[dict[str, Any]] = None,
    ):
        root = Path(tmp) / "pkg"
        (root / "srt").mkdir(parents=True)
        mod_fp = root / "srt" / "mod.py"
        init_src = "def fwd(x):\n    return x + 1\n"
        mod_fp.write_text(init_src)
        tree = SourceTree(str(root))

        def _make_mod() -> types.ModuleType:
            m = types.ModuleType("sglang.srt.mod")
            m.__file__ = str(mod_fp)
            exec(compile(init_src, str(mod_fp), "exec"), m.__dict__)
            return m

        mod0, mod1 = _make_mod(), _make_mod()
        mod = mod0

        c0 = ctrl0 if ctrl0 is not None else {"next_action": GraphAction.PATCH}
        c1 = ctrl1 if ctrl1 is not None else {"next_action": GraphAction.PATCH}
        s0, s1 = _FakeScheduler(), _FakeScheduler()
        gs0 = (
            RankGraphState(
                generation=1,
                step_factory=lambda _a, _r, _u: _FakeGraphStep(controller=c0),
            )
            if graph_enabled
            else None
        )
        gs1 = (
            RankGraphState(
                generation=1,
                step_factory=lambda _a, _r, _u: _FakeGraphStep(controller=c1),
            )
            if graph_enabled
            else None
        )
        u0 = RankUpdater(
            rank=0,
            pid=100,
            generation=1,
            scheduler=s0,
            snapshot_fn=lambda: StageRecord(
                role=ProcessRole.RANK,
                rank=0,
                pid=100,
                generation=1,
                coverage_complete=True,
            ),
            module_lookup_fn=lambda name: mod0 if name == "sglang.srt.mod" else None,
            graph_state=gs0,
        )
        u1 = RankUpdater(
            rank=1,
            pid=101,
            generation=1,
            scheduler=s1,
            snapshot_fn=lambda: StageRecord(
                role=ProcessRole.RANK,
                rank=1,
                pid=101,
                generation=1,
                coverage_complete=True,
            ),
            module_lookup_fn=lambda name: mod1 if name == "sglang.srt.mod" else None,
            graph_state=gs1,
        )
        sup = _TP2GraphSupervisor([u0, u1])
        mgr = LiveUpdateManager(
            source_tree=tree,
            supervisor=sup,
            plan_fn=_mf_planner,
            backend_certified=True,
            allow_live_runtime=True,
            graph_update_enabled=graph_enabled,
        )
        return mgr, tree, sup, (s0, s1), (gs0, gs1), (c0, c1), mod

    def test_prepare_polls_all_ranks_without_closing_admission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr, tree, sup, schedulers, states, _, _ = self._make_env(tmp)
            build = KernelBuild(
                family=TritonKernelAdapter.family,
                name=TritonKernelAdapter.moe_path,
                path="staged",
                digest="test",
            )
            for updater, state in zip(sup.updaters, states):
                updater._kernels = (TritonKernelAdapter(),)
                state.active.graph_step.updater = types.SimpleNamespace(
                    registry=types.SimpleNamespace(entries=lambda: [])
                )
            before = tree.digest()
            with (
                patch.object(mgr, "_build_kernels_for_plan", return_value=(build,)),
                patch.object(TritonKernelAdapter, "prepare_moe") as start,
                patch.object(
                    TritonKernelAdapter,
                    "poll_warmup",
                    side_effect=[False, True, False, False],
                ),
                patch("sglang.srt.live_update.manager.time.sleep") as delay,
            ):
                result = mgr.prepare(
                    files={"srt/mod.py": "def fwd(x):\n    return x + 2\n"},
                    base_digest=before,
                )
            self.assertTrue(result.success, result.message)
            self.assertIn("graph_warmup", result.seconds)
            delay.assert_called_once_with(0.02)
            self.assertEqual(start.call_count, 2)
            self.assertEqual(sup.steps_seen, [RankStep.GRAPH_WARMUP] * 2)
            self.assertEqual(tree.digest(), before)
            self.assertTrue(all(not s.events for s in schedulers))
            self.assertTrue(all(u._tx is None for u in sup.updaters))
            self.assertFalse(sup.updaters[0].graph_warmup_pending())
            with patch.object(TritonKernelAdapter, "warmup_pending", return_value=True):
                self.assertTrue(sup.updaters[0].graph_warmup_pending())
                reply = sup.updaters[0].handle_step(result.tx_id, RankStep.QUIESCE)
                self.assertTrue(reply.busy)
                self.assertFalse(reply.ok)
            mgr._discard_pending()

    def test_warmup_failure_falls_back_only_for_recoverable_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, sup, *_ = self._make_env(tmp)
            rank = sup.updaters[0]
            adapter = TritonKernelAdapter()
            rank._kernels = (adapter,)
            with patch.object(
                adapter,
                "poll_warmup",
                side_effect=[
                    GraphUpdateRefused("unsupported specialization"),
                    RuntimeError("CUDA illegal memory access"),
                ],
            ):
                cold = rank.handle_step("cold", RankStep.GRAPH_WARMUP)
                fatal = rank.handle_step("fatal", RankStep.GRAPH_WARMUP)
            self.assertTrue(cold.ok)
            self.assertFalse(cold.busy)
            self.assertFalse(fatal.ok)
            self.assertIn("illegal memory access", fatal.error)
            self.assertIsNone(rank._tx)

    def test_flag_off_keeps_exact_four_step_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr, tree, sup, (s0, s1), _, _, _ = self._make_env(tmp, graph_enabled=False)
            d0 = tree.digest()
            r = mgr.commit(
                base_digest=d0,
                files={"srt/mod.py": "def fwd(x):\n    return x + 2\n"},
            )
            self.assertTrue(r.success, r.message)
            self.assertEqual(r.graph_action, "")
            self.assertNotIn(RankStep.GRAPH_PREFLIGHT, sup.steps_seen)
            self.assertNotIn(RankStep.GRAPH_DECIDE, sup.steps_seen)
            self.assertNotIn(RankStep.GRAPH_GC, sup.steps_seen)
            self.assertIn("init_graphs", s0.events)
            self.assertIn("init_graphs", s1.events)

    def test_consecutive_patch_and_direct_receipt_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr, tree, sup, (s0, s1), (gs0, gs1), _, mod = self._make_env(tmp)
            assert gs0 is not None and gs1 is not None
            d0 = tree.digest()

            r1 = mgr.commit(
                base_digest=d0,
                files={"srt/mod.py": "def fwd(x):\n    return x + 2\n"},
            )
            self.assertTrue(r1.success, r1.message)
            self.assertEqual(r1.graph_action, "patch")
            self.assertEqual(mod.fwd(10), 12)
            self.assertEqual(len(gs0.active.receipt_ids), 1)
            self.assertEqual(len(gs1.active.receipt_ids), 1)
            self.assertNotIn("init_graphs", s0.events)

            r2 = mgr.commit(
                base_digest=r1.tree_digest,
                files={"srt/mod.py": "def fwd(x):\n    return x + 3\n"},
            )
            self.assertTrue(r2.success, r2.message)
            self.assertEqual(r2.graph_action, "patch")
            self.assertEqual(mod.fwd(10), 13)
            self.assertEqual(len(gs0.active.receipt_ids), 2)

            # Explicit rollback pops receipt directly (never stacks reverse patch!).
            rb2 = mgr.rollback()
            self.assertTrue(rb2.success, rb2.message)
            self.assertEqual(rb2.graph_action, "undo")
            self.assertEqual(rb2.tree_digest, r1.tree_digest)
            self.assertEqual(mod.fwd(10), 12)
            self.assertEqual(len(gs0.active.receipt_ids), 1)
            self.assertEqual(len(gs1.active.receipt_ids), 1)

            rb1 = mgr.rollback()
            self.assertTrue(rb1.success, rb1.message)
            self.assertEqual(rb1.graph_action, "undo")
            self.assertEqual(rb1.tree_digest, d0)
            self.assertEqual(mod.fwd(10), 11)
            self.assertEqual(len(gs0.active.receipt_ids), 0)
            self.assertNotIn("init_graphs", s0.events)
            self.assertNotIn("init_graphs", s1.events)

    def test_backend_keep_requires_every_lease_and_retires_on_undo(self) -> None:
        from sglang.srt.live_update import backend_reuse

        def vote(plan, swaps):
            return (
                GraphAction.RECAPTURE
                if Stage.BACKENDS in plan.rerun
                else GraphAction.KEEP
            )

        def planner(**kwargs):
            return msgspec.structs.replace(
                _mf_planner(**kwargs), rerun=(Stage.BACKENDS, Stage.GRAPHS)
            )

        # Isolate the wire protocol from the source and tensor checks tested
        # separately in test_backend_reuse. A missing source payload must fail.
        def equivalent(plan, old, new):
            return bool(old and new and old.keys() == new.keys() == {"srt/mod.py"})

        for missing in (False, True):
            with (
                self.subTest(missing=missing),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(backend_reuse, "equivalent_factory", equivalent),
                patch.object(
                    backend_reuse.BackendLease, "capture", lambda runner: runner
                ),
            ):
                mgr, tree, sup, schedulers, states, _, _ = self._make_env(
                    tmp, ctrl0={"next_action": vote}, ctrl1={"next_action": vote}
                )
                mgr._plan_fn = planner
                for i, (scheduler, state) in enumerate(zip(schedulers, states)):
                    scheduler.runner = (
                        None
                        if i and missing
                        else types.SimpleNamespace(matches=lambda x: True)
                    )
                    state.active.graph_step.updater = types.SimpleNamespace(
                        registry=types.SimpleNamespace(entries=lambda: [object()])
                    )
                base = tree.digest()
                result = mgr.commit(
                    base_digest=base,
                    files={"srt/mod.py": "def fwd(x):\n    return x + 2\n"},
                )
                self.assertTrue(result.success, result.message)
                self.assertEqual(
                    result.graph_action, "recapture" if missing else "keep"
                )
                for scheduler, state in zip(schedulers, states):
                    self.assertEqual("init_graphs" in scheduler.events, missing)
                    self.assertEqual(len(state.active.backend_leases), int(not missing))
                if not missing:
                    undo = mgr.rollback()
                    self.assertTrue(undo.success, undo.message)
                    self.assertEqual(undo.graph_action, "undo")
                    self.assertEqual(undo.tree_digest, base)
                    for state in states:
                        self.assertFalse(state.active.backend_leases)
                self.assertFalse(sup.restarts)

    def test_single_rank_recapture_vote_forces_unanimous_recapture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr, tree, _, (s0, s1), (gs0, gs1), _, _ = self._make_env(
                tmp,
                ctrl0={"next_action": GraphAction.PATCH},
                ctrl1={"next_action": GraphAction.RECAPTURE},
            )
            assert gs0 is not None and gs1 is not None
            r = mgr.commit(
                base_digest=tree.digest(),
                files={"srt/mod.py": "def fwd(x):\n    return x + 9\n"},
            )
            self.assertTrue(r.success, r.message)
            self.assertEqual(r.graph_action, "recapture")
            self.assertIn("init_graphs", s0.events)
            self.assertIn("init_graphs", s1.events)
            self.assertIsNotNone(gs0.stashed)
            self.assertIsNotNone(gs1.stashed)

    def test_mixed_recapture_then_patch_preserves_stash_isolation(self) -> None:
        """A --(RECAPTURE+stash)--> B --(PATCH)--> C --(undo)--> B --(restore)--> A."""
        with tempfile.TemporaryDirectory() as tmp:
            c0 = {"next_action": GraphAction.RECAPTURE}
            c1 = {"next_action": GraphAction.RECAPTURE}
            mgr, tree, _, (s0, s1), (gs0, gs1), _, mod = self._make_env(
                tmp, ctrl0=c0, ctrl1=c1
            )
            assert gs0 is not None and gs1 is not None
            d0 = tree.digest()

            # Step 1: RECAPTURE A -> B (A stashed).
            r_b = mgr.commit(
                base_digest=d0,
                files={"srt/mod.py": "def fwd(x):\n    return x + 10\n"},
            )
            self.assertTrue(r_b.success, r_b.message)
            self.assertEqual(r_b.graph_action, "recapture")
            stashed_a_step = gs0.stashed.graph_step
            self.assertEqual(stashed_a_step.events, ["decide:recapture"])

            # Step 2: PATCH B -> C on cohort B (stashed cohort A must NEVER be touched!).
            c0["next_action"] = GraphAction.PATCH
            c1["next_action"] = GraphAction.PATCH
            r_c = mgr.commit(
                base_digest=r_b.tree_digest,
                files={"srt/mod.py": "def fwd(x):\n    return x + 20\n"},
            )
            self.assertTrue(r_c.success, r_c.message)
            self.assertEqual(r_c.graph_action, "patch")
            self.assertEqual(stashed_a_step.events, ["decide:recapture"])
            self.assertEqual(s0.stashed_graph_epoch, "boot")

            # Step 3: Rollback C -> B must use direct receipt undo, leaving stash A intact!
            rb_b = mgr.rollback()
            self.assertTrue(rb_b.success, rb_b.message)
            self.assertEqual(rb_b.graph_action, "undo")
            self.assertEqual(rb_b.tree_digest, r_b.tree_digest)
            self.assertEqual(s0.stashed_graph_epoch, "boot")
            self.assertEqual(mod.fwd(1), 11)

            # Step 4: Rollback B -> A restores stashed cohort A without recapture!
            init_count_before = s0.events.count("init_graphs")
            rb_a = mgr.rollback()
            self.assertTrue(rb_a.success, rb_a.message)
            self.assertEqual(rb_a.graph_action, "restore")
            self.assertEqual(rb_a.tree_digest, d0)
            self.assertEqual(s0.events.count("init_graphs"), init_count_before)
            self.assertEqual(mod.fwd(1), 2)

    def test_mixed_patch_then_recapture_restores_cohort_receipt_stack(self) -> None:
        """A --(PATCH)--> B --(RECAPTURE+stash)--> C --(restore)--> B --(undo)--> A."""
        with tempfile.TemporaryDirectory() as tmp:
            c0 = {"next_action": GraphAction.PATCH}
            c1 = {"next_action": GraphAction.PATCH}
            mgr, tree, _, (s0, _), (gs0, _), _, mod = self._make_env(
                tmp, ctrl0=c0, ctrl1=c1
            )
            assert gs0 is not None
            d0 = tree.digest()

            r_b = mgr.commit(
                base_digest=d0,
                files={"srt/mod.py": "def fwd(x):\n    return x + 2\n"},
            )
            self.assertEqual(r_b.graph_action, "patch")

            c0["next_action"] = GraphAction.RECAPTURE
            c1["next_action"] = GraphAction.RECAPTURE
            r_c = mgr.commit(
                base_digest=r_b.tree_digest,
                files={"srt/mod.py": "def fwd(x):\n    return x + 3\n"},
            )
            self.assertEqual(r_c.graph_action, "recapture")
            self.assertIsNotNone(gs0.stashed)
            self.assertEqual(len(gs0.stashed.receipt_ids), 1)

            rb_b = mgr.rollback()
            self.assertTrue(rb_b.success, rb_b.message)
            self.assertEqual(rb_b.graph_action, "restore")
            self.assertEqual(len(gs0.active.receipt_ids), 1)

            rb_a = mgr.rollback()
            self.assertTrue(rb_a.success, rb_a.message)
            self.assertEqual(rb_a.graph_action, "undo")
            self.assertEqual(rb_a.tree_digest, d0)
            self.assertEqual(mod.fwd(5), 6)

    def test_late_rank1_dispatch_refusal_compensates_rank0_and_recaptures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c0: dict[str, Any] = {"next_action": GraphAction.PATCH}
            c1: dict[str, Any] = {"next_action": GraphAction.PATCH}
            mgr, tree, sup, (s0, s1), (gs0, gs1), _, mod = self._make_env(
                tmp, ctrl0=c0, ctrl1=c1
            )
            assert gs0 is not None and gs1 is not None
            d0 = tree.digest()

            # First commit succeeds via PATCH so both ranks hold an older receipt AB.
            r1 = mgr.commit(
                base_digest=d0,
                files={"srt/mod.py": "def fwd(x):\n    return x + 2\n"},
            )
            self.assertTrue(r1.success)
            self.assertEqual(len(gs0.active.receipt_ids), 1)
            self.assertEqual(len(gs1.active.receipt_ids), 1)
            old_r0_id = gs0.active.receipt_ids[0]
            old_r1_id = gs1.active.receipt_ids[0]

            # Second commit: Rank 0 applies PATCH, Rank 1 raises GraphDispatchRefused!
            c1["fail_next_rebuild"] = GraphDispatchRefused("dispatch mismatch on rank 1")
            r2 = mgr.commit(
                base_digest=r1.tree_digest,
                files={"srt/mod.py": "def fwd(x):\n    return x + 5\n"},
            )
            self.assertTrue(r2.success, r2.message)
            self.assertEqual(r2.graph_action, "recapture")
            self.assertIn(RankStep.GRAPH_COMPENSATE, sup.steps_seen)
            self.assertEqual(mod.fwd(10), 15)
            # Older receipt on stashed cohort was NOT popped on rank 1!
            self.assertIsNotNone(gs0.stashed)
            self.assertIsNotNone(gs1.stashed)
            self.assertEqual(gs0.stashed.receipt_ids, [old_r0_id])
            self.assertEqual(gs1.stashed.receipt_ids, [old_r1_id])
            self.assertEqual(sup.restarts, [])

    def test_explicit_undo_rollback_error_discards_and_recaptures_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c0: dict[str, Any] = {"next_action": GraphAction.PATCH}
            c1: dict[str, Any] = {"next_action": GraphAction.PATCH}
            mgr, tree, sup, (s0, s1), _, _, mod = self._make_env(
                tmp, ctrl0=c0, ctrl1=c1
            )
            d0 = tree.digest()
            r1 = mgr.commit(
                base_digest=d0,
                files={"srt/mod.py": "def fwd(x):\n    return x + 7\n"},
            )
            self.assertTrue(r1.success)

            # Inject GraphRollbackError on rank 1 during explicit rollback undo!
            c1["fail_next_undo"] = GraphRollbackError("cuGraphExecUpdate stale")
            rb = mgr.rollback()
            self.assertTrue(rb.success, rb.message)
            self.assertEqual(rb.graph_action, "recapture")
            self.assertEqual(rb.tree_digest, d0)
            self.assertIn(RankStep.GRAPH_DISCARD, sup.steps_seen)
            self.assertIn("init_graphs", s0.events)
            self.assertIn("init_graphs", s1.events)
            self.assertEqual(mod.fwd(10), 11)

    def test_enumerate_serving_graphs_full_and_breakable(self) -> None:
        g_dec1, g_dec2 = object(), object()
        g_pre1, g_pre2 = object(), object()
        runner = types.SimpleNamespace(
            eager_runner=object(),
            decode_cuda_graph_runner=types.SimpleNamespace(
                backend=types.SimpleNamespace(_graphs={1: g_dec1, 2: g_dec2})
            ),
            prefill_cuda_graph_runner=types.SimpleNamespace(
                backend=types.SimpleNamespace(
                    _graphs={
                        16: types.SimpleNamespace(_segments=[g_pre1, g_pre2])
                    }
                )
            ),
        )
        ids = enumerate_serving_graphs(runner)
        self.assertEqual(ids, {id(g_dec1), id(g_dec2), id(g_pre1), id(g_pre2)})

    def test_cuda_jit_stage_activate_and_single_decrement_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            so_a = Path(tmp) / "a.so"
            so_b = Path(tmp) / "b.so"
            so_a.write_bytes(b"binary_a")
            so_b.write_bytes(b"binary_b")
            sha_b = hashlib.sha256(b"binary_b").hexdigest()
            dig_a = "bk1:dk1:" + hashlib.sha256(b"binary_a").hexdigest()
            dig_b = f"bk2:dk2:{sha_b}"

            mod_a = types.SimpleNamespace(run_activation=lambda *a: "a")
            mod_b = types.SimpleNamespace(run_activation=lambda *a: "b")
            loaded_mods = {str(so_a): mod_a, str(so_b): mod_b}

            ad = cj.CudaJitKernelAdapter(module_loader=lambda p: loaded_mods[p])
            sid = "test_sid_release"
            kb_a = KernelBuild(
                name=f"cuda_jit:{sid}",
                path=str(so_a),
                digest=dig_a,
                family=cj.CUDA_JIT_FAMILY,
                is_baseline=True,
            )
            kb_b = KernelBuild(
                name=f"cuda_jit:{sid}",
                path=str(so_b),
                digest=dig_b,
                family=cj.CUDA_JIT_FAMILY,
                is_baseline=False,
            )
            mf_a = cj.JitManifest(
                spec_id=sid,
                spec_json="{}",
                deps=(("kernels/jit/csrc/elementwise/activation.cuh", "h1"),),
                digest=dig_a,
                so_path=str(so_a),
                binary_sha256=hashlib.sha256(b"binary_a").hexdigest(),
                exports=("run_activation",),
            )
            saved_active = dict(cj._RUNTIME.active)
            saved_res = dict(cj._RUNTIME.resident)
            saved_base = dict(cj._RUNTIME.baseline_digests)
            saved_extra = cj._RUNTIME.extra_loads
            saved_rel = set(cj._RUNTIME.released_keys)
            try:
                cj._RUNTIME.active[sid] = cj._ActiveBinding(
                    module=mod_a, build=kb_a, manifest=mf_a
                )
                cj._RUNTIME.resident[(sid, dig_a)] = cj._RUNTIME.active[sid]
                cj._RUNTIME.baseline_digests[sid] = dig_a
                cj._RUNTIME.extra_loads = 0
                cj._RUNTIME.released_keys.clear()

                # Staging loads B without mutating active A!
                ad.stage_bindings("tx1", [kb_b])
                self.assertIs(cj._RUNTIME.active[sid].module, mod_a)
                self.assertEqual(cj._RUNTIME.extra_loads, 1)

                # Activate reuses already-staged resident B (no double increment!).
                undo = ad.activate([kb_b])
                self.assertIs(cj._RUNTIME.active[sid].module, mod_b)
                self.assertEqual(cj._RUNTIME.extra_loads, 1)

                # Releasing active B is refused.
                self.assertEqual(ad.release([kb_b]), [])

                # Switch back to A, discard staged tx1, then release B -> decrements once.
                ad.activate(undo)
                ad.discard_staged_bindings("tx1")
                self.assertEqual(ad.release([kb_b]), [kb_b])
                self.assertEqual(cj._RUNTIME.extra_loads, 0)
                # Double-release is a safe no-op.
                self.assertEqual(ad.release([kb_b]), [])
                self.assertEqual(cj._RUNTIME.extra_loads, 0)

                # Reloading the SAME digest and releasing again must decrement cleanly (#16)!
                ad.stage_bindings("tx2", [kb_b])
                self.assertEqual(cj._RUNTIME.extra_loads, 1)
                undo2 = ad.activate([kb_b])
                ad.activate(undo2)
                ad.discard_staged_bindings("tx2")
                self.assertEqual(ad.release([kb_b]), [kb_b])
                self.assertEqual(cj._RUNTIME.extra_loads, 0)
            finally:
                cj._RUNTIME.active = saved_active
                cj._RUNTIME.resident = saved_res
                cj._RUNTIME.baseline_digests = saved_base
                cj._RUNTIME.extra_loads = saved_extra
                cj._RUNTIME.released_keys = saved_rel

    def test_triton_artifact_pin_and_release(self) -> None:
        import gc
        import weakref

        class _WeakCK:
            def __init__(self, fn: int) -> None:
                self.function = fn

        ad = TritonKernelAdapter()
        fake_jit = types.SimpleNamespace(
            __module__="sglang.kernels.ops.fake_triton_mod",
            fn=types.SimpleNamespace(__module__="sglang.kernels.ops.fake_triton_mod"),
        )
        fake_ck = _WeakCK(123456)
        wr = weakref.ref(fake_ck)
        observe_triton_compiled_kernel(fake_jit, fake_ck)
        kb = KernelBuild(
            name="kernels/ops/fake_triton_mod.py",
            path="kernels/ops/fake_triton_mod.py",
            digest="dig_v1",
            family="triton.jit",
            is_baseline=False,
        )
        ad._pinned_builds[(kb.name, kb.digest)] = {123456: fake_ck}
        with patch.object(cg_driver, "available", return_value=True), patch.object(
            cg_driver, "func_name", return_value="fake_triton_k"
        ):
            refs = ad.graph_kernels([kb])
            self.assertEqual(len(refs), 1)
            self.assertEqual(refs[0].func, 123456)
        del fake_ck
        self.assertEqual(ad.release([kb]), [kb])
        gc.collect()
        # Global weak observation table must NOT leak a strong ref after release (#17)!
        self.assertIsNone(wr())
        self.assertEqual(ad.release([kb]), [])

    def test_external_recapture_invalidates_old_receipts(self) -> None:
        g1 = object()
        g2 = object()
        runner = types.SimpleNamespace(
            eager_runner=object(),
            decode_cuda_graph_runner=types.SimpleNamespace(
                backend=types.SimpleNamespace(_graphs={1: g1})
            ),
            prefill_cuda_graph_runner=None,
        )
        gs = RankGraphState(
            generation=1,
            runner_fn=lambda: runner,
            step_factory=lambda _a, _r, _u: _FakeGraphStep(controller={}),
        )
        self.assertEqual(gs.active.graph_ids, {id(g1)})
        gs.record_receipt("r1", "ep1")
        self.assertEqual(gs.active.receipt_ids, ["r1"])
        # Simulate external /update_weights_from_disk(recapture_cuda_graph=True) replacing g1 -> g2.
        runner.decode_cuda_graph_runner.backend._graphs = {1: g2}
        gs.refresh_active_ownership()
        self.assertEqual(gs.active.graph_ids, {id(g2)})
        self.assertEqual(gs.active.receipt_ids, [])

    def test_fatal_cuda_error_in_decide_triggers_warm_restart_not_abort(self) -> None:
        def _boom(_plan, _swaps):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

        with tempfile.TemporaryDirectory() as tmp:
            mgr, tree, sup, _, _, _, _ = self._make_env(
                tmp,
                ctrl0={"next_action": GraphAction.PATCH},
                ctrl1={"next_action": _boom},
            )
            r = mgr.commit(
                base_digest=tree.digest(),
                files={"srt/mod.py": "def fwd(x):\n    return x + 2\n"},
            )
            self.assertFalse(r.success)
            self.assertEqual(len(sup.restarts), 1)
            self.assertNotIn(RankStep.ABORT, sup.steps_seen)

    def test_receipt_pins_are_dropped_on_retire(self) -> None:
        gs = RankGraphState(
            generation=1,
            step_factory=lambda _a, _r, _u: _FakeGraphStep(controller={}),
        )
        kb1 = KernelBuild(
            name="cuda_jit:s1", path="/tmp/1.so", digest="d1", family="cuda_jit"
        )
        kb2 = KernelBuild(
            name="cuda_jit:s1", path="/tmp/2.so", digest="d2", family="cuda_jit"
        )
        gs.active.graph_step.decide(plan=Plan(level=Level.MODEL_FORWARD))
        gs.active.graph_step.rebuild(previous_builds=[kb1])
        gs.record_receipt("rid1", "ep1", kernel_builds=[kb1])
        gs.active.graph_step.decide(plan=Plan(level=Level.MODEL_FORWARD))
        gs.active.graph_step.rebuild(previous_builds=[kb2])
        gs.record_receipt("rid2", "ep2", kernel_builds=[kb2])
        self.assertEqual(gs.active.active_build_pins(), {kb1, kb2})
        # Retire rid1 (only rid2 remains reachable): kb1 must no longer be pinned!
        gs.gc_and_release(
            adapters=(),
            loaded_inventory={kb1: None, kb2: None},
            active_builds=(),
            pinned_builds=(),
            reachable_receipt_ids=("rid2",),
        )
        self.assertEqual(gs.active.receipt_ids, ["rid2"])
        self.assertEqual(gs.active.active_build_pins(), {kb2})


if __name__ == "__main__":
    unittest.main()
