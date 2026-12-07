# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the live_update package interfaces (sgl-project/sglang#55337)."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import dataclasses
import hashlib
import inspect
import io
import sys
import unittest
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

from sglang.srt.live_update import __main__ as live_update_main
from sglang.srt.live_update import (
    differ,
    kernels,
    manager,
    plan,
    recorder,
    scheduler,
    schema,
    source_tree,
    stages,
    swap,
    table_check,
)
from sglang.srt.live_update.kernels import (
    FlashInferKernelAdapter,
    KernelAdapter,
    KernelManager,
    SglangJitKernelAdapter,
    TritonKernelAdapter,
)
from sglang.srt.live_update.manager import (
    HttpLiveUpdateCoordinator,
    LiveUpdateManager,
)
from sglang.srt.live_update.recorder import StageRecorder
from sglang.srt.live_update.scheduler import (
    HttpSupervisorAdapter,
    RankSchedulerAdapter,
)
from sglang.srt.live_update.schema import (
    BusyPolicy,
    EngineState,
    FileChange,
    FileDiff,
    FunctionPlan,
    InvalidPathError,
    KernelBuildArtifact,
    KernelBuildSpec,
    KernelFamily,
    LiveUpdateReply,
    LiveUpdateRequest,
    PlannerCapabilities,
    ProcessKind,
    RankBallot,
    Stage,
    StageRecord,
    SwapReport,
    TransactionPhase,
    UpdateLevel,
    UpdatePlan,
    max_level,
)
from sglang.srt.live_update.source_tree import SourceTree, SourceTreeSnapshot
from sglang.srt.live_update.stages import ForwardStageController
from sglang.srt.live_update.swap import CodeSwapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------
# In-memory fakes exercising the interface contracts
# ---------------------------------------------------------------------------


class _FakeSourceTree(SourceTree):
    def __init__(
        self,
        files: Mapping[str, bytes],
        *,
        events: Optional[list[str]] = None,
    ):
        self._files: dict[str, bytes] = dict(files)
        self._events = events if events is not None else []
        self.staged_dirs: list[str] = []
        self.cleaned_dirs: list[str] = []

    @property
    def root(self) -> str:
        return "/fake/sglang"

    @property
    def flashinfer_root(self) -> Optional[str]:
        return "/fake/flashinfer"

    def validate_paths(
        self,
        paths: Sequence[str],
        *,
        files: Optional[Mapping[str, bytes]] = None,
        max_total_bytes: Optional[int] = None,
    ) -> None:
        for path in paths:
            if not path or path.startswith("/") or ".." in path.split("/"):
                raise InvalidPathError(f"path escapes engine tree: {path!r}")
        if files is not None and max_total_bytes is not None:
            total = sum(len(v) for v in files.values())
            if total > max_total_bytes:
                raise InvalidPathError(
                    f"payload size {total} exceeds limit {max_total_bytes}"
                )

    def tree_digest(self) -> str:
        h = hashlib.sha256()
        for path in sorted(self._files):
            h.update(path.encode("utf-8") + b"\0" + self._files[path] + b"\0")
        return h.hexdigest()[:16]

    def read_file(self, rel_path: str) -> Optional[bytes]:
        return self._files.get(rel_path)

    def diff_against(
        self,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str] = (),
    ) -> list[FileChange]:
        changes: list[FileChange] = []
        for path in sorted(files):
            changes.append(
                FileChange(
                    path=path,
                    old_content=self._files.get(path),
                    new_content=files[path],
                )
            )
        for path in sorted(deleted_files):
            changes.append(
                FileChange(
                    path=path,
                    old_content=self._files.get(path),
                    new_content=None,
                )
            )
        return changes

    def write_files(
        self,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str] = (),
    ) -> SourceTreeSnapshot:
        self._events.append("write_files")
        prev: dict[str, Optional[bytes]] = {}
        snap_digest = self.tree_digest()
        for path, content in files.items():
            prev[path] = self._files.get(path)
            self._files[path] = content
        for path in deleted_files:
            prev[path] = self._files.pop(path, None)
        return SourceTreeSnapshot(tree_digest=snap_digest, previous_files=prev)

    def restore(self, snapshot: SourceTreeSnapshot) -> None:
        self._events.append("restore_tree")
        for path, content in snapshot.previous_files.items():
            if content is None:
                self._files.pop(path, None)
            else:
                self._files[path] = content

    def stage_copy(
        self,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str] = (),
    ) -> str:
        self._events.append("stage_copy")
        _ = (files, deleted_files)
        staging = f"/tmp/fake-stage-{len(self.staged_dirs)}"
        self.staged_dirs.append(staging)
        return staging

    def cleanup_stage_copy(self, staging_root: str) -> None:
        self._events.append("cleanup_stage_copy")
        self.cleaned_dirs.append(staging_root)

    def digest_functions(self, function_keys: Sequence[str]) -> str:
        h = hashlib.sha256()
        for key in sorted(function_keys):
            h.update(key.encode("utf-8"))
        return h.hexdigest()[:16]


class _FakeStageRecorder(StageRecorder):
    def __init__(
        self,
        *,
        kind: ProcessKind = ProcessKind.RANK,
        functions: Optional[dict[str, dict[Stage, tuple[str, ...]]]] = None,
        events: Optional[list[str]] = None,
    ):
        self._kind = kind
        self._functions = functions or {}
        self._events = events if events is not None else []
        self.swapped: list[tuple[str, str]] = []

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    @contextlib.contextmanager
    def stage(self, stage: Stage) -> Iterator[None]:
        self._events.append(f"stage:{stage.value}")
        yield

    def snapshot(self) -> StageRecord:
        return StageRecord(
            pid=100,
            kind=self._kind,
            complete=True,
            stage=Stage.SERVE,
            functions=self._functions,
        )

    def functions_in_stage(self, *target_stages: Stage) -> tuple[str, ...]:
        wanted = set(target_stages)
        return tuple(
            sorted(
                k for k, st in self._functions.items() if any(s in wanted for s in st)
            )
        )

    def missing_stages(self) -> tuple[Stage, ...]:
        return ()

    def record_swapped_function(self, old_key: str, new_key: str) -> None:
        self._events.append(f"record_swap:{new_key}")
        self.swapped.append((old_key, new_key))

    def flush(self) -> None:
        pass


class _FakeDiffer(differ.SourceDiffer):
    def __init__(self, diffs: Optional[dict[str, FileDiff]] = None):
        self._diffs = diffs or {}

    def diff_source(
        self,
        old_src: Optional[str],
        new_src: Optional[str],
        *,
        path: str = "",
    ) -> FileDiff:
        if path in self._diffs:
            return self._diffs[path]
        if old_src == new_src:
            return FileDiff(path=path)
        return FileDiff(path=path, changed=("fn",))


class _FakePlanner(plan.Planner):
    def __init__(self, fixed_plan: UpdatePlan):
        self.fixed_plan = fixed_plan

    def level_of(self, stages_iter: Iterable[Stage]) -> UpdateLevel:
        stage_set = set(stages_iter)
        if Stage.WEIGHTS in stage_set:
            return UpdateLevel.WEIGHT
        if stage_set & plan.RESTART_STAGES:
            return UpdateLevel.WARM_RESTART
        if stage_set & plan.FORWARD_STAGES:
            return UpdateLevel.MODEL_FORWARD
        return (
            UpdateLevel.RUNTIME if Stage.SERVE in stage_set else UpdateLevel.SWAP_ONLY
        )

    def plan(
        self,
        changes: Sequence[FileChange],
        records: Sequence[StageRecord],
        *,
        kernel_specs: Sequence[KernelBuildSpec] = (),
        capabilities: Optional[PlannerCapabilities] = None,
    ) -> UpdatePlan:
        _ = (changes, records, capabilities)
        if kernel_specs and not self.fixed_plan.kernel_specs:
            return dataclasses.replace(
                self.fixed_plan,
                level=max_level(self.fixed_plan.level, UpdateLevel.MODEL_FORWARD),
                kernel_specs=tuple(kernel_specs),
                rerun=self.fixed_plan.rerun or (Stage.GRAPHS,),
                requires_kv_flush=True,
            )
        return self.fixed_plan

    def merge_rank_plans(self, plans: Sequence[UpdatePlan]) -> UpdatePlan:
        level = max_level(*(p.level for p in plans))
        rerun = tuple(dict.fromkeys(stage for p in plans for stage in p.rerun))
        functions = tuple(f for p in plans for f in p.functions)
        refused = tuple(dict.fromkeys(r for p in plans for r in p.refused))
        unknown = tuple(dict.fromkeys(u for p in plans for u in p.unknown))
        stale = tuple(dict.fromkeys(s for p in plans for s in p.stale))
        specs = tuple(s for p in plans for s in p.kernel_specs)
        return UpdatePlan(
            level=level,
            action=plans[0].action,
            rerun=rerun,
            functions=functions,
            refused=refused,
            unknown=unknown,
            stale=stale,
            kernel_specs=specs,
            requires_kv_flush=any(p.requires_kv_flush for p in plans),
            requires_event_loop_restart=any(
                p.requires_event_loop_restart for p in plans
            ),
            allow_when_busy_keep=all(p.allow_when_busy_keep for p in plans),
        )

    def format_plan(self, update_plan: UpdatePlan, *, why: bool = False) -> str:
        _ = why
        return f"{update_plan.level.value}: {update_plan.action}"


class _FakeRankScheduler(RankSchedulerAdapter):
    def __init__(
        self,
        *,
        events: Optional[list[str]] = None,
        idle: bool = True,
        open_control: bool = False,
        free_mem_bytes: Optional[int] = 10_000_000_000,
        flush_result: bool = True,
        peer_ballots: Optional[list[Optional[RankBallot]]] = None,
    ):
        self._events = events if events is not None else []
        self.idle = idle
        self.open_control = open_control
        self.free_mem_bytes = free_mem_bytes
        self.flush_result = flush_result
        self._peer_ballots = list(peer_ballots) if peer_ballots is not None else []
        self.aborted_reasons: list[str] = []
        self.restarted_event_loop = False
        self.gather_calls = 0

    @property
    def rank_id(self) -> int:
        return 0

    @property
    def world_size(self) -> int:
        return 2 if self._peer_ballots else 1

    def is_fully_idle(self) -> bool:
        return self.idle

    def drain_or_retract(self, policy: BusyPolicy, *, deadline_s: float) -> bool:
        _ = deadline_s
        self._events.append(f"drain:{policy.value}")
        if policy == BusyPolicy.KEEP:
            return True
        if policy == BusyPolicy.RETRACT:
            self.idle = True
            return True
        return self.idle

    def wait_for_launched_forward(self) -> None:
        self._events.append("wait_for_launched_forward")

    def flush_kv_cache(self, *, empty_cache: bool = True) -> bool:
        _ = empty_cache
        self._events.append("flush_kv_cache")
        return self.flush_result

    def request_event_loop_restart(self) -> None:
        self._events.append("request_event_loop_restart")
        self.restarted_event_loop = True

    def all_gather_object(self, obj: Any) -> list[Any]:
        idx = self.gather_calls
        self.gather_calls += 1
        if idx < len(self._peer_ballots) and self._peer_ballots[idx] is not None:
            return [obj, self._peer_ballots[idx]]
        return [obj]

    def has_open_control_transaction(self) -> bool:
        return self.open_control

    def free_device_memory_bytes(self) -> Optional[int]:
        return self.free_mem_bytes

    def abort_rank(self, reason: str) -> None:
        self._events.append("abort_rank")
        self.aborted_reasons.append(reason)


class _FakeCodeSwapper(CodeSwapper):
    def __init__(
        self,
        *,
        events: Optional[list[str]] = None,
        fail_on_path: Optional[str] = None,
        code_mismatches: Sequence[str] = (),
    ):
        self._events = events if events is not None else []
        self.fail_on_path = fail_on_path
        self.code_mismatches = list(code_mismatches)
        self.rolled_back: list[str] = []

    def apply(self, path: str, old_src: str, new_src: str) -> SwapReport:
        _ = (old_src, new_src)
        self._events.append(f"swap:{path}")
        if path == self.fail_on_path:
            raise RuntimeError(f"swap failed for {path}")
        return SwapReport(
            path=path,
            changed=("fn",),
            functions_swapped=1,
            undo_token=path,
        )

    def rollback(self, report: SwapReport) -> None:
        self._events.append(f"rollback_swap:{report.path}")
        self.rolled_back.append(report.path)

    def verify_loaded_code(
        self, source_tree_obj: SourceTree, changed_keys: Sequence[str]
    ) -> list[str]:
        _ = (source_tree_obj, changed_keys)
        self._events.append("verify_loaded_code")
        return list(self.code_mismatches)


class _FakeForwardStages(ForwardStageController):
    def __init__(
        self,
        *,
        events: Optional[list[str]] = None,
        graph_mem_bytes: Optional[int] = 1_000_000_000,
        changed_weights: Sequence[str] = (),
        stale_refs: Sequence[str] = (),
        probation_exc: Optional[Exception] = None,
    ):
        self._events = events if events is not None else []
        self.graph_mem_bytes = graph_mem_bytes
        self.changed_weights = list(changed_weights)
        self.stale_refs = list(stale_refs)
        self.probation_exc = probation_exc
        self.backends_included_in_refs: Optional[bool] = None

    def recorded_graph_memory_bytes(self) -> Optional[int]:
        return self.graph_mem_bytes

    def capture_weight_storage_manifest(self) -> Any:
        self._events.append("capture_weight_storage_manifest")
        return {"weights": "manifest"}

    def verify_weight_storages_unchanged(self, manifest: Any) -> list[str]:
        _ = manifest
        self._events.append("verify_weight_storages_unchanged")
        return list(self.changed_weights)

    def capture_replaceable_refs(self, *, include_backends: bool) -> list[Any]:
        self._events.append("capture_replaceable_refs")
        self.backends_included_in_refs = include_backends
        return ["ref"]

    def verify_no_stale_refs(self, refs: Sequence[Any]) -> list[str]:
        _ = refs
        self._events.append("verify_no_stale_refs")
        return list(self.stale_refs)

    def release_all_graphs(self) -> float:
        self._events.append("release_all_graphs")
        return 0.1

    def reset_derived_caches(self) -> None:
        self._events.append("reset_derived_caches")

    def rerun_attention_backends(self) -> float:
        self._events.append("rerun_attention_backends")
        return 0.2

    def recapture_all_graphs(self) -> float:
        self._events.append("recapture_all_graphs")
        return 0.5

    def run_probation_warmup(self) -> None:
        self._events.append("run_probation_warmup")
        if self.probation_exc is not None:
            raise self.probation_exc


class _FakeKernelAdapter(KernelAdapter):
    def __init__(
        self,
        *,
        family: KernelFamily = KernelFamily.SGLANG_JIT,
        events: Optional[list[str]] = None,
        toolchain_reason: Optional[str] = None,
        specs: Optional[list[KernelBuildSpec]] = None,
        activate_failures: Sequence[str] = (),
        prepare_exc: Optional[Exception] = None,
        cap: int = 32,
    ):
        self._family = family
        self._events = events if events is not None else []
        self._toolchain_reason = toolchain_reason
        self.specs = (
            list(specs)
            if specs is not None
            else [
                KernelBuildSpec(
                    family=family,
                    uri="add_constant",
                    source_paths=("kernels/jit/csrc/add_constant.cuh",),
                )
            ]
        )
        self.activate_failures = list(activate_failures)
        self.prepare_exc = prepare_exc
        self._cap = cap
        self._loaded: list[KernelBuildArtifact] = []

    @property
    def family(self) -> KernelFamily:
        return self._family

    @property
    def build_count_cap(self) -> int:
        return self._cap

    def check_toolchain(self) -> Optional[str]:
        return self._toolchain_reason

    def owns_path(self, rel_path: str) -> bool:
        return rel_path.endswith(".cuh")

    def affected_builds(
        self, changed_paths: Sequence[str], source_tree_obj: SourceTree
    ) -> list[KernelBuildSpec]:
        _ = (changed_paths, source_tree_obj)
        return list(self.specs)

    def prepare_in_subprocess(
        self,
        specs: Sequence[KernelBuildSpec],
        *,
        staging_root: str,
        tree_digest: str,
        deadline_s: float,
    ) -> list[KernelBuildArtifact]:
        _ = (staging_root, deadline_s)
        self._events.append("prepare_kernels")
        if self.prepare_exc is not None:
            raise self.prepare_exc
        return [
            KernelBuildArtifact(
                spec=s,
                library_path=f"/cache/{s.uri}-{tree_digest[:8]}.so",
                binary_sha256="deadbeef",
                tree_digest=tree_digest,
            )
            for s in specs
        ]

    def activate(self, artifacts: Sequence[KernelBuildArtifact]) -> list[str]:
        self._events.append("activate_kernels")
        if self.activate_failures:
            return list(self.activate_failures)
        self._loaded.extend(artifacts)
        return []

    def loaded_artifacts(self) -> tuple[KernelBuildArtifact, ...]:
        return tuple(self._loaded)


class _FakeHttpSupervisor(HttpSupervisorAdapter):
    def __init__(
        self,
        *,
        rank_replies: Optional[list[LiveUpdateReply]] = None,
        restart_exc: Optional[Exception] = None,
    ):
        self._updating = False
        self.updating_history: list[bool] = []
        self.rank_replies = rank_replies or [
            LiveUpdateReply(success=True, tree_digest="d1", message="ok")
        ]
        self.restart_exc = restart_exc
        self.updated_scheduler_info: Optional[dict[str, Any]] = None
        self.dispatched: list[LiveUpdateRequest] = []

    def set_updating(self, updating: bool) -> None:
        self._updating = updating
        self.updating_history.append(updating)

    def is_updating(self) -> bool:
        return self._updating

    async def dispatch_to_ranks(
        self, request: LiveUpdateRequest
    ) -> list[LiveUpdateReply]:
        self.dispatched.append(request)
        return list(self.rank_replies)

    async def restart_ranks(self, *, deadline_s: float) -> dict[str, Any]:
        _ = deadline_s
        if self.restart_exc is not None:
            raise self.restart_exc
        return {"max_req_len": 8192, "max_req_input_len": 4096}

    def update_scheduler_info(self, scheduler_info: dict[str, Any]) -> None:
        self.updated_scheduler_info = scheduler_info


# ---------------------------------------------------------------------------
# Helper builders
# ---------------------------------------------------------------------------


def _runtime_plan(*, allow_busy_keep: bool = False) -> UpdatePlan:
    return UpdatePlan(
        level=UpdateLevel.RUNTIME,
        action="swap the code objects, flush KV, enter the event loop again",
        functions=(
            FunctionPlan(
                function="srt/managers/schedule_policy.py::fn",
                level=UpdateLevel.RUNTIME,
                stages={Stage.SERVE: ("_dispatch_event_loop_once", "fn")},
            ),
        ),
        requires_kv_flush=True,
        requires_event_loop_restart=True,
        allow_when_busy_keep=allow_busy_keep,
    )


def _forward_plan(*, rerun: tuple[Stage, ...] = (Stage.GRAPHS,)) -> UpdatePlan:
    return UpdatePlan(
        level=UpdateLevel.MODEL_FORWARD,
        action="swap, release all graphs, re-run graphs, flush KV",
        rerun=rerun,
        functions=(
            FunctionPlan(
                function="srt/layers/logits_processor.py::fn",
                level=UpdateLevel.MODEL_FORWARD,
                stages={Stage.GRAPHS: ("init_all_cuda_graphs", "fn")},
            ),
        ),
        requires_kv_flush=True,
    )


def _make_manager(
    *,
    files: Optional[dict[str, bytes]] = None,
    update_plan: Optional[UpdatePlan] = None,
    scheduler_adapter: Optional[_FakeRankScheduler] = None,
    swapper_adapter: Optional[_FakeCodeSwapper] = None,
    stages_adapter: Optional[_FakeForwardStages] = None,
    kernel_adapter: Optional[_FakeKernelAdapter] = None,
) -> tuple[LiveUpdateManager, _FakeSourceTree, _FakeRankScheduler, list[str]]:
    events: list[str] = []
    tree = _FakeSourceTree(
        files or {"srt/layers/logits_processor.py": b"def fn():\n    return 1\n"},
        events=events,
    )
    sched = scheduler_adapter or _FakeRankScheduler(events=events)
    if scheduler_adapter is not None:
        scheduler_adapter._events = events
    swapper = swapper_adapter or _FakeCodeSwapper(events=events)
    if swapper_adapter is not None:
        swapper_adapter._events = events
    fwd_stages = stages_adapter or _FakeForwardStages(events=events)
    if stages_adapter is not None:
        stages_adapter._events = events
    km = (
        KernelManager([kernel_adapter])
        if kernel_adapter is not None
        else KernelManager()
    )
    if kernel_adapter is not None:
        kernel_adapter._events = events
    mgr = LiveUpdateManager(
        source_tree=tree,
        recorder=_FakeStageRecorder(events=events),
        differ=_FakeDiffer(),
        planner=_FakePlanner(update_plan or _forward_plan()),
        scheduler=sched,
        swapper=swapper,
        stages=fwd_stages,
        kernels=km,
    )
    return mgr, tree, sched, events


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLiveUpdateManagerContracts(CustomTestCase):
    def test_check_folds_plans_across_tp_ranks(self):
        peer_forward = RankBallot(
            rank=1,
            ok=True,
            payload=_forward_plan(rerun=(Stage.BACKENDS, Stage.GRAPHS)),
        )
        sched = _FakeRankScheduler(peer_ballots=[peer_forward])
        mgr, tree, _, _ = _make_manager(
            update_plan=_runtime_plan(), scheduler_adapter=sched
        )
        reply = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.CHECK,
                base_digest=tree.tree_digest(),
                files={"srt/layers/logits_processor.py": b"def fn():\n    return 2\n"},
            )
        )
        self.assertTrue(reply.success)
        self.assertEqual(reply.update_plan.level, UpdateLevel.MODEL_FORWARD)
        self.assertEqual(reply.update_plan.rerun, (Stage.BACKENDS, Stage.GRAPHS))

    def test_check_rejects_stale_digest_and_open_control_and_low_memory(self):
        mgr, tree, sched, _ = _make_manager(update_plan=_forward_plan())
        stale = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.CHECK,
                base_digest="wrong-digest",
                files={"srt/layers/logits_processor.py": b"def fn():\n    return 2\n"},
            )
        )
        self.assertFalse(stale.success)
        self.assertIn("stale base_digest", stale.message)

        sched.open_control = True
        conflict = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.CHECK,
                base_digest=tree.tree_digest(),
                files={"srt/layers/logits_processor.py": b"def fn():\n    return 2\n"},
            )
        )
        self.assertFalse(conflict.success)
        self.assertIn("control transaction", conflict.message)

        sched.open_control = False
        sched.free_mem_bytes = 100
        oom = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.CHECK,
                base_digest=tree.tree_digest(),
                files={"srt/layers/logits_processor.py": b"def fn():\n    return 2\n"},
            )
        )
        self.assertFalse(oom.success)
        self.assertIn("insufficient device memory", oom.message)

    def test_commit_runtime_order_and_status_promotion(self):
        mgr, tree, sched, events = _make_manager(
            files={"srt/managers/schedule_policy.py": b"def fn():\n    return 1\n"},
            update_plan=_runtime_plan(),
        )
        self.assertTrue(mgr.status().promoted)
        old_digest = tree.tree_digest()
        reply = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.COMMIT,
                base_digest=old_digest,
                files={"srt/managers/schedule_policy.py": b"def fn():\n    return 2\n"},
            )
        )
        self.assertTrue(reply.success)
        self.assertNotEqual(reply.tree_digest, old_digest)
        self.assertTrue(sched.restarted_event_loop)
        self.assertFalse(mgr.status().promoted)
        self.assertEqual(mgr.updates_applied, 1)
        self.assertEqual(
            events,
            [
                "drain:refuse",
                "wait_for_launched_forward",
                "swap:srt/managers/schedule_policy.py",
                "write_files",
                "verify_loaded_code",
                "flush_kv_cache",
                "request_event_loop_restart",
                "record_swap:srt/managers/schedule_policy.py::fn",
            ],
        )

    def test_commit_runtime_rolls_back_in_place_on_peer_swap_failure(self):
        peer_ballots = [
            RankBallot(rank=1, ok=True, payload=_runtime_plan()),
            RankBallot(rank=1, ok=True),  # prepared kernels check
            RankBallot(rank=1, ok=True),  # ready check
            RankBallot(rank=1, ok=False, error="closure mismatch"),  # swap ballot
        ]
        sched = _FakeRankScheduler(peer_ballots=peer_ballots)
        swapper = _FakeCodeSwapper()
        mgr, tree, _, _ = _make_manager(
            files={"srt/managers/schedule_policy.py": b"def fn():\n    return 1\n"},
            update_plan=_runtime_plan(),
            scheduler_adapter=sched,
            swapper_adapter=swapper,
        )
        old_digest = tree.tree_digest()
        reply = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.COMMIT,
                base_digest=old_digest,
                files={"srt/managers/schedule_policy.py": b"def fn():\n    return 2\n"},
            )
        )
        self.assertFalse(reply.success)
        self.assertIn("closure mismatch", reply.message)
        self.assertEqual(swapper.rolled_back, ["srt/managers/schedule_policy.py"])
        self.assertEqual(tree.tree_digest(), old_digest)
        self.assertEqual(sched.aborted_reasons, [])
        self.assertEqual(mgr.state, EngineState.SERVING)

    def test_commit_runtime_keep_policy_gating_and_skip_kv_flush(self):
        mgr, tree, _, _ = _make_manager(
            files={"srt/managers/schedule_policy.py": b"def fn():\n    return 1\n"},
            update_plan=_runtime_plan(allow_busy_keep=False),
        )
        refused = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.COMMIT,
                base_digest=tree.tree_digest(),
                files={"srt/managers/schedule_policy.py": b"def fn():\n    return 2\n"},
                when_busy=BusyPolicy.KEEP,
            )
        )
        self.assertFalse(refused.success)
        self.assertIn("keep", refused.message)

        mgr_keep, tree_keep, _, events = _make_manager(
            files={"srt/managers/schedule_policy.py": b"def fn():\n    return 1\n"},
            update_plan=_runtime_plan(allow_busy_keep=True),
        )
        ok = mgr_keep.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.COMMIT,
                base_digest=tree_keep.tree_digest(),
                files={"srt/managers/schedule_policy.py": b"def fn():\n    return 2\n"},
                when_busy=BusyPolicy.KEEP,
            )
        )
        self.assertTrue(ok.success)
        self.assertNotIn("flush_kv_cache", events)

    def test_commit_model_forward_full_order_with_kernels_and_backends(self):
        adapter = _FakeKernelAdapter()
        mgr, tree, sched, events = _make_manager(
            files={
                "srt/layers/logits_processor.py": b"def fn():\n    return 1\n",
                "kernels/jit/csrc/add_constant.cuh": b"// old\n",
            },
            update_plan=_forward_plan(rerun=(Stage.BACKENDS, Stage.GRAPHS)),
            kernel_adapter=adapter,
        )
        base = tree.tree_digest()
        candidate_files = {
            "srt/layers/logits_processor.py": b"def fn():\n    return 2\n",
            "kernels/jit/csrc/add_constant.cuh": b"// new\n",
        }

        # Commit before prepare fails BEFORE graph release.
        no_prep = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.COMMIT,
                base_digest=base,
                files=candidate_files,
            )
        )
        self.assertFalse(no_prep.success)
        self.assertIn("prepare first", no_prep.message)
        self.assertNotIn("release_all_graphs", events)

        # Prepare stages copy, builds kernel, cleans up staging copy.
        prep = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.PREPARE,
                base_digest=base,
                files=candidate_files,
            )
        )
        self.assertTrue(prep.success)
        self.assertEqual(tree.staged_dirs, tree.cleaned_dirs)
        events.clear()

        # Commit runs exact forward layer-by-layer sequence.
        reply = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.COMMIT,
                base_digest=base,
                files=candidate_files,
            )
        )
        self.assertTrue(reply.success)
        self.assertEqual(sched.aborted_reasons, [])
        self.assertEqual(
            events,
            [
                "drain:refuse",
                "wait_for_launched_forward",
                "capture_weight_storage_manifest",
                "capture_replaceable_refs",
                "release_all_graphs",
                "write_files",
                "swap:srt/layers/logits_processor.py",
                "activate_kernels",
                "flush_kv_cache",
                "reset_derived_caches",
                "rerun_attention_backends",
                "recapture_all_graphs",
                "verify_loaded_code",
                "verify_weight_storages_unchanged",
                "verify_no_stale_refs",
                "run_probation_warmup",
                "record_swap:srt/layers/logits_processor.py::fn",
            ],
        )

    def test_commit_rejects_kernel_inventory_drift_before_release(self):
        adapter = _FakeKernelAdapter()
        mgr, tree, _, events = _make_manager(
            files={"kernels/jit/csrc/add_constant.cuh": b"// old\n"},
            update_plan=_forward_plan(),
            kernel_adapter=adapter,
        )
        base = tree.tree_digest()
        files = {"kernels/jit/csrc/add_constant.cuh": b"// new\n"}
        self.assertTrue(
            mgr.handle(
                LiveUpdateRequest(
                    phase=TransactionPhase.PREPARE,
                    base_digest=base,
                    files=files,
                )
            ).success
        )
        # Serving lazily loads a second specialization during prepare.
        adapter.specs.append(
            KernelBuildSpec(
                family=KernelFamily.SGLANG_JIT,
                uri="add_constant_fp16",
                source_paths=("kernels/jit/csrc/add_constant.cuh",),
            )
        )
        events.clear()
        reply = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.COMMIT,
                base_digest=base,
                files=files,
            )
        )
        self.assertFalse(reply.success)
        self.assertIn("inventory changed", reply.message)
        self.assertNotIn("release_all_graphs", events)

    def test_commit_post_release_failure_restores_tree_and_aborts_rank(self):
        fwd = _FakeForwardStages(stale_refs=["AttentionBackend@0x1234"])
        mgr, tree, sched, _ = _make_manager(
            update_plan=_forward_plan(), stages_adapter=fwd
        )
        old_digest = tree.tree_digest()
        reply = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.COMMIT,
                base_digest=old_digest,
                files={"srt/layers/logits_processor.py": b"def fn():\n    return 2\n"},
            )
        )
        self.assertFalse(reply.success)
        self.assertIn("stale reference", reply.message)
        self.assertEqual(tree.tree_digest(), old_digest)
        self.assertEqual(mgr.state, EngineState.UNHEALTHY)
        self.assertEqual(len(sched.aborted_reasons), 1)

    def test_commit_model_forward_skips_backend_rerun_when_only_graphs_dirty(self):
        fwd = _FakeForwardStages()
        mgr, tree, _, events = _make_manager(
            update_plan=_forward_plan(rerun=(Stage.GRAPHS,)),
            stages_adapter=fwd,
        )
        reply = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.COMMIT,
                base_digest=tree.tree_digest(),
                files={"srt/layers/logits_processor.py": b"def fn():\n    return 2\n"},
            )
        )
        self.assertTrue(reply.success)
        self.assertFalse(fwd.backends_included_in_refs)
        self.assertNotIn("rerun_attention_backends", events)
        self.assertIn("recapture_all_graphs", events)

    def test_rollback_discards_prepare_or_reverts_commit(self):
        # Pending prepare with no commits is discarded cleanly.
        adapter = _FakeKernelAdapter()
        mgr_prep, tree_prep, _, _ = _make_manager(
            files={"kernels/jit/csrc/add_constant.cuh": b"// old\n"},
            update_plan=_forward_plan(),
            kernel_adapter=adapter,
        )
        base_prep = tree_prep.tree_digest()
        self.assertTrue(
            mgr_prep.handle(
                LiveUpdateRequest(
                    phase=TransactionPhase.PREPARE,
                    base_digest=base_prep,
                    files={"kernels/jit/csrc/add_constant.cuh": b"// new\n"},
                )
            ).success
        )
        discarded = mgr_prep.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.ROLLBACK,
                base_digest=base_prep,
            )
        )
        self.assertTrue(discarded.success)
        self.assertIn("discarded pending prepare", discarded.message)

        # Committed update rolls back via a fresh commit to the previous snapshot.
        mgr, tree, _, _ = _make_manager(
            files={"srt/managers/schedule_policy.py": b"def fn():\n    return 1\n"},
            update_plan=_runtime_plan(),
        )
        orig_digest = tree.tree_digest()
        committed = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.COMMIT,
                base_digest=orig_digest,
                files={"srt/managers/schedule_policy.py": b"def fn():\n    return 2\n"},
            )
        )
        self.assertTrue(committed.success)
        self.assertNotEqual(tree.tree_digest(), orig_digest)

        rolled = mgr.handle(
            LiveUpdateRequest(
                phase=TransactionPhase.ROLLBACK,
                base_digest=committed.tree_digest,
            )
        )
        self.assertTrue(rolled.success)
        self.assertEqual(tree.tree_digest(), orig_digest)


class TestHttpCoordinatorContracts(CustomTestCase):
    def test_http_coordinator_vetoes_http_code_and_path_traversal(self):
        tree = _FakeSourceTree(
            {"srt/entrypoints/http_server.py": b"def route():\n    return 1\n"}
        )
        http_rec = _FakeStageRecorder(
            kind=ProcessKind.HTTP,
            functions={
                "srt/entrypoints/http_server.py::route": {Stage.BOOT: ("route",)}
            },
        )
        sup = _FakeHttpSupervisor()
        coord = HttpLiveUpdateCoordinator(
            source_tree=tree,
            supervisor=sup,
            http_recorder=http_rec,
            differ=_FakeDiffer(
                {
                    "srt/entrypoints/http_server.py": FileDiff(
                        path="srt/entrypoints/http_server.py", changed=("route",)
                    )
                }
            ),
            max_request_bytes=64,
        )

        # Path traversal blocked.
        bad_path = asyncio.run(
            coord.handle_http_request(
                LiveUpdateRequest(
                    phase=TransactionPhase.CHECK,
                    base_digest=tree.tree_digest(),
                    files={"../etc/passwd": b"x"},
                )
            )
        )
        self.assertFalse(bad_path.success)
        self.assertIn("escapes", bad_path.message)

        # Oversize payload blocked.
        oversize = asyncio.run(
            coord.handle_http_request(
                LiveUpdateRequest(
                    phase=TransactionPhase.CHECK,
                    base_digest=tree.tree_digest(),
                    files={"srt/a.py": b"x" * 100},
                )
            )
        )
        self.assertFalse(oversize.success)
        self.assertIn("exceeds limit", oversize.message)

        # Edit to HTTP-process function vetoed as FULL_RESTART.
        vetoed = asyncio.run(
            coord.handle_http_request(
                LiveUpdateRequest(
                    phase=TransactionPhase.CHECK,
                    base_digest=tree.tree_digest(),
                    files={
                        "srt/entrypoints/http_server.py": b"def route():\n    return 2\n"
                    },
                )
            )
        )
        self.assertFalse(vetoed.success)
        self.assertEqual(vetoed.update_plan.level, UpdateLevel.FULL_RESTART)
        self.assertEqual(sup.dispatched, [])

        # Concurrent transaction rejected while one is in flight.
        req = LiveUpdateRequest(
            phase=TransactionPhase.CHECK,
            base_digest=tree.tree_digest(),
        )
        self.assertIsNone(coord.begin_in_http_process(req))
        concurrent = coord.begin_in_http_process(req)
        self.assertIsNotNone(concurrent)
        self.assertFalse(concurrent.success)
        self.assertIn("already in flight", concurrent.message)
        coord.end_in_http_process(req)

    def test_http_restart_restores_tree_on_failure_and_updates_info_on_success(self):
        tree = _FakeSourceTree({"srt/a.py": b"old"})
        failing_sup = _FakeHttpSupervisor(restart_exc=TimeoutError("rank hung"))
        coord = HttpLiveUpdateCoordinator(source_tree=tree, supervisor=failing_sup)
        old_digest = tree.tree_digest()
        fail_reply = asyncio.run(
            coord.handle_http_request(
                LiveUpdateRequest(
                    phase=TransactionPhase.RESTART,
                    base_digest=old_digest,
                    files={"srt/a.py": b"new"},
                )
            )
        )
        self.assertFalse(fail_reply.success)
        self.assertEqual(tree.tree_digest(), old_digest)
        self.assertEqual(failing_sup.updating_history, [True, False])

        ok_sup = _FakeHttpSupervisor()
        coord_ok = HttpLiveUpdateCoordinator(source_tree=tree, supervisor=ok_sup)
        ok_reply = asyncio.run(
            coord_ok.handle_http_request(
                LiveUpdateRequest(
                    phase=TransactionPhase.RESTART,
                    base_digest=old_digest,
                    files={"srt/a.py": b"new"},
                )
            )
        )
        self.assertTrue(ok_reply.success)
        self.assertNotEqual(ok_reply.tree_digest, old_digest)
        self.assertEqual(
            ok_sup.updated_scheduler_info,
            {"max_req_len": 8192, "max_req_input_len": 4096},
        )


class TestHelpersAndPackageBoundaries(CustomTestCase):
    def test_code_swapper_apply_batch_rolls_back_in_reverse_order(self):
        events: list[str] = []
        swapper = _FakeCodeSwapper(events=events, fail_on_path="srt/b.py")
        changes = [
            FileChange(path="srt/a.py", old_content=b"a1", new_content=b"a2"),
            FileChange(path="srt/b.py", old_content=b"b1", new_content=b"b2"),
        ]
        with self.assertRaisesRegex(RuntimeError, "swap failed"):
            swapper.apply_batch(changes)
        self.assertEqual(
            events, ["swap:srt/a.py", "swap:srt/b.py", "rollback_swap:srt/a.py"]
        )

    def test_kernel_manager_enforces_build_cap_and_toolchain(self):
        adapter = _FakeKernelAdapter(cap=0)
        km = KernelManager([adapter])
        tree = _FakeSourceTree({"kernels/jit/csrc/add_constant.cuh": b""})
        specs, refusals = km.affected_builds(
            ["kernels/jit/csrc/add_constant.cuh"], tree
        )
        self.assertEqual(specs, [])
        self.assertTrue(any("cap" in r for r in refusals))

        triton = TritonKernelAdapter()
        supported, unsupported = KernelManager([triton]).probe_toolchains()
        self.assertEqual(supported, frozenset())
        self.assertIn(KernelFamily.TRITON, unsupported)

    def test_cli_stages_subcommand_and_parser(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = live_update_main.main(["stages"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Scheduler.init_all_cuda_graphs", out)
        self.assertIn("ModelRunner.forward", out)

    def test_stdlib_only_and_module_decoupling(self):
        """Every module in live_update uses stdlib only, and parallel parts
        share only ``schema`` at runtime."""
        package = "sglang.srt.live_update"
        all_modules = [
            schema,
            recorder,
            source_tree,
            differ,
            plan,
            table_check,
            scheduler,
            swap,
            stages,
            kernels,
            manager,
            live_update_main,
        ]
        stdlib = sys.stdlib_module_names | {"__future__"}

        def runtime_imports(mod) -> set[str]:
            """Imports outside ``if TYPE_CHECKING:`` blocks."""
            tree = ast.parse(inspect.getsource(mod))
            found: set[str] = set()

            def visit(stmts) -> None:
                for node in stmts:
                    if isinstance(node, ast.If):
                        test = node.test
                        if (
                            isinstance(test, ast.Name) and test.id == "TYPE_CHECKING"
                        ) or (
                            isinstance(test, ast.Attribute)
                            and test.attr == "TYPE_CHECKING"
                        ):
                            continue
                        visit(node.body)
                        visit(node.orelse)
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            found.add(alias.name)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        found.add(node.module)

            visit(tree.body)
            return found

        for mod in all_modules:
            imports = runtime_imports(mod)
            for name in imports:
                top = name.split(".")[0]
                self.assertTrue(
                    top in stdlib or name.startswith(package),
                    f"{mod.__name__} has non-stdlib import {name!r}",
                )

        # schema imports nothing from sglang.
        self.assertFalse([n for n in runtime_imports(schema) if n.startswith("sglang")])

        # Parallel roadmap leaf modules share only schema at runtime.
        leaf_modules = [
            recorder,
            source_tree,
            differ,
            plan,
            scheduler,
            swap,
            stages,
            kernels,
        ]
        for mod in leaf_modules:
            pkg_imports = {n for n in runtime_imports(mod) if n.startswith(package)}
            self.assertLessEqual(
                pkg_imports,
                {f"{package}.schema"},
                f"{mod.__name__} couples to sibling modules: {pkg_imports}",
            )

    def test_roadmap_stubs_raise_not_implemented_with_issue_reference(self):
        tree = _FakeSourceTree({})
        rec = _FakeStageRecorder()
        stubs = [
            lambda: recorder.arm(),
            lambda: recorder.load_records([]),
            lambda: source_tree.running_from_engine_copy(),
            lambda: source_tree.reexec_from_engine_copy(),
            lambda: differ.diff_source("", ""),
            lambda: plan.level_of([]),
            lambda: plan.plan([], []),
            lambda: plan.merge_rank_plans([]),
            lambda: plan.format_plan(_runtime_plan()),
            lambda: table_check.check_stage_table(),
            lambda: table_check.source_files(),
            lambda: scheduler.reap_processes([]),
            lambda: swap.apply("a.py", "", ""),
            lambda: swap.rollback(SwapReport(path="a.py")),
            lambda: stages.compute_forward_code_digest(tree, rec),
            lambda: SglangJitKernelAdapter().check_toolchain(),
            lambda: FlashInferKernelAdapter().check_toolchain(),
        ]
        for call in stubs:
            with self.assertRaisesRegex(NotImplementedError, "#55337"):
                call()


if __name__ == "__main__":
    unittest.main()
