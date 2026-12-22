"""Parent coordinator and rank-side lockstep steps for live code updates (Part 1.6).

``LiveUpdateManager`` lives in the surviving HTTP / ``TokenizerManager`` parent
process: it owns the single ``SourceTree``, runs out-of-rank kernel builds at
``prepare``, serializes write transactions, drives TP ranks across four named
quorum barriers (``QUIESCE -> SWAP_AND_FLUSH -> REBUILD_AND_VERIFY -> FINALIZE``),
and warm-restarts the worker group if a rank fails after releasing CUDA graphs.

``RankUpdater`` lives in each TP ``Scheduler`` process and executes rank-local
steps, turning worker exceptions into structured ``RankStepReply`` payloads so
no error kills ``Scheduler`` with ``SIGQUIT`` (while letting
``LiveUpdateLoopReentry`` unwind the loop in Part 5).
"""

from __future__ import annotations

import enum
import hashlib
import json
import logging
import math
import os
import sys
import threading
import time
import types
import uuid
from collections import deque
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

import msgspec

from sglang.srt.live_update import plan as _plan_mod
from sglang.srt.live_update import recorder as _recorder_mod
from sglang.srt.live_update import stages as _stages_mod
from sglang.srt.live_update import swap as _swap_mod
from sglang.srt.live_update.graph_lifecycle import (
    GraphCommand,
    GraphResult,
    RankGraphState,
)
from sglang.srt.live_update.kernels import (
    KernelAdapter,
    KernelBuild,
    TritonKernelAdapter,
    snapshot_triton_compiled_kernels,
    validate_kernel_builds,
)
from sglang.srt.live_update.plan import FileChange, Level, Plan
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.scheduler import LiveUpdateLoopReentry, RankScheduler
from sglang.srt.live_update.source_tree import (
    SourceTree,
    StaleTreeError,
    _PlanView,
    validate_rel_path,
)
from sglang.srt.live_update.stages import ResetRegistry, WeightCorruptedError
from sglang.srt.live_update.state_guard import (
    ResourceReport,
    Snapshot,
    StateGuard,
    agree,
    coverage_gaps,
)
from sglang.srt.live_update.swap import SwapReport

logger = logging.getLogger(__name__)

_UNRECOVERABLE_ERROR_TOKENS = (
    "illegal memory access",
    "illegal address",
    "device-side assert",
    "cudaerrorillegaladdress",
    "nccl",
    "communicator",
)


# Reserve space for the launch tree and the current head in addition to
# every reachable rollback target. Repeated digests still count as separate
# undo steps (they can carry different kernel bindings).
_ROLLBACK_LIMIT = 8
_TREE_LIMIT = _ROLLBACK_LIMIT + 2


class Phase(str, enum.Enum):
    CHECK = "check"
    PREPARE = "prepare"
    COMMIT = "commit"
    ROLLBACK = "rollback"
    RESTART = "restart"
    STATUS = "status"


class EngineState(str, enum.Enum):
    SERVING = "serving"
    PREPARING = "preparing"
    UPDATING = "updating"
    RESTARTING = "restarting"
    UNHEALTHY = "unhealthy"


class RankStep(str, enum.Enum):
    SNAPSHOT = "snapshot"
    GRAPH_WARMUP = "graph_warmup"
    QUIESCE = "quiesce"
    ABORT = "abort"
    GRAPH_PREFLIGHT = "graph_preflight"
    GRAPH_DECIDE = "graph_decide"
    SWAP_AND_FLUSH = "swap_and_flush"
    REBUILD_AND_VERIFY = "rebuild_and_verify"
    GRAPH_COMPENSATE = "graph_compensate"
    GRAPH_DISCARD = "graph_discard"
    REFRESH_BUDGET = "refresh_budget"
    FAST_UNDO = "fast_undo"
    FINALIZE = "finalize"
    GRAPH_GC = "graph_gc"
    RESUME = "resume"
    UNDO = "undo"


class RankStepReply(msgspec.Struct, frozen=True, kw_only=True):
    rank: int
    pid: int
    generation: int
    tx_id: str
    step: RankStep
    ok: bool = True
    busy: bool = False
    weights_corrupted: bool = False
    error: str = ""
    record: Optional[StageRecord] = None
    previous_kernels: tuple[KernelBuild, ...] = ()
    can_stash_graph: bool = False
    stashed_graph_epoch: str = ""
    graph_stash_ready: bool = True
    resources: Optional[ResourceReport] = None
    free_after_swap: Optional[int] = None
    stash_intact: bool = False
    # Optional PR #57046 CUDA Graph reuse protocol fields (all default-empty when disabled).
    graph_action: str = ""
    graph_result: str = ""
    graph_reasons: tuple[str, ...] = ()
    graph_epoch: str = ""
    graph_cohort_id: str = ""
    graph_receipt_id: str = ""
    graph_applied: bool = False
    graph_pending: int = 0
    graph_attempt: int = 0
    graph_metadata_digest: str = ""
    graph_restart_reasons: tuple[str, ...] = ()
    graph_released: int = 0
    previous_real_kernels: tuple[KernelBuild, ...] = ()
    graph_receipt_summary: Optional[dict[str, Any]] = None


class PreparedUpdate(msgspec.Struct, frozen=True, kw_only=True):
    tx_id: str
    base_digest: str
    candidate_digest: str
    weight_digest: str
    forward_digest: str
    plan: Plan
    loaded_kernels: tuple[str, ...] = ()
    kernel_builds: tuple[KernelBuild, ...] = ()


class LiveUpdateReply(msgspec.Struct, frozen=True, kw_only=True):
    success: bool
    message: str = ""
    tx_id: str = ""
    error_code: str = ""
    tree_digest: str = ""  # of the tree the engine runs after the phase
    graph_action: str = ""
    plan: Optional[Plan] = None
    status: Optional[LiveUpdateStatus] = None
    seconds: dict[str, float] = {}


class LiveUpdateStatus(msgspec.Struct, frozen=True, kw_only=True):
    tree_digest: str
    enabled: bool = True
    ready: bool = True
    state: EngineState = EngineState.SERVING
    weight_digest: str = ""
    forward_digest: str = ""
    # Live updates since the ranks started; 0 means they run as after a cold start.
    updates: int = 0
    rollback_depth: int = 0
    retained_versions: int = 0
    loaded_kernels: dict[str, str] = {}
    last_error: str = ""


class WorkerSupervisor(Protocol):
    """Parent-process transport and lifecycle hooks implemented by the engine host."""

    def expected_processes(self) -> Sequence[tuple[ProcessRole, int, int, int]]:
        """Authoritative live ``(role, rank, pid, generation)`` roster."""

    def collect_records(self, deadline_s: float = 30.0) -> list[StageRecord]:
        """Snapshot StageRecords of HTTP, Detokenizer, all TP ranks, and WeightDaemon."""

    def run_rank_step(
        self,
        tx_id: str,
        step: RankStep,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
        deadline_s: float = 120.0,
    ) -> list[RankStepReply]:
        """Broadcast ``step`` to every TP rank in lockstep and collect named replies."""

    def warm_restart(
        self,
        tree_digest: str,
        weight_digest: str,
        forward_digest: str,
        reload_weights: bool,
        invalidate_graph_archive: bool,
        active_kernels: Sequence[KernelBuild] = (),
        deadline_s: float = 120.0,
    ) -> None:
        """Respawn TP ranks and detokenizer on ``tree_digest`` while HTTP stays up (Part 2).

        Reuses ``WeightCacheDaemon`` (#53081 ``LoadSpec`` / #51486 ``SnapshotManifest``)
        when ``reload_weights`` is False, and forces a new weight generation when True.
        """


class _Deadline:
    def __init__(self, deadline_s: float) -> None:
        if not math.isfinite(deadline_s) or deadline_s <= 0.0:
            raise ValueError(
                f"deadline_s must be a positive finite number, got {deadline_s!r}"
            )
        self._start = time.monotonic()
        self._end = self._start + deadline_s

    def elapsed(self) -> float:
        return round(time.monotonic() - self._start, 4)

    def remaining(self, *, floor_s: float = 0.0) -> float:
        rem = self._end - time.monotonic()
        if rem <= 0.0:
            if floor_s > 0.0:
                return floor_s
            raise TimeoutError("live update deadline exceeded")
        return rem


def _plan_digest(p: Plan) -> str:
    encoded = json.dumps(msgspec.to_builtins(p), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _module_name_for_rel_path(rel_path: str) -> Optional[str]:
    norm = validate_rel_path(rel_path)
    if not norm.endswith(".py"):
        return None
    stem = norm[:-3]
    if stem == "__init__":
        return "sglang"
    if stem.endswith("/__init__"):
        return "sglang." + stem[: -len("/__init__")].replace("/", ".")
    return "sglang." + stem.replace("/", ".")


class _RankTx:
    def __init__(self, tx_id: str) -> None:
        self.tx_id = tx_id
        self.state = "quiesced"
        self.baseline_sig = b""
        self.preflight_model_sig = b""
        self.swap_reports: list[SwapReport] = []
        self.kernel_undos: list[tuple[KernelAdapter, list[KernelBuild]]] = []
        self.unloaded_edited_modules: list[str] = []
        self.reenter_event_loop: bool = False
        self.before: Optional[Snapshot] = None
        self.pending_budget: Optional[int] = None
        # Rank-local PR #57046 CUDA Graph reuse state (never serialized across processes).
        self.graph_route: str = ""
        self.graph_attempt: int = 0
        self.graph_cmd: Optional[GraphCommand] = None
        self.graph_jobs: list[Any] = []
        self.previous_real_builds: list[KernelBuild] = []
        self.graph_plan: Any = None
        self.op_impls: dict[str, Any] = {}
        self.graph_receipt: Any = None
        self.graph_applied: bool = False
        self.pre_swap_triton_pins: list[Any] = []
        self.backend_lease = None


class RankUpdater:
    """Rank-local executor hosted inside each TP ``Scheduler`` process."""

    def __init__(
        self,
        rank: int,
        scheduler: RankScheduler,
        kernels: Sequence[KernelAdapter] = (),
        resets: Optional[ResetRegistry] = None,
        pid: Optional[int] = None,
        generation: int = 0,
        snapshot_fn: Callable[[], Optional[StageRecord]] = _recorder_mod.snapshot,
        module_lookup_fn: Optional[Callable[[str], Optional[types.ModuleType]]] = None,
        swap_apply_fn: Callable[..., SwapReport] = _swap_mod.apply,
        swap_verify_fn: Callable[..., None] = _swap_mod.verify,
        swap_rollback_fn: Callable[[SwapReport], None] = _swap_mod.rollback,
        teardown_fn: Callable[..., bytes] = _stages_mod.teardown_before_swap,
        rebuild_fn: Callable[..., None] = _stages_mod.rebuild,
        state_guard: Optional[StateGuard] = None,
        graph_state: Optional[RankGraphState] = None,
    ):
        self._rank = rank
        self._scheduler = scheduler
        self._kernels = tuple(kernels)
        self._resets = resets if resets is not None else ResetRegistry()
        self._pid = os.getpid() if pid is None else pid
        self._generation = generation
        self._snapshot_fn = snapshot_fn
        self._module_lookup = (
            module_lookup_fn
            if module_lookup_fn is not None
            else lambda mod_name: sys.modules.get(mod_name)
        )
        self._swap_apply_fn = swap_apply_fn
        self._swap_verify_fn = swap_verify_fn
        self._swap_rollback_fn = swap_rollback_fn
        self._teardown_fn = teardown_fn
        self._rebuild_fn = rebuild_fn
        self._state_guard = state_guard
        self._graph_state = graph_state
        self._tx: Optional[_RankTx] = None
        self._last_finalized_tx: str = ""

    @property
    def resets(self) -> ResetRegistry:
        return self._resets

    def _reply(
        self,
        tx_id: str,
        step: RankStep,
        *,
        ok: bool = True,
        busy: bool = False,
        weights_corrupted: bool = False,
        error: str = "",
        record: Optional[StageRecord] = None,
        previous_kernels: tuple[KernelBuild, ...] = (),
        can_stash_graph: bool = False,
        stashed_graph_epoch: str = "",
        graph_stash_ready: bool = True,
        resources: Optional[ResourceReport] = None,
        free_after_swap: Optional[int] = None,
        stash_intact: bool = False,
        graph_action: str = "",
        graph_result: str = "",
        graph_reasons: tuple[str, ...] = (),
        graph_epoch: str = "",
        graph_cohort_id: str = "",
        graph_receipt_id: str = "",
        graph_applied: bool = False,
        graph_pending: int = 0,
        graph_attempt: int = 0,
        graph_metadata_digest: str = "",
        graph_restart_reasons: tuple[str, ...] = (),
        graph_released: int = 0,
        previous_real_kernels: tuple[KernelBuild, ...] = (),
        graph_receipt_summary: Optional[dict[str, Any]] = None,
    ) -> RankStepReply:
        return RankStepReply(
            rank=self._rank,
            pid=self._pid,
            generation=self._generation,
            tx_id=tx_id,
            step=step,
            ok=ok,
            busy=busy,
            weights_corrupted=weights_corrupted,
            error=error,
            record=record,
            previous_kernels=previous_kernels,
            can_stash_graph=can_stash_graph,
            stashed_graph_epoch=stashed_graph_epoch,
            graph_stash_ready=graph_stash_ready,
            resources=resources,
            free_after_swap=free_after_swap,
            stash_intact=stash_intact,
            graph_action=graph_action,
            graph_result=graph_result,
            graph_reasons=graph_reasons,
            graph_epoch=graph_epoch,
            graph_cohort_id=graph_cohort_id,
            graph_receipt_id=graph_receipt_id,
            graph_applied=graph_applied,
            graph_pending=graph_pending,
            graph_attempt=graph_attempt,
            graph_metadata_digest=graph_metadata_digest,
            graph_restart_reasons=graph_restart_reasons,
            graph_released=graph_released,
            previous_real_kernels=previous_real_kernels,
            graph_receipt_summary=graph_receipt_summary,
        )

    def _require_tx(self, tx_id: str, expected_state: str) -> _RankTx:
        ctx = self._tx
        if ctx is None or ctx.tx_id != tx_id:
            raise RuntimeError(f"No active rank transaction for tx_id={tx_id!r}")
        if ctx.state != expected_state:
            raise RuntimeError(
                f"Invalid step order for tx_id={tx_id!r}: state={ctx.state!r}, expected={expected_state!r}"
            )
        return ctx

    def handle_step(
        self,
        tx_id: str,
        step: RankStep,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
        graph_command: Optional[GraphCommand] = None,
    ) -> RankStepReply:
        """Execute one lockstep barrier step on this rank without crashing Scheduler."""
        try:
            if step == RankStep.SNAPSHOT:
                return self._reply(tx_id, step, record=self._snapshot_fn())
            if step == RankStep.GRAPH_WARMUP:
                return self._step_graph_warmup(tx_id, kernel_builds)
            if step == RankStep.QUIESCE:
                return self._step_quiesce(tx_id)
            if step == RankStep.ABORT:
                return self._step_abort(tx_id)
            if step == RankStep.GRAPH_PREFLIGHT:
                return self._step_graph_preflight(
                    tx_id=tx_id,
                    plan=plan,
                    kernel_builds=kernel_builds,
                    graph_command=graph_command,
                )
            if step == RankStep.GRAPH_DECIDE:
                return self._step_graph_decide(
                    tx_id=tx_id,
                    plan=plan,
                    graph_command=graph_command,
                    old_files=old_files,
                    files=files,
                )
            if step == RankStep.SWAP_AND_FLUSH:
                return self._step_swap_and_flush(
                    tx_id=tx_id,
                    old_files=old_files or {},
                    files=files or {},
                    plan=plan,
                    kernel_builds=kernel_builds,
                    graph_command=graph_command,
                )
            if step == RankStep.REBUILD_AND_VERIFY:
                return self._step_rebuild_and_verify(
                    tx_id=tx_id, plan=plan, graph_command=graph_command
                )
            if step == RankStep.GRAPH_COMPENSATE:
                return self._step_graph_compensate(
                    tx_id=tx_id, graph_command=graph_command
                )
            if step == RankStep.GRAPH_DISCARD:
                return self._step_graph_discard(
                    tx_id=tx_id, graph_command=graph_command
                )
            if step == RankStep.REFRESH_BUDGET:
                return self._step_refresh_budget(tx_id=tx_id, plan=plan)
            if step == RankStep.FAST_UNDO:
                return self._step_fast_undo(tx_id=tx_id, plan=plan)
            if step == RankStep.FINALIZE:
                return self._step_finalize(tx_id, graph_command=graph_command)
            if step == RankStep.GRAPH_GC:
                return self._step_graph_gc(tx_id=tx_id, graph_command=graph_command)
            if step == RankStep.RESUME:
                return self._step_resume(tx_id)
            if step == RankStep.UNDO:
                return self._step_undo(tx_id)
            return self._reply(
                tx_id, step, ok=False, error=f"Unsupported rank step: {step}"
            )
        except LiveUpdateLoopReentry:
            raise
        except WeightCorruptedError as exc:
            return self._reply(
                tx_id, step, ok=False, weights_corrupted=True, error=str(exc)
            )
        except Exception as exc:
            from sglang.srt.live_update.cuda_graph.spec import (
                GraphDispatchRefused,
                GraphRollbackError,
                GraphUpdateRefused,
            )

            g_res = ""
            if not LiveUpdateManager._is_recoverable_error(str(exc)):
                g_res = GraphResult.FATAL.value
            elif isinstance(exc, GraphRollbackError):
                g_res = GraphResult.ROLLBACK_FAILED.value
            elif isinstance(exc, (GraphDispatchRefused, GraphUpdateRefused)):
                g_res = GraphResult.REFUSED_CLEAN.value
            intact = bool(getattr(self._scheduler, "stashed_graph_epoch", ""))
            ctx = self._tx
            return self._reply(
                tx_id,
                step,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                stash_intact=intact,
                graph_result=g_res,
                graph_applied=bool(ctx is not None and ctx.graph_applied),
                graph_attempt=int(
                    graph_command.attempt if graph_command is not None else 0
                ),
            )

    def _discard_adapter_staged(self, tx_id: str) -> None:
        for adapter in self._kernels:
            fn = getattr(adapter, "discard_staged_bindings", None)
            if callable(fn):
                try:
                    fn(tx_id)
                except Exception:
                    pass

    def _step_graph_warmup(self, tx_id, builds):
        """Start or poll compilation. Never close admission or wait on the scheduler."""
        if self._tx is not None:
            raise RuntimeError("cannot precompile during a rank transaction")
        pending = False
        for adapter in self._kernels:
            if not isinstance(adapter, TritonKernelAdapter) or self._graph_state is None:
                continue
            try:
                if builds and not adapter.warmup_pending():
                    (build,) = builds
                    active = self._graph_state.active
                    entries = active.graph_step.updater.registry.entries()
                    adapter.prepare_moe(tx_id, build, entries)
                pending |= adapter.poll_warmup()
            except Exception as exc:
                if not LiveUpdateManager._is_recoverable_error(str(exc)):
                    raise
                logger.info("Triton MoE graph warmup skipped: %s", type(exc).__name__)
        return self._reply(tx_id, RankStep.GRAPH_WARMUP, busy=pending)

    def graph_warmup_pending(self) -> bool:
        return any(
            isinstance(a, TritonKernelAdapter) and a.warmup_pending()
            for a in self._kernels
        )

    def _step_quiesce(self, tx_id: str) -> RankStepReply:
        if self._tx is not None:
            raise RuntimeError(
                f"Rank already holds active tx_id={self._tx.tx_id!r} (state={self._tx.state!r})"
            )
        # A timed-out prepare can leave a compile finishing in the background.
        if self.graph_warmup_pending() or not self._scheduler.is_fully_idle():
            return self._reply(
                tx_id, RankStep.QUIESCE, ok=False, busy=True, error="engine is busy"
            )
        self._scheduler.set_live_update_gate(True)
        try:
            rec = self._snapshot_fn()
            if rec is None:
                rec = StageRecord(
                    pid=self._pid,
                    role=ProcessRole.RANK,
                    rank=self._rank,
                    generation=self._generation,
                    coverage_complete=False,
                )
            self._tx = _RankTx(tx_id)
            if self._state_guard is not None:
                self._tx.before = self._state_guard.snapshot()
            can_stash_fn = getattr(self._scheduler, "can_stash_cuda_graphs", None)
            can_stash = bool(can_stash_fn()) if callable(can_stash_fn) else False
            stashed_ep = str(getattr(self._scheduler, "stashed_graph_epoch", "") or "")
            g_epoch = ""
            g_cohort = ""
            g_receipt = ""
            g_pending = 0
            if self._graph_state is not None:
                self._graph_state.refresh_active_ownership()
                act = self._graph_state.active
                g_epoch = act.epoch
                g_cohort = act.cohort_id
                g_receipt = act.top_receipt_id()
                g_pending = int(getattr(act.graph_step, "pending", 0))
            return self._reply(
                tx_id,
                RankStep.QUIESCE,
                record=rec,
                can_stash_graph=can_stash,
                stashed_graph_epoch=stashed_ep,
                resources=(
                    self._tx.before.report if self._tx.before is not None else None
                ),
                graph_epoch=g_epoch,
                graph_cohort_id=g_cohort,
                graph_receipt_id=g_receipt,
                graph_pending=g_pending,
            )
        except Exception:
            self._scheduler.set_live_update_gate(False)
            self._tx = None
            raise

    def _step_abort(self, tx_id: str) -> RankStepReply:
        if self._tx is not None and self._tx.tx_id != tx_id:
            raise RuntimeError(
                f"Cannot abort tx_id={tx_id!r}; rank holds {self._tx.tx_id!r}"
            )
        if self._tx is not None and self._tx.state not in (
            "quiesced",
            "graph_preflighted",
            "graph_decided",
            "rewound",
            "fast_undone",
        ):
            raise RuntimeError(f"Cannot abort pre-release in state={self._tx.state!r}")
        if self._tx is not None and self._tx.pending_budget is not None:
            raise RuntimeError("DeepGEMM budget refresh still pending after fast undo")
        self._discard_adapter_staged(tx_id)
        self._tx = None
        self._scheduler.set_live_update_gate(False)
        return self._reply(tx_id, RankStep.ABORT)

    def _step_graph_preflight(
        self,
        *,
        tx_id: str,
        plan: Optional[Plan],
        kernel_builds: Sequence[KernelBuild],
        graph_command: Optional[GraphCommand],
    ) -> RankStepReply:
        if plan is None:
            raise ValueError("RankStep.GRAPH_PREFLIGHT requires a Plan")
        ctx = self._require_tx(tx_id, "quiesced")
        ctx.graph_cmd = graph_command
        if self._graph_state is None:
            ctx.state = "graph_preflighted"
            return self._reply(
                tx_id,
                RankStep.GRAPH_PREFLIGHT,
                graph_action="recapture",
                graph_reasons=("rank graph reuse state is not initialized",),
            )

        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.synchronize()
        ctx.preflight_model_sig = self._scheduler.capture_model_signature()
        self._graph_state.refresh_active_ownership(ctx.preflight_model_sig)
        act = self._graph_state.active
        if act.state != "ACTIVE" or getattr(act.graph_step, "rollback_error", None):
            ctx.state = "graph_preflighted"
            return self._reply(
                tx_id,
                RankStep.GRAPH_PREFLIGHT,
                graph_action="recapture",
                graph_reasons=(
                    getattr(act.graph_step, "rollback_error", None)
                    or f"active cohort state is {act.state}",
                ),
                graph_cohort_id=act.cohort_id,
                graph_epoch=act.epoch,
            )

        prev_real: list[KernelBuild] = []
        if kernel_builds:
            from sglang.srt.live_update.cuda_graph.spec import KernelCommunication
            from sglang.srt.live_update.cuda_graph.step import _graph_inputs

            for adapter in self._kernels:
                matched = [
                    b
                    for b in kernel_builds
                    if (b.family and b.family == adapter.family)
                    or (not b.family and len(self._kernels) == 1)
                ]
                if not matched:
                    continue
                snap_fn = getattr(adapter, "snapshot_bindings", None)
                if not callable(snap_fn):
                    ctx.state = "graph_preflighted"
                    return self._reply(
                        tx_id,
                        RankStep.GRAPH_PREFLIGHT,
                        graph_action="recapture",
                        graph_reasons=(
                            f"adapter {type(adapter).__name__} lacks snapshot_bindings",
                        ),
                        graph_cohort_id=act.cohort_id,
                        graph_epoch=act.epoch,
                    )
                prev_real.extend(snap_fn(matched))
                stage_fn = getattr(adapter, "stage_bindings", None)
                if callable(stage_fn):
                    stage_fn(tx_id, matched)

            # Always preserve real previous bindings even if graph reuse falls back to RECAPTURE.
            ctx.previous_real_builds = prev_real
            jobs = _graph_inputs(self._kernels, prev_real, list(kernel_builds))
            if jobs is None or any(
                mode is not KernelCommunication.LOCAL for _, _, _, mode, _ in jobs
            ):
                ctx.state = "graph_preflighted"
                return self._reply(
                    tx_id,
                    RankStep.GRAPH_PREFLIGHT,
                    graph_action="recapture",
                    graph_reasons=(
                        "kernel adapter cannot certify local graph reuse",
                    ),
                    graph_cohort_id=act.cohort_id,
                    graph_epoch=act.epoch,
                    previous_real_kernels=tuple(prev_real),
                )
            sig_payload = [
                (
                    a.family,
                    mode.value,
                    len(old),
                    [(b.name, b.digest) for b in (*old, *new)],
                )
                for a, old, new, mode, _ in jobs
            ]
            meta_digest = hashlib.sha256(
                json.dumps(sig_payload, sort_keys=True).encode("utf-8")
            ).hexdigest()
            ctx.graph_jobs = jobs
        else:
            meta_digest = "python_only"
            ctx.graph_jobs = []
            ctx.previous_real_builds = []

        ctx.state = "graph_preflighted"
        return self._reply(
            tx_id,
            RankStep.GRAPH_PREFLIGHT,
            graph_action="ready",
            graph_cohort_id=act.cohort_id,
            graph_epoch=act.epoch,
            graph_metadata_digest=meta_digest,
            previous_real_kernels=tuple(prev_real),
        )

    def _step_graph_decide(
        self,
        *,
        tx_id: str,
        plan: Optional[Plan],
        graph_command: Optional[GraphCommand],
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
    ) -> RankStepReply:
        if plan is None:
            raise ValueError("RankStep.GRAPH_DECIDE requires a Plan")
        ctx = self._require_tx(tx_id, "graph_preflighted")
        if self._graph_state is None:
            ctx.state = "graph_decided"
            return self._reply(
                tx_id,
                RankStep.GRAPH_DECIDE,
                graph_action="recapture",
                graph_reasons=("rank graph reuse state is not initialized",),
            )
        from sglang.srt.live_update.cuda_graph.spec import (
            GraphAction,
            GraphPlan,
            GraphUpdateRefused,
            KernelSwap,
            OpSwap,
            RegionSwap,
            communication_error,
        )

        act = self._graph_state.active
        active_entries = (
            act.graph_step.updater.registry.entries()
            if hasattr(act.graph_step, "updater")
            and hasattr(act.graph_step.updater, "registry")
            else None
        )
        swaps: Optional[list[Any]] = []
        op_impls: dict[str, Any] = {}
        unused_mods: set[int] = set()

        for adapter, old, mine, mode, modules in ctx.graph_jobs:
            try:
                try:
                    found = adapter.graph_swaps(
                        old,
                        mine,
                        communication=mode,
                        group=None,
                        active_entries=active_entries,
                    )
                except TypeError:
                    found = adapter.graph_swaps(
                        old, mine, communication=mode, group=None
                    )
            except GraphUpdateRefused:
                swaps = None
                break
            if found is None:
                swaps = None
                break
            extras_fn = getattr(adapter, "consume_graph_swap_extras", None)
            if callable(extras_fn):
                extra_impls, extra_unused = extras_fn()
                op_impls.update(extra_impls)
                unused_mods.update(extra_unused)
            elif not found:
                # Adapter returned explicit empty list without reporting unused modules -> fail closed.
                swaps = None
                break
            for sw in found:
                if isinstance(sw, KernelSwap):
                    if (
                        not sw.old.func
                        or not sw.new.func
                        or not sw.canary_verified
                        or sw.mismatches
                    ):
                        swaps = None
                        break
                elif isinstance(sw, OpSwap):
                    if not sw.canary_verified or sw.mismatches:
                        swaps = None
                        break
                elif isinstance(sw, RegionSwap):
                    if sw.schedule_only or not sw.verified or sw.mismatches:
                        swaps = None
                        break
                else:
                    swaps = None
                    break
                if sw.communication is not mode or communication_error(sw):
                    swaps = None
                    break
                swaps.append(
                    msgspec.structs.replace(
                        sw, source_modules=tuple(sorted(modules))
                    )
                )
            if swaps is None:
                break

        forward_refusals = []
        if swaps is not None and files and old_files and active_entries:
            from sglang.srt.live_update.cuda_graph.forward import (
                FORWARD,
                return_candidate,
                source_swaps,
            )

            by_source = {}
            for fn in plan.functions:
                key = fn.function
                if Stage.GRAPHS not in fn.stages or not (
                    key == FORWARD or return_candidate(key)
                ):
                    continue
                path = key.partition("::")[0]
                by_source.setdefault(path, []).append(key)
            for path, keys in by_source.items():
                old, new = old_files.get(path), files.get(path)
                if not old or not new:
                    continue
                try:
                    mappings = source_swaps(keys, old, new, active_entries)
                except GraphUpdateRefused as exc:
                    # Leave the function uncovered. The planner must still vote
                    # RECAPTURE if it ran during capture, including mixed edits.
                    reason = f"{', '.join(keys)}: {exc}"
                    forward_refusals.append(reason)
                    logger.info("Forward graph reuse refused: %s", reason)
                else:
                    for swap, launcher in mappings:
                        name = swap.region if isinstance(swap, RegionSwap) else swap.op
                        if name in op_impls:
                            swaps = None
                            break
                        swaps.append(swap)
                        op_impls[name] = launcher
                    if swaps is None:
                        break

        if Stage.BACKENDS in plan.rerun and active_entries and swaps == []:
            from sglang.srt.live_update.backend_reuse import (
                BackendLease,
                equivalent_factory,
            )

            if equivalent_factory(plan, old_files, files):
                ctx.backend_lease = BackendLease.capture(
                    getattr(self._scheduler, "runner", None)
                )
                if ctx.backend_lease is not None:
                    # Local decision only. Keep the original plan for the rank
                    # vote and for a fresh backend on any fallback.
                    plan = msgspec.structs.replace(plan, rerun=(Stage.GRAPHS,))

        if swaps is None:
            gp = GraphPlan(
                action=GraphAction.RECAPTURE,
                reasons=("adapter declined or failed canary verification for graph reuse",),
            )
            act.graph_step.graph_plan = gp
        else:
            try:
                gp = act.graph_step.decide(
                    plan=plan,
                    swaps=swaps,
                    verified_unused_modules=tuple(sorted(unused_mods)),
                )
            except TypeError:
                gp = act.graph_step.decide(plan=plan, swaps=swaps)
            except GraphUpdateRefused as exc:
                gp = GraphPlan(action=GraphAction.RECAPTURE, reasons=(str(exc),))
                act.graph_step.graph_plan = gp

        ctx.graph_plan = gp
        ctx.op_impls = op_impls
        ctx.state = "graph_decided"
        return self._reply(
            tx_id,
            RankStep.GRAPH_DECIDE,
            graph_action=gp.action.value,
            graph_reasons=gp.reasons + tuple(forward_refusals),
            graph_cohort_id=act.cohort_id,
            graph_epoch=act.epoch,
        )

    def _activate_rank_kernels(
        self, ctx: _RankTx, kernel_builds: Sequence[KernelBuild]
    ) -> list[KernelBuild]:
        if not kernel_builds:
            return []
        if not self._kernels:
            raise RuntimeError(
                "Kernel builds provided with no KernelAdapter configured"
            )
        all_prev: list[KernelBuild] = []
        handled: set[str] = set()
        for adapter in self._kernels:
            matched = [
                b
                for b in kernel_builds
                if (b.family and b.family == adapter.family)
                or (not b.family and len(self._kernels) == 1)
            ]
            if not matched:
                continue
            prev = list(adapter.activate(matched))
            ctx.kernel_undos.append((adapter, prev))
            adapter.verify(matched)
            all_prev.extend(prev)
            handled.update(b.name for b in matched)
        unhandled = sorted({b.name for b in kernel_builds} - handled)
        if unhandled:
            raise RuntimeError(f"No KernelAdapter matched build(s): {unhandled}")
        return all_prev

    def _step_swap_and_flush(
        self,
        *,
        tx_id: str,
        old_files: Mapping[str, Optional[str]],
        files: Mapping[str, Optional[str]],
        plan: Optional[Plan],
        kernel_builds: Sequence[KernelBuild],
        graph_command: Optional[GraphCommand] = None,
    ) -> RankStepReply:
        if plan is None:
            raise ValueError("RankStep.SWAP_AND_FLUSH requires a Plan")
        ctx = self._tx
        if ctx is None or ctx.tx_id != tx_id:
            raise RuntimeError(f"No active rank transaction for tx_id={tx_id!r}")
        if ctx.state not in (
            "quiesced",
            "graph_preflighted",
            "graph_decided",
            "rewound",
        ):
            raise RuntimeError(
                f"Invalid step order for tx_id={tx_id!r}: state={ctx.state!r}"
            )
        ctx.state = "swapping"
        ctx.reenter_event_loop = bool(plan.reenter_event_loop)
        ctx.graph_cmd = graph_command
        ctx.graph_route = graph_command.route if graph_command is not None else ""
        ctx.graph_attempt = graph_command.attempt if graph_command is not None else 0
        ctx.graph_applied = False
        ctx.graph_receipt = None
        ctx.swap_reports.clear()
        ctx.kernel_undos.clear()
        ctx.unloaded_edited_modules.clear()

        graph_stash_ready = True
        in_place_graph = plan.level == Level.MODEL_FORWARD and ctx.graph_route in (
            "reuse",
            "undo",
        )
        if in_place_graph:
            if Stage.BACKENDS in plan.rerun:
                from sglang.srt.live_update.backend_reuse import equivalent_factory

                if ctx.graph_route == "undo":
                    ctx.backend_lease = self._graph_state.active.backend_leases.get(
                        graph_command.receipt_id
                    )
                if (
                    not equivalent_factory(plan, old_files, files)
                    or ctx.backend_lease is None
                    or not ctx.backend_lease.matches(self._scheduler.runner)
                ):
                    raise RuntimeError(
                        "Attention backend or graph buffer changed before swap"
                    )
            ctx.baseline_sig = (
                ctx.preflight_model_sig or self._scheduler.capture_model_signature()
            )
            if plan.invalidate_graph_archive:
                self._scheduler.invalidate_cuda_graph_archive()
            # Keep active CUDA graphs live: never evict CUDA-tensor LRU caches or
            # release/stash graphs on in-place PATCH/REINSTANTIATE/KEEP/undo.
            _stages_mod.clear_sglang_lru_caches(preserve_cuda_tensors=True)
            ctx.pre_swap_triton_pins = snapshot_triton_compiled_kernels()
        elif plan.level == Level.MODEL_FORWARD:
            stash_op = plan.graph_stash_op
            if stash_op.startswith("stash|") and callable(
                getattr(self._scheduler, "stash_cuda_graphs", None)
            ):
                _, prev_ep, _ = stash_op.split("|", 2)
                ctx.baseline_sig = self._scheduler.capture_model_signature()
                if plan.invalidate_graph_archive:
                    self._scheduler.invalidate_cuda_graph_archive()
                # Stash BEFORE clearing LRU caches so stash_cuda_graphs pins any
                # graph-referenced @lru_cache CUDA tensors before eviction.
                self._scheduler.stash_cuda_graphs(prev_ep, ctx.baseline_sig)
                # Keep logical stashed cohort aligned with physical stash eviction!
                if self._graph_state is not None:
                    self._graph_state.evict_stashed_cohort()
                _stages_mod.clear_sglang_lru_caches()
            elif stash_op.startswith("restore|") and callable(
                getattr(self._scheduler, "restore_stashed_cuda_graphs", None)
            ):
                ctx.baseline_sig = self._scheduler.capture_model_signature()
                _stages_mod.clear_sglang_lru_caches()
                if plan.invalidate_graph_archive:
                    self._scheduler.invalidate_cuda_graph_archive()
                self._scheduler.release_cuda_graphs(evict_stash=False)
            else:
                ctx.baseline_sig = self._teardown_fn(
                    scheduler=self._scheduler,
                    invalidate_archive=plan.invalidate_graph_archive,
                    release_graphs=True,
                )
        else:
            # Active CUDA graphs remain live on RUNTIME/SWAP_ONLY; leave any
            # @lru_cache holding CUDA tensors intact instead of reallocating/leaking.
            _stages_mod.clear_sglang_lru_caches(preserve_cuda_tensors=True)
            if plan.invalidate_graph_archive:
                self._scheduler.invalidate_cuda_graph_archive()
            ctx.baseline_sig = self._scheduler.capture_model_signature()

        for rel_path in sorted(files):
            new_src = files[rel_path]
            old_src = old_files.get(rel_path)
            mod_name = _module_name_for_rel_path(rel_path)
            if mod_name is None or new_src is None or old_src == new_src:
                continue
            mod = self._module_lookup(mod_name)
            if mod is None:
                ctx.unloaded_edited_modules.append(mod_name)
                continue
            if old_src is None:
                raise RuntimeError(
                    f"Loaded module {mod_name!r} has no baseline source in tree"
                )
            rep = self._swap_apply_fn(module=mod, old_src=old_src, new_src=new_src)
            ctx.swap_reports.append(rep)
            self._swap_verify_fn(module=mod, expected_src=new_src)

        prev_kernels = self._activate_rank_kernels(ctx, kernel_builds)
        self._resets.run_resets()
        if plan.level in (Level.RUNTIME, Level.MODEL_FORWARD) or bool(kernel_builds):
            if not self._scheduler.flush_cache():
                raise RuntimeError("Scheduler.flush_cache() refused while gated")

        if (
            plan.level == Level.MODEL_FORWARD
            and not in_place_graph
            and plan.graph_stash_op
        ):
            ready_fn = getattr(self._scheduler, "check_graph_stash_ready", None)
            if callable(ready_fn):
                graph_stash_ready = bool(ready_fn(plan.graph_stash_op))

        ctx.state = "swapped"
        stash_intact = bool(getattr(self._scheduler, "stashed_graph_epoch", ""))
        return self._reply(
            tx_id,
            RankStep.SWAP_AND_FLUSH,
            previous_kernels=tuple(prev_kernels),
            previous_real_kernels=tuple(ctx.previous_real_builds),
            graph_stash_ready=graph_stash_ready,
            free_after_swap=(
                self._state_guard.available_bytes()
                if self._state_guard is not None
                and plan.level == Level.MODEL_FORWARD
                and not in_place_graph
                else None
            ),
            stash_intact=stash_intact,
            graph_attempt=ctx.graph_attempt,
        )

    def _step_rebuild_and_verify(
        self,
        *,
        tx_id: str,
        plan: Optional[Plan],
        graph_command: Optional[GraphCommand] = None,
    ) -> RankStepReply:
        if plan is None:
            raise ValueError("RankStep.REBUILD_AND_VERIFY requires a Plan")
        ctx = self._require_tx(tx_id, "swapped")
        ctx.state = "rebuilding"
        if graph_command is not None:
            ctx.graph_cmd = graph_command
            ctx.graph_route = graph_command.route
            ctx.graph_attempt = graph_command.attempt

        route = ctx.graph_route
        g_action = ""
        g_result = ""
        g_cohort = ""
        g_epoch = ""
        g_receipt_id = ""
        g_summary: Optional[dict[str, Any]] = None
        storage_rebuilt = plan.level == Level.MODEL_FORWARD

        if route in ("reuse", "undo") and ctx.backend_lease is not None:
            if not ctx.backend_lease.matches(self._scheduler.runner):
                raise RuntimeError(
                    "Attention backend or graph buffer changed during swap"
                )

        if plan.level == Level.MODEL_FORWARD and route == "reuse":
            if self._graph_state is None or graph_command is None:
                raise RuntimeError("Graph reuse requires initialized RankGraphState")
            from sglang.srt.live_update.cuda_graph.spec import (
                GraphDispatchRefused,
                GraphRollbackError,
                GraphUpdateRefused,
            )

            act = self._graph_state.active
            try:
                receipt = act.graph_step.rebuild(
                    scheduler=None,
                    op_impls=ctx.op_impls,
                    previous_builds=ctx.previous_real_builds,
                )
            except GraphRollbackError:
                act.state = "POISONED"
                raise
            except (GraphDispatchRefused, GraphUpdateRefused):
                raise
            ctx.graph_receipt = receipt
            ctx.graph_applied = True
            self._graph_state.record_receipt(
                graph_command.receipt_id,
                graph_command.target_epoch or f"tx_{tx_id}",
                triton_pins=ctx.pre_swap_triton_pins,
                kernel_builds=ctx.previous_real_builds,
            )
            if ctx.backend_lease is not None:
                act.backend_leases[graph_command.receipt_id] = ctx.backend_lease
            if hasattr(self._scheduler, "current_graph_epoch"):
                self._scheduler.current_graph_epoch = act.epoch
            self._scheduler.verify_model_signature(ctx.baseline_sig)
            if self._scheduler.capture_model_signature() != ctx.baseline_sig:
                raise GraphUpdateRefused(
                    "Model buffer storage pointer drifted during in-place graph reuse"
                )
            self._resets.run_resets()
            g_action = receipt.action.value
            g_result = GraphResult.APPLIED.value
            g_cohort = act.cohort_id
            g_epoch = act.epoch
            g_receipt_id = graph_command.receipt_id
            g_summary = receipt.summary() if hasattr(receipt, "summary") else None
            storage_rebuilt = False
        elif plan.level == Level.MODEL_FORWARD and route == "undo":
            if self._graph_state is None or graph_command is None:
                raise RuntimeError("Graph undo requires initialized RankGraphState")
            receipt = self._graph_state.undo_expected(
                graph_command.receipt_id, target_epoch=graph_command.target_epoch
            )
            ctx.graph_receipt = receipt
            ctx.graph_applied = True
            act = self._graph_state.active
            if hasattr(self._scheduler, "current_graph_epoch"):
                self._scheduler.current_graph_epoch = act.epoch
            self._scheduler.verify_model_signature(ctx.baseline_sig)
            if self._scheduler.capture_model_signature() != ctx.baseline_sig:
                raise RuntimeError(
                    "Model buffer storage pointer drifted during in-place graph undo"
                )
            self._resets.run_resets()
            g_action = "undo"
            g_result = GraphResult.APPLIED.value
            g_cohort = act.cohort_id
            g_epoch = act.epoch
            g_receipt_id = act.top_receipt_id()
            g_summary = receipt.summary() if hasattr(receipt, "summary") else None
            storage_rebuilt = False
        elif plan.level == Level.MODEL_FORWARD:
            stash_op = plan.graph_stash_op
            if stash_op.startswith("restore|") and callable(
                getattr(self._scheduler, "restore_stashed_cuda_graphs", None)
            ):
                _, target_ep = stash_op.split("|", 1)
                _stages_mod.clear_sglang_lru_caches()
                orig_sig = self._scheduler.restore_stashed_cuda_graphs(target_ep)
                self._scheduler.verify_model_signature(orig_sig)
                self._scheduler.verify_model_signature(ctx.baseline_sig)
                if self._graph_state is not None:
                    restored = self._graph_state.restore_stashed_cohort(target_ep)
                    g_cohort = restored.cohort_id
                    g_epoch = restored.epoch
                    g_receipt_id = restored.top_receipt_id()
                g_action = "restore"
                g_result = GraphResult.APPLIED.value
            elif stash_op.startswith("stash|") and callable(
                getattr(self._scheduler, "stash_cuda_graphs", None)
            ):
                _, _, new_ep = stash_op.split("|", 2)
                # Always build a fresh AttentionBackend so B's graph metadata
                # never overwrites the stashed A backend's device buffers.
                # Keep the stash intact on failure so parent can coordinate FAST_UNDO.
                self._rebuild_fn(
                    scheduler=self._scheduler,
                    rerun=(Stage.BACKENDS, Stage.GRAPHS),
                    baseline_signature=ctx.baseline_sig,
                    resets=self._resets,
                )
                self._scheduler.current_graph_epoch = new_ep
                if self._graph_state is not None:
                    fresh = self._graph_state.start_new_cohort(
                        cohort_id=(
                            graph_command.cohort_id if graph_command is not None else ""
                        ),
                        epoch=new_ep,
                        stash_previous=True,
                        model_signature=ctx.baseline_sig,
                    )
                    g_cohort = fresh.cohort_id
                    g_epoch = fresh.epoch
                g_action = "recapture"
                g_result = GraphResult.APPLIED.value
            else:
                evict_fn = getattr(
                    self._scheduler, "evict_stashed_cuda_graphs", None
                )
                if callable(evict_fn):
                    evict_fn()
                self._rebuild_fn(
                    scheduler=self._scheduler,
                    rerun=plan.rerun,
                    baseline_signature=ctx.baseline_sig,
                    resets=self._resets,
                )
                new_ep = (
                    (graph_command.target_epoch if graph_command is not None else "")
                    or f"tx_{tx_id}"
                )
                if hasattr(self._scheduler, "current_graph_epoch"):
                    self._scheduler.current_graph_epoch = new_ep
                if self._graph_state is not None:
                    self._graph_state.evict_stashed_cohort()
                    fresh = self._graph_state.start_new_cohort(
                        cohort_id=(
                            graph_command.cohort_id if graph_command is not None else ""
                        ),
                        epoch=new_ep,
                        stash_previous=False,
                        model_signature=ctx.baseline_sig,
                    )
                    g_cohort = fresh.cohort_id
                    g_epoch = fresh.epoch
                g_action = "recapture"
                g_result = GraphResult.APPLIED.value
            # Re-run resets after recapture/restore so warmup-populated caches (e.g. DSA budget) stay fresh.
            self._resets.run_resets()
        else:
            self._scheduler.verify_model_signature(ctx.baseline_sig)

        drifted = self._resets.verify_derived()
        if drifted:
            raise RuntimeError("Derived value mismatch: " + "; ".join(drifted))
        # Check AFTER all rebuild and derived-value callbacks so lazy imports cannot slip through!
        stale_imported = [
            m for m in ctx.unloaded_edited_modules if self._module_lookup(m) is not None
        ]
        if stale_imported:
            raise RuntimeError(
                f"Rebuild dynamically imported pre-write module(s) {stale_imported}; warm restart required"
            )
        resources = None
        if self._state_guard is not None:
            if ctx.before is None:
                raise RuntimeError("missing pre-update resource snapshot")
            restoring = (
                plan.level == Level.MODEL_FORWARD
                and plan.graph_stash_op.startswith("restore|")
            )
            resources = self._state_guard.after_rebuild(
                ctx.before,
                graph_changed=storage_rebuilt,
                restoring_prior_graph=restoring,
            )
            if plan.level == Level.MODEL_FORWARD and resources.refresh_budget:
                ctx.pending_budget = resources.free_bytes
        ctx.state = "rebuilt"
        stash_intact = bool(getattr(self._scheduler, "stashed_graph_epoch", ""))
        return self._reply(
            tx_id,
            RankStep.REBUILD_AND_VERIFY,
            resources=resources,
            stash_intact=stash_intact,
            graph_action=g_action,
            graph_result=g_result,
            graph_cohort_id=g_cohort,
            graph_epoch=g_epoch,
            graph_receipt_id=g_receipt_id,
            graph_applied=ctx.graph_applied,
            graph_attempt=ctx.graph_attempt,
            graph_receipt_summary=g_summary,
        )

    def _step_graph_compensate(
        self, *, tx_id: str, graph_command: Optional[GraphCommand]
    ) -> RankStepReply:
        """Undo in-place graph mutation on successful peers and rewind Python/kernel swaps to A."""
        ctx = self._tx
        if ctx is None or ctx.tx_id != tx_id:
            raise RuntimeError(f"No active rank transaction for tx_id={tx_id!r}")
        if ctx.state == "rewound":
            return self._reply(
                tx_id,
                RankStep.GRAPH_COMPENSATE,
                graph_result=GraphResult.APPLIED.value,
                graph_attempt=int(
                    graph_command.attempt if graph_command is not None else 0
                ),
            )
        if ctx.state not in ("swapped", "rebuilding", "rebuilt"):
            raise RuntimeError(
                f"Cannot compensate tx_id={tx_id!r} from state={ctx.state!r}"
            )
        if ctx.graph_applied and self._graph_state is not None:
            rid = (
                graph_command.receipt_id
                if graph_command is not None and graph_command.receipt_id
                else (ctx.graph_cmd.receipt_id if ctx.graph_cmd is not None else "")
            )
            prev_ep = (
                graph_command.expected_epoch
                if graph_command is not None and graph_command.expected_epoch
                else (
                    ctx.graph_cmd.expected_epoch if ctx.graph_cmd is not None else ""
                )
            )
            self._graph_state.undo_expected(rid, target_epoch=prev_ep)
            ctx.graph_applied = False
            ctx.graph_receipt = None
            if prev_ep and hasattr(self._scheduler, "current_graph_epoch"):
                self._scheduler.current_graph_epoch = prev_ep

        ctx.pending_budget = None
        for adapter, prev in reversed(ctx.kernel_undos):
            adapter.activate(prev)
        ctx.kernel_undos.clear()
        for rep in reversed(ctx.swap_reports):
            _stages_mod.clear_sglang_lru_caches(preserve_cuda_tensors=True)
            self._swap_rollback_fn(rep)
        ctx.swap_reports.clear()
        self._discard_adapter_staged(tx_id)
        self._resets.run_resets()
        if not self._scheduler.flush_cache():
            raise RuntimeError(
                "Scheduler.flush_cache() failed during graph compensation"
            )
        if ctx.baseline_sig:
            self._scheduler.verify_model_signature(ctx.baseline_sig)
        ctx.state = "rewound"
        can_stash_fn = getattr(self._scheduler, "can_stash_cuda_graphs", None)
        can_stash = bool(can_stash_fn()) if callable(can_stash_fn) else False
        return self._reply(
            tx_id,
            RankStep.GRAPH_COMPENSATE,
            can_stash_graph=can_stash,
            graph_result=GraphResult.APPLIED.value,
            graph_attempt=int(
                graph_command.attempt if graph_command is not None else 0
            ),
        )

    def _step_graph_discard(
        self, *, tx_id: str, graph_command: Optional[GraphCommand]
    ) -> RankStepReply:
        """Poison & release stale/untrustworthy graphs before unified full RECAPTURE (no stash)."""
        ctx = self._tx
        if ctx is None or ctx.tx_id != tx_id:
            raise RuntimeError(f"No active rank transaction for tx_id={tx_id!r}")
        if self._graph_state is not None:
            self._graph_state.active.state = "POISONED"
        ctx.pending_budget = None
        ctx.graph_applied = False
        ctx.graph_receipt = None
        try:
            self._scheduler.release_cuda_graphs(evict_stash=True)
        except TypeError:
            self._scheduler.release_cuda_graphs()
        if self._graph_state is not None:
            self._graph_state.evict_stashed_cohort()
        mode = graph_command.mode if graph_command is not None else "commit"
        if mode == "commit":
            for adapter, prev in reversed(ctx.kernel_undos):
                adapter.activate(prev)
            ctx.kernel_undos.clear()
            for rep in reversed(ctx.swap_reports):
                _stages_mod.clear_sglang_lru_caches()
                self._swap_rollback_fn(rep)
            ctx.swap_reports.clear()
            self._discard_adapter_staged(tx_id)
            ctx.state = "rewound"
        else:
            ctx.state = "swapped"
        return self._reply(
            tx_id,
            RankStep.GRAPH_DISCARD,
            graph_result=GraphResult.APPLIED.value,
            graph_attempt=int(
                graph_command.attempt if graph_command is not None else 0
            ),
            free_after_swap=(
                self._state_guard.available_bytes()
                if self._state_guard is not None
                else None
            ),
        )

    def _step_refresh_budget(
        self, *, tx_id: str, plan: Optional[Plan]
    ) -> RankStepReply:
        ctx = self._tx
        if ctx is None or ctx.tx_id != tx_id:
            raise RuntimeError(f"No active rank transaction for tx_id={tx_id!r}")
        if ctx.state not in ("rebuilt", "fast_undone"):
            raise RuntimeError(
                f"Invalid step order for tx_id={tx_id!r}: state={ctx.state!r}"
            )
        amount = plan.group_free_bytes if plan is not None else None
        if (
            self._state_guard is None
            or ctx.pending_budget is None
            or amount is None
            or not 0 <= amount <= ctx.pending_budget
        ):
            raise RuntimeError("unexpected group memory budget")
        self._state_guard.refresh(amount)
        ctx.pending_budget = None
        return self._reply(tx_id, RankStep.REFRESH_BUDGET)

    def _step_fast_undo(self, *, tx_id: str, plan: Optional[Plan]) -> RankStepReply:
        """Restore the 1-slot stashed previous version in-process without evicting it."""
        if plan is None or not plan.graph_stash_op.startswith("stash|"):
            raise RuntimeError("FAST_UNDO requires an active stash|<prev>|<new> plan")
        ctx = self._tx
        if ctx is None or ctx.tx_id != tx_id:
            raise RuntimeError(f"No active rank transaction for tx_id={tx_id!r}")
        if ctx.state not in ("swapped", "rebuilding", "rebuilt"):
            raise RuntimeError(
                f"Cannot fast-undo tx_id={tx_id!r} from state={ctx.state!r}"
            )
        _, prev_ep, _ = plan.graph_stash_op.split("|", 2)
        restore_fn = getattr(self._scheduler, "restore_stashed_cuda_graphs", None)
        if not callable(restore_fn):
            raise RuntimeError("Scheduler does not support stashed graph restoration")
        if str(getattr(self._scheduler, "stashed_graph_epoch", "") or "") != prev_ep:
            raise RuntimeError(
                f"Stashed graph epoch missing or mismatched for FAST_UNDO (expected {prev_ep!r})"
            )

        ctx.pending_budget = None
        self._scheduler.release_cuda_graphs(evict_stash=False)
        for adapter, prev in reversed(ctx.kernel_undos):
            adapter.activate(prev)
        ctx.kernel_undos.clear()
        for rep in reversed(ctx.swap_reports):
            _stages_mod.clear_sglang_lru_caches()
            self._swap_rollback_fn(rep)
        ctx.swap_reports.clear()

        _stages_mod.clear_sglang_lru_caches()
        orig_sig = restore_fn(prev_ep)
        if (
            self._graph_state is not None
            and self._graph_state.stashed is not None
            and self._graph_state.stashed.epoch == prev_ep
        ):
            self._graph_state.restore_stashed_cohort(prev_ep)
        self._discard_adapter_staged(tx_id)
        self._scheduler.verify_model_signature(orig_sig)
        self._scheduler.verify_model_signature(ctx.baseline_sig)
        self._resets.run_resets()
        drifted = self._resets.verify_derived()
        if drifted:
            raise RuntimeError("Derived value mismatch after FAST_UNDO: " + "; ".join(drifted))

        resources = None
        if self._state_guard is not None:
            if ctx.before is None:
                raise RuntimeError("missing pre-update resource snapshot for FAST_UNDO")
            resources = self._state_guard.after_rebuild(
                ctx.before, graph_changed=True, restoring_prior_graph=True
            )
            if resources.refresh_budget:
                ctx.pending_budget = resources.free_bytes
        ctx.state = "fast_undone"
        return self._reply(tx_id, RankStep.FAST_UNDO, resources=resources)

    def _step_finalize(
        self, tx_id: str, *, graph_command: Optional[GraphCommand] = None
    ) -> RankStepReply:
        if self._tx is None and self._last_finalized_tx == tx_id:
            return self._reply(tx_id, RankStep.FINALIZE)
        ctx = self._require_tx(tx_id, "rebuilt")
        if ctx.pending_budget is not None:
            raise RuntimeError("DeepGEMM budget refresh still pending")
        if graph_command is not None:
            # Graph protocol splits FINALIZE -> parent commit point -> GRAPH_GC -> RESUME.
            ctx.state = "finalized"
            return self._reply(tx_id, RankStep.FINALIZE)
        need_reentry = bool(getattr(ctx, "reenter_event_loop", False))
        self._tx = None
        self._last_finalized_tx = tx_id
        _recorder_mod.clear_code_lookups()
        self._scheduler.set_live_update_gate(False)
        if need_reentry and hasattr(self._scheduler, "request_event_loop_reentry"):
            self._scheduler.request_event_loop_reentry()
        return self._reply(tx_id, RankStep.FINALIZE)

    def _step_graph_gc(
        self, *, tx_id: str, graph_command: Optional[GraphCommand]
    ) -> RankStepReply:
        """Post-commit maintenance while gate stays closed: retire unreachable receipts & release old libs."""
        self._require_tx(tx_id, "finalized")
        self._discard_adapter_staged(tx_id)
        if self._graph_state is None or graph_command is None:
            return self._reply(tx_id, RankStep.GRAPH_GC)

        loaded_inv: dict[KernelBuild, Optional[int]] = {}
        active_builds: list[KernelBuild] = []
        for adapter in self._kernels:
            inv_fn = getattr(adapter, "loaded_inventory", None)
            if callable(inv_fn):
                loaded_inv.update(inv_fn())
            act_fn = getattr(adapter, "active_builds", None)
            if callable(act_fn):
                active_builds.extend(act_fn())

        res = self._graph_state.gc_and_release(
            adapters=self._kernels,
            loaded_inventory=loaded_inv,
            active_builds=active_builds,
            pinned_builds=graph_command.pinned_builds,
            reachable_receipt_ids=graph_command.retain_receipts,
        )
        return self._reply(
            tx_id,
            RankStep.GRAPH_GC,
            graph_released=len(res.released),
            graph_pending=res.pending,
            graph_restart_reasons=tuple(res.restart_reasons),
            graph_cohort_id=self._graph_state.active.cohort_id,
            graph_epoch=self._graph_state.active.epoch,
            graph_receipt_id=self._graph_state.active.top_receipt_id(),
        )

    def _step_resume(self, tx_id: str) -> RankStepReply:
        """Reopen scheduler admission after post-commit GRAPH_GC completes."""
        if self._tx is None and self._last_finalized_tx == tx_id:
            return self._reply(tx_id, RankStep.RESUME)
        ctx = self._require_tx(tx_id, "finalized")
        need_reentry = bool(getattr(ctx, "reenter_event_loop", False))
        self._tx = None
        self._last_finalized_tx = tx_id
        _recorder_mod.clear_code_lookups()
        self._scheduler.set_live_update_gate(False)
        if need_reentry and hasattr(self._scheduler, "request_event_loop_reentry"):
            self._scheduler.request_event_loop_reentry()
        return self._reply(tx_id, RankStep.RESUME)

    def _step_undo(self, tx_id: str) -> RankStepReply:
        ctx = self._tx
        errs: list[str] = []
        self._discard_adapter_staged(tx_id)
        if ctx is not None and ctx.tx_id == tx_id:
            if ctx.graph_applied and self._graph_state is not None:
                try:
                    rid = ctx.graph_cmd.receipt_id if ctx.graph_cmd is not None else ""
                    if rid:
                        self._graph_state.undo_expected(rid)
                except Exception as exc:
                    errs.append(f"graph_undo: {exc}")
            for adapter, prev in reversed(ctx.kernel_undos):
                try:
                    adapter.activate(prev)
                except Exception as exc:
                    errs.append(f"kernel_undo: {exc}")
            for rep in reversed(ctx.swap_reports):
                try:
                    self._swap_rollback_fn(rep)
                except Exception as exc:
                    errs.append(f"swap_undo: {exc}")
            self._tx = None
        evict_fn = getattr(self._scheduler, "evict_stashed_cuda_graphs", None)
        if callable(evict_fn):
            try:
                evict_fn()
            except Exception as exc:
                errs.append(f"graph_stash_evict: {exc}")
        if self._graph_state is not None:
            try:
                self._graph_state.evict_stashed_cohort()
            except Exception as exc:
                errs.append(f"graph_cohort_evict: {exc}")
        return self._reply(tx_id, RankStep.UNDO, ok=not errs, error="; ".join(errs))


class _PendingBundle(msgspec.Struct, frozen=True, kw_only=True):
    prepared: PreparedUpdate
    staged_tree: Any
    old_files: dict[str, Optional[str]]
    files: dict[str, Optional[str]]
    raw_patch: dict[str, Optional[bytes]]
    roster: tuple[tuple[ProcessRole, int, int, int], ...]


class _CommittedEntry(msgspec.Struct, frozen=True, kw_only=True):
    prev_digest: str
    head_digest: str
    undo_bytes: dict[str, Optional[bytes]]
    previous_kernels: tuple[KernelBuild, ...] = ()
    activated_names: tuple[str, ...] = ()
    loaded_kernels: tuple[str, ...] = ()
    prev_graph_epoch: str = ""
    new_graph_epoch: str = ""
    commit_tx_id: str = ""
    graph_action: str = ""
    graph_route: str = ""
    graph_receipt_id: str = ""
    prev_cohort_id: str = ""
    new_cohort_id: str = ""
    graph_generation: int = 0
    worker_generation: Optional[int] = None
    previous_real_kernels: tuple[KernelBuild, ...] = ()
    activated_kernels: tuple[KernelBuild, ...] = ()


class LiveUpdateManager:
    """Parent-process coordinator serialized across admin requests."""

    def __init__(
        self,
        source_tree: SourceTree,
        supervisor: WorkerSupervisor,
        kernels: Sequence[KernelAdapter] = (),
        plan_fn: Callable[..., Plan] = _plan_mod.plan,
        backend_certified: bool = False,
        allow_live_runtime: bool = False,
        require_state_guard: bool = False,
        graph_update_enabled: bool = False,
    ):
        self._source_tree = source_tree
        self._supervisor = supervisor
        self._kernels = tuple(kernels)
        self._plan_fn = plan_fn
        self._backend_certified = backend_certified
        self._allow_live_runtime = allow_live_runtime
        self._require_state_guard = require_state_guard
        self._graph_update_enabled = graph_update_enabled
        self._last_gaps: tuple[str, ...] = ()

        self._lock = threading.Lock()
        self._state = EngineState.SERVING
        self._last_good_digest = source_tree.digest()
        self._last_good_w = source_tree.weight_digest()
        self._last_good_f = source_tree.forward_digest()
        self._launch_digest = self._last_good_digest
        self._retained_trees: dict[str, dict[str, bytes]] = {
            self._last_good_digest: source_tree.read_all_bytes()
        }
        self._weights_tainted = False
        self._pending: Optional[_PendingBundle] = None
        self._history: deque[_CommittedEntry] = deque(maxlen=_ROLLBACK_LIMIT)
        self._active_kernels: dict[str, KernelBuild] = {}
        self._graph_epoch: str = "boot"
        self._graph_cohort_id: str = "cohort_boot"
        self._cohort_seq: int = 0
        self._last_quiesce_replies: list[RankStepReply] = []
        self._last_swap_stash_ready: bool = True
        self._updates = 0
        self._last_error = ""
        self._published_status = self._build_status()

    def _build_status(self) -> LiveUpdateStatus:
        return LiveUpdateStatus(
            tree_digest=self._last_good_digest,
            enabled=True,
            ready=True,
            state=self._state,
            weight_digest=self._last_good_w,
            forward_digest=self._last_good_f,
            updates=self._updates,
            rollback_depth=len(self._history),
            retained_versions=len(self._retained_trees),
            loaded_kernels={
                name: b.digest
                for name, b in sorted(self._active_kernels.items())
                if not b.is_baseline
            },
            last_error=self._last_error,
        )

    def _publish_state(
        self, state: EngineState, *, last_error: Optional[str] = None
    ) -> LiveUpdateStatus:
        self._state = state
        if last_error is not None:
            self._last_error = last_error
        self._published_status = self._build_status()
        return self.status()

    def status(self) -> LiveUpdateStatus:
        """O(1) coherent snapshot reported in ``/server_info`` (never blocks serving)."""
        snap = self._published_status
        return msgspec.structs.replace(snap, loaded_kernels=dict(snap.loaded_kernels))

    def _fail_unlocked(
        self,
        message: str,
        *,
        tx_id: str = "",
        error_code: str = "",
    ) -> LiveUpdateReply:
        """Build a failure reply without mutating state owned by the lock holder."""
        st = self.status()
        return LiveUpdateReply(
            success=False,
            message=message,
            tx_id=tx_id,
            error_code=error_code,
            tree_digest=st.tree_digest,
            status=st,
        )

    def _fail(
        self,
        message: str,
        *,
        tx_id: str = "",
        error_code: str = "",
        plan: Optional[Plan] = None,
        seconds: Optional[dict[str, float]] = None,
    ) -> LiveUpdateReply:
        st = self._publish_state(self._state, last_error=message)
        return LiveUpdateReply(
            success=False,
            message=message,
            tx_id=tx_id,
            error_code=error_code,
            tree_digest=st.tree_digest,
            plan=plan,
            status=msgspec.structs.replace(st, loaded_kernels=dict(st.loaded_kernels)),
            seconds=seconds or {},
        )

    def execute(
        self,
        phase: Phase,
        base_digest: str = "",
        target_digest: str = "",
        tx_id: str = "",
        files: Optional[Mapping[str, Optional[str]]] = None,
        deadline_s: float = 120.0,
        force_reload_weights: bool = False,
    ) -> LiveUpdateReply:
        """Unified dispatcher invoked by the HTTP / TokenizerManager control route."""
        if phase == Phase.STATUS:
            st = self.status()
            return LiveUpdateReply(
                success=True,
                message=st.state.value,
                tree_digest=st.tree_digest,
                status=st,
            )
        if phase == Phase.CHECK:
            return self.check(files=files or {}, deadline_s=deadline_s)
        if phase == Phase.PREPARE:
            return self.prepare(
                files=files or {}, base_digest=base_digest, deadline_s=deadline_s
            )
        if phase == Phase.COMMIT:
            return self.commit(
                base_digest=base_digest,
                tx_id=tx_id,
                files=files,
                deadline_s=deadline_s,
            )
        if phase == Phase.ROLLBACK:
            return self.rollback(
                tx_id=tx_id, base_digest=base_digest, deadline_s=deadline_s
            )
        if phase == Phase.RESTART:
            return self.restart(
                base_digest=base_digest,
                target_digest=target_digest,
                files=files,
                deadline_s=deadline_s,
                force_reload_weights=force_reload_weights,
            )
        return self._fail_unlocked(f"Unknown phase: {phase}")

    def _sorted_roster(self) -> tuple[tuple[ProcessRole, int, int, int], ...]:
        roster = tuple(
            sorted(
                self._supervisor.expected_processes(),
                key=lambda item: (item[0].value, item[1], item[2], item[3]),
            )
        )
        if not any(role == ProcessRole.RANK for role, _, _, _ in roster):
            raise RuntimeError("WorkerSupervisor reported zero rank processes")
        return roster

    @staticmethod
    def _expected_ranks(
        roster: Sequence[tuple[ProcessRole, int, int, int]],
    ) -> tuple[tuple[int, int, int], ...]:
        ranks = tuple(
            (rank, pid, gen)
            for role, rank, pid, gen in roster
            if role == ProcessRole.RANK
        )
        if not ranks:
            raise RuntimeError("No TP rank processes in roster")
        return ranks

    def _verify_records_quorum(
        self,
        records: Sequence[StageRecord],
        roster: Sequence[tuple[ProcessRole, int, int, int]],
    ) -> None:
        got = [(r.role, r.rank, r.pid, r.generation) for r in records]
        if len(got) != len(set(got)):
            raise RuntimeError(f"Duplicate StageRecord entries: {got}")
        if set(got) != set(roster):
            raise RuntimeError(
                f"StageRecord quorum mismatch: expected {list(roster)}, got {got}"
            )

    def _call_rank_quorum(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        tx_id: str,
        step: RankStep,
        budget: _Deadline,
        floor_s: float = 0.0,
        destructive: bool = False,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
        graph_command: Optional[GraphCommand] = None,
    ) -> tuple[bool, list[RankStepReply], str]:
        try:
            call_kwargs: dict[str, Any] = dict(
                tx_id=tx_id,
                step=step,
                old_files=old_files,
                files=files,
                plan=plan,
                kernel_builds=kernel_builds,
                deadline_s=budget.remaining(floor_s=floor_s),
            )
            if graph_command is not None:
                call_kwargs["graph_command"] = graph_command
            replies = list(self._supervisor.run_rank_step(**call_kwargs))
        except Exception as exc:
            if destructive:
                self._weights_tainted = True
            return (
                False,
                [],
                f"{step.value} transport error: {type(exc).__name__}: {exc}",
            )

        if any(r.weights_corrupted for r in replies):
            self._weights_tainted = True
        got_ids = [(r.rank, r.pid, r.generation) for r in replies]
        if len(got_ids) != len(expected_ranks) or set(got_ids) != set(expected_ranks):
            if destructive:
                self._weights_tainted = True
            return (
                False,
                replies,
                f"{step.value} quorum mismatch: expected {list(expected_ranks)}, got {got_ids}",
            )
        for rep in replies:
            if rep.tx_id != tx_id or rep.step != step:
                if destructive:
                    self._weights_tainted = True
                return (
                    False,
                    replies,
                    f"{step.value} reply envelope mismatch: ({rep.tx_id!r}, {rep.step!r})",
                )
            if (
                graph_command is not None
                and step
                in (
                    RankStep.SWAP_AND_FLUSH,
                    RankStep.REBUILD_AND_VERIFY,
                    RankStep.GRAPH_COMPENSATE,
                    RankStep.GRAPH_DISCARD,
                )
                and rep.graph_attempt != graph_command.attempt
            ):
                if destructive:
                    self._weights_tainted = True
                return (
                    False,
                    replies,
                    f"{step.value} attempt mismatch: expected {graph_command.attempt}, got {rep.graph_attempt}",
                )
        failed = [r for r in replies if not r.ok]
        if failed:
            err = "; ".join(f"rank {r.rank}: {r.error or 'failed'}" for r in failed)
            return False, replies, err
        return True, replies, ""

    @staticmethod
    def _decode_patch_to_text(
        raw_map: Mapping[str, Optional[bytes]],
    ) -> dict[str, Optional[str]]:
        out: dict[str, Optional[str]] = {}
        for p, val in raw_map.items():
            if val is None:
                out[p] = None
            else:
                try:
                    out[p] = val.decode("utf-8")
                except UnicodeDecodeError:
                    out[p] = f"<binary:{hashlib.sha256(val).hexdigest()}>"
        return out

    def _stage_and_plan_bytes(
        self,
        *,
        base_digest: str,
        raw_patch: Mapping[str, Optional[bytes]],
        budget: _Deadline,
        override_records: Optional[Sequence[StageRecord]] = None,
        materialize: bool = False,
    ) -> tuple[
        SourceTree | _PlanView,
        dict[str, Optional[str]],
        dict[str, Optional[str]],
        dict[str, Optional[bytes]],
        Plan,
        str,
        str,
        tuple[tuple[ProcessRole, int, int, int], ...],
        list[StageRecord],
    ]:
        # Only the built-in planner knows how to read an in-memory candidate.
        # Compilers and external planners always receive a real scratch tree.
        stage = (
            self._source_tree.stage_for_plan
            if not materialize and self._plan_fn is _plan_mod.plan
            else self._source_tree.stage_bytes
        )
        staged = stage(raw_patch, base_digest=base_digest)
        try:
            norm_raw = {validate_rel_path(k): v for k, v in raw_patch.items()}
            old_raw = {p: self._source_tree.read_bytes(p) for p in norm_raw}
            old_text = self._decode_patch_to_text(old_raw)
            new_text = self._decode_patch_to_text(norm_raw)
            changes = [
                FileChange(path=p, old=old_text[p], new=new_text[p])
                for p in sorted(norm_raw)
                if old_raw[p] != norm_raw[p]
            ]
            roster = self._sorted_roster()
            records = (
                list(override_records)
                if override_records is not None
                else list(
                    self._supervisor.collect_records(deadline_s=budget.remaining())
                )
            )
            self._verify_records_quorum(records, roster)
            cand_w = staged.weight_digest()
            cand_f = staged.forward_digest()
            w_changed = cand_w != self._last_good_w
            f_changed = cand_f != self._last_good_f
            computed_plan = self._plan_fn(
                changes=changes,
                records=records,
                source_tree=staged,
                kernels=self._kernels,
                expected_processes=list(roster),
                weight_changed=w_changed,
                forward_changed=f_changed,
                backend_certified=self._backend_certified,
                allow_live_runtime=self._allow_live_runtime,
            )
            return (
                staged,
                old_text,
                new_text,
                norm_raw,
                computed_plan,
                cand_w,
                cand_f,
                roster,
                records,
            )
        except Exception:
            staged.discard_staged()
            raise

    @staticmethod
    def _encode_text_patch(
        files: Mapping[str, Optional[str]],
    ) -> dict[str, Optional[bytes]]:
        out: dict[str, Optional[bytes]] = {}
        for k, v in files.items():
            if v is not None and not isinstance(v, str):
                raise TypeError(
                    f"File content for {k!r} must be str or None, got {type(v).__name__}"
                )
            out[validate_rel_path(k)] = v.encode("utf-8") if v is not None else None
        return out

    def _discard_pending(self) -> None:
        if self._pending is not None:
            try:
                self._pending.staged_tree.discard_staged()
            except Exception:
                pass
            self._pending = None

    def check(
        self, files: Mapping[str, Optional[str]], deadline_s: float = 30.0
    ) -> LiveUpdateReply:
        """Plan ``files`` against every process's stage records; changes nothing."""
        try:
            budget = _Deadline(deadline_s)
        except Exception as exc:
            return self._fail_unlocked(str(exc), error_code="bad_request")
        if not self._lock.acquire(blocking=False):
            return self._fail_unlocked(
                f"another update is in progress ({self.status().state.value})"
            )
        try:
            raw_patch = self._encode_text_patch(files)
            active = self._source_tree.digest()
            staged, _, _, _, p, _, _, _, _ = self._stage_and_plan_bytes(
                base_digest=active, raw_patch=raw_patch, budget=budget
            )
            staged.discard_staged()
            return LiveUpdateReply(
                success=True,
                message=p.level.value,
                tree_digest=active,
                plan=p,
                status=self.status(),
                seconds={"check": budget.elapsed()},
            )
        except Exception as exc:
            return self._fail(str(exc), seconds={"check": budget.elapsed()})
        finally:
            self._lock.release()

    def prepare(
        self,
        files: Mapping[str, Optional[str]],
        base_digest: str,
        deadline_s: float = 120.0,
    ) -> LiveUpdateReply:
        """Stage ``files`` and build affected kernels out-of-process while serving (Part 4)."""
        try:
            budget = _Deadline(deadline_s)
        except Exception as exc:
            return self._fail_unlocked(str(exc), error_code="bad_request")
        if not self._lock.acquire(blocking=False):
            return self._fail_unlocked(
                f"another update is in progress ({self.status().state.value})"
            )
        prior = self._state
        staged: Optional[SourceTree | _PlanView] = None
        try:
            if self._state == EngineState.UNHEALTHY:
                return self._fail(
                    f"engine is UNHEALTHY ({self._last_error}); invoke restart first"
                )
            raw_patch = self._encode_text_patch(files)
            self._discard_pending()
            # Plan with zero-copy in-memory _PlanView first; only materialize an on-disk
            # staging directory when a kernel adapter actually needs to compile staged files.
            (
                staged,
                old_files,
                norm_files,
                norm_raw,
                p,
                cand_w,
                cand_f,
                roster,
                records,
            ) = self._stage_and_plan_bytes(
                base_digest=base_digest,
                raw_patch=raw_patch,
                budget=budget,
                materialize=False,
            )
            if p.level in (Level.WARM_RESTART, Level.WEIGHT, Level.FULL_RESTART):
                staged.discard_staged()
                return LiveUpdateReply(
                    success=True,
                    message=f"plan requires {p.level.value}",
                    tx_id="",
                    tree_digest=self._last_good_digest,
                    plan=p,
                    status=self.status(),
                    seconds={"prepare": budget.elapsed()},
                )

            self._publish_state(EngineState.PREPARING)
            active_specs = tuple(sorted({k for r in records for k in r.loaded_kernels}))
            if p.kernel_paths and not isinstance(staged, SourceTree):
                disk_staged = self._source_tree.stage_bytes(
                    norm_raw, base_digest=base_digest
                )
                staged.discard_staged()
                staged = disk_staged
            built_kernels = self._build_kernels_for_plan(staged, p, active_specs)
            tx_id = uuid.uuid4().hex[:12]
            timings = {}
            if (
                self._graph_update_enabled
                and p.level is Level.MODEL_FORWARD
                and len(built_kernels) == 1
                and built_kernels[0].family == TritonKernelAdapter.family
                and built_kernels[0].name == TritonKernelAdapter.moe_path
            ):
                start = time.monotonic()
                self._warmup_ranks(tx_id, self._expected_ranks(roster), built_kernels, budget)
                timings["graph_warmup"] = round(time.monotonic() - start, 4)
            prep = PreparedUpdate(
                tx_id=tx_id,
                base_digest=base_digest,
                candidate_digest=staged.digest(),
                weight_digest=cand_w,
                forward_digest=cand_f,
                plan=p,
                loaded_kernels=active_specs,
                kernel_builds=built_kernels,
            )
            self._pending = _PendingBundle(
                prepared=prep,
                staged_tree=staged,
                old_files=old_files,
                files=norm_files,
                raw_patch=norm_raw,
                roster=roster,
            )
            staged = None
            st = self._publish_state(EngineState.SERVING)
            return LiveUpdateReply(
                success=True,
                message="prepared",
                tx_id=tx_id,
                tree_digest=st.tree_digest,
                plan=p,
                status=st,
                seconds={"prepare": budget.elapsed(), **timings},
            )
        except Exception as exc:
            self._publish_state(prior)
            if staged is not None:
                staged.discard_staged()
            return self._fail(str(exc), seconds={"prepare": budget.elapsed()})
        finally:
            self._lock.release()

    def _warmup_ranks(self, tx_id, ranks, builds, budget):
        """Keep the manager's preparation deadline while ranks continue serving."""
        interval = 0.02
        while True:
            ok, replies, error = self._call_rank_quorum(
                expected_ranks=ranks,
                tx_id=tx_id,
                step=RankStep.GRAPH_WARMUP,
                kernel_builds=builds,
                budget=budget,
            )
            if not ok:
                raise RuntimeError(error)
            if not any(r.busy for r in replies):
                return
            builds = ()  # Poll only: never restart a finished rank's compilation.
            time.sleep(min(interval, budget.remaining()))
            interval = min(0.2, interval * 2)

    def _build_kernels_for_plan(
        self,
        staged: SourceTree,
        p: Plan,
        active_specs: Sequence[str],
    ) -> tuple[KernelBuild, ...]:
        if not p.kernel_paths:
            return ()
        all_builds: list[KernelBuild] = []
        covered: set[str] = set()
        for adapter in self._kernels:
            owned = [path for path in p.kernel_paths if adapter.owns(path)]
            if not owned:
                continue
            covered.update(owned)
            builds = list(
                adapter.prepare(
                    staged_tree=staged,
                    changed_paths=owned,
                    active_kernels=active_specs,
                )
            )
            if not builds:
                raise RuntimeError(
                    f"KernelAdapter {type(adapter).__name__} returned empty builds for {owned}"
                )
            validate_kernel_builds(builds, allow_baseline=False)
            all_builds.extend(builds)
        uncovered = sorted(set(p.kernel_paths) - covered)
        if uncovered:
            raise RuntimeError(f"No KernelAdapter owned kernel_paths: {uncovered}")
        validate_kernel_builds(all_builds, allow_baseline=False)
        return tuple(all_builds)

    def _resolve_commit_bundle(
        self,
        *,
        base_digest: str,
        tx_id: str,
        files: Optional[Mapping[str, Optional[str]]],
        budget: _Deadline,
    ) -> tuple[_PendingBundle, bool]:
        active = self._source_tree.digest()
        if base_digest != active:
            raise StaleTreeError(
                f"stale base_digest {base_digest!r} != current {active!r}"
            )
        if tx_id:
            b = self._pending
            if b is None or b.prepared.tx_id != tx_id:
                raise RuntimeError(f"Unknown or expired prepared tx_id {tx_id!r}")
            if b.prepared.base_digest != active:
                self._discard_pending()
                raise StaleTreeError("prepared update base_digest is stale")
            if files is not None:
                if self._encode_text_patch(files) != b.raw_patch:
                    raise RuntimeError(
                        f"commit files do not match immutable prepared tx_id {tx_id!r}"
                    )
            if self._sorted_roster() != b.roster:
                self._discard_pending()
                raise RuntimeError(
                    f"process roster changed since prepare for tx_id {tx_id!r}"
                )
            if b.prepared.plan.kernel_paths:
                validate_kernel_builds(b.prepared.kernel_builds, allow_baseline=False)
            return b, True

        if files is None:
            raise ValueError("commit requires either tx_id or files")
        raw_patch = self._encode_text_patch(files)
        self._discard_pending()
        (
            staged,
            old_files,
            norm_files,
            norm_raw,
            p,
            cand_w,
            cand_f,
            roster,
            records,
        ) = self._stage_and_plan_bytes(
            base_digest=base_digest, raw_patch=raw_patch, budget=budget
        )
        if p.kernel_paths and p.level not in (
            Level.WARM_RESTART,
            Level.WEIGHT,
            Level.FULL_RESTART,
        ):
            staged.discard_staged()
            raise RuntimeError("kernel edits require phase='prepare' before commit")
        active_specs = tuple(sorted({k for r in records for k in r.loaded_kernels}))
        prep = PreparedUpdate(
            tx_id=uuid.uuid4().hex[:12],
            base_digest=base_digest,
            candidate_digest=staged.digest(),
            weight_digest=cand_w,
            forward_digest=cand_f,
            plan=p,
            loaded_kernels=active_specs,
        )
        return (
            _PendingBundle(
                prepared=prep,
                staged_tree=staged,
                old_files=old_files,
                files=norm_files,
                raw_patch=norm_raw,
                roster=roster,
            ),
            False,
        )

    def _abort_or_recover(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        tx_id: str,
        plan: Plan,
        timings: dict[str, float],
        error: str,
        budget: _Deadline,
    ) -> LiveUpdateReply:
        ok, _, abort_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.ABORT,
            budget=budget,
            floor_s=5.0,
        )
        if not ok:
            return self._recover_to_last_good(
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=f"{error}; abort failed ({abort_err})",
                budget=budget,
            )
        self._publish_state(EngineState.SERVING)
        return self._fail(
            f"aborted before release: {error}",
            tx_id=tx_id,
            plan=plan,
            seconds=timings,
        )

    def _recover_to_last_good(
        self,
        *,
        tx_id: str,
        plan: Optional[Plan],
        timings: dict[str, float],
        error: str,
        budget: _Deadline,
    ) -> LiveUpdateReply:
        target = self._last_good_digest
        reload_w = self._weights_tainted or (plan is not None and plan.reload_weights)
        if reload_w:
            self._weights_tainted = True
        self._publish_state(EngineState.UNHEALTHY, last_error=error)
        notes: list[str] = []

        try:
            self._supervisor.run_rank_step(
                tx_id=tx_id,
                step=RankStep.UNDO,
                deadline_s=budget.remaining(floor_s=5.0),
            )
        except Exception as exc:
            notes.append(f"undo: {exc}")

        self._discard_pending()
        tree_ok = False
        try:
            tree_ok = self._restore_tree_snapshot(target)
        except Exception as exc:
            notes.append(f"restore_tree: {exc}")

        sup_ok = False
        if tree_ok:
            try:
                self._supervisor.warm_restart(
                    tree_digest=target,
                    weight_digest=self._source_tree.weight_digest(),
                    forward_digest=self._source_tree.forward_digest(),
                    reload_weights=reload_w,
                    invalidate_graph_archive=True,
                    active_kernels=tuple(self._active_kernels.values()),
                    deadline_s=budget.remaining(floor_s=15.0),
                )
                sup_ok = True
            except Exception as exc:
                notes.append(f"supervisor: {exc}")

        if tree_ok and sup_ok:
            if reload_w:
                self._weights_tainted = False
            self._graph_epoch = "boot"
            self._graph_cohort_id = "cohort_boot"
            self._publish_state(EngineState.SERVING)
            msg = f"failed after release; recovered on {target}: {error}"
        else:
            detail = "; ".join(notes) or "state diverged"
            msg = f"failed ({error}) and recovery incomplete ({detail})"
        return self._fail(msg, tx_id=tx_id, plan=plan, seconds=timings)

    def _remember_tree(
        self, digest: str, base_digest: str, patch: Mapping[str, Optional[bytes]]
    ) -> None:
        """Publish a verified head only after the transaction has succeeded.

        Snapshot dictionaries share immutable file bytes. Their insertion order
        tracks activation order, including rollbacks and same-digest restarts.
        Update the undo stack before calling this so eviction sees its new pins.
        """
        trees = self._retained_trees
        if digest in trees:
            snapshot = trees.pop(digest)
        elif base_digest in trees:
            snapshot = trees[base_digest].copy()
            for path, data in patch.items():
                if data is None:
                    snapshot.pop(path, None)
                elif snapshot.get(path) != data:
                    snapshot[path] = data
        else:
            # The working tree diverged from all known versions. Never derive
            # a snapshot from a different base, even during recovery.
            snapshot = self._source_tree.read_all_bytes()
        trees[digest] = snapshot
        self._last_good_digest = digest
        if len(trees) > _TREE_LIMIT:
            pinned = {self._launch_digest, digest}
            pinned.update(entry.prev_digest for entry in self._history)
            oldest = next(key for key in trees if key not in pinned)
            del trees[oldest]

    def _snapshot_patch(
        self, active: str, target: Mapping[str, bytes]
    ) -> dict[str, Optional[bytes]]:
        current = self._retained_trees.get(active)
        if current is None:
            # A failed write can leave the disk on an unpublished version.
            current = self._source_tree.read_all_bytes()
        patch: dict[str, Optional[bytes]] = {
            p: None for p in current if p not in target
        }
        for path, raw in target.items():
            if current.get(path) != raw:
                patch[path] = raw
        return patch

    def _restore_tree_snapshot(self, target_digest: str) -> bool:
        active = self._source_tree.digest()
        if active == target_digest:
            return True
        snap = self._retained_trees.get(target_digest)
        if snap is None:
            return False
        self._source_tree.write_bytes(self._snapshot_patch(active, snap))
        return self._source_tree.digest() == target_digest

    def _quiesce_and_recheck(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        roster: Sequence[tuple[ProcessRole, int, int, int]],
        tx_id: str,
        base_digest: str,
        raw_patch: Mapping[str, Optional[bytes]],
        expected_plan: Plan,
        expected_w: str,
        expected_f: str,
        expected_loaded_kernels: Optional[tuple[str, ...]],
        timings: dict[str, float],
        budget: _Deadline,
        on_fail_cleanup: Callable[[bool], None],
    ) -> Optional[LiveUpdateReply]:
        tq = time.monotonic()
        self._last_quiesce_replies = []
        q_ok, q_replies, q_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.QUIESCE,
            budget=budget,
        )
        timings["quiesce"] = round(time.monotonic() - tq, 4)
        if q_ok:
            self._last_quiesce_replies = list(q_replies)
        if not q_ok:
            failed = [r for r in q_replies if not r.ok]
            only_busy = (
                bool(failed)
                and all(r.busy for r in failed)
                and len(q_replies) == len(expected_ranks)
            )
            on_fail_cleanup(only_busy)
            return self._abort_or_recover(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                plan=expected_plan,
                timings=timings,
                error=q_err,
                budget=budget,
            )

        try:
            checked = agree(
                [r.resources for r in q_replies], required=self._require_state_guard
            )
            if (
                checked is not None
                and expected_plan.level == Level.MODEL_FORWARD
                and checked.capture_min_bytes > 0
                and checked.free_bytes < checked.capture_min_bytes
            ):
                logger.warning(
                    "Live update pre-teardown notice: min free=%d < capture_min=%d bytes; "
                    "will verify actual headroom after graph stash/release.",
                    checked.free_bytes,
                    checked.capture_min_bytes,
                )
            if self._sorted_roster() != tuple(roster):
                raise RuntimeError("process roster changed during quiesce")
            t_records = time.monotonic()
            rank_records = [r.record for r in q_replies if r.record is not None]
            non_rank = [
                r
                for r in self._supervisor.collect_records(deadline_s=budget.remaining())
                if r.role != ProcessRole.RANK
            ]
            combined_records = [*non_rank, *rank_records]
            if expected_plan.kernel_paths and expected_loaded_kernels is not None:
                fresh_specs = tuple(
                    sorted({k for r in combined_records for k in r.loaded_kernels})
                )
                if fresh_specs != expected_loaded_kernels:
                    raise RuntimeError(
                        f"loaded kernel specializations changed since prepare: {expected_loaded_kernels} -> {fresh_specs}"
                    )
            timings["recheck_records"] = round(time.monotonic() - t_records, 4)
            t_plan = time.monotonic()
            staged, _, _, _, fresh_plan, cand_w, cand_f, _, _ = (
                self._stage_and_plan_bytes(
                    base_digest=base_digest,
                    raw_patch=raw_patch,
                    budget=budget,
                    override_records=combined_records,
                )
            )
            staged.discard_staged()
            timings["recheck_plan"] = round(time.monotonic() - t_plan, 4)
            if cand_w != expected_w or cand_f != expected_f:
                raise RuntimeError("candidate boundary digest changed since prepare")
            if _plan_digest(fresh_plan) != _plan_digest(expected_plan):
                raise RuntimeError(
                    f"plan changed after quiesce ({expected_plan.level.value} -> {fresh_plan.level.value})"
                )
        except Exception as exc:
            on_fail_cleanup(False)
            return self._abort_or_recover(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                plan=expected_plan,
                timings=timings,
                error=str(exc),
                budget=budget,
            )
        return None

    @staticmethod
    def _unanimous_previous_kernels(
        replies: Sequence[RankStepReply],
    ) -> tuple[KernelBuild, ...]:
        if not replies:
            return ()
        first = replies[0].previous_kernels
        sig0 = [(b.name, b.digest) for b in first]
        for rep in replies[1:]:
            if [(b.name, b.digest) for b in rep.previous_kernels] != sig0:
                raise RuntimeError(
                    f"Rank {rep.rank} reported divergent previous kernel bindings"
                )
        validate_kernel_builds(first, allow_baseline=True)
        return first

    @staticmethod
    def _is_recoverable_error(error: str) -> bool:
        low = error.lower()
        return not any(tok in low for tok in _UNRECOVERABLE_ERROR_TOKENS)

    def _fast_undo_or_recover(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        tx_id: str,
        plan: Plan,
        timings: dict[str, float],
        error: str,
        budget: _Deadline,
        replies: Sequence[RankStepReply] = (),
    ) -> LiveUpdateReply:
        """Restore the 1-slot stashed version in-process on recoverable rejection;
        fall back to warm restart when the stash is unavailable or restoration fails."""
        can_try = (
            plan.level == Level.MODEL_FORWARD
            and plan.graph_stash_op.startswith("stash|")
            and not self._weights_tainted
            and self._is_recoverable_error(error)
            and len(replies) == len(expected_ranks)
            and all(
                r.stash_intact and not r.weights_corrupted for r in replies
            )
        )
        if not can_try:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=error, budget=budget
            )

        t_undo = time.monotonic()
        u_ok, u_replies, u_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.FAST_UNDO,
            plan=plan,
            budget=budget,
            destructive=True,
        )
        timings["fast_undo"] = round(time.monotonic() - t_undo, 4)
        if not u_ok:
            return self._recover_to_last_good(
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=f"{error}; fast_undo failed ({u_err})",
                budget=budget,
            )

        try:
            checked = agree(
                [r.resources for r in u_replies],
                required=self._require_state_guard
                or any(q.resources is not None for q in self._last_quiesce_replies),
            )
            if checked is not None and checked.refresh_budget:
                rb_ok, _, rb_err = self._call_rank_quorum(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    step=RankStep.REFRESH_BUDGET,
                    plan=msgspec.structs.replace(
                        plan, group_free_bytes=checked.free_bytes
                    ),
                    budget=budget,
                    destructive=True,
                )
                if not rb_ok:
                    raise RuntimeError(f"refresh_budget after fast_undo failed: {rb_err}")
            a_ok, _, a_err = self._call_rank_quorum(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                step=RankStep.ABORT,
                budget=budget,
                floor_s=5.0,
            )
            if not a_ok:
                raise RuntimeError(f"abort after fast_undo failed: {a_err}")
        except Exception as exc:
            return self._recover_to_last_good(
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=f"{error}; fast_undo finalize failed ({exc})",
                budget=budget,
            )

        self._discard_pending()
        self._publish_state(EngineState.SERVING)
        return self._fail(
            f"rejected and fast-restored previous version: {error}",
            tx_id=tx_id,
            plan=plan,
            seconds=timings,
        )

    def _run_four_step_barriers(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        tx_id: str,
        old_files: Mapping[str, Optional[str]],
        files: Mapping[str, Optional[str]],
        plan: Plan,
        kernel_builds: Sequence[KernelBuild],
        write_tree_fn: Callable[[], tuple[dict[str, Optional[bytes]], str]],
        finalize_state_fn: Callable[
            [dict[str, Optional[bytes]], str, tuple[KernelBuild, ...]], None
        ],
        timings: dict[str, float],
        budget: _Deadline,
    ) -> Optional[LiveUpdateReply]:
        ts = time.monotonic()
        s_ok, s_replies, s_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.SWAP_AND_FLUSH,
            budget=budget,
            destructive=True,
            old_files=old_files,
            files=files,
            plan=plan,
            kernel_builds=kernel_builds,
        )
        timings["swap"] = round(time.monotonic() - ts, 4)
        if not s_ok:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=s_err, budget=budget
            )

        try:
            prev_kernels = self._unanimous_previous_kernels(s_replies)
        except Exception as exc:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=str(exc), budget=budget
            )

        orig_stash_op = plan.graph_stash_op
        self._last_swap_stash_ready = all(r.graph_stash_ready for r in s_replies)
        if (
            plan.level == Level.MODEL_FORWARD
            and plan.graph_stash_op
            and not self._last_swap_stash_ready
        ):
            fallback_rerun = (
                (Stage.BACKENDS, Stage.GRAPHS)
                if Stage.BACKENDS not in plan.rerun
                else plan.rerun
            )
            plan = msgspec.structs.replace(
                plan, graph_stash_op="", rerun=fallback_rerun
            )

        # Verify actual post-stash/release headroom Fs before any rank starts capture.
        if plan.level == Level.MODEL_FORWARD and not plan.graph_stash_op.startswith(
            "restore|"
        ):
            try:
                before_by_rank = {
                    r.rank: r.resources for r in self._last_quiesce_replies
                }
                pressure_ranks: list[int] = []
                min_fs: Optional[int] = None
                for r in s_replies:
                    info = before_by_rank.get(r.rank)
                    if info is None:
                        continue
                    free = r.free_after_swap
                    if free is None or free < max(
                        info.capture_min_bytes, info.reserve_bytes
                    ):
                        raise RuntimeError(
                            f"rank {r.rank} insufficient headroom before graph capture "
                            f"(free={free}, required={max(info.capture_min_bytes, info.reserve_bytes)})"
                        )
                    min_fs = free if min_fs is None else min(min_fs, free)
                    if free < info.graph_bytes + info.reserve_bytes:
                        pressure_ranks.append(r.rank)
                if pressure_ranks and min_fs is not None:
                    sample = before_by_rank[pressure_ranks[0]]
                    assert sample is not None
                    logger.warning(
                        "Live update capture pressure on %d rank(s) (min free=%.2f GiB, "
                        "prev graph=%.2f GiB, reserve=%.2f GiB); capture peak unknown.",
                        len(pressure_ranks),
                        min_fs / (1 << 30),
                        sample.graph_bytes / (1 << 30),
                        sample.reserve_bytes / (1 << 30),
                    )
            except Exception as exc:
                undo_plan = (
                    msgspec.structs.replace(plan, graph_stash_op=orig_stash_op)
                    if orig_stash_op.startswith("stash|")
                    else plan
                )
                return self._fast_undo_or_recover(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    plan=undo_plan,
                    timings=timings,
                    error=str(exc),
                    budget=budget,
                    replies=s_replies,
                )

        tr = time.monotonic()
        r_ok, r_replies, r_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.REBUILD_AND_VERIFY,
            budget=budget,
            destructive=True,
            plan=plan,
        )
        timings["rebuild"] = round(time.monotonic() - tr, 4)
        if not r_ok:
            return self._fast_undo_or_recover(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=r_err,
                budget=budget,
                replies=r_replies,
            )

        checked: Optional[ResourceReport] = None
        gaps: tuple[str, ...] = ()
        try:
            reports = [r.resources for r in r_replies]
            checked = agree(
                reports,
                required=self._require_state_guard
                or any(q.resources is not None for q in self._last_quiesce_replies),
            )
            gaps = coverage_gaps(checked) if checked is not None else ()
            if (
                checked is not None
                and plan.level == Level.MODEL_FORWARD
                and checked.refresh_budget
            ):
                t_refresh = time.monotonic()
                ok, _, error = self._call_rank_quorum(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    step=RankStep.REFRESH_BUDGET,
                    plan=msgspec.structs.replace(
                        plan, group_free_bytes=checked.free_bytes
                    ),
                    budget=budget,
                    destructive=True,
                )
                timings["refresh_budget"] = round(time.monotonic() - t_refresh, 4)
                if not ok:
                    raise RuntimeError(error)
        except Exception as exc:
            return self._fast_undo_or_recover(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=str(exc),
                budget=budget,
                replies=r_replies,
            )

        # Write candidate files before opening ingress, keeping _last_good_digest
        # and _history untouched until FINALIZE quorum completes!
        try:
            undo_bytes, written_digest = write_tree_fn()
        except Exception as exc:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=str(exc), budget=budget
            )

        f_ok, _, f_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.FINALIZE,
            budget=budget,
            destructive=True,
        )
        if not f_ok:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=f_err, budget=budget
            )

        finalize_state_fn(undo_bytes, written_digest, prev_kernels)
        if checked is not None:
            q_reports = [
                q.resources
                for q in self._last_quiesce_replies
                if q.resources is not None
            ]
            if q_reports:
                f0 = min(r.free_bytes for r in q_reports)
                g0 = max(r.graph_bytes for r in q_reports)
                logger.info(
                    "Live update memory summary: min_free %.2f -> %.2f GiB (delta %+.2f GiB), "
                    "graph %.2f -> %.2f GiB (delta %+.2f GiB)",
                    f0 / (1 << 30),
                    checked.free_bytes / (1 << 30),
                    (checked.free_bytes - f0) / (1 << 30),
                    g0 / (1 << 30),
                    checked.graph_bytes / (1 << 30),
                    (checked.graph_bytes - g0) / (1 << 30),
                )
        if gaps and gaps != self._last_gaps:
            logger.warning(
                "Live update: %s. Some batches may run eagerly. The peak memory "
                "for those batches has not been tested.",
                ", ".join(gaps),
            )
        self._last_gaps = gaps
        return None

    def _next_cohort_id(self, generation: int) -> str:
        self._cohort_seq += 1
        return f"cohort_{generation}_{self._cohort_seq}"

    def _collect_pinned_builds(self) -> tuple[KernelBuild, ...]:
        """All non-baseline builds pinned by active bindings or reachable rollback history."""
        pinned: list[KernelBuild] = []
        for kb in self._active_kernels.values():
            if not kb.is_baseline:
                pinned.append(kb)
        for entry in self._history:
            for kb in (
                *entry.previous_real_kernels,
                *entry.previous_kernels,
                *entry.activated_kernels,
            ):
                if not kb.is_baseline:
                    pinned.append(kb)
        return tuple(dict.fromkeys(pinned))

    def _reachable_receipt_ids(self) -> tuple[str, ...]:
        return tuple(
            e.graph_receipt_id for e in self._history if e.graph_receipt_id
        )

    @staticmethod
    def _heaviest_graph_action(actions: Sequence[str]) -> str:
        order = ("keep", "patch", "reinstantiate", "recapture")
        valid = [a for a in actions if a in order]
        if not valid:
            return "recapture"
        return max(valid, key=order.index)

    def _finalize_with_graph_gc(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        tx_id: str,
        plan: Plan,
        write_tree_fn: Callable[[], tuple[dict[str, Optional[bytes]], str]],
        commit_parent_state_fn: Callable[[dict[str, Optional[bytes]], str], None],
        timings: dict[str, float],
        budget: _Deadline,
        checked: Optional[ResourceReport],
        gaps: tuple[str, ...],
    ) -> Optional[LiveUpdateReply]:
        """Write SourceTree -> gated FINALIZE -> parent commit point -> GRAPH_GC -> RESUME."""
        try:
            t_write = time.monotonic()
            undo_bytes, written_digest = write_tree_fn()
            timings["write_tree"] = round(time.monotonic() - t_write, 4)
        except Exception as exc:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=str(exc), budget=budget
            )

        t_finalize = time.monotonic()
        fin_cmd = GraphCommand(mode="commit", route="finalize")
        f_ok, _, f_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.FINALIZE,
            budget=budget,
            destructive=True,
            graph_command=fin_cmd,
        )
        if not f_ok:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=f_err, budget=budget
            )

        # Parent commit point: publish new digest, history, epoch, cohort, and kernel bindings.
        commit_parent_state_fn(undo_bytes, written_digest)
        timings["finalize"] = round(time.monotonic() - t_finalize, 4)

        # Post-commit maintenance while scheduler admission stays closed.
        t_gc = time.monotonic()
        gc_cmd = GraphCommand(
            mode="commit",
            route="gc",
            retain_receipts=self._reachable_receipt_ids(),
            pinned_builds=self._collect_pinned_builds(),
        )
        gc_ok, gc_replies, gc_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.GRAPH_GC,
            budget=budget,
            floor_s=5.0,
            destructive=True,
            graph_command=gc_cmd,
        )
        timings["graph_gc"] = round(time.monotonic() - t_gc, 4)
        if not gc_ok:
            return self._recover_to_last_good(
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=f"graph_gc failed after commit: {gc_err}",
                budget=budget,
            )
        restart_notes = [
            f"rank {r.rank}: {'; '.join(r.graph_restart_reasons)}"
            for r in gc_replies
            if r.graph_restart_reasons
        ]
        if restart_notes:
            logger.warning(
                "Live update graph GC budget notice (warm restart recommended): %s",
                " | ".join(restart_notes),
            )

        t_resume = time.monotonic()
        res_ok, _, res_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.RESUME,
            budget=budget,
            floor_s=5.0,
            destructive=True,
        )
        timings["resume"] = round(time.monotonic() - t_resume, 4)
        if not res_ok:
            return self._recover_to_last_good(
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=f"resume failed after commit: {res_err}",
                budget=budget,
            )

        if checked is not None:
            q_reports = [
                q.resources
                for q in self._last_quiesce_replies
                if q.resources is not None
            ]
            if q_reports:
                f0 = min(r.free_bytes for r in q_reports)
                g0 = max(r.graph_bytes for r in q_reports)
                logger.info(
                    "Live update memory summary: min_free %.2f -> %.2f GiB (delta %+.2f GiB), "
                    "graph %.2f -> %.2f GiB (delta %+.2f GiB)",
                    f0 / (1 << 30),
                    checked.free_bytes / (1 << 30),
                    (checked.free_bytes - f0) / (1 << 30),
                    g0 / (1 << 30),
                    checked.graph_bytes / (1 << 30),
                    (checked.graph_bytes - g0) / (1 << 30),
                )
        if gaps and gaps != self._last_gaps:
            logger.warning(
                "Live update: %s. Some batches may run eagerly. The peak memory "
                "for those batches has not been tested.",
                ", ".join(gaps),
            )
        self._last_gaps = gaps
        return None

    @staticmethod
    def _unanimous_previous_real_kernels(
        replies: Sequence[RankStepReply],
    ) -> tuple[KernelBuild, ...]:
        if not replies:
            return ()
        first = replies[0].previous_real_kernels
        sig0 = [(b.name, b.digest) for b in first]
        for rep in replies[1:]:
            if [(b.name, b.digest) for b in rep.previous_real_kernels] != sig0:
                raise RuntimeError(
                    f"Rank {rep.rank} reported divergent previous real kernel bindings"
                )
        return first

    def _verify_recapture_headroom(self, replies: Sequence[RankStepReply]) -> None:
        before_by_rank = {
            r.rank: r.resources for r in self._last_quiesce_replies
        }
        for r in replies:
            info = before_by_rank.get(r.rank)
            if info is None:
                continue
            free = r.free_after_swap
            if free is None or free < max(info.capture_min_bytes, info.reserve_bytes):
                raise RuntimeError(
                    f"rank {r.rank} insufficient headroom before graph capture "
                    f"(free={free}, required={max(info.capture_min_bytes, info.reserve_bytes)})"
                )

    def _is_fatal_replies(
        self, replies: Sequence[RankStepReply], error: str
    ) -> bool:
        return (
            self._weights_tainted
            or not self._is_recoverable_error(error)
            or any(
                r.weights_corrupted or r.graph_result == GraphResult.FATAL.value
                for r in replies
            )
        )

    def _run_graph_commit_barriers(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        tx_id: str,
        old_files: Mapping[str, Optional[str]],
        files: Mapping[str, Optional[str]],
        plan: Plan,
        kernel_builds: Sequence[KernelBuild],
        prev_ep: str,
        new_ep: str,
        write_tree_fn: Callable[[], tuple[dict[str, Optional[bytes]], str]],
        finalize_graph_state_fn: Callable[
            [
                dict[str, Optional[bytes]],
                str,
                tuple[KernelBuild, ...],
                tuple[KernelBuild, ...],
                str,
                str,
                str,
                str,
                int,
            ],
            None,
        ],
        timings: dict[str, float],
        budget: _Deadline,
    ) -> tuple[Optional[LiveUpdateReply], str]:
        """PR #57046 graph-reuse commit protocol with unanimous fallback to full RECAPTURE."""
        cur_gen = expected_ranks[0][2]
        prev_cohort = (
            self._last_quiesce_replies[0].graph_cohort_id
            if self._last_quiesce_replies
            and self._last_quiesce_replies[0].graph_cohort_id
            else self._graph_cohort_id
        )

        # 1. GRAPH_PREFLIGHT: verify metadata & stage candidate builds across all ranks.
        t_pf = time.monotonic()
        pf_ok, pf_replies, pf_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.GRAPH_PREFLIGHT,
            budget=budget,
            plan=plan,
            kernel_builds=kernel_builds,
            graph_command=GraphCommand(
                mode="commit", route="plan", expected_epoch=prev_ep
            ),
        )
        timings["graph_preflight"] = round(time.monotonic() - t_pf, 4)
        if not pf_ok:
            if self._is_fatal_replies(pf_replies, pf_err):
                return (
                    self._recover_to_last_good(
                        tx_id=tx_id,
                        plan=plan,
                        timings=timings,
                        error=pf_err,
                        budget=budget,
                    ),
                    "",
                )
            return (
                self._abort_or_recover(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    plan=plan,
                    timings=timings,
                    error=pf_err,
                    budget=budget,
                ),
                "",
            )

        preflight_ready = (
            all(r.graph_action == "ready" for r in pf_replies)
            and len({r.graph_metadata_digest for r in pf_replies}) == 1
        )
        route = "recapture"
        planned_action = "recapture"

        # 2. GRAPH_DECIDE: run adapter probes/canaries and local GraphStep.decide, then vote.
        if preflight_ready:
            from sglang.srt.live_update.cuda_graph.forward import (
                FORWARD,
                return_candidate,
            )

            paths = {
                fn.function.partition("::")[0]
                for fn in plan.functions
                if Stage.GRAPHS in fn.stages
                and (fn.function == FORWARD or return_candidate(fn.function))
            }
            if Stage.BACKENDS in plan.rerun:
                from sglang.srt.live_update.backend_reuse import equivalent_factory

                if equivalent_factory(plan, old_files, files):
                    paths.update(files)
            t_dec = time.monotonic()
            d_ok, d_replies, d_err = self._call_rank_quorum(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                step=RankStep.GRAPH_DECIDE,
                budget=budget,
                plan=plan,
                old_files={p: old_files[p] for p in paths if p in old_files} or None,
                files={p: files[p] for p in paths if p in files} or None,
                graph_command=GraphCommand(
                    mode="commit", route="plan", expected_epoch=prev_ep
                ),
            )
            timings["graph_decide"] = round(time.monotonic() - t_dec, 4)
            if not d_ok:
                if self._is_fatal_replies(d_replies, d_err):
                    return (
                        self._recover_to_last_good(
                            tx_id=tx_id,
                            plan=plan,
                            timings=timings,
                            error=d_err,
                            budget=budget,
                        ),
                        "",
                    )
                return (
                    self._abort_or_recover(
                        expected_ranks=expected_ranks,
                        tx_id=tx_id,
                        plan=plan,
                        timings=timings,
                        error=d_err,
                        budget=budget,
                    ),
                    "",
                )
            if not any(r.graph_action == "recapture" for r in d_replies):
                route = "reuse"
                planned_action = self._heaviest_graph_action(
                    [r.graph_action for r in d_replies]
                )

        # 3. Try in-place REUSE (KEEP / PATCH / REINSTANTIATE) if unanimously approved.
        attempt = 0
        allow_stash = bool(
            self._last_quiesce_replies
            and all(r.can_stash_graph for r in self._last_quiesce_replies)
        )
        if route == "reuse":
            receipt_id = f"{cur_gen}/{prev_cohort}/{tx_id}"
            reuse_cmd = GraphCommand(
                mode="commit",
                route="reuse",
                attempt=0,
                expected_epoch=prev_ep,
                target_epoch=new_ep,
                cohort_id=prev_cohort,
                receipt_id=receipt_id,
            )
            ts = time.monotonic()
            s_ok, s_replies, s_err = self._call_rank_quorum(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                step=RankStep.SWAP_AND_FLUSH,
                budget=budget,
                destructive=True,
                old_files=old_files,
                files=files,
                plan=plan,
                kernel_builds=kernel_builds,
                graph_command=reuse_cmd,
            )
            timings["swap"] = round(time.monotonic() - ts, 4)
            if not s_ok:
                return (
                    self._recover_to_last_good(
                        tx_id=tx_id,
                        plan=plan,
                        timings=timings,
                        error=s_err,
                        budget=budget,
                    ),
                    "",
                )
            try:
                prev_kernels = self._unanimous_previous_kernels(s_replies)
                prev_real = self._unanimous_previous_real_kernels(s_replies)
            except Exception as exc:
                return (
                    self._recover_to_last_good(
                        tx_id=tx_id,
                        plan=plan,
                        timings=timings,
                        error=str(exc),
                        budget=budget,
                    ),
                    "",
                )

            tr = time.monotonic()
            r_ok, r_replies, r_err = self._call_rank_quorum(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                step=RankStep.REBUILD_AND_VERIFY,
                budget=budget,
                destructive=True,
                plan=plan,
                graph_command=reuse_cmd,
            )
            timings["graph_apply"] = round(time.monotonic() - tr, 4)

            checked: Optional[ResourceReport] = None
            gaps: tuple[str, ...] = ()
            reuse_err = r_err
            if r_ok:
                try:
                    checked = agree(
                        [r.resources for r in r_replies],
                        required=self._require_state_guard
                        or any(
                            q.resources is not None
                            for q in self._last_quiesce_replies
                        ),
                    )
                    gaps = coverage_gaps(checked) if checked is not None else ()
                    if checked is not None and checked.refresh_budget:
                        t_ref = time.monotonic()
                        rb_ok, _, rb_err = self._call_rank_quorum(
                            expected_ranks=expected_ranks,
                            tx_id=tx_id,
                            step=RankStep.REFRESH_BUDGET,
                            plan=msgspec.structs.replace(
                                plan, group_free_bytes=checked.free_bytes
                            ),
                            budget=budget,
                            destructive=True,
                        )
                        timings["refresh_budget"] = round(
                            time.monotonic() - t_ref, 4
                        )
                        if not rb_ok:
                            raise RuntimeError(rb_err)
                except Exception as exc:
                    r_ok = False
                    reuse_err = str(exc)

            if r_ok:
                eff_action = self._heaviest_graph_action(
                    [r.graph_action or planned_action for r in r_replies]
                )
                fin_err = self._finalize_with_graph_gc(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    plan=plan,
                    write_tree_fn=write_tree_fn,
                    commit_parent_state_fn=lambda ub, wd: finalize_graph_state_fn(
                        ub,
                        wd,
                        prev_kernels,
                        prev_real,
                        eff_action,
                        "reuse",
                        receipt_id,
                        prev_cohort,
                        cur_gen,
                    ),
                    timings=timings,
                    budget=budget,
                    checked=checked,
                    gaps=gaps,
                )
                return fin_err, eff_action

            # Reuse failed/refused: check whether we can cleanly compensate & fall back to RECAPTURE.
            if (
                self._weights_tainted
                or not self._is_recoverable_error(reuse_err)
                or len(r_replies) != len(expected_ranks)
                or any(r.weights_corrupted for r in r_replies)
            ):
                return (
                    self._recover_to_last_good(
                        tx_id=tx_id,
                        plan=plan,
                        timings=timings,
                        error=reuse_err,
                        budget=budget,
                    ),
                    "",
                )

            had_rollback_err = any(
                r.graph_result == GraphResult.ROLLBACK_FAILED.value for r in r_replies
            )
            if not had_rollback_err:
                tc = time.monotonic()
                comp_ok, comp_replies, comp_err = self._call_rank_quorum(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    step=RankStep.GRAPH_COMPENSATE,
                    budget=budget,
                    destructive=True,
                    graph_command=GraphCommand(
                        mode="commit",
                        route="compensate",
                        attempt=0,
                        expected_epoch=prev_ep,
                        receipt_id=receipt_id,
                    ),
                )
                timings["graph_compensate"] = round(time.monotonic() - tc, 4)
                if comp_ok:
                    allow_stash = all(r.can_stash_graph for r in comp_replies)
                    attempt = 1
                elif any(
                    r.graph_result == GraphResult.ROLLBACK_FAILED.value
                    for r in comp_replies
                ):
                    had_rollback_err = True
                else:
                    return (
                        self._recover_to_last_good(
                            tx_id=tx_id,
                            plan=plan,
                            timings=timings,
                            error=f"{reuse_err}; compensate failed ({comp_err})",
                            budget=budget,
                        ),
                        "",
                    )

            if had_rollback_err:
                td = time.monotonic()
                disc_ok, _, disc_err = self._call_rank_quorum(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    step=RankStep.GRAPH_DISCARD,
                    budget=budget,
                    destructive=True,
                    graph_command=GraphCommand(
                        mode="commit", route="discard", attempt=0
                    ),
                )
                timings["graph_discard"] = round(time.monotonic() - td, 4)
                if not disc_ok:
                    return (
                        self._recover_to_last_good(
                            tx_id=tx_id,
                            plan=plan,
                            timings=timings,
                            error=f"{reuse_err}; discard failed ({disc_err})",
                            budget=budget,
                        ),
                        "",
                    )
                allow_stash = False
                attempt = 1

        # 4. Unified full RECAPTURE path (initial vote OR seamless fallback from reuse).
        new_cohort = self._next_cohort_id(cur_gen)
        recap_plan = (
            msgspec.structs.replace(plan, graph_stash_op=f"stash|{prev_ep}|{new_ep}")
            if allow_stash
            else msgspec.structs.replace(plan, graph_stash_op="")
        )
        recap_cmd = GraphCommand(
            mode="commit",
            route="recapture",
            attempt=attempt,
            expected_epoch=prev_ep,
            target_epoch=new_ep,
            cohort_id=new_cohort,
        )
        ts = time.monotonic()
        s_ok, s_replies, s_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.SWAP_AND_FLUSH,
            budget=budget,
            destructive=True,
            old_files=old_files,
            files=files,
            plan=recap_plan,
            kernel_builds=kernel_builds,
            graph_command=recap_cmd,
        )
        timings["swap"] = round(time.monotonic() - ts, 4)
        if not s_ok:
            return (
                self._recover_to_last_good(
                    tx_id=tx_id,
                    plan=recap_plan,
                    timings=timings,
                    error=s_err,
                    budget=budget,
                ),
                "",
            )
        try:
            prev_kernels = self._unanimous_previous_kernels(s_replies)
            prev_real = self._unanimous_previous_real_kernels(s_replies)
        except Exception as exc:
            return (
                self._recover_to_last_good(
                    tx_id=tx_id,
                    plan=recap_plan,
                    timings=timings,
                    error=str(exc),
                    budget=budget,
                ),
                "",
            )

        orig_stash_op = recap_plan.graph_stash_op
        self._last_swap_stash_ready = all(r.graph_stash_ready for r in s_replies)
        if recap_plan.graph_stash_op and not self._last_swap_stash_ready:
            fallback_rerun = (
                (Stage.BACKENDS, Stage.GRAPHS)
                if Stage.BACKENDS not in recap_plan.rerun
                else recap_plan.rerun
            )
            recap_plan = msgspec.structs.replace(
                recap_plan, graph_stash_op="", rerun=fallback_rerun
            )

        # Full-recapture headroom check before capture starts.
        try:
            before_by_rank = {
                r.rank: r.resources for r in self._last_quiesce_replies
            }
            for r in s_replies:
                info = before_by_rank.get(r.rank)
                if info is None:
                    continue
                free = r.free_after_swap
                if free is None or free < max(
                    info.capture_min_bytes, info.reserve_bytes
                ):
                    raise RuntimeError(
                        f"rank {r.rank} insufficient headroom before graph capture "
                        f"(free={free}, required={max(info.capture_min_bytes, info.reserve_bytes)})"
                    )
        except Exception as exc:
            undo_plan = (
                msgspec.structs.replace(recap_plan, graph_stash_op=orig_stash_op)
                if orig_stash_op.startswith("stash|")
                else recap_plan
            )
            return (
                self._fast_undo_or_recover(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    plan=undo_plan,
                    timings=timings,
                    error=str(exc),
                    budget=budget,
                    replies=s_replies,
                ),
                "",
            )

        tr = time.monotonic()
        r_ok, r_replies, r_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.REBUILD_AND_VERIFY,
            budget=budget,
            destructive=True,
            plan=recap_plan,
            graph_command=recap_cmd,
        )
        timings["graph_recapture"] = round(time.monotonic() - tr, 4)
        timings["rebuild"] = timings["graph_recapture"]
        if not r_ok:
            return (
                self._fast_undo_or_recover(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    plan=recap_plan,
                    timings=timings,
                    error=r_err,
                    budget=budget,
                    replies=r_replies,
                ),
                "",
            )

        checked_r: Optional[ResourceReport] = None
        gaps_r: tuple[str, ...] = ()
        try:
            checked_r = agree(
                [r.resources for r in r_replies],
                required=self._require_state_guard
                or any(
                    q.resources is not None for q in self._last_quiesce_replies
                ),
            )
            gaps_r = coverage_gaps(checked_r) if checked_r is not None else ()
            if checked_r is not None and checked_r.refresh_budget:
                t_ref = time.monotonic()
                rb_ok, _, rb_err = self._call_rank_quorum(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    step=RankStep.REFRESH_BUDGET,
                    plan=msgspec.structs.replace(
                        recap_plan, group_free_bytes=checked_r.free_bytes
                    ),
                    budget=budget,
                    destructive=True,
                )
                timings["refresh_budget"] = round(time.monotonic() - t_ref, 4)
                if not rb_ok:
                    raise RuntimeError(rb_err)
        except Exception as exc:
            return (
                self._fast_undo_or_recover(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    plan=recap_plan,
                    timings=timings,
                    error=str(exc),
                    budget=budget,
                    replies=r_replies,
                ),
                "",
            )

        fin_err = self._finalize_with_graph_gc(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            plan=recap_plan,
            write_tree_fn=write_tree_fn,
            commit_parent_state_fn=lambda ub, wd: finalize_graph_state_fn(
                ub,
                wd,
                prev_kernels,
                prev_real,
                "recapture",
                "recapture",
                "",
                new_cohort,
                cur_gen,
            ),
            timings=timings,
            budget=budget,
            checked=checked_r,
            gaps=gaps_r,
        )
        return fin_err, "recapture"

    def _run_graph_rollback_barriers(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        tx_id: str,
        entry: _CommittedEntry,
        old_files: Mapping[str, Optional[str]],
        files: Mapping[str, Optional[str]],
        rb_plan: Plan,
        write_tree_fn: Callable[[], tuple[dict[str, Optional[bytes]], str]],
        finalize_rb_state_fn: Callable[[str, str], None],
        timings: dict[str, float],
        budget: _Deadline,
    ) -> tuple[Optional[LiveUpdateReply], str]:
        """Explicit rollback preferring direct receipt undo -> 1-slot stash restore -> full recapture."""
        cur_gen = expected_ranks[0][2]
        q_replies = self._last_quiesce_replies

        backend_undo = Stage.BACKENDS not in rb_plan.rerun
        if (
            not backend_undo
            and entry.graph_route == "reuse"
            and entry.graph_action == "keep"
        ):
            from sglang.srt.live_update.backend_reuse import equivalent_factory

            backend_undo = equivalent_factory(rb_plan, old_files, files)
        can_undo = (
            bool(entry.graph_receipt_id)
            and entry.graph_generation == cur_gen
            and backend_undo
            and bool(q_replies)
            and all(
                r.graph_cohort_id == entry.new_cohort_id
                and r.graph_epoch == entry.new_graph_epoch
                and r.graph_receipt_id == entry.graph_receipt_id
                for r in q_replies
            )
        )
        target_ep = entry.prev_graph_epoch
        can_restore = (
            not can_undo
            and bool(target_ep)
            and bool(q_replies)
            and all(r.stashed_graph_epoch == target_ep for r in q_replies)
        )

        if can_undo:
            undo_cmd = GraphCommand(
                mode="rollback",
                route="undo",
                attempt=0,
                expected_epoch=entry.new_graph_epoch,
                target_epoch=target_ep or "boot",
                cohort_id=entry.new_cohort_id,
                receipt_id=entry.graph_receipt_id,
            )
            ts = time.monotonic()
            s_ok, _, s_err = self._call_rank_quorum(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                step=RankStep.SWAP_AND_FLUSH,
                budget=budget,
                destructive=True,
                old_files=old_files,
                files=files,
                plan=rb_plan,
                kernel_builds=entry.previous_kernels,
                graph_command=undo_cmd,
            )
            timings["swap"] = round(time.monotonic() - ts, 4)
            if not s_ok:
                return (
                    self._recover_to_last_good(
                        tx_id=tx_id,
                        plan=rb_plan,
                        timings=timings,
                        error=s_err,
                        budget=budget,
                    ),
                    "",
                )
            tu = time.monotonic()
            r_ok, r_replies, r_err = self._call_rank_quorum(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                step=RankStep.REBUILD_AND_VERIFY,
                budget=budget,
                destructive=True,
                plan=rb_plan,
                graph_command=undo_cmd,
            )
            timings["graph_undo"] = round(time.monotonic() - tu, 4)
            if r_ok:
                try:
                    checked = agree(
                        [r.resources for r in r_replies],
                        required=self._require_state_guard
                        or any(q.resources is not None for q in q_replies),
                    )
                    gaps = coverage_gaps(checked) if checked is not None else ()
                    if checked is not None and checked.refresh_budget:
                        rb_ok, _, rb_err = self._call_rank_quorum(
                            expected_ranks=expected_ranks,
                            tx_id=tx_id,
                            step=RankStep.REFRESH_BUDGET,
                            plan=msgspec.structs.replace(
                                rb_plan, group_free_bytes=checked.free_bytes
                            ),
                            budget=budget,
                            destructive=True,
                        )
                        if not rb_ok:
                            raise RuntimeError(rb_err)
                except Exception as exc:
                    return (
                        self._recover_to_last_good(
                            tx_id=tx_id,
                            plan=rb_plan,
                            timings=timings,
                            error=str(exc),
                            budget=budget,
                        ),
                        "",
                    )
                fin_err = self._finalize_with_graph_gc(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    plan=rb_plan,
                    write_tree_fn=write_tree_fn,
                    commit_parent_state_fn=lambda _ub, _wd: finalize_rb_state_fn(
                        target_ep or "boot", entry.new_cohort_id
                    ),
                    timings=timings,
                    budget=budget,
                    checked=checked,
                    gaps=gaps,
                )
                return fin_err, "undo"

            # Direct undo failed (e.g. stale graph): discard poisoned cohort & recapture target B.
            if (
                self._weights_tainted
                or not self._is_recoverable_error(r_err)
                or any(r.weights_corrupted for r in r_replies)
            ):
                return (
                    self._recover_to_last_good(
                        tx_id=tx_id,
                        plan=rb_plan,
                        timings=timings,
                        error=r_err,
                        budget=budget,
                    ),
                    "",
                )
            disc_ok, disc_replies, disc_err = self._call_rank_quorum(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                step=RankStep.GRAPH_DISCARD,
                budget=budget,
                destructive=True,
                graph_command=GraphCommand(
                    mode="rollback", route="discard", attempt=0
                ),
            )
            if not disc_ok:
                return (
                    self._recover_to_last_good(
                        tx_id=tx_id,
                        plan=rb_plan,
                        timings=timings,
                        error=f"{r_err}; discard failed ({disc_err})",
                        budget=budget,
                    ),
                    "",
                )
            try:
                self._verify_recapture_headroom(disc_replies)
            except Exception as exc:
                return (
                    self._recover_to_last_good(
                        tx_id=tx_id,
                        plan=rb_plan,
                        timings=timings,
                        error=f"{r_err}; {exc}",
                        budget=budget,
                    ),
                    "",
                )
            new_cohort = self._next_cohort_id(cur_gen)
            fallback_plan = msgspec.structs.replace(
                rb_plan, rerun=(Stage.BACKENDS, Stage.GRAPHS), graph_stash_op=""
            )
            fb_cmd = GraphCommand(
                mode="rollback",
                route="recapture",
                attempt=1,
                target_epoch=f"tx_{tx_id}",
                cohort_id=new_cohort,
            )
            tr = time.monotonic()
            fb_ok, fb_replies, fb_err = self._call_rank_quorum(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                step=RankStep.REBUILD_AND_VERIFY,
                budget=budget,
                destructive=True,
                plan=fallback_plan,
                graph_command=fb_cmd,
            )
            timings["graph_recapture"] = round(time.monotonic() - tr, 4)
            if not fb_ok:
                return (
                    self._recover_to_last_good(
                        tx_id=tx_id,
                        plan=fallback_plan,
                        timings=timings,
                        error=f"{r_err}; fallback recapture failed ({fb_err})",
                        budget=budget,
                    ),
                    "",
                )
            try:
                checked_fb = agree(
                    [r.resources for r in fb_replies],
                    required=self._require_state_guard
                    or any(q.resources is not None for q in q_replies),
                )
                gaps_fb = coverage_gaps(checked_fb) if checked_fb is not None else ()
                if checked_fb is not None and checked_fb.refresh_budget:
                    rb_ok, _, rb_err = self._call_rank_quorum(
                        expected_ranks=expected_ranks,
                        tx_id=tx_id,
                        step=RankStep.REFRESH_BUDGET,
                        plan=msgspec.structs.replace(
                            fallback_plan, group_free_bytes=checked_fb.free_bytes
                        ),
                        budget=budget,
                        destructive=True,
                    )
                    if not rb_ok:
                        raise RuntimeError(rb_err)
            except Exception as exc:
                return (
                    self._recover_to_last_good(
                        tx_id=tx_id,
                        plan=fallback_plan,
                        timings=timings,
                        error=str(exc),
                        budget=budget,
                    ),
                    "",
                )
            fin_err = self._finalize_with_graph_gc(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                plan=fallback_plan,
                write_tree_fn=write_tree_fn,
                commit_parent_state_fn=lambda _ub, _wd: finalize_rb_state_fn(
                    f"tx_{tx_id}", new_cohort
                ),
                timings=timings,
                budget=budget,
                checked=checked_fb,
                gaps=gaps_fb,
            )
            return fin_err, "recapture"

        # 1-slot stash restore or full recapture rollback.
        exec_plan = (
            msgspec.structs.replace(rb_plan, graph_stash_op=f"restore|{target_ep}")
            if can_restore
            else msgspec.structs.replace(rb_plan, graph_stash_op="")
        )
        new_cohort = (
            entry.prev_cohort_id
            if can_restore and entry.prev_cohort_id
            else self._next_cohort_id(cur_gen)
        )
        rb_cmd = GraphCommand(
            mode="rollback",
            route="restore" if can_restore else "recapture",
            attempt=0,
            target_epoch=target_ep if can_restore else f"tx_{tx_id}",
            cohort_id=new_cohort,
        )
        ts = time.monotonic()
        s_ok, s_replies, s_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.SWAP_AND_FLUSH,
            budget=budget,
            destructive=True,
            old_files=old_files,
            files=files,
            plan=exec_plan,
            kernel_builds=entry.previous_kernels,
            graph_command=rb_cmd,
        )
        timings["swap"] = round(time.monotonic() - ts, 4)
        if not s_ok:
            return (
                self._recover_to_last_good(
                    tx_id=tx_id,
                    plan=exec_plan,
                    timings=timings,
                    error=s_err,
                    budget=budget,
                ),
                "",
            )
        self._last_swap_stash_ready = all(r.graph_stash_ready for r in s_replies)
        if exec_plan.graph_stash_op and not self._last_swap_stash_ready:
            fallback_rerun = (
                (Stage.BACKENDS, Stage.GRAPHS)
                if Stage.BACKENDS not in exec_plan.rerun
                else exec_plan.rerun
            )
            exec_plan = msgspec.structs.replace(
                exec_plan, graph_stash_op="", rerun=fallback_rerun
            )
            new_cohort = self._next_cohort_id(cur_gen)
            rb_cmd = msgspec.structs.replace(
                rb_cmd,
                route="recapture",
                target_epoch=f"tx_{tx_id}",
                cohort_id=new_cohort,
            )

        if not exec_plan.graph_stash_op.startswith("restore|"):
            try:
                self._verify_recapture_headroom(s_replies)
            except Exception as exc:
                return (
                    self._recover_to_last_good(
                        tx_id=tx_id,
                        plan=exec_plan,
                        timings=timings,
                        error=str(exc),
                        budget=budget,
                    ),
                    "",
                )

        tr = time.monotonic()
        r_ok, r_replies, r_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.REBUILD_AND_VERIFY,
            budget=budget,
            destructive=True,
            plan=exec_plan,
            graph_command=rb_cmd,
        )
        timings["rebuild"] = round(time.monotonic() - tr, 4)
        if not r_ok:
            return (
                self._recover_to_last_good(
                    tx_id=tx_id,
                    plan=exec_plan,
                    timings=timings,
                    error=r_err,
                    budget=budget,
                ),
                "",
            )
        try:
            checked_rr = agree(
                [r.resources for r in r_replies],
                required=self._require_state_guard
                or any(q.resources is not None for q in q_replies),
            )
            gaps_rr = coverage_gaps(checked_rr) if checked_rr is not None else ()
            if checked_rr is not None and checked_rr.refresh_budget:
                rb_ok, _, rb_err = self._call_rank_quorum(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    step=RankStep.REFRESH_BUDGET,
                    plan=msgspec.structs.replace(
                        exec_plan, group_free_bytes=checked_rr.free_bytes
                    ),
                    budget=budget,
                    destructive=True,
                )
                if not rb_ok:
                    raise RuntimeError(rb_err)
        except Exception as exc:
            return (
                self._recover_to_last_good(
                    tx_id=tx_id,
                    plan=exec_plan,
                    timings=timings,
                    error=str(exc),
                    budget=budget,
                ),
                "",
            )
        eff_action = (
            "restore"
            if (can_restore and self._last_swap_stash_ready)
            else "recapture"
        )
        final_ep = (
            target_ep
            if (can_restore and self._last_swap_stash_ready)
            else f"tx_{tx_id}"
        )
        fin_err = self._finalize_with_graph_gc(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            plan=exec_plan,
            write_tree_fn=write_tree_fn,
            commit_parent_state_fn=lambda _ub, _wd: finalize_rb_state_fn(
                final_ep, new_cohort
            ),
            timings=timings,
            budget=budget,
            checked=checked_rr,
            gaps=gaps_rr,
        )
        return fin_err, eff_action

    def commit(
        self,
        base_digest: str,
        tx_id: str = "",
        files: Optional[Mapping[str, Optional[str]]] = None,
        deadline_s: float = 120.0,
    ) -> LiveUpdateReply:
        """Apply a prepared ``tx_id`` or direct ``files`` edit on an idle engine."""
        try:
            budget = _Deadline(deadline_s)
        except Exception as exc:
            return self._fail_unlocked(str(exc), tx_id=tx_id, error_code="bad_request")
        if not self._lock.acquire(blocking=False):
            return self._fail_unlocked(
                f"another update is in progress ({self.status().state.value})",
                tx_id=tx_id,
            )
        prior = self._state
        try:
            if self._state == EngineState.UNHEALTHY:
                return self._fail(
                    f"engine is UNHEALTHY ({self._last_error}); invoke restart first",
                    tx_id=tx_id,
                )
            bundle, from_pending = self._resolve_commit_bundle(
                base_digest=base_digest, tx_id=tx_id, files=files, budget=budget
            )
            prep = bundle.prepared
            p = prep.plan
            if p.level in (Level.WARM_RESTART, Level.WEIGHT, Level.FULL_RESTART):
                bundle.staged_tree.discard_staged()
                if from_pending:
                    self._pending = None
                hint = (
                    "restart the server externally"
                    if p.level == Level.FULL_RESTART
                    else "invoke phase='restart'"
                )
                return self._fail(
                    f"plan requires {p.level.value}; {hint}",
                    tx_id=prep.tx_id,
                    plan=p,
                )

            if (
                p.level == Level.SWAP_ONLY
                and not p.functions
                and not p.kernel_paths
                and not prep.kernel_builds
            ):
                return self._commit_noop(
                    bundle=bundle, from_pending=from_pending, budget=budget
                )

            return self._commit_live(
                bundle=bundle, from_pending=from_pending, budget=budget
            )
        except Exception as exc:
            if self._state == EngineState.PREPARING:
                self._publish_state(prior)
            elif self._state == EngineState.UPDATING:
                self._publish_state(EngineState.UNHEALTHY)
            return self._fail(str(exc), tx_id=tx_id)
        finally:
            self._lock.release()

    def _commit_noop(
        self, *, bundle: _PendingBundle, from_pending: bool, budget: _Deadline
    ) -> LiveUpdateReply:
        prep = bundle.prepared
        try:
            noop_undo = self._source_tree.write_bytes(
                bundle.raw_patch, base_digest=prep.base_digest
            )
            bundle.staged_tree.discard_staged()
            if from_pending:
                self._pending = None
            new_digest = self._source_tree.digest()
            if new_digest != prep.candidate_digest:
                if not self._restore_tree_snapshot(self._last_good_digest):
                    self._publish_state(EngineState.UNHEALTHY)
                return self._fail("Committed tree digest mismatch", tx_id=prep.tx_id)
            self._last_good_w = self._source_tree.weight_digest()
            self._last_good_f = self._source_tree.forward_digest()
            if self._history and self._history[-1].head_digest == prep.base_digest:
                prev_entry = self._history[-1]
                merged_undo = dict(noop_undo)
                merged_undo.update(prev_entry.undo_bytes)
                self._history[-1] = msgspec.structs.replace(
                    prev_entry, head_digest=new_digest, undo_bytes=merged_undo
                )
            self._remember_tree(new_digest, prep.base_digest, bundle.raw_patch)
            st = self._publish_state(EngineState.SERVING, last_error="")
            return LiveUpdateReply(
                success=True,
                message="noop",
                tx_id=prep.tx_id,
                tree_digest=new_digest,
                plan=prep.plan,
                status=st,
                seconds={"commit": budget.elapsed()},
            )
        except Exception as exc:
            bundle.staged_tree.discard_staged()
            if from_pending:
                self._pending = None
            return self._fail(str(exc), tx_id=prep.tx_id, plan=prep.plan)

    def _commit_live(
        self, *, bundle: _PendingBundle, from_pending: bool, budget: _Deadline
    ) -> LiveUpdateReply:
        prep = bundle.prepared
        expected_ranks = self._expected_ranks(bundle.roster)
        timings: dict[str, float] = {"resolve_bundle": budget.elapsed()}
        self._publish_state(EngineState.UPDATING)

        def _cleanup_on_quiesce_fail(only_busy: bool) -> None:
            if from_pending and only_busy:
                self._pending = bundle
            else:
                bundle.staged_tree.discard_staged()
                if from_pending:
                    self._pending = None

        q_err = self._quiesce_and_recheck(
            expected_ranks=expected_ranks,
            roster=bundle.roster,
            tx_id=prep.tx_id,
            base_digest=prep.base_digest,
            raw_patch=bundle.raw_patch,
            expected_plan=prep.plan,
            expected_w=prep.weight_digest,
            expected_f=prep.forward_digest,
            expected_loaded_kernels=prep.loaded_kernels,
            timings=timings,
            budget=budget,
            on_fail_cleanup=_cleanup_on_quiesce_fail,
        )
        if q_err is not None:
            return q_err

        if from_pending:
            self._pending = None

        def _write_tree() -> tuple[dict[str, Optional[bytes]], str]:
            undo_b = self._source_tree.write_bytes(
                bundle.raw_patch, base_digest=prep.base_digest
            )
            new_d = self._source_tree.digest()
            if new_d != prep.candidate_digest:
                raise RuntimeError("Committed tree digest mismatch")
            return undo_b, new_d

        prev_ep = self._graph_epoch
        new_ep = (
            f"tx_{prep.tx_id}"
            if prep.plan.level == Level.MODEL_FORWARD
            else prev_ep
        )
        exec_plan = prep.plan
        if (
            prep.plan.level == Level.MODEL_FORWARD
            and self._last_quiesce_replies
            and all(r.can_stash_graph for r in self._last_quiesce_replies)
        ):
            exec_plan = msgspec.structs.replace(
                prep.plan, graph_stash_op=f"stash|{prev_ep}|{new_ep}"
            )

        def _finalize_commit(
            undo_b: dict[str, Optional[bytes]],
            new_d: str,
            prev_kernels: tuple[KernelBuild, ...],
        ) -> None:
            for kb in prep.kernel_builds:
                self._active_kernels[kb.name] = kb
            self._last_good_w = prep.weight_digest
            self._last_good_f = prep.forward_digest
            self._graph_epoch = new_ep
            self._updates += 1
            self._history.append(
                _CommittedEntry(
                    prev_digest=prep.base_digest,
                    head_digest=new_d,
                    undo_bytes=undo_b,
                    previous_kernels=prev_kernels,
                    activated_names=tuple(kb.name for kb in prep.kernel_builds),
                    loaded_kernels=prep.loaded_kernels,
                    prev_graph_epoch=prev_ep,
                    new_graph_epoch=new_ep,
                    worker_generation=expected_ranks[0][2] if expected_ranks else None,
                )
            )
            self._remember_tree(new_d, prep.base_digest, bundle.raw_patch)

        prev_cohort = self._graph_cohort_id
        effective_graph_action = ""

        def _finalize_commit_graph(
            undo_b: dict[str, Optional[bytes]],
            new_d: str,
            prev_kernels: tuple[KernelBuild, ...],
            prev_real_kernels: tuple[KernelBuild, ...],
            eff_action: str,
            eff_route: str,
            receipt_id: str,
            new_cohort_id: str,
            gen: int,
        ) -> None:
            for kb in prep.kernel_builds:
                self._active_kernels[kb.name] = kb
            self._last_good_w = prep.weight_digest
            self._last_good_f = prep.forward_digest
            self._graph_epoch = new_ep
            self._graph_cohort_id = new_cohort_id
            self._updates += 1
            self._history.append(
                _CommittedEntry(
                    prev_digest=prep.base_digest,
                    head_digest=new_d,
                    undo_bytes=undo_b,
                    previous_kernels=prev_kernels,
                    activated_names=tuple(kb.name for kb in prep.kernel_builds),
                    loaded_kernels=prep.loaded_kernels,
                    prev_graph_epoch=prev_ep,
                    new_graph_epoch=new_ep,
                    commit_tx_id=prep.tx_id,
                    graph_action=eff_action,
                    graph_route=eff_route,
                    graph_receipt_id=receipt_id,
                    prev_cohort_id=prev_cohort,
                    new_cohort_id=new_cohort_id,
                    graph_generation=gen,
                    worker_generation=expected_ranks[0][2] if expected_ranks else None,
                    previous_real_kernels=prev_real_kernels,
                    activated_kernels=prep.kernel_builds,
                )
            )
            self._remember_tree(new_d, prep.base_digest, bundle.raw_patch)

        try:
            if (
                self._graph_update_enabled
                and prep.plan.level == Level.MODEL_FORWARD
            ):
                b_err, effective_graph_action = self._run_graph_commit_barriers(
                    expected_ranks=expected_ranks,
                    tx_id=prep.tx_id,
                    old_files=bundle.old_files,
                    files=bundle.files,
                    plan=prep.plan,
                    kernel_builds=prep.kernel_builds,
                    prev_ep=prev_ep,
                    new_ep=new_ep,
                    write_tree_fn=_write_tree,
                    finalize_graph_state_fn=_finalize_commit_graph,
                    timings=timings,
                    budget=budget,
                )
            else:
                b_err = self._run_four_step_barriers(
                    expected_ranks=expected_ranks,
                    tx_id=prep.tx_id,
                    old_files=bundle.old_files,
                    files=bundle.files,
                    plan=exec_plan,
                    kernel_builds=prep.kernel_builds,
                    write_tree_fn=_write_tree,
                    finalize_state_fn=_finalize_commit,
                    timings=timings,
                    budget=budget,
                )
        finally:
            t_discard = time.monotonic()
            bundle.staged_tree.discard_staged()
            timings["discard_staged"] = round(time.monotonic() - t_discard, 4)
        if b_err is not None:
            return b_err

        # Refresh committed entry's `loaded_kernels` with post-activation manifest tokens
        # (e.g. replaced CUDA JIT manifests) so subsequent rollback matches cleanly.
        if self._history and prep.kernel_builds:
            t_refresh = time.monotonic()
            post_recs = self._supervisor.collect_records()
            post_specs = tuple(
                sorted({k for r in post_recs for k in r.loaded_kernels})
            )
            if post_specs:
                self._history[-1] = msgspec.structs.replace(
                    self._history[-1], loaded_kernels=post_specs
                )
            timings["refresh_records"] = round(time.monotonic() - t_refresh, 4)

        st = self._publish_state(EngineState.SERVING, last_error="")
        timings["commit"] = budget.elapsed()
        return LiveUpdateReply(
            success=True,
            message="committed",
            tx_id=prep.tx_id,
            tree_digest=self._last_good_digest,
            graph_action=effective_graph_action,
            plan=prep.plan,
            status=st,
            seconds=timings,
        )

    def rollback(
        self,
        tx_id: str = "",
        base_digest: str = "",
        deadline_s: float = 120.0,
    ) -> LiveUpdateReply:
        """Discard a pending ``tx_id`` built by ``prepare``, or when ``tx_id`` is
        empty, reverse-plan and return the serving engine to the previous commit."""
        try:
            budget = _Deadline(deadline_s)
        except Exception as exc:
            return self._fail_unlocked(str(exc), tx_id=tx_id, error_code="bad_request")
        if not self._lock.acquire(blocking=False):
            return self._fail_unlocked(
                f"another update is in progress ({self.status().state.value})",
                tx_id=tx_id,
            )
        try:
            if tx_id:
                if self._pending is None or self._pending.prepared.tx_id != tx_id:
                    return self._fail(
                        f"Unknown or expired prepared tx_id {tx_id!r}", tx_id=tx_id
                    )
                self._discard_pending()
                st = self.status()
                return LiveUpdateReply(
                    success=True,
                    message="discarded prepared update",
                    tx_id=tx_id,
                    tree_digest=st.tree_digest,
                    status=st,
                    seconds={"rollback": budget.elapsed()},
                )
            if self._state == EngineState.UNHEALTHY:
                return self._fail(
                    f"engine is UNHEALTHY ({self._last_error}); invoke restart first"
                )
            return self._rollback_committed(base_digest=base_digest, budget=budget)
        except Exception as exc:
            if self._state == EngineState.UPDATING:
                self._publish_state(EngineState.UNHEALTHY)
            return self._fail(str(exc), tx_id=tx_id)
        finally:
            self._lock.release()

    def _rollback_committed(
        self, *, base_digest: str, budget: _Deadline
    ) -> LiveUpdateReply:
        active = self._source_tree.digest()
        if base_digest and base_digest != active:
            return self._fail(
                f"stale base_digest {base_digest!r} != current {active!r}"
            )
        if not self._history:
            if self._updates:
                return self._fail(
                    "rollback history exhausted; restart with the launch digest "
                    f"{self._launch_digest!r} or submit the desired files"
                )
            return self._fail("no committed live update to roll back")
        entry = self._history[-1]
        if entry.head_digest != active:
            return self._fail(
                f"active tree {active!r} diverged from rollback head {entry.head_digest!r}"
            )

        (
            staged,
            old_files,
            norm_text,
            norm_raw,
            rb_plan,
            cand_w,
            cand_f,
            roster,
            records,
        ) = self._stage_and_plan_bytes(
            base_digest=active, raw_patch=entry.undo_bytes, budget=budget
        )
        staged.discard_staged()

        if rb_plan.level in (Level.WARM_RESTART, Level.WEIGHT, Level.FULL_RESTART):
            hint = (
                f"invoke restart with target_digest={entry.prev_digest!r}"
                if rb_plan.level != Level.FULL_RESTART
                else "restart the server externally"
            )
            return self._fail(
                f"rollback requires {rb_plan.level.value}; {hint}", plan=rb_plan
            )
        if rb_plan.kernel_paths:
            if not entry.previous_kernels:
                return self._fail(
                    f"rollback kernel snapshot missing; invoke restart with target_digest={entry.prev_digest!r}",
                    plan=rb_plan,
                )
            cur_specs = tuple(sorted({k for r in records for k in r.loaded_kernels}))
            if cur_specs != entry.loaded_kernels:
                return self._fail(
                    f"loaded kernel specializations changed since commit ({entry.loaded_kernels} -> {cur_specs}); invoke restart with target_digest={entry.prev_digest!r}",
                    plan=rb_plan,
                )

        expected_ranks = self._expected_ranks(roster)
        cur_gen = expected_ranks[0][2] if expected_ranks else None
        if (
            rb_plan.kernel_paths
            and entry.worker_generation is not None
            and cur_gen is not None
            and entry.worker_generation != cur_gen
        ):
            return self._fail(
                f"kernel rollback spans a warm restart (committed gen={entry.worker_generation}, "
                f"current gen={cur_gen}); invoke restart with target_digest={entry.prev_digest!r}",
                plan=rb_plan,
            )
        rb_tx = uuid.uuid4().hex[:12]
        timings: dict[str, float] = {}
        self._publish_state(EngineState.UPDATING)

        q_err = self._quiesce_and_recheck(
            expected_ranks=expected_ranks,
            roster=roster,
            tx_id=rb_tx,
            base_digest=active,
            raw_patch=norm_raw,
            expected_plan=rb_plan,
            expected_w=cand_w,
            expected_f=cand_f,
            expected_loaded_kernels=(
                entry.loaded_kernels if rb_plan.kernel_paths else None
            ),
            timings=timings,
            budget=budget,
            on_fail_cleanup=lambda _busy: None,
        )
        if q_err is not None:
            return q_err

        def _write_rb_tree() -> tuple[dict[str, Optional[bytes]], str]:
            if not self._history or self._history[-1] != entry:
                raise RuntimeError("rollback history changed concurrently")
            undo_b = self._source_tree.write_bytes(norm_raw, base_digest=active)
            restored = self._source_tree.digest()
            if restored != entry.prev_digest:
                raise RuntimeError("Restored tree digest did not match previous commit")
            return undo_b, restored

        target_ep = entry.prev_graph_epoch
        can_fast_restore = (
            rb_plan.level == Level.MODEL_FORWARD
            and bool(target_ep)
            and bool(self._last_quiesce_replies)
            and all(
                r.stashed_graph_epoch == target_ep for r in self._last_quiesce_replies
            )
        )
        rb_exec_plan = (
            msgspec.structs.replace(rb_plan, graph_stash_op=f"restore|{target_ep}")
            if can_fast_restore
            else rb_plan
        )

        def _finalize_rb(
            _undo_b: dict[str, Optional[bytes]],
            restored: str,
            _prev_k: tuple[KernelBuild, ...],
        ) -> None:
            self._history.pop()
            for name in entry.activated_names:
                self._active_kernels.pop(name, None)
            for prev_b in entry.previous_kernels:
                if not prev_b.is_baseline:
                    self._active_kernels[prev_b.name] = prev_b
            self._remember_tree(restored, active, norm_raw)
            self._last_good_w = cand_w
            self._last_good_f = cand_f
            if rb_plan.level == Level.MODEL_FORWARD:
                self._graph_epoch = (
                    target_ep
                    if (can_fast_restore and self._last_swap_stash_ready)
                    else f"tx_{rb_tx}"
                )
            self._updates = max(0, self._updates - 1)

        def _finalize_rb_graph(final_ep: str, final_cohort: str) -> None:
            self._history.pop()
            for name in entry.activated_names:
                self._active_kernels.pop(name, None)
            restored_k = entry.previous_real_kernels or entry.previous_kernels
            for prev_b in restored_k:
                if not prev_b.is_baseline:
                    self._active_kernels[prev_b.name] = prev_b
            self._remember_tree(entry.prev_digest, active, norm_raw)
            self._last_good_w = cand_w
            self._last_good_f = cand_f
            self._graph_epoch = final_ep
            self._graph_cohort_id = final_cohort
            self._updates = max(0, self._updates - 1)

        effective_rb_action = ""
        if self._graph_update_enabled and rb_plan.level == Level.MODEL_FORWARD:
            b_err, effective_rb_action = self._run_graph_rollback_barriers(
                expected_ranks=expected_ranks,
                tx_id=rb_tx,
                entry=entry,
                old_files=old_files,
                files=norm_text,
                rb_plan=rb_plan,
                write_tree_fn=_write_rb_tree,
                finalize_rb_state_fn=_finalize_rb_graph,
                timings=timings,
                budget=budget,
            )
        else:
            b_err = self._run_four_step_barriers(
                expected_ranks=expected_ranks,
                tx_id=rb_tx,
                old_files=old_files,
                files=norm_text,
                plan=rb_exec_plan,
                kernel_builds=entry.previous_kernels,
                write_tree_fn=_write_rb_tree,
                finalize_state_fn=_finalize_rb,
                timings=timings,
                budget=budget,
            )
        if b_err is not None:
            return b_err

        st = self._publish_state(EngineState.SERVING, last_error="")
        timings["rollback"] = budget.elapsed()
        return LiveUpdateReply(
            success=True,
            message="rolled back",
            tx_id=rb_tx,
            tree_digest=self._last_good_digest,
            graph_action=effective_rb_action,
            plan=rb_plan,
            status=st,
            seconds=timings,
        )

    def restart(
        self,
        base_digest: str = "",
        target_digest: str = "",
        files: Optional[Mapping[str, Optional[str]]] = None,
        deadline_s: float = 120.0,
        force_reload_weights: bool = False,
    ) -> LiveUpdateReply:
        """Warm-restart the worker group onto ``files``, ``target_digest``, or last-good recovery."""
        try:
            budget = _Deadline(deadline_s)
        except Exception as exc:
            return self._fail_unlocked(str(exc), error_code="bad_request")
        if not self._lock.acquire(blocking=False):
            return self._fail_unlocked(
                f"another update is in progress ({self.status().state.value})"
            )
        prior = self._state
        try:
            self._discard_pending()
            if prior == EngineState.UNHEALTHY and not target_digest and files is None:
                return self._emergency_restart(base_digest=base_digest, budget=budget)
            return self._planned_restart(
                prior_state=prior,
                base_digest=base_digest,
                target_digest=target_digest,
                files=files,
                budget=budget,
                force_reload_weights=force_reload_weights,
            )
        except Exception as exc:
            self._publish_state(
                EngineState.UNHEALTHY
                if self._state == EngineState.RESTARTING
                else prior
            )
            return self._fail(str(exc))
        finally:
            self._lock.release()

    def _emergency_restart(
        self, *, base_digest: str, budget: _Deadline
    ) -> LiveUpdateReply:
        target = self._last_good_digest
        if base_digest and base_digest != target:
            return self._fail(
                f"stale base_digest {base_digest!r} != last_good {target!r}"
            )
        self._weights_tainted = True
        self._publish_state(EngineState.RESTARTING)
        tree_ok = self._restore_tree_snapshot(target)
        if not tree_ok:
            self._publish_state(EngineState.UNHEALTHY)
            return self._fail(f"failed to restore snapshot {target!r}")
        self._supervisor.warm_restart(
            tree_digest=target,
            weight_digest=self._source_tree.weight_digest(),
            forward_digest=self._source_tree.forward_digest(),
            reload_weights=True,
            invalidate_graph_archive=True,
            active_kernels=tuple(self._active_kernels.values()),
            deadline_s=budget.remaining(floor_s=15.0),
        )
        self._weights_tainted = False
        self._graph_epoch = "boot"
        self._graph_cohort_id = "cohort_boot"
        self._last_good_w = self._source_tree.weight_digest()
        self._last_good_f = self._source_tree.forward_digest()
        st = self._publish_state(EngineState.SERVING, last_error="")
        return LiveUpdateReply(
            success=True,
            message="recovered",
            tree_digest=target,
            status=st,
            seconds={"restart": budget.elapsed()},
        )

    def _planned_restart(
        self,
        *,
        prior_state: EngineState,
        base_digest: str,
        target_digest: str,
        files: Optional[Mapping[str, Optional[str]]],
        budget: _Deadline,
        force_reload_weights: bool = False,
    ) -> LiveUpdateReply:
        active = self._source_tree.digest()
        if target_digest:
            if files is not None:
                return self._fail("cannot combine target_digest with files")
            if base_digest and base_digest != active:
                return self._fail(
                    f"stale base_digest {base_digest!r} != current {active!r}"
                )
            snap = self._retained_trees.get(target_digest)
            if snap is None:
                return self._fail(
                    f"unknown retained target_digest {target_digest!r} "
                    "(never committed or evicted); submit the desired files"
                )
            raw_patch = self._snapshot_patch(active, snap)
            base_digest = active
        else:
            if files is None:
                return self._fail(
                    "restart requires files or target_digest when healthy"
                )
            raw_patch = self._encode_text_patch(files)

        # Reject invalid Python syntax before tearing down healthy workers.
        for path, data in raw_patch.items():
            if data is not None and path.endswith(".py"):
                compile(data, path, "exec", dont_inherit=True)

        staged, _, _, norm_raw, p, cand_w, cand_f, _, _ = self._stage_and_plan_bytes(
            base_digest=base_digest, raw_patch=raw_patch, budget=budget
        )
        expected_digest = target_digest or staged.digest()
        staged.discard_staged()
        if p.level == Level.FULL_RESTART:
            self._publish_state(prior_state)
            return self._fail(
                "plan requires full restart; restart the server externally", plan=p
            )

        prev_tainted = self._weights_tainted
        prev_state = self._state
        reload_w = (
            force_reload_weights
            or p.level == Level.WEIGHT
            or p.reload_weights
            or self._weights_tainted
        )
        if reload_w:
            self._weights_tainted = True
        inv_arch = p.invalidate_graph_archive or reload_w
        if reload_w:
            p = msgspec.structs.replace(
                p, reload_weights=True, invalidate_graph_archive=True
            )
        same_head = expected_digest == self._last_good_digest
        carry_kernels = tuple(self._active_kernels.values()) if same_head else ()

        self._publish_state(EngineState.RESTARTING)
        self._source_tree.write_bytes(norm_raw, base_digest=base_digest)
        new_digest = self._source_tree.digest()
        if new_digest != expected_digest:
            return self._recover_to_last_good(
                tx_id="restart",
                plan=p,
                timings={"restart": budget.elapsed()},
                error=f"post-write digest {new_digest!r} != expected {expected_digest!r}",
                budget=budget,
            )
        try:
            self._supervisor.warm_restart(
                tree_digest=new_digest,
                weight_digest=cand_w,
                forward_digest=cand_f,
                reload_weights=reload_w,
                invalidate_graph_archive=inv_arch,
                active_kernels=carry_kernels,
                deadline_s=budget.remaining(),
            )
        except Exception as exc:
            if getattr(exc, "preflight_only", False) and self._restore_tree_snapshot(
                self._last_good_digest
            ):
                self._weights_tainted = prev_tainted
                self._publish_state(prev_state)
                return self._fail(
                    f"warm restart rejected before teardown: {exc}",
                    plan=p,
                    seconds={"restart": budget.elapsed()},
                )
            return self._recover_to_last_good(
                tx_id="restart",
                plan=p,
                timings={"restart": budget.elapsed()},
                error=str(exc),
                budget=budget,
            )

        if reload_w:
            self._weights_tainted = False
        self._last_good_w = cand_w
        self._last_good_f = cand_f
        self._graph_epoch = "boot"
        self._graph_cohort_id = "cohort_boot"
        if not same_head:
            self._active_kernels.clear()
            self._history.clear()
            self._updates = 0
        self._remember_tree(new_digest, active, norm_raw)
        st = self._publish_state(EngineState.SERVING, last_error="")
        return LiveUpdateReply(
            success=True,
            message="warm_restarted",
            tree_digest=new_digest,
            plan=p,
            status=st,
            seconds={"restart": budget.elapsed()},
        )


def format_live_update_reply(reply: LiveUpdateReply) -> Any:
    """Convert ``LiveUpdateReply`` into wire ``LiveUpdateReqOutput``."""
    from sglang.srt.managers.io_struct import LiveUpdateReqOutput

    p = reply.plan
    return LiveUpdateReqOutput(
        success=reply.success,
        message=reply.message,
        tx_id=reply.tx_id,
        error_code=reply.error_code,
        tree_digest=reply.tree_digest,
        level=p.level.value if p is not None else "",
        graph_action=reply.graph_action,
        reload_weights=p.reload_weights if p is not None else False,
        invalidate_graph_archive=(
            p.invalidate_graph_archive if p is not None else False
        ),
        plan=msgspec.to_builtins(p) if p is not None else None,
        status=msgspec.to_builtins(reply.status) if reply.status is not None else None,
        seconds=dict(reply.seconds),
    )


def _decode_one_rank_payload(payload: Mapping[str, Any]) -> RankStepReply:
    rank = int(payload.get("rank", -1))
    pid = int(payload.get("pid", 0))
    if rank < 0 or pid <= 0:
        raise RuntimeError(f"Worker reply missing valid rank/pid identity: {payload}")
    rec_raw = payload.get("record")
    rec = msgspec.convert(rec_raw, StageRecord) if rec_raw is not None else None
    prev_k = tuple(
        msgspec.convert(item, KernelBuild)
        for item in payload.get("previous_kernels", ())
    )
    prev_real_k = tuple(
        msgspec.convert(item, KernelBuild)
        for item in payload.get("previous_real_kernels", ())
    )
    return RankStepReply(
        rank=rank,
        pid=pid,
        generation=int(payload.get("generation", 0)),
        tx_id=str(payload.get("tx_id", "")),
        step=RankStep(str(payload["step"])),
        ok=bool(payload.get("ok", False)),
        busy=bool(payload.get("busy", False)),
        weights_corrupted=bool(payload.get("weights_corrupted", False)),
        error=str(payload.get("error", "")),
        record=rec,
        previous_kernels=prev_k,
        can_stash_graph=bool(payload.get("can_stash_graph", False)),
        stashed_graph_epoch=str(payload.get("stashed_graph_epoch", "") or ""),
        graph_stash_ready=bool(payload.get("graph_stash_ready", True)),
        resources=(
            msgspec.convert(payload["resources"], ResourceReport)
            if payload.get("resources") is not None
            else None
        ),
        free_after_swap=msgspec.convert(
            payload.get("free_after_swap"), Optional[int]
        ),
        stash_intact=bool(payload.get("stash_intact", False)),
        graph_action=str(payload.get("graph_action", "") or ""),
        graph_result=str(payload.get("graph_result", "") or ""),
        graph_reasons=tuple(str(x) for x in payload.get("graph_reasons", ())),
        graph_epoch=str(payload.get("graph_epoch", "") or ""),
        graph_cohort_id=str(payload.get("graph_cohort_id", "") or ""),
        graph_receipt_id=str(payload.get("graph_receipt_id", "") or ""),
        graph_applied=bool(payload.get("graph_applied", False)),
        graph_pending=int(payload.get("graph_pending", 0)),
        graph_attempt=int(payload.get("graph_attempt", 0)),
        graph_metadata_digest=str(payload.get("graph_metadata_digest", "") or ""),
        graph_restart_reasons=tuple(
            str(x) for x in payload.get("graph_restart_reasons", ())
        ),
        graph_released=int(payload.get("graph_released", 0)),
        previous_real_kernels=prev_real_k,
        graph_receipt_summary=payload.get("graph_receipt_summary"),
    )


def decode_rank_step_replies(wire_outputs: Sequence[Any]) -> list[RankStepReply]:
    """Decode DP communicator ``LiveUpdateWorkerReqOutput``s into per-TP-rank replies."""
    out: list[RankStepReply] = []
    for wire in wire_outputs:
        for payload in wire.replies:
            out.append(_decode_one_rank_payload(payload))
    return out


def decode_rank_step_reply(wire: Any) -> RankStepReply:
    """Decode a single-rank ``LiveUpdateWorkerReqOutput``."""
    decoded = decode_rank_step_replies([wire])
    if len(decoded) != 1:
        raise RuntimeError(f"Expected 1 rank reply, got {len(decoded)}")
    return decoded[0]


def handle_scheduler_live_update_step(
    updater: Optional[RankUpdater],
    recv_req: Any,
    *,
    tp_rank: int = 0,
    all_gather: Optional[Callable[[Any], list[Any]]] = None,
) -> Any:
    """Adapter invoked by ``Scheduler.handle_live_update_step`` across TP ranks."""
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqOutput

    gather = all_gather if all_gather is not None else (lambda item: [item])
    if updater is None:
        local_payload: dict[str, Any] = {
            "rank": max(0, tp_rank),
            "pid": os.getpid(),
            "generation": 0,
            "tx_id": recv_req.tx_id,
            "step": recv_req.step,
            "ok": False,
            "busy": False,
            "weights_corrupted": False,
            "error": "rank live_update_updater is not initialized",
            "record": None,
            "previous_kernels": [],
        }
        return LiveUpdateWorkerReqOutput(replies=gather(local_payload))

    try:
        step = RankStep(recv_req.step)
        plan_obj = (
            msgspec.convert(recv_req.plan_payload, Plan)
            if recv_req.plan_payload is not None
            else None
        )
        k_builds = [
            msgspec.convert(item, KernelBuild)
            for item in recv_req.kernel_builds_payload
        ]
        g_payload = getattr(recv_req, "graph_payload", None)
        g_cmd = (
            msgspec.convert(g_payload, GraphCommand) if g_payload is not None else None
        )
        reply = updater.handle_step(
            tx_id=recv_req.tx_id,
            step=step,
            old_files=recv_req.old_files,
            files=recv_req.files,
            plan=plan_obj,
            kernel_builds=k_builds,
            graph_command=g_cmd,
        )
        local_payload = msgspec.to_builtins(reply)
    except LiveUpdateLoopReentry:
        raise
    except Exception as exc:
        local_payload = {
            "rank": updater._rank,
            "pid": updater._pid,
            "generation": updater._generation,
            "tx_id": recv_req.tx_id,
            "step": recv_req.step,
            "ok": False,
            "busy": False,
            "weights_corrupted": False,
            "error": f"{type(exc).__name__}: {exc}",
            "record": None,
            "previous_kernels": [],
        }
    return LiveUpdateWorkerReqOutput(replies=gather(local_payload))
