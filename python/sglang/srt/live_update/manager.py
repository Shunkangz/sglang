# SPDX-License-Identifier: Apache-2.0
"""Live-update transaction orchestrators (sgl-project/sglang#55337).

Fixes the transaction order, multi-rank synchronization, and failure-recovery
invariants across all five roadmap parts while delegating every layer's details
to its own module:
  * ``LiveUpdateManager`` runs inside each TP rank (called by the scheduler's
    request dispatcher via ``handle(req)``).
  * ``HttpLiveUpdateCoordinator`` runs inside the HTTP process to enforce the
    trust boundary, veto HTTP-process edits, fan out rank phases, and perform
    warm rank restarts.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
from typing import Any, Mapping, Optional, Sequence

from sglang.srt.live_update.differ import SourceDiffer
from sglang.srt.live_update.kernels import KernelManager
from sglang.srt.live_update.plan import Planner
from sglang.srt.live_update.recorder import StageRecorder
from sglang.srt.live_update.scheduler import (
    HttpSupervisorAdapter,
    RankSchedulerAdapter,
)
from sglang.srt.live_update.schema import (
    BusyPolicy,
    EngineBusyError,
    EngineState,
    FileChange,
    InvalidPathError,
    KernelBuildArtifact,
    KernelBuildError,
    KernelBuildSpec,
    LiveUpdateError,
    LiveUpdateReply,
    LiveUpdateRequest,
    LiveUpdateStatus,
    OpenControlTransactionError,
    PlannerCapabilities,
    RankBallot,
    Stage,
    StageRecord,
    StageRerunError,
    StaleBaseDigestError,
    SwapReport,
    TransactionPhase,
    UpdateLevel,
    UpdatePlan,
    VerificationError,
    VerificationReport,
)
from sglang.srt.live_update.source_tree import SourceTree, SourceTreeSnapshot
from sglang.srt.live_update.stages import ForwardStageController
from sglang.srt.live_update.swap import CodeSwapper

DEFAULT_MAX_REQUEST_BYTES = 16 * 1024 * 1024


def _candidate_fingerprint(
    base_digest: str,
    files: Mapping[str, bytes],
    deleted_files: Sequence[str],
) -> str:
    """Stable hash pairing a base tree digest with submitted file bytes."""
    h = hashlib.sha256()
    h.update(base_digest.encode("utf-8"))
    for path in sorted(files):
        h.update(b"\0W\0")
        h.update(path.encode("utf-8"))
        h.update(b"\0")
        h.update(files[path])
    for path in sorted(deleted_files):
        h.update(b"\0D\0")
        h.update(path.encode("utf-8"))
    return h.hexdigest()


def _spec_inventory_key(
    specs: Sequence[KernelBuildSpec],
) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    return tuple(
        sorted((s.family.value, s.uri, tuple(sorted(s.source_paths))) for s in specs)
    )


def _format_ballot_errors(ballots: Sequence[RankBallot]) -> Optional[str]:
    errors = [
        f"rank {b.rank}: {b.error or 'failed'}" for b in ballots if not b.ok or b.error
    ]
    return " | ".join(errors) if errors else None


@dataclasses.dataclass(frozen=True, kw_only=True)
class _PreparedEntry:
    base_digest: str
    candidate_key: str
    specs: tuple[KernelBuildSpec, ...]
    artifacts: tuple[KernelBuildArtifact, ...]


class LiveUpdateManager:
    """Rank-side transaction coordinator invoked by ``Scheduler``'s dispatcher.

    Every phase reaches all TP ranks in the same scheduler step. Multi-rank
    phases fold outcomes with ``scheduler.all_gather_object`` so every rank
    commits unanimously or recovers together.
    """

    def __init__(
        self,
        *,
        source_tree: SourceTree,
        recorder: StageRecorder,
        differ: SourceDiffer,
        planner: Planner,
        scheduler: RankSchedulerAdapter,
        swapper: CodeSwapper,
        stages: ForwardStageController,
        kernels: Optional[KernelManager] = None,
        capabilities: Optional[PlannerCapabilities] = None,
        http_records: Sequence[StageRecord] = (),
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    ):
        self._source_tree = source_tree
        self._recorder = recorder
        self._differ = differ
        self._planner = planner
        self._scheduler = scheduler
        self._swapper = swapper
        self._stages = stages
        self._kernels = kernels if kernels is not None else KernelManager()
        self._base_capabilities = capabilities or PlannerCapabilities()
        self._http_records: tuple[StageRecord, ...] = tuple(http_records)
        self._max_request_bytes = max_request_bytes

        self._state: EngineState = EngineState.SERVING
        self._updates_applied: int = 0
        self._last_plan: Optional[UpdatePlan] = None
        self._prepared: Optional[_PreparedEntry] = None
        self._history: list[SourceTreeSnapshot] = []
        self._forward_digest: str = ""
        self._weight_code_digest: str = ""

    @property
    def state(self) -> EngineState:
        return self._state

    @property
    def updates_applied(self) -> int:
        return self._updates_applied

    def handle(self, req: LiveUpdateRequest) -> LiveUpdateReply:
        """Dispatch one transaction phase on this rank."""
        if req.phase == TransactionPhase.CHECK:
            return self._handle_check(req)
        if req.phase == TransactionPhase.PREPARE:
            return self._handle_prepare(req)
        if req.phase == TransactionPhase.COMMIT:
            return self._handle_commit(req)
        if req.phase == TransactionPhase.ROLLBACK:
            return self._handle_rollback(req)
        if req.phase == TransactionPhase.RESTART:
            return LiveUpdateReply(
                success=False,
                tree_digest=self._source_tree.tree_digest(),
                message="restart runs in the HTTP process (HttpLiveUpdateCoordinator.restart)",
            )
        return LiveUpdateReply(
            success=False,
            tree_digest=self._source_tree.tree_digest(),
            message=f"unknown live-update phase: {req.phase!r}",
        )

    def status(self) -> LiveUpdateStatus:
        """Snapshot of this rank's live-update state for ``/server_info``."""
        _, unsupported = self._kernels.probe_toolchains()
        return LiveUpdateStatus(
            enabled=True,
            state=self._state,
            tree_digest=self._source_tree.tree_digest(),
            forward_digest=self._forward_digest,
            weight_code_digest=self._weight_code_digest,
            updates_applied=self._updates_applied,
            loaded_kernels=self._kernels.loaded_artifacts(),
            last_plan=self._last_plan,
            unsupported_kernel_families=unsupported,
        )

    # ------------------------------------------------------------------ check

    def _handle_check(self, req: LiveUpdateRequest) -> LiveUpdateReply:
        t0 = time.monotonic()
        current_digest = self._source_tree.tree_digest()
        local_plan, error = self._plan_locally(req, current_digest)
        if error is None and local_plan is not None:
            error = self._check_memory_headroom(local_plan)

        ballots = self._gather_ballot(ok=error is None, error=error, payload=local_plan)
        elapsed = {"check": time.monotonic() - t0}
        combined_error = _format_ballot_errors(ballots)
        if combined_error is not None:
            return LiveUpdateReply(
                success=False,
                tree_digest=current_digest,
                seconds=elapsed,
                message=combined_error,
            )

        merged = self._planner.merge_rank_plans([b.payload for b in ballots])
        self._last_plan = merged
        return LiveUpdateReply(
            success=True,
            tree_digest=current_digest,
            plan=merged.plan_summary(),
            seconds=elapsed,
            message=merged.action,
            update_plan=merged,
        )

    # ---------------------------------------------------------------- prepare

    def _handle_prepare(self, req: LiveUpdateRequest) -> LiveUpdateReply:
        t0 = time.monotonic()
        current_digest = self._source_tree.tree_digest()
        if self._state != EngineState.SERVING:
            error: Optional[str] = (
                f"cannot prepare while engine state is {self._state.value!r}"
            )
            local_plan = None
        else:
            local_plan, error = self._plan_locally(req, current_digest)

        plan_ballots = self._gather_ballot(
            ok=error is None, error=error, payload=local_plan
        )
        combined_error = _format_ballot_errors(plan_ballots)
        if combined_error is not None:
            return LiveUpdateReply(
                success=False,
                tree_digest=current_digest,
                seconds={"prepare": time.monotonic() - t0},
                message=combined_error,
            )

        merged = self._planner.merge_rank_plans([b.payload for b in plan_ballots])
        self._last_plan = merged
        if merged.requires_restart:
            return LiveUpdateReply(
                success=False,
                tree_digest=current_digest,
                plan=merged.plan_summary(),
                seconds={"prepare": time.monotonic() - t0},
                message=f"prepare skipped: edit requires {merged.level.value}",
                update_plan=merged,
            )
        if not merged.kernel_specs:
            return LiveUpdateReply(
                success=True,
                tree_digest=current_digest,
                plan=merged.plan_summary(),
                seconds={"prepare": time.monotonic() - t0},
                message="no kernel builds required",
                update_plan=merged,
            )

        candidate_key = _candidate_fingerprint(
            current_digest, req.files, req.deleted_files
        )
        self._state = EngineState.PREPARING
        staging_root: Optional[str] = None
        artifacts: list[KernelBuildArtifact] = []
        build_error: Optional[str] = None
        try:
            staging_root = self._source_tree.stage_copy(req.files, req.deleted_files)
            artifacts = self._kernels.prepare(
                merged.kernel_specs,
                staging_root=staging_root,
                tree_digest=candidate_key,
                deadline_s=req.deadline_s,
            )
        except Exception as exc:
            build_error = repr(exc)
        finally:
            if staging_root is not None:
                self._source_tree.cleanup_stage_copy(staging_root)
            self._state = EngineState.SERVING

        build_ballots = self._gather_ballot(
            ok=build_error is None, error=build_error, payload=len(artifacts)
        )
        combined_build_error = _format_ballot_errors(build_ballots)
        if combined_build_error is not None:
            self._prepared = None
            return LiveUpdateReply(
                success=False,
                tree_digest=current_digest,
                plan=merged.plan_summary(),
                seconds={"prepare": time.monotonic() - t0},
                message=combined_build_error,
                update_plan=merged,
            )

        self._prepared = _PreparedEntry(
            base_digest=current_digest,
            candidate_key=candidate_key,
            specs=tuple(merged.kernel_specs),
            artifacts=tuple(artifacts),
        )
        return LiveUpdateReply(
            success=True,
            tree_digest=current_digest,
            plan=merged.plan_summary(),
            seconds={"prepare": time.monotonic() - t0},
            message=f"prepared {len(artifacts)} kernel artifact(s)",
            update_plan=merged,
        )

    # ----------------------------------------------------------------- commit

    def _handle_commit(
        self, req: LiveUpdateRequest, *, pop_history_on_success: bool = False
    ) -> LiveUpdateReply:
        t0 = time.monotonic()
        seconds: dict[str, float] = {}
        current_digest = self._source_tree.tree_digest()
        entered_updating = False
        if self._state != EngineState.SERVING:
            local_plan = None
            error: Optional[str] = (
                f"cannot commit while engine state is {self._state.value!r}"
            )
        else:
            self._state = EngineState.UPDATING
            entered_updating = True
            local_plan, error = self._plan_locally(req, current_digest)

        try:
            # 1. Pre-release planning and validation on every rank.
            plan_ballots = self._gather_ballot(
                ok=error is None, error=error, payload=local_plan
            )
            combined_error = _format_ballot_errors(plan_ballots)
            if combined_error is not None:
                return self._pre_release_failure(
                    current_digest,
                    combined_error,
                    seconds,
                    restore_serving=entered_updating,
                )

            merged = self._planner.merge_rank_plans([b.payload for b in plan_ballots])
            self._last_plan = merged
            if merged.requires_restart:
                return self._pre_release_failure(
                    current_digest,
                    f"edit requires {merged.level.value}; use restart instead of commit",
                    seconds,
                    plan=merged,
                )

            # 2. Verify prepared kernel artifacts & specialization inventory before teardown.
            candidate_key = _candidate_fingerprint(
                current_digest, req.files, req.deleted_files
            )
            prepared_artifacts, prep_error = self._validate_prepared_kernels(
                current_digest, candidate_key, merged.kernel_specs
            )
            if prep_error is None:
                prep_error = self._check_memory_headroom(merged)
            prep_ballots = self._gather_ballot(ok=prep_error is None, error=prep_error)
            combined_prep_error = _format_ballot_errors(prep_ballots)
            if combined_prep_error is not None:
                return self._pre_release_failure(
                    current_digest, combined_prep_error, seconds, plan=merged
                )

            # 3. Enforce busy policy and reach unanimous readiness before any mutation.
            ready_error = self._ensure_ready_for_commit(req, merged)
            ready_ballots = self._gather_ballot(
                ok=ready_error is None, error=ready_error
            )
            combined_ready_error = _format_ballot_errors(ready_ballots)
            if combined_ready_error is not None:
                return self._pre_release_failure(
                    current_digest, combined_ready_error, seconds, plan=merged
                )

            # Fence host/schedule work behind previously launched GPU forwards.
            self._scheduler.wait_for_launched_forward()

            changes = self._source_tree.diff_against(req.files, req.deleted_files)
            changed_keys = tuple(f.function for f in merged.functions if f.swappable)

            if merged.level == UpdateLevel.MODEL_FORWARD:
                reply = self._commit_model_forward(
                    req=req,
                    merged=merged,
                    changes=changes,
                    changed_keys=changed_keys,
                    prepared_artifacts=prepared_artifacts,
                    seconds=seconds,
                    pop_history_on_success=pop_history_on_success,
                )
            else:
                reply = self._commit_runtime_or_swap(
                    req=req,
                    merged=merged,
                    changes=changes,
                    changed_keys=changed_keys,
                    seconds=seconds,
                    pop_history_on_success=pop_history_on_success,
                )
            seconds["total"] = time.monotonic() - t0
            return dataclasses.replace(reply, seconds=dict(seconds))
        finally:
            if entered_updating and self._state == EngineState.UPDATING:
                self._state = EngineState.SERVING

    def _commit_runtime_or_swap(
        self,
        *,
        req: LiveUpdateRequest,
        merged: UpdatePlan,
        changes: Sequence[FileChange],
        changed_keys: Sequence[str],
        seconds: dict[str, float],
        pop_history_on_success: bool,
    ) -> LiveUpdateReply:
        """Apply ``SWAP_ONLY`` or ``RUNTIME`` update (recoverable in place)."""
        current_digest = self._source_tree.tree_digest()
        t_swap = time.monotonic()
        swap_reports: list[SwapReport] = []
        swap_error: Optional[str] = None
        try:
            swap_reports = self._swapper.apply_batch(changes)
        except Exception as exc:
            swap_error = repr(exc)
        seconds["swap"] = time.monotonic() - t_swap

        swap_ballots = self._gather_ballot(ok=swap_error is None, error=swap_error)
        combined_swap_error = _format_ballot_errors(swap_ballots)
        if combined_swap_error is not None:
            self._swapper.rollback_batch(swap_reports)
            return self._pre_release_failure(
                current_digest, combined_swap_error, seconds, plan=merged
            )

        snapshot: Optional[SourceTreeSnapshot] = None
        write_error: Optional[str] = None
        skip_kv_flush = req.when_busy == BusyPolicy.KEEP and merged.allow_when_busy_keep
        try:
            snapshot = self._source_tree.write_files(req.files, req.deleted_files)
            code_mismatches = self._swapper.verify_loaded_code(
                self._source_tree, changed_keys
            )
            if code_mismatches:
                raise VerificationError(code_mismatches)
            if merged.requires_kv_flush and not skip_kv_flush:
                t_kv = time.monotonic()
                flushed = self._scheduler.flush_kv_cache()
                seconds["flush_kv"] = time.monotonic() - t_kv
                if not flushed:
                    raise StageRerunError("KV cache flush returned False")
        except Exception as exc:
            write_error = repr(exc)

        final_ballots = self._gather_ballot(ok=write_error is None, error=write_error)
        combined_final_error = _format_ballot_errors(final_ballots)
        if combined_final_error is not None:
            self._swapper.rollback_batch(swap_reports)
            if snapshot is not None:
                self._source_tree.restore(snapshot)
            return self._pre_release_failure(
                current_digest, combined_final_error, seconds, plan=merged
            )

        if merged.requires_event_loop_restart:
            self._scheduler.request_event_loop_restart()

        self._record_swaps(changed_keys)
        self._finalize_history(snapshot, pop_history_on_success=pop_history_on_success)
        self._updates_applied += 1
        self._state = EngineState.SERVING
        return LiveUpdateReply(
            success=True,
            tree_digest=self._source_tree.tree_digest(),
            plan=merged.plan_summary(),
            seconds=dict(seconds),
            message=merged.action,
            update_plan=merged,
        )

    def _commit_model_forward(
        self,
        *,
        req: LiveUpdateRequest,
        merged: UpdatePlan,
        changes: Sequence[FileChange],
        changed_keys: Sequence[str],
        prepared_artifacts: Sequence[KernelBuildArtifact],
        seconds: dict[str, float],
        pop_history_on_success: bool,
    ) -> LiveUpdateReply:
        """Apply ``MODEL_FORWARD`` update: release graphs, swap, rebuild, verify.

        Once ``release_all_graphs`` runs, any error on any rank restores the
        previous source tree and calls ``scheduler.abort_rank`` so no rank waits
        in a collective and the HTTP supervisor restarts ranks cleanly.
        """
        include_backends = Stage.BACKENDS in merged.rerun
        weight_manifest = self._stages.capture_weight_storage_manifest()
        replaceable_refs = self._stages.capture_replaceable_refs(
            include_backends=include_backends
        )

        snapshot: Optional[SourceTreeSnapshot] = None
        released = False
        error: Optional[str] = None
        try:
            released = True
            seconds["release_graphs"] = self._stages.release_all_graphs()

            snapshot = self._source_tree.write_files(req.files, req.deleted_files)

            t_swap = time.monotonic()
            self._swapper.apply_batch(changes)
            seconds["swap"] = time.monotonic() - t_swap

            if prepared_artifacts:
                t_kern = time.monotonic()
                kernel_failures = self._kernels.activate(prepared_artifacts)
                seconds["activate_kernels"] = time.monotonic() - t_kern
                if kernel_failures:
                    raise KernelBuildError("; ".join(kernel_failures))

            t_kv = time.monotonic()
            flushed = self._scheduler.flush_kv_cache()
            seconds["flush_kv"] = time.monotonic() - t_kv
            if not flushed:
                raise StageRerunError("KV cache flush returned False")

            self._stages.reset_derived_caches()

            if include_backends:
                seconds["rerun_backends"] = self._stages.rerun_attention_backends()

            seconds["recapture_graphs"] = self._stages.recapture_all_graphs()

            verification = self._run_post_commit_verification(
                changed_keys=changed_keys,
                weight_manifest=weight_manifest,
                replaceable_refs=replaceable_refs,
            )
            if not verification.ok:
                raise VerificationError(verification.failures)
        except Exception as exc:
            error = repr(exc)

        ballots = self._gather_ballot(ok=error is None, error=error)
        combined_error = _format_ballot_errors(ballots)
        if combined_error is not None:
            if snapshot is not None:
                self._source_tree.restore(snapshot)
            if released:
                self._state = EngineState.UNHEALTHY
                self._scheduler.abort_rank(
                    f"live update failed after graph release: {combined_error}"
                )
            return LiveUpdateReply(
                success=False,
                tree_digest=self._source_tree.tree_digest(),
                plan=merged.plan_summary(),
                seconds=dict(seconds),
                message=combined_error,
                update_plan=merged,
            )

        self._record_swaps(changed_keys)
        self._prepared = None
        self._finalize_history(snapshot, pop_history_on_success=pop_history_on_success)
        self._updates_applied += 1
        self._state = EngineState.SERVING
        return LiveUpdateReply(
            success=True,
            tree_digest=self._source_tree.tree_digest(),
            plan=merged.plan_summary(),
            seconds=dict(seconds),
            message=merged.action,
            update_plan=merged,
        )

    # --------------------------------------------------------------- rollback

    def _handle_rollback(self, req: LiveUpdateRequest) -> LiveUpdateReply:
        current_digest = self._source_tree.tree_digest()
        if self._prepared is not None and not self._history and not req.files:
            self._prepared = None
            return LiveUpdateReply(
                success=True,
                tree_digest=current_digest,
                message="discarded pending prepare",
            )
        if not self._history:
            return LiveUpdateReply(
                success=False,
                tree_digest=current_digest,
                message="no previous snapshot to roll back to",
            )
        previous = self._history[-1]
        restore_files = {
            path: content
            for path, content in previous.previous_files.items()
            if content is not None
        }
        delete_files = tuple(
            path for path, content in previous.previous_files.items() if content is None
        )
        rollback_req = LiveUpdateRequest(
            phase=TransactionPhase.COMMIT,
            base_digest=req.base_digest or current_digest,
            files=restore_files,
            deleted_files=delete_files,
            when_busy=req.when_busy,
            deadline_s=req.deadline_s,
        )
        return self._handle_commit(rollback_req, pop_history_on_success=True)

    # ---------------------------------------------------------------- helpers

    def _plan_locally(
        self, req: LiveUpdateRequest, current_digest: str
    ) -> tuple[Optional[UpdatePlan], Optional[str]]:
        try:
            all_paths = list(req.files.keys()) + list(req.deleted_files)
            self._source_tree.validate_paths(
                all_paths,
                files=req.files,
                max_total_bytes=self._max_request_bytes,
            )
            if req.base_digest != current_digest:
                raise StaleBaseDigestError(
                    f"stale base_digest {req.base_digest!r}; "
                    f"active tree is {current_digest!r}"
                )
            if self._scheduler.has_open_control_transaction():
                raise OpenControlTransactionError(
                    "another control transaction is currently open"
                )
            changes = self._source_tree.diff_against(req.files, req.deleted_files)
            changed_paths = [c.path for c in changes]
            kernel_specs, kernel_refusals = self._kernels.affected_builds(
                changed_paths, self._source_tree
            )
            supported_families, _ = self._kernels.probe_toolchains()
            capabilities = dataclasses.replace(
                self._base_capabilities,
                supported_kernel_families=supported_families,
            )
            records = [self._recorder.snapshot(), *self._http_records]
            update_plan = self._planner.plan(
                changes,
                records,
                kernel_specs=kernel_specs,
                capabilities=capabilities,
            )
            if kernel_refusals:
                update_plan = dataclasses.replace(
                    update_plan,
                    level=(
                        update_plan.level
                        if update_plan.level
                        in (UpdateLevel.WEIGHT, UpdateLevel.FULL_RESTART)
                        else UpdateLevel.WARM_RESTART
                    ),
                    refused=tuple(update_plan.refused) + tuple(kernel_refusals),
                )
            return update_plan, None
        except LiveUpdateError as exc:
            return None, str(exc)
        except Exception as exc:
            return None, repr(exc)

    def _check_memory_headroom(self, update_plan: UpdatePlan) -> Optional[str]:
        if update_plan.level != UpdateLevel.MODEL_FORWARD:
            return None
        free_bytes = self._scheduler.free_device_memory_bytes()
        graph_bytes = self._stages.recorded_graph_memory_bytes()
        if free_bytes is not None and graph_bytes is not None:
            if free_bytes < graph_bytes:
                return (
                    f"insufficient device memory for graph recapture: "
                    f"free={free_bytes} bytes < recorded_graphs={graph_bytes} bytes"
                )
        return None

    def _validate_prepared_kernels(
        self,
        current_digest: str,
        candidate_key: str,
        specs: Sequence[KernelBuildSpec],
    ) -> tuple[tuple[KernelBuildArtifact, ...], Optional[str]]:
        if not specs:
            return (), None
        entry = self._prepared
        if (
            entry is None
            or entry.base_digest != current_digest
            or entry.candidate_key != candidate_key
        ):
            return (
                (),
                "missing prepared kernel builds for this revision; run prepare first",
            )
        if _spec_inventory_key(entry.specs) != _spec_inventory_key(specs):
            return (
                (),
                "kernel specialization inventory changed during prepare; "
                "re-run prepare before commit",
            )
        return entry.artifacts, None

    def _ensure_ready_for_commit(
        self, req: LiveUpdateRequest, merged: UpdatePlan
    ) -> Optional[str]:
        if req.when_busy == BusyPolicy.KEEP and not merged.allow_when_busy_keep:
            return "when_busy='keep' is not permitted for this update plan"
        try:
            ready = self._scheduler.drain_or_retract(
                req.when_busy, deadline_s=req.deadline_s
            )
        except Exception as exc:
            return repr(exc)
        if not ready:
            return str(
                EngineBusyError(f"engine is busy under policy {req.when_busy.value!r}")
            )
        return None

    def _run_post_commit_verification(
        self,
        *,
        changed_keys: Sequence[str],
        weight_manifest: Any,
        replaceable_refs: Sequence[Any],
    ) -> VerificationReport:
        code_mismatches = tuple(
            self._swapper.verify_loaded_code(self._source_tree, changed_keys)
        )
        changed_weights = tuple(
            self._stages.verify_weight_storages_unchanged(weight_manifest)
        )
        stale_refs = tuple(self._stages.verify_no_stale_refs(replaceable_refs))
        probation_error: Optional[str] = None
        try:
            self._stages.run_probation_warmup()
        except Exception as exc:
            probation_error = repr(exc)
        return VerificationReport(
            code_mismatches=code_mismatches,
            changed_weight_storages=changed_weights,
            stale_references=stale_refs,
            probation_error=probation_error,
        )

    def _gather_ballot(
        self, *, ok: bool, error: Optional[str] = None, payload: Any = None
    ) -> list[RankBallot]:
        ballot = RankBallot(
            rank=self._scheduler.rank_id,
            ok=ok,
            error=error,
            payload=payload,
        )
        return self._scheduler.all_gather_object(ballot)

    def _pre_release_failure(
        self,
        tree_digest: str,
        message: str,
        seconds: Mapping[str, float],
        *,
        plan: Optional[UpdatePlan] = None,
        restore_serving: bool = True,
    ) -> LiveUpdateReply:
        if restore_serving:
            self._state = EngineState.SERVING
        return LiveUpdateReply(
            success=False,
            tree_digest=tree_digest,
            plan=plan.plan_summary() if plan is not None else (),
            seconds=dict(seconds),
            message=message,
            update_plan=plan,
        )

    def _record_swaps(self, changed_keys: Sequence[str]) -> None:
        for key in changed_keys:
            self._recorder.record_swapped_function(key, key)

    def _finalize_history(
        self,
        snapshot: Optional[SourceTreeSnapshot],
        *,
        pop_history_on_success: bool,
    ) -> None:
        if pop_history_on_success and self._history:
            self._history.pop()
        elif snapshot is not None:
            self._history.append(snapshot)


class HttpLiveUpdateCoordinator:
    """HTTP-process live-update coordinator (Parts 1.6, 2.1, 2.2).

    Enforces single-transaction mutual exclusion, path/size trust boundaries,
    vetoes edits that touch code the surviving HTTP process executed, fans out
    rank phases, and owns warm rank restarts.
    """

    def __init__(
        self,
        *,
        source_tree: SourceTree,
        supervisor: HttpSupervisorAdapter,
        http_recorder: Optional[StageRecorder] = None,
        differ: Optional[SourceDiffer] = None,
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    ):
        self._source_tree = source_tree
        self._supervisor = supervisor
        self._http_recorder = http_recorder
        self._differ = differ
        self._max_request_bytes = max_request_bytes
        self._in_flight: bool = False
        self._last_snapshot: Optional[SourceTreeSnapshot] = None

    def begin_in_http_process(
        self, req: LiveUpdateRequest
    ) -> Optional[LiveUpdateReply]:
        """Validate ``req`` in the HTTP process; return a refusal reply or ``None``."""
        current_digest = self._source_tree.tree_digest()
        if self._in_flight:
            return LiveUpdateReply(
                success=False,
                tree_digest=current_digest,
                message="another live-update transaction is already in flight",
            )
        all_paths = list(req.files.keys()) + list(req.deleted_files)
        try:
            self._source_tree.validate_paths(
                all_paths,
                files=req.files,
                max_total_bytes=self._max_request_bytes,
            )
        except InvalidPathError as exc:
            return LiveUpdateReply(
                success=False,
                tree_digest=current_digest,
                message=str(exc),
            )

        veto = self._veto_http_process_edits(req, current_digest)
        if veto is not None:
            return veto

        self._in_flight = True
        return None

    def end_in_http_process(self, req: LiveUpdateRequest) -> None:
        """Release the HTTP-side transaction lock."""
        _ = req
        self._in_flight = False

    async def handle_http_request(self, req: LiveUpdateRequest) -> LiveUpdateReply:
        """Full HTTP entrypoint for ``POST /live_update``."""
        refusal = self.begin_in_http_process(req)
        if refusal is not None:
            return refusal
        updating = req.phase in (
            TransactionPhase.COMMIT,
            TransactionPhase.ROLLBACK,
            TransactionPhase.RESTART,
        )
        if updating:
            self._supervisor.set_updating(True)
        try:
            if req.phase == TransactionPhase.RESTART:
                reply, _ = await self.restart(req)
                return reply
            replies = await self._supervisor.dispatch_to_ranks(req)
            return self.merge_rank_replies(replies)
        finally:
            if updating:
                self._supervisor.set_updating(False)
            self.end_in_http_process(req)

    async def restart(
        self, req: LiveUpdateRequest
    ) -> tuple[LiveUpdateReply, Optional[dict[str, Any]]]:
        """Warm-restart rank and detokenizer processes from candidate files."""
        t0 = time.monotonic()
        current_digest = self._source_tree.tree_digest()
        if req.base_digest and req.base_digest != current_digest:
            return (
                LiveUpdateReply(
                    success=False,
                    tree_digest=current_digest,
                    seconds={"restart": time.monotonic() - t0},
                    message=(
                        f"stale base_digest {req.base_digest!r}; "
                        f"active tree is {current_digest!r}"
                    ),
                ),
                None,
            )

        snapshot: Optional[SourceTreeSnapshot] = None
        if req.files or req.deleted_files:
            snapshot = self._source_tree.write_files(req.files, req.deleted_files)
            self._last_snapshot = snapshot

        try:
            scheduler_info = await self._supervisor.restart_ranks(
                deadline_s=req.deadline_s
            )
            self._supervisor.update_scheduler_info(scheduler_info)
            self._last_snapshot = None
            return (
                LiveUpdateReply(
                    success=True,
                    tree_digest=self._source_tree.tree_digest(),
                    plan=("restart: warm restart applied",),
                    seconds={"restart": time.monotonic() - t0},
                    message="warm restart complete",
                ),
                scheduler_info,
            )
        except Exception as exc:
            if snapshot is not None:
                self._source_tree.restore(snapshot)
                self._last_snapshot = None
            return (
                LiveUpdateReply(
                    success=False,
                    tree_digest=self._source_tree.tree_digest(),
                    seconds={"restart": time.monotonic() - t0},
                    message=f"warm restart failed and restored previous tree: {exc!r}",
                ),
                None,
            )

    def restore_last_known_good_tree(self) -> bool:
        """Restore the engine copy after an unexpected rank crash (Part 2.2)."""
        if self._last_snapshot is None:
            return False
        self._source_tree.restore(self._last_snapshot)
        self._last_snapshot = None
        return True

    @staticmethod
    def merge_rank_replies(replies: Sequence[LiveUpdateReply]) -> LiveUpdateReply:
        """Return the first failing rank reply, or the first reply when all succeed."""
        if not replies:
            return LiveUpdateReply(
                success=False,
                tree_digest="",
                message="no rank replies received",
            )
        return next((r for r in replies if not r.success), replies[0])

    def _veto_http_process_edits(
        self, req: LiveUpdateRequest, current_digest: str
    ) -> Optional[LiveUpdateReply]:
        if (
            self._http_recorder is None
            or self._differ is None
            or not (req.files or req.deleted_files)
        ):
            return None
        http_record = self._http_recorder.snapshot()
        if not http_record.functions:
            return None
        changes = self._source_tree.diff_against(req.files, req.deleted_files)
        diffs = self._differ.diff_changes(changes)
        http_hits: list[str] = []
        for diff in diffs:
            for qual in (*diff.changed, *diff.refused_functions):
                key = f"{diff.path}::{qual}"
                if key in http_record.functions:
                    http_hits.append(key)
            if diff.refused and not any(
                h.startswith(f"{diff.path}::") for h in http_hits
            ):
                prefix = f"{diff.path}::"
                if any(k.startswith(prefix) for k in http_record.functions):
                    http_hits.append(f"{diff.path}::<module>")
        if not http_hits:
            return None
        reason = f"edited code ran in HTTP process: {', '.join(http_hits)}"
        veto_plan = UpdatePlan(
            level=UpdateLevel.FULL_RESTART,
            action="restart the whole engine",
            refused=(reason,),
        )
        return LiveUpdateReply(
            success=False,
            tree_digest=current_digest,
            plan=veto_plan.plan_summary(),
            message=reason,
            update_plan=veto_plan,
        )
