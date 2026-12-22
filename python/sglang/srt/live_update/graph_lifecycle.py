# SPDX-License-Identifier: Apache-2.0
"""Cohort-isolated CUDA Graph lifecycle and global kernel-reference accounting.

Bridges PR #57046's ``GraphRegistry`` / ``GraphStep`` with PR-7's 1-slot GPU/TMS
graph stash and ``LiveUpdateManager``'s rollback history:

1. **Active-only mutation**: Each physical capture generation is a ``GraphCohort``
   bound to a ``GraphRegistryView`` containing ONLY that cohort's serving graphs.
   Stashed (and potentially TMS-paused) graphs from an earlier generation never
   appear in ``inventory()``, ``apply()``, or ``verify()``.
2. **All-live reference scanning**: Kernel library release checks scan EVERY live
   entry in the global ``GraphRegistry`` (active + stashed + dormant executables)
   plus EVERY unretired receipt across all live cohorts, plus explicit active,
   stash, and rollback-history build pins.
3. **Explicit receipt identity**: Each committed in-place update carries a
   parent-assigned ``receipt_id`` so explicit ``/live_update rollback`` pops the
   exact matching receipt via ``GraphStep.undo()`` instead of stacking a reverse
   patch.
"""

from __future__ import annotations

import collections
import enum
import gc
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import msgspec

from sglang.srt.live_update.kernels import KernelAdapter, KernelBuild

logger = logging.getLogger(__name__)


class GraphResult(str, enum.Enum):
    """Structured outcome of a rank-side graph reuse or undo operation."""

    NONE = ""
    APPLIED = "applied"
    REFUSED_CLEAN = "refused_clean"
    ROLLBACK_FAILED = "rollback_failed"
    FATAL = "fatal"


class GraphCommand(msgspec.Struct, frozen=True, kw_only=True):
    """Internal parent -> rank execution directive carried outside ``Plan``.

    Kept separate from ``Plan`` so ``_plan_digest(fresh_plan) == _plan_digest(expected_plan)``
    remains strictly invariant across ``prepare`` and ``quiesce``.
    """

    mode: str = "commit"  # "commit" | "rollback"
    route: str = ""  # "plan" | "reuse" | "undo" | "recapture" | "restore"
    attempt: int = 0
    expected_epoch: str = ""
    target_epoch: str = ""
    cohort_id: str = ""
    receipt_id: str = ""
    retain_receipts: tuple[str, ...] = ()
    pinned_builds: tuple[KernelBuild, ...] = ()


def enumerate_serving_graphs(runner: Any) -> set[int]:
    """Return ``id(torch.cuda.CUDAGraph)`` for every active serving graph owned by ``runner``.

    Covers both full decode backends (``backend._graphs[key] -> CUDAGraph``) and
    breakable prefill backends (``backend._graphs[key]._segments -> [CUDAGraph, ...]``),
    excluding ``eager_runner``.
    """
    if runner is None:
        return set()
    eager = getattr(runner, "eager_runner", None)
    found: set[int] = set()
    for attr in ("decode_cuda_graph_runner", "prefill_cuda_graph_runner"):
        gr = getattr(runner, attr, None)
        if gr is None or gr is eager:
            continue
        backend = getattr(gr, "backend", None)
        graphs_map = getattr(backend, "_graphs", None)
        if not isinstance(graphs_map, dict):
            continue
        for item in graphs_map.values():
            if item is None:
                continue
            segs = getattr(item, "_segments", None)
            if isinstance(segs, (list, tuple)):
                for seg in segs:
                    if seg is not None:
                        found.add(id(seg))
            else:
                found.add(id(item))
    return found


@dataclass
class GraphCohort:
    """One physical generation of captured CUDA graphs and its local undo stack."""

    cohort_id: str
    epoch: str
    generation: int
    graph_step: Any  # GraphStep (or CPU test fake)
    state: str = "ACTIVE"  # ACTIVE | STASHED | RETIRING | POISONED
    graph_ids: set[int] = field(default_factory=set)
    receipt_ids: list[str] = field(default_factory=list)
    model_signature: bytes = b""
    receipt_triton_pins: dict[str, list[Any]] = field(default_factory=dict)
    receipt_build_pins: dict[str, tuple[KernelBuild, ...]] = field(default_factory=dict)
    backend_leases: dict[str, Any] = field(default_factory=dict, repr=False)

    def can_undo(self, receipt_id: str, expected_epoch: str) -> bool:
        if not receipt_id or self.state != "ACTIVE":
            return False
        if expected_epoch and self.epoch != expected_epoch:
            return False
        if getattr(self.graph_step, "rollback_error", None):
            return False
        if not self.receipt_ids or self.receipt_ids[-1] != receipt_id:
            return False
        if getattr(self.graph_step, "pending", 0) != len(self.receipt_ids):
            return False
        return True

    def top_receipt_id(self) -> str:
        return self.receipt_ids[-1] if self.receipt_ids else ""

    def active_build_pins(self) -> set[KernelBuild]:
        out: set[KernelBuild] = set()
        for rid in self.receipt_ids:
            out.update(self.receipt_build_pins.get(rid, ()))
        return out

    def drop_receipt_pins(self, receipt_ids: Sequence[str]) -> None:
        for rid in receipt_ids:
            self.receipt_triton_pins.pop(rid, None)
            self.receipt_build_pins.pop(rid, None)
            self.backend_leases.pop(rid, None)


class RankGraphState:
    """Cross-transaction CUDA graph cohort and kernel-release coordinator on one rank."""

    def __init__(
        self,
        *,
        generation: int = 0,
        runner_fn: Optional[Callable[[], Any]] = None,
        registry: Any = None,
        step_factory: Optional[Callable[[Any, Callable, Callable], Any]] = None,
        max_extra_builds: Optional[int] = None,
        max_extra_bytes: Optional[int] = None,
    ) -> None:
        self._generation = generation
        self._runner_fn = runner_fn
        self._registry = registry
        self._step_factory = step_factory
        self._max_extra_builds = max_extra_builds
        self._max_extra_bytes = max_extra_bytes
        self._cohort_seq = 0
        self.active: GraphCohort = self._make_cohort(
            cohort_id="cohort_boot", epoch="boot"
        )
        self.stashed: Optional[GraphCohort] = None
        self.retiring: list[GraphCohort] = []
        self._refresh_active_graph_ids()

    def _get_registry(self) -> Any:
        if self._registry is not None:
            return self._registry
        from sglang.srt.live_update.cuda_graph.registry import get_registry

        return get_registry()

    def _make_cohort(self, *, cohort_id: str, epoch: str) -> GraphCohort:
        cohort_ref: list[GraphCohort] = []

        def _allowed_ids() -> set[int]:
            if not cohort_ref:
                return set()
            c = cohort_ref[0]
            if c.state == "ACTIVE" and not c.graph_ids and self._runner_fn is not None:
                live = enumerate_serving_graphs(self._runner_fn())
                if live:
                    c.graph_ids = live
            return set(c.graph_ids)

        if self._step_factory is not None:
            step = self._step_factory(
                _allowed_ids, self.global_references, self.global_unpatchable
            )
        else:
            from sglang.srt.live_update.cuda_graph.registry import GraphRegistryView
            from sglang.srt.live_update.cuda_graph.step import GraphStep
            from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater

            view = GraphRegistryView(self._get_registry(), _allowed_ids)
            step = GraphStep(
                CudaGraphUpdater(registry=view),
                global_refs_fn=self.global_references,
                global_unpatchable_fn=self.global_unpatchable,
            )

        cohort = GraphCohort(
            cohort_id=cohort_id,
            epoch=epoch,
            generation=self._generation,
            graph_step=step,
        )
        cohort_ref.append(cohort)
        return cohort

    def _refresh_active_graph_ids(self) -> None:
        if self._runner_fn is None:
            return
        try:
            live = enumerate_serving_graphs(self._runner_fn())
        except Exception:
            return
        prev_ids = self.active.graph_ids
        if prev_ids and live != prev_ids:
            # External recapture (e.g. /update_weights_from_disk with recapture_cuda_graph=True)
            # replaced the physical serving graphs behind live_update's back. Invalidate all
            # receipts bound to the old physical graphs so rollback never skips dead targets.
            logger.warning(
                "Detected external CUDA graph replacement on cohort %s; invalidating %d receipt(s)",
                self.active.cohort_id,
                len(self.active.receipt_ids),
            )
            self._cohort_seq += 1
            new_cid = f"cohort_{self._generation}_ext_{self._cohort_seq}"
            old_epoch = self.active.epoch
            self._retire_and_move_to_retiring(self.active)
            fresh = self._make_cohort(cohort_id=new_cid, epoch=old_epoch)
            fresh.graph_ids = live
            self.active = fresh
            return
        self.active.graph_ids = live

    def refresh_active_ownership(self, model_signature: bytes = b"") -> None:
        self._refresh_active_graph_ids()
        if model_signature:
            self.active.model_signature = model_signature

    def all_cohorts(self) -> list[GraphCohort]:
        out = [self.active]
        if self.stashed is not None:
            out.append(self.stashed)
        out.extend(self.retiring)
        return out

    def global_unpatchable(self) -> tuple[str, ...]:
        reasons: list[str] = []
        reg = self._get_registry()
        if hasattr(reg, "unpatchable"):
            reasons.extend(reg.unpatchable())
        for cohort in self.all_cohorts():
            if cohort.state == "POISONED":
                reasons.append(f"cohort {cohort.cohort_id} is poisoned")
        return tuple(dict.fromkeys(reasons))

    def global_references(self) -> collections.Counter:
        """Scan ALL live graphs (active + stashed + dormant) and ALL pending receipts."""
        refs: collections.Counter = collections.Counter()
        all_receipts = []
        for cohort in self.all_cohorts():
            step = cohort.graph_step
            recs = getattr(step, "receipts", None)
            if recs is not None:
                all_receipts.extend(recs)
            elif hasattr(step, "_receipts"):
                all_receipts.extend(step._receipts)

        reg = self._get_registry()
        # Use a temporary updater over the raw global registry so stashed / TMS-paused
        # entries and dormant executables are ALWAYS counted for release safety.
        if hasattr(reg, "entries") and self._step_factory is None:
            from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater

            global_updater = CudaGraphUpdater(registry=reg)
            refs.update(global_updater.references(all_receipts))
        else:
            for cohort in self.all_cohorts():
                if hasattr(cohort.graph_step, "references"):
                    refs.update(cohort.graph_step.references())
        return refs

    def record_receipt(
        self,
        receipt_id: str,
        new_epoch: str,
        *,
        triton_pins: Sequence[Any] = (),
        kernel_builds: Sequence[KernelBuild] = (),
    ) -> None:
        self.active.receipt_ids.append(receipt_id)
        self.active.epoch = new_epoch
        if triton_pins:
            self.active.receipt_triton_pins[receipt_id] = list(triton_pins)
        if kernel_builds:
            self.active.receipt_build_pins[receipt_id] = tuple(kernel_builds)

    def undo_expected(self, receipt_id: str, target_epoch: str = "") -> Any:
        from sglang.srt.live_update.cuda_graph.spec import GraphRollbackError

        # First detect any external graph replacement before trusting the receipt stack.
        self._refresh_active_graph_ids()
        cohort = self.active
        if not cohort.receipt_ids or cohort.receipt_ids[-1] != receipt_id:
            got = cohort.receipt_ids[-1] if cohort.receipt_ids else "<empty>"
            raise GraphRollbackError(
                f"Graph receipt mismatch: expected {receipt_id!r}, top is {got!r}"
            )
        if cohort.state != "ACTIVE":
            raise GraphRollbackError(
                f"Cannot undo receipt {receipt_id!r} on cohort in state {cohort.state!r}"
            )
        # Refuse silent skip if any graph mutated by this receipt has been destroyed externally.
        top_recs = getattr(cohort.graph_step, "receipts", ())
        if top_recs:
            top = top_recs[-1]
            for rec in (*getattr(top, "_installs", ()), *getattr(top, "_patched", ())):
                if rec.entry.graph() is None:
                    cohort.state = "POISONED"
                    raise GraphRollbackError(
                        f"Graph targeted by receipt {receipt_id!r} was destroyed before undo"
                    )
        try:
            receipt = cohort.graph_step.undo()
        except Exception:
            cohort.state = "POISONED"
            raise
        cohort.receipt_ids.pop()
        cohort.drop_receipt_pins((receipt_id,))
        if target_epoch:
            cohort.epoch = target_epoch
        return receipt

    def start_new_cohort(
        self,
        *,
        cohort_id: str = "",
        epoch: str,
        stash_previous: bool = False,
        poison_previous: bool = False,
        model_signature: bytes = b"",
    ) -> GraphCohort:
        prev = self.active
        if stash_previous:
            if self.stashed is not None:
                self._retire_and_move_to_retiring(self.stashed)
            prev.state = "STASHED"
            self.stashed = prev
        else:
            if poison_previous:
                prev.state = "POISONED"
            self._retire_and_move_to_retiring(prev)

        if not cohort_id:
            self._cohort_seq += 1
            cohort_id = f"cohort_{self._generation}_{self._cohort_seq}"
        fresh = self._make_cohort(cohort_id=cohort_id, epoch=epoch)
        fresh.model_signature = model_signature
        self.active = fresh
        self._refresh_active_graph_ids()
        return fresh

    def restore_stashed_cohort(self, expected_epoch: str) -> GraphCohort:
        if self.stashed is None:
            raise RuntimeError("No stashed GraphCohort to restore")
        if expected_epoch and self.stashed.epoch != expected_epoch:
            raise RuntimeError(
                f"Stashed GraphCohort epoch mismatch: expected {expected_epoch!r}, "
                f"got {self.stashed.epoch!r}"
            )
        self._retire_and_move_to_retiring(self.active)
        restored = self.stashed
        self.stashed = None
        restored.state = "ACTIVE"
        self.active = restored
        self._refresh_active_graph_ids()
        return restored

    def evict_stashed_cohort(self) -> None:
        if self.stashed is None:
            return
        st = self.stashed
        self.stashed = None
        self._retire_and_move_to_retiring(st)

    def _retire_and_move_to_retiring(self, cohort: GraphCohort) -> None:
        if cohort.state != "POISONED":
            cohort.state = "RETIRING"
            try:
                cohort.graph_step.retire(keep=0)
            except Exception as exc:
                logger.warning(
                    "Retiring cohort %s receipts raised: %s", cohort.cohort_id, exc
                )
        cohort.receipt_ids.clear()
        cohort.receipt_triton_pins.clear()
        cohort.receipt_build_pins.clear()
        cohort.backend_leases.clear()
        self.retiring.append(cohort)

    def prune_retiring(self) -> None:
        """Drop retiring cohorts once none of their graphs remain alive in the registry."""
        if not self.retiring:
            return
        gc.collect()
        reg = self._get_registry()
        live_graph_ids: set[int] = set()
        if hasattr(reg, "entries"):
            for e in reg.entries():
                g = e.graph()
                if g is not None:
                    live_graph_ids.add(id(g))
        kept: list[GraphCohort] = []
        for cohort in self.retiring:
            if cohort.graph_ids & live_graph_ids:
                kept.append(cohort)
        self.retiring = kept

    def gc_and_release(
        self,
        *,
        adapters: Sequence[KernelAdapter],
        loaded_inventory: Mapping[KernelBuild, Optional[int]],
        active_builds: Sequence[KernelBuild],
        pinned_builds: Sequence[KernelBuild],
        reachable_receipt_ids: Sequence[str],
    ) -> Any:
        """Retire unreachable receipts per cohort and release unreferenced kernel builds."""
        self.prune_retiring()
        reachable = set(reachable_receipt_ids)

        # Retire unreachable receipts on stashed cohort (if any).
        if self.stashed is not None and self.stashed.state != "POISONED":
            st_keep = self._suffix_keep_count(self.stashed.receipt_ids, reachable)
            st_retired = self.stashed.graph_step.retire(keep=st_keep)
            if st_retired > 0:
                dropped = self.stashed.receipt_ids[:st_retired]
                del self.stashed.receipt_ids[:st_retired]
                self.stashed.drop_receipt_pins(dropped)

        # Compute exact reachable suffix for active cohort and drop pins for receipts
        # that finalize() is about to retire BEFORE building the pinned set!
        act_keep = self._suffix_keep_count(self.active.receipt_ids, reachable)
        retiring_act_n = max(len(self.active.receipt_ids) - act_keep, 0)
        retiring_act_ids = set(self.active.receipt_ids[:retiring_act_n])

        all_pinned: list[KernelBuild] = list(active_builds)
        all_pinned.extend(pinned_builds)
        for cohort in self.all_cohorts():
            for rid in cohort.receipt_ids:
                if cohort is self.active and rid in retiring_act_ids:
                    continue
                all_pinned.extend(cohort.receipt_build_pins.get(rid, ()))
            if cohort is not self.active and hasattr(
                cohort.graph_step, "rollback_builds"
            ):
                all_pinned.extend(cohort.graph_step.rollback_builds())
        dedup_pinned = list(dict.fromkeys(all_pinned))

        # Ensure every non-baseline pinned build appears in loaded_inventory so
        # GraphStep.finalize() validates cleanly without dropping pins.
        inv = dict(loaded_inventory)
        for b in dedup_pinned:
            if not b.is_baseline and b not in inv:
                inv[b] = None

        result = self.active.graph_step.finalize(
            adapters=adapters,
            loaded=inv,
            active=dedup_pinned,
            keep=act_keep,
            max_builds=self._max_extra_builds,
            max_bytes=self._max_extra_bytes,
        )
        if result.retired > 0:
            dropped = self.active.receipt_ids[: result.retired]
            del self.active.receipt_ids[: result.retired]
            self.active.drop_receipt_pins(dropped)
        return result

    @staticmethod
    def _suffix_keep_count(receipt_ids: Sequence[str], reachable: set[str]) -> int:
        keep = 0
        for rid in reversed(receipt_ids):
            if rid in reachable:
                keep += 1
            else:
                break
        return keep
