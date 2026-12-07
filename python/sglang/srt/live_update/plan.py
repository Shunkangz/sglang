# SPDX-License-Identifier: Apache-2.0
"""Level planner interface (Part 1.4, 3.5, 5.2).

Joins edited/refused function keys (from ``differ.py``) and affected native
kernel builds (from ``kernels.py``) against per-process ``StageRecord``s (from
``recorder.py``) to select the lightest ``UpdateLevel`` that preserves
cold-start equivalence across all TP ranks and surviving processes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Optional, Sequence

from sglang.srt.live_update.schema import (
    FileChange,
    KernelBuildSpec,
    PlannerCapabilities,
    Stage,
    StageRecord,
    UpdateLevel,
    UpdatePlan,
)

RESTART_STAGES: frozenset[Stage] = frozenset(
    {
        Stage.BOOT,
        Stage.LOAD_OTHER,
        Stage.CONSTRUCT,
        Stage.POOLS,
        Stage.POST_CAPTURE,
        Stage.SCHED_INIT,
    }
)

FORWARD_STAGES: frozenset[Stage] = frozenset(
    {
        Stage.BACKENDS,
        Stage.GRAPHS,
        Stage.FWD,
    }
)

LEVEL_ACTIONS: dict[UpdateLevel, str] = {
    UpdateLevel.SWAP_ONLY: "swap the code objects; no state was built from this code",
    UpdateLevel.RUNTIME: "swap the code objects, flush KV, enter the event loop again",
    UpdateLevel.MODEL_FORWARD: (
        "swap the code objects, release all graphs, re-run {stages}, flush KV"
    ),
    UpdateLevel.WARM_RESTART: (
        "restart the rank processes from the new tree; "
        "weights are reused when the weight cache is on"
    ),
    UpdateLevel.WEIGHT: (
        "restart the rank processes from the new tree and reload the weights"
    ),
    UpdateLevel.FULL_RESTART: "restart the whole engine",
}


class Planner(ABC):
    """Map candidate edits and process stage records to an ``UpdatePlan``."""

    @abstractmethod
    def level_of(self, stages: Iterable[Stage]) -> UpdateLevel:
        """Level required for one function given the rank stages it ran in."""

    @abstractmethod
    def plan(
        self,
        changes: Sequence[FileChange],
        records: Sequence[StageRecord],
        *,
        kernel_specs: Sequence[KernelBuildSpec] = (),
        capabilities: Optional[PlannerCapabilities] = None,
    ) -> UpdatePlan:
        """Compute the update plan for ``changes`` against ``records``.

        Applies ``capabilities`` so engines without Part 5 Runtime re-entry or
        with non-recapturable graph configurations escalate conservatively to
        ``UpdateLevel.WARM_RESTART``.
        """

    @abstractmethod
    def merge_rank_plans(self, plans: Sequence[UpdatePlan]) -> UpdatePlan:
        """Fold per-rank ``UpdatePlan``s from all TP ranks into one consensus plan."""

    @abstractmethod
    def format_plan(self, update_plan: UpdatePlan, *, why: bool = False) -> str:
        """Render ``update_plan`` for CLI output and logs."""


def level_of(stages: Iterable[Stage]) -> UpdateLevel:
    """Level required for one function given the rank stages it ran in."""
    raise NotImplementedError(
        "the planner lands with sgl-project/sglang#55337 Part 1.4"
    )


def plan(
    changes: Sequence[FileChange],
    records: Sequence[StageRecord],
    *,
    kernel_specs: Sequence[KernelBuildSpec] = (),
    capabilities: Optional[PlannerCapabilities] = None,
) -> UpdatePlan:
    """Compute the update plan for ``changes`` against ``records``."""
    raise NotImplementedError(
        "the planner lands with sgl-project/sglang#55337 Part 1.4"
    )


def merge_rank_plans(plans: Sequence[UpdatePlan]) -> UpdatePlan:
    """Fold per-rank ``UpdatePlan``s from all TP ranks into one consensus plan."""
    raise NotImplementedError(
        "the planner lands with sgl-project/sglang#55337 Part 1.4"
    )


def format_plan(update_plan: UpdatePlan, *, why: bool = False) -> str:
    """Render ``update_plan`` as human-readable text."""
    raise NotImplementedError(
        "the planner lands with sgl-project/sglang#55337 Part 1.4"
    )
