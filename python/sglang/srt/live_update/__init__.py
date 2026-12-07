# SPDX-License-Identifier: Apache-2.0
"""Live code update for a running development engine (sgl-project/sglang#55337).

Each roadmap part implements its own module against the shared contracts in
``schema.py``, allowing Parts 1-5 to proceed in parallel:

    schema.py       shared stdlib-only data contracts, enums, and errors
    source_tree.py  Part 1.2: engine-owned source copy, digests, staging, restore
    recorder.py     Part 1.3: per-process startup stage recorder (sys.monitoring)
    differ.py       Part 1.4: AST diff by definition (changed bodies & refusals)
    plan.py         Part 1.4: level rule across processes and TP rank folding
    table_check.py  Part 1.5: CI check that STAGE_MARKERS matches the source
    scheduler.py    Part 1.6 / 2 / 3.2 / 5: rank scheduler & HTTP supervisor adapters
    swap.py         Part 3.1: in-place function.__code__ swap and rollback
    stages.py       Part 2.4 / 3.3 / 3.4: graph release/recapture & checks
    kernels.py      Part 4: SGLang JIT, FlashInfer C++, and Triton adapters
    manager.py      transaction orchestration (LiveUpdateManager, HttpLiveUpdateCoordinator)
    __main__.py     CLI: stages, verify, summary, check, prepare, commit, rollback, restart, status

Every module in this package uses the Python standard library only so
``recorder.py`` can start before the rest of SGLang is imported.
"""

from __future__ import annotations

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
    EventLoopSupervisor,
    HttpSupervisorAdapter,
    RankSchedulerAdapter,
)
from sglang.srt.live_update.schema import (
    BusyPolicy,
    EngineState,
    FileChange,
    FileDiff,
    FunctionPlan,
    KernelBuildArtifact,
    KernelBuildSpec,
    KernelFamily,
    LiveUpdateError,
    LiveUpdateReply,
    LiveUpdateRequest,
    LiveUpdateStatus,
    PlannerCapabilities,
    ProcessKind,
    RankBallot,
    Stage,
    StageRecord,
    StageRerunReport,
    SwapReport,
    TransactionPhase,
    UpdateLevel,
    UpdatePlan,
    VerificationReport,
)
from sglang.srt.live_update.source_tree import SourceTree, SourceTreeSnapshot
from sglang.srt.live_update.stages import ForwardStageController
from sglang.srt.live_update.swap import CodeSwapper

__all__ = [
    "BusyPolicy",
    "CodeSwapper",
    "EngineState",
    "EventLoopSupervisor",
    "FileChange",
    "FileDiff",
    "FlashInferKernelAdapter",
    "ForwardStageController",
    "FunctionPlan",
    "HttpLiveUpdateCoordinator",
    "HttpSupervisorAdapter",
    "KernelAdapter",
    "KernelBuildArtifact",
    "KernelBuildSpec",
    "KernelFamily",
    "KernelManager",
    "LiveUpdateError",
    "LiveUpdateManager",
    "LiveUpdateReply",
    "LiveUpdateRequest",
    "LiveUpdateStatus",
    "PlannerCapabilities",
    "ProcessKind",
    "RankBallot",
    "RankSchedulerAdapter",
    "SglangJitKernelAdapter",
    "SourceTree",
    "SourceTreeSnapshot",
    "Stage",
    "StageRecord",
    "StageRecorder",
    "StageRerunReport",
    "SwapReport",
    "TransactionPhase",
    "TritonKernelAdapter",
    "UpdateLevel",
    "UpdatePlan",
    "VerificationReport",
]
