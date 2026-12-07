# SPDX-License-Identifier: Apache-2.0
"""Data contracts for live code update (sgl-project/sglang#55337).

Standard library only and no imports from ``sglang``: every module under
``sglang.srt.live_update`` shares these types, so Parts 1-5 of the roadmap can
implement their own modules in parallel and ``recorder.py`` can start before the
rest of SGLang is imported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional


class Stage(str, Enum):
    """Startup and serving stages recorded per Python code object.

    Ordered from process startup through serving. Outside any marker the active
    stage is ``BOOT`` until ``Scheduler.init_model_worker`` returns, then
    ``SCHED_INIT`` until the event loop dispatches.
    """

    BOOT = "boot"
    LOAD_OTHER = "load_other"
    CONSTRUCT = "construct"
    WEIGHTS = "weights"
    POOLS = "pools"
    BACKENDS = "backends"
    GRAPHS = "graphs"
    POST_CAPTURE = "post_capture"
    SCHED_INIT = "sched_init"
    SERVE = "serve"
    FWD = "fwd"


STAGES: tuple[Stage, ...] = (
    Stage.BOOT,
    Stage.LOAD_OTHER,
    Stage.CONSTRUCT,
    Stage.WEIGHTS,
    Stage.POOLS,
    Stage.BACKENDS,
    Stage.GRAPHS,
    Stage.POST_CAPTURE,
    Stage.SCHED_INIT,
    Stage.SERVE,
    Stage.FWD,
)


class UpdateLevel(str, Enum):
    """Heaviest action required to apply an edit with cold-start equivalence.

    Ordered lightest to heaviest in ``UPDATE_LEVEL_ORDER``:
      * ``SWAP_ONLY`` / ``RUNTIME`` / ``MODEL_FORWARD`` apply live inside ranks.
      * ``WARM_RESTART`` / ``WEIGHT`` restart rank and detokenizer processes
        while the HTTP process keeps the port.
      * ``FULL_RESTART`` requires restarting the entire engine.
    """

    SWAP_ONLY = "swap only"
    RUNTIME = "Runtime"
    MODEL_FORWARD = "Model Forward"
    WARM_RESTART = "warm restart"
    WEIGHT = "Weight"
    FULL_RESTART = "full restart"

    @property
    def is_live(self) -> bool:
        return self in (
            UpdateLevel.SWAP_ONLY,
            UpdateLevel.RUNTIME,
            UpdateLevel.MODEL_FORWARD,
        )

    @property
    def requires_restart(self) -> bool:
        return not self.is_live


UPDATE_LEVEL_ORDER: tuple[UpdateLevel, ...] = (
    UpdateLevel.SWAP_ONLY,
    UpdateLevel.RUNTIME,
    UpdateLevel.MODEL_FORWARD,
    UpdateLevel.WARM_RESTART,
    UpdateLevel.WEIGHT,
    UpdateLevel.FULL_RESTART,
)

_LEVEL_RANK: dict[UpdateLevel, int] = {
    level: idx for idx, level in enumerate(UPDATE_LEVEL_ORDER)
}


def max_level(*levels: UpdateLevel) -> UpdateLevel:
    """Return the heaviest level among ``levels`` (``SWAP_ONLY`` if empty)."""
    if not levels:
        return UpdateLevel.SWAP_ONLY
    return max(levels, key=lambda lv: _LEVEL_RANK[lv])


class TransactionPhase(str, Enum):
    """Phases of the ``/live_update`` control transaction."""

    CHECK = "check"
    PREPARE = "prepare"
    COMMIT = "commit"
    ROLLBACK = "rollback"
    RESTART = "restart"


class BusyPolicy(str, Enum):
    """How ``commit`` behaves when requests are in flight."""

    REFUSE = "refuse"
    RETRACT = "retract"
    KEEP = "keep"


class EngineState(str, Enum):
    """Live-update state exposed in ``/server_info`` and ``/health``."""

    SERVING = "serving"
    PREPARING = "preparing"
    UPDATING = "updating"
    UNHEALTHY = "unhealthy"


class ProcessKind(str, Enum):
    """Role of a process whose execution was captured in a ``StageRecord``."""

    RANK = "rank"
    HTTP = "http"
    DETOKENIZER = "detokenizer"
    WEIGHT_DAEMON = "weight_daemon"
    OTHER = "other"


class KernelFamily(str, Enum):
    """Native kernel families classified by live-update support."""

    SGLANG_JIT = "sglang_jit"
    FLASHINFER_CPP = "flashinfer_cpp"
    TRITON = "triton"
    OTHER_DSL = "other_dsl"
    PREBUILT = "prebuilt"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class LiveUpdateError(RuntimeError):
    """Base error for live code update operations."""


class StaleBaseDigestError(LiveUpdateError):
    """Submitted ``base_digest`` does not match the active engine tree."""


class InvalidPathError(LiveUpdateError):
    """A candidate path escapes the engine tree or violates request bounds."""


class EditRefusedError(LiveUpdateError):
    """An edit cannot be expressed as an in-place code swap."""

    def __init__(self, reasons: tuple[str, ...] | list[str]):
        self.reasons: tuple[str, ...] = tuple(reasons)
        super().__init__("; ".join(self.reasons))


class EngineBusyError(LiveUpdateError):
    """Commit refused because requests are running or could not drain in time."""


class OpenControlTransactionError(LiveUpdateError):
    """Another live-update or control transaction (e.g. weight update) is open."""


class KernelBuildError(LiveUpdateError):
    """Background kernel preparation or commit-time activation failed."""


class StageRerunError(LiveUpdateError):
    """Graph release, backend re-init, or graph recapture failed."""


class VerificationError(LiveUpdateError):
    """Post-commit cold-start equivalence verification failed."""

    def __init__(self, failures: tuple[str, ...] | list[str]):
        self.failures: tuple[str, ...] = tuple(failures)
        super().__init__("; ".join(self.failures))


class TransactionTimeoutError(LiveUpdateError):
    """A live-update phase exceeded its deadline."""


# ---------------------------------------------------------------------------
# Shared data contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class LiveUpdateRequest:
    """In-package representation of a ``/live_update`` request.

    Wired to ``LiveUpdateReqInput`` in ``io_struct.py`` in Part 1.6.
    """

    phase: TransactionPhase
    base_digest: str
    files: Mapping[str, bytes] = field(default_factory=dict)
    deleted_files: tuple[str, ...] = ()
    when_busy: BusyPolicy = BusyPolicy.REFUSE
    deadline_s: float = 120.0


@dataclass(frozen=True, kw_only=True)
class FileChange:
    """Old and new bytes for one package-relative path."""

    path: str
    old_content: Optional[bytes]
    new_content: Optional[bytes]

    @property
    def is_python(self) -> bool:
        return self.path.endswith(".py")


@dataclass(frozen=True, kw_only=True)
class FileDiff:
    """AST-level diff of a single Python source file."""

    path: str = ""
    changed: tuple[str, ...] = ()
    """Outermost qualified names whose function body changed."""
    added: tuple[str, ...] = ()
    """Newly added top-level functions or imports eligible for live addition."""
    refused: tuple[str, ...] = ()
    """``<where>: <reason>`` entries for changes a code swap cannot express."""
    refused_functions: tuple[str, ...] = ()
    """Qualified names covered by a refusal whose stage records set restart weight."""


@dataclass(frozen=True, kw_only=True)
class StageRecord:
    """Stages each function ran in for a single process."""

    version: int = 1
    pid: int = 0
    kind: ProcessKind = ProcessKind.OTHER
    complete: bool = True
    stage: Stage = Stage.BOOT
    opened: tuple[Stage, ...] = ()
    missing: tuple[Stage, ...] = ()
    forwards: int = 0
    functions: Mapping[str, Mapping[Stage, tuple[str, ...]]] = field(
        default_factory=dict
    )
    """``<file>::<qualname>`` -> ``{stage: first_caller_chain}``."""
    argv: tuple[str, ...] = ()
    path: Optional[str] = None


@dataclass(frozen=True, kw_only=True)
class PlannerCapabilities:
    """Engine capabilities that gate which levels may run live.

    Until Part 5 lands, ``allow_runtime_live_update`` defaults to ``False`` so
    Runtime plans escalate to ``UpdateLevel.WARM_RESTART``.
    """

    allow_runtime_live_update: bool = False
    allow_forward_live_update: bool = True
    allow_busy_keep: bool = False
    supported_kernel_families: frozenset[KernelFamily] = frozenset()


@dataclass(frozen=True, kw_only=True)
class KernelBuildSpec:
    """One native kernel specialization affected by a candidate edit."""

    family: KernelFamily
    uri: str
    source_paths: tuple[str, ...] = ()
    specialization: Mapping[str, Any] = field(default_factory=dict)
    stages: tuple[Stage, ...] = (Stage.GRAPHS,)


@dataclass(frozen=True, kw_only=True)
class KernelBuildArtifact:
    """Immutable compiled library produced by ``prepare`` and loaded at ``commit``."""

    spec: KernelBuildSpec
    library_path: str
    binary_sha256: str
    tree_digest: str
    build_seconds: float = 0.0
    device_memory_bytes: int = 0


@dataclass(frozen=True, kw_only=True)
class FunctionPlan:
    """Planned level for one edited or refused function."""

    function: str
    level: UpdateLevel
    stages: Mapping[Stage, tuple[str, ...]] = field(default_factory=dict)
    other_processes: tuple[int, ...] = ()
    swappable: bool = True


@dataclass(frozen=True, kw_only=True)
class UpdatePlan:
    """Result of classifying a candidate edit against process stage records."""

    level: UpdateLevel
    action: str
    rerun: tuple[Stage, ...] = ()
    functions: tuple[FunctionPlan, ...] = ()
    refused: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    stale: tuple[str, ...] = ()
    kernel_specs: tuple[KernelBuildSpec, ...] = ()
    requires_kv_flush: bool = False
    requires_event_loop_restart: bool = False
    allow_when_busy_keep: bool = False

    @property
    def is_live(self) -> bool:
        return self.level.is_live

    @property
    def requires_restart(self) -> bool:
        return self.level.requires_restart

    def plan_summary(self) -> tuple[str, ...]:
        """Compact per-stage step list for ``LiveUpdateReply.plan``."""
        if self.level == UpdateLevel.FULL_RESTART:
            reason = self._restart_reason("edit affects non-rank process")
            return (f"full restart: {reason}",)
        if self.level in (UpdateLevel.WARM_RESTART, UpdateLevel.WEIGHT):
            default = (
                "weight-loading code changed"
                if self.level == UpdateLevel.WEIGHT
                else "non-live startup stage or structural edit"
            )
            reason = self._restart_reason(default)
            prefix = "weight restart" if self.level == UpdateLevel.WEIGHT else "restart"
            return (f"{prefix}: {reason}",)
        steps: list[str] = ["swap"]
        if self.kernel_specs:
            steps.append("switch_kernels")
        for stage in self.rerun:
            steps.append(f"rerun:{stage.value}")
        if self.requires_kv_flush:
            steps.append("flush_kv")
        if self.requires_event_loop_restart:
            steps.append("reenter_event_loop")
        return tuple(steps)

    def _restart_reason(self, default: str) -> str:
        if self.stale:
            return self.stale[0]
        if self.refused:
            return self.refused[0]
        if self.unknown:
            return f"missing stage record for {self.unknown[0]}"
        return default


@dataclass(frozen=True, kw_only=True)
class SwapReport:
    """Outcome of swapping code objects for one loaded Python module."""

    path: str
    changed: tuple[str, ...] = ()
    added: tuple[str, ...] = ()
    functions_swapped: int = 0
    still_running_old: tuple[tuple[int, str], ...] = ()
    undo_token: Any = None


@dataclass(frozen=True, kw_only=True)
class StageRerunReport:
    """Timing and scope of a Model Forward stage release and rebuild."""

    released_seconds: float = 0.0
    backends_seconds: float = 0.0
    graphs_seconds: float = 0.0
    kv_flush_seconds: float = 0.0
    rerun: tuple[Stage, ...] = ()


@dataclass(frozen=True, kw_only=True)
class VerificationReport:
    """Cold-start equivalence checks executed before publishing a commit."""

    code_mismatches: tuple[str, ...] = ()
    changed_weight_storages: tuple[str, ...] = ()
    stale_references: tuple[str, ...] = ()
    kernel_failures: tuple[str, ...] = ()
    probation_error: Optional[str] = None

    @property
    def failures(self) -> tuple[str, ...]:
        items: list[str] = []
        items.extend(f"code mismatch: {m}" for m in self.code_mismatches)
        items.extend(f"weight storage moved: {n}" for n in self.changed_weight_storages)
        items.extend(f"stale reference: {r}" for r in self.stale_references)
        items.extend(f"kernel verification: {k}" for k in self.kernel_failures)
        if self.probation_error is not None:
            items.append(f"probation: {self.probation_error}")
        return tuple(items)

    @property
    def ok(self) -> bool:
        return not self.failures


@dataclass(frozen=True, kw_only=True)
class RankBallot:
    """One rank's contribution to a control-plane all-gather."""

    rank: int
    ok: bool = True
    error: Optional[str] = None
    payload: Any = None


@dataclass(frozen=True, kw_only=True)
class LiveUpdateReply:
    """Outcome of one ``/live_update`` transaction phase."""

    success: bool
    tree_digest: str
    plan: tuple[str, ...] = ()
    seconds: Mapping[str, float] = field(default_factory=dict)
    message: str = ""
    update_plan: Optional[UpdatePlan] = None


@dataclass(frozen=True, kw_only=True)
class LiveUpdateStatus:
    """Live-update status reported under ``/server_info``."""

    enabled: bool = True
    state: EngineState = EngineState.SERVING
    tree_digest: str = ""
    forward_digest: str = ""
    weight_code_digest: str = ""
    updates_applied: int = 0
    loaded_kernels: tuple[KernelBuildArtifact, ...] = ()
    last_plan: Optional[UpdatePlan] = None
    unsupported_kernel_families: Mapping[KernelFamily, str] = field(
        default_factory=dict
    )

    @property
    def promoted(self) -> bool:
        """True only after a cold start or warm restart (``updates_applied == 0``)."""
        return self.updates_applied == 0
