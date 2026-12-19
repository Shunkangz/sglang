"""The level of an edit: what applying it takes, over every process of the engine.

The differ names the changed functions, and the stage records say which stages
each one ran in, under the same ``"<file>::<qualname>"`` keys. A function takes
the heaviest level its stages ask for, and an edit the heaviest of its
functions. Functions executed or registered in the HTTP process take a full
restart, Detokenizer edits take a warm restart (Part 2.1), and WeightCacheDaemon
edits take ``Level.WEIGHT`` (Part 2.3).
"""

from __future__ import annotations

import ast
import enum
from collections import defaultdict
from typing import Optional, Sequence

import msgspec

from sglang.srt.live_update.differ import diff_source
from sglang.srt.live_update.kernels import KernelAdapter
from sglang.srt.live_update.recorder import (
    LIVE_ENTRIES,
    ProcessRole,
    Stage,
    StageRecord,
)
from sglang.srt.live_update.source_tree import (
    WEIGHT_BOUNDARY_PREFIXES,
    InvalidSourcePathError,
    SourceTree,
    validate_rel_path,
)


class Level(str, enum.Enum):
    """What applying an edit takes, lightest first."""

    SWAP_ONLY = "swap only"
    RUNTIME = "Runtime"
    MODEL_FORWARD = "Model Forward"
    WARM_RESTART = "warm restart"
    WEIGHT = "Weight"
    FULL_RESTART = "full restart"


STAGE_LEVEL: dict[Stage, Level] = {
    Stage.BOOT: Level.WARM_RESTART,
    Stage.LOAD_OTHER: Level.WARM_RESTART,
    Stage.CONSTRUCT: Level.WARM_RESTART,
    Stage.WEIGHTS: Level.WEIGHT,
    Stage.POOLS: Level.WARM_RESTART,
    Stage.BACKENDS: Level.MODEL_FORWARD,
    Stage.GRAPHS: Level.MODEL_FORWARD,
    Stage.POST_CAPTURE: Level.WARM_RESTART,
    Stage.SCHED_INIT: Level.WARM_RESTART,
    Stage.SERVE: Level.RUNTIME,
    Stage.FWD: Level.MODEL_FORWARD,
}

_LEVEL_RANK: dict[Level, int] = {lvl: idx for idx, lvl in enumerate(Level)}


def _max_level(a: Level, b: Level) -> Level:
    return a if _LEVEL_RANK[a] >= _LEVEL_RANK[b] else b


class FileChange(msgspec.Struct, frozen=True, kw_only=True):
    path: str  # relative to the sglang package
    old: Optional[str]  # None for an added file
    new: Optional[str]  # None for a deleted file


class FunctionPlan(msgspec.Struct, frozen=True, kw_only=True):
    function: str  # "<file>::<qualname>"
    level: Level
    stages: dict[Stage, tuple[str, ...]] = {}
    swappable: bool = True


class Plan(msgspec.Struct, frozen=True, kw_only=True):
    level: Level
    rerun: tuple[Stage, ...] = ()
    functions: tuple[FunctionPlan, ...] = ()
    kernel_paths: tuple[str, ...] = ()
    kernel_families: tuple[tuple[str, str], ...] = ()
    reload_weights: bool = False
    invalidate_graph_archive: bool = False
    reenter_event_loop: bool = False
    refused: tuple[str, ...] = ()
    stale: tuple[str, ...] = ()


# Subsystem ownership boundaries relative to python/sglang/
_PARENT_HTTP_PREFIXES: tuple[str, ...] = (
    "__init__.py",
    "srt/live_update/",
    "srt/entrypoints/",
    "srt/managers/tokenizer_",
    "srt/managers/io_struct.py",
    "srt/managers/req_types.py",
    "srt/managers/template_manager.py",
    "srt/managers/multimodal_processor",
    "srt/managers/mm_utils.py",
    "srt/multimodal/",
    "kernels/ops/mm/",
    "srt/hf_transformers/",
    "srt/parser/",
    "srt/function_call/",
    "srt/connector/",
    "srt/session/session_controller.py",
    "srt/ray/",
    "srt/server_args.py",
    "srt/arg_groups/",
    "srt/sampling/sampling_params.py",
    "srt/sampling/sampling_mask.py",
    "srt/sampling/stop_regex.py",
    "srt/models/unlimited_ocr_v2_support/",
    "launch_server.py",
)

_EXTERNAL_IN_PKG_PREFIXES: tuple[str, ...] = (
    "multimodal_gen/",
    "cli/",
    "rust_server/",
    "kernels/aot/",
)

_DETOK_PREFIXES: tuple[str, ...] = (
    "srt/managers/detokenizer_",
    "srt/managers/multi_tokenizer_",
)

_WEIGHT_PRODUCER_PREFIXES: tuple[str, ...] = (
    "srt/model_loader/",
    "srt/weight_cache/",
    "srt/lora/",
    "kernels/ops/quantization/",
    "srt/layers/ple_host_table.py",
    "srt/layers/offloader.py",
    "srt/layers/moe/paged_experts/",
    "srt/model_executor/weight_checker.py",
    "srt/model_executor/model_runner_components/weight_exporter.py",
)

_WEIGHT_FUNC_KEYWORDS: tuple[str, ...] = (
    "load_weights",
    "weight_loader",
    "process_weights_after_loading",
    "_after_loading",
    "create_weights",
    "_prepare_weights",
    "pack_weight",
    "_compute_inv_freq",
    "params_mapping",
    "shard_offset",
    "expert_id",
    "unquantized_gemm_shapes",
)


def _is_weight_fn_name(qual: str) -> bool:
    leaf = qual.rsplit(".", 1)[-1]
    if any(k in leaf for k in _WEIGHT_FUNC_KEYWORDS):
        return True
    if leaf.startswith(("_load_", "load_")) and (
        "weight" in leaf or "expert" in leaf or "ckpt" in leaf or "shard" in leaf
    ):
        return True
    return False


def _build_intra_file_reverse_callers(
    *sources: Optional[str],
) -> dict[str, set[str]]:
    """Map ``callee_qual -> {caller_quals}`` within the same file (for wrapper propagation)."""
    rev: dict[str, set[str]] = defaultdict(set)
    for src in sources:
        if not src:
            continue
        try:
            t = ast.parse(src)
        except SyntaxError:
            continue
        defs: list[tuple[str, str, ast.AST]] = []

        def collect(body: list[ast.stmt], pfx: str = "") -> None:
            for s in body:
                if isinstance(s, ast.ClassDef):
                    collect(s.body, f"{pfx}{s.name}.")
                elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defs.append((f"{pfx}{s.name}", pfx, s))

        collect(t.body)
        all_quals = {q for q, _, _ in defs}
        for caller_q, pfx, fn_node in defs:
            for n in ast.walk(fn_node):
                if isinstance(n, ast.Call):
                    callee_expr = (
                        n.func.value if isinstance(n.func, ast.Subscript) else n.func
                    )
                    if (
                        isinstance(callee_expr, ast.Name)
                        and callee_expr.id in all_quals
                    ):
                        rev[callee_expr.id].add(caller_q)
                    elif (
                        isinstance(callee_expr, ast.Attribute)
                        and isinstance(callee_expr.value, ast.Name)
                        and callee_expr.value.id in ("self", "cls")
                        and pfx
                    ):
                        cand = f"{pfx}{callee_expr.attr}"
                        if cand in all_quals:
                            rev[cand].add(caller_q)
    return rev


def _expand_intra_file_ancestors(
    qual: str, rev_callers: dict[str, set[str]]
) -> set[str]:
    seen = {qual}
    work = [qual]
    while work:
        cur = work.pop()
        for nxt in rev_callers.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                work.append(nxt)
    return seen


def _stages(records: Sequence[StageRecord], key: str) -> dict[Stage, tuple[str, ...]]:
    """Union obligations, including code nested inside a changed definition."""
    stages = {}
    for record in records:
        for name, evidence in record.functions.items():
            if name == key or name.startswith(key + ".<locals>."):
                stages.update(evidence)
    return stages


def _has_weight_evidence(record: StageRecord) -> bool:
    return any(Stage.WEIGHTS in stages for stages in record.functions.values())


def _uses_ipc(record: StageRecord) -> bool:
    return any(
        name.startswith("srt/weight_cache/") and name.endswith(".load_model")
        for name in record.functions
    )


def plan(
    changes: Sequence[FileChange],
    records: Sequence[StageRecord],
    source_tree: SourceTree | None = None,
    kernels: Sequence[KernelAdapter] = (),
    expected_processes: Sequence[
        tuple[ProcessRole, int] | tuple[ProcessRole, int, int, int]
    ] = (),
    weight_changed: bool = False,
    forward_changed: bool = False,
    backend_certified: bool = False,
    allow_live_runtime: bool = False,
) -> Plan:
    """Combine declared serving contracts and observed resource dependencies.

    We never infer safety from absence of calls. An unknown helper used in a
    graph may also run from the scheduler, so gate both paths. An unknown
    function without evidence requires a restart.
    """
    if source_tree is not None:
        source_tree.verify_staged()
    ranks = [r for r in records if r.is_rank]
    daemons = [r for r in records if r.role == ProcessRole.WEIGHT_DAEMON]
    http = [r for r in records if r.role == ProcessRole.HTTP]
    detok = [r for r in records if r.role == ProcessRole.DETOKENIZER]
    level = Level.SWAP_ONLY
    stale, refused, functions = [], [], []
    kernel_families = set()
    reload_weights = False
    invalidate_archive = forward_changed
    reenter = False
    rebuild_backends = False

    def require(required: Level) -> None:
        nonlocal level, reload_weights, invalidate_archive
        level = _max_level(level, required)
        if required == Level.WEIGHT:
            reload_weights = invalidate_archive = True

    def incomplete(role: ProcessRole, rank: int, reason: str) -> None:
        stale.append(f"{role.value}[{rank}]: {reason}")
        if role == ProcessRole.HTTP:
            require(Level.FULL_RESTART)
        elif role in (ProcessRole.WEIGHT_DAEMON, ProcessRole.RANK):
            # A missing producer can hide a weight helper anywhere in srt/.
            require(Level.WEIGHT)
        else:
            require(Level.WARM_RESTART)

    roster = {(r.role, r.rank, r.pid, r.generation) for r in records}
    for expected in expected_processes:
        if not any(actual[: len(expected)] == expected for actual in roster):
            incomplete(*expected[:2], "missing_process")
    for record in records:
        if record.monitoring_gap:
            incomplete(record.role, record.rank, "monitoring_gap")
        elif not record.coverage_complete or record.missing:
            incomplete(record.role, record.rank, "coverage_incomplete")
    daemon_ranks = {r.rank for r in daemons if _has_weight_evidence(r)}
    for rank in ranks:
        if _uses_ipc(rank) and rank.rank not in daemon_ranks:
            incomplete(rank.role, rank.rank, "missing_weight_daemon")
    if weight_changed and (
        not changes
        or not ranks
        or any(
            not _has_weight_evidence(r) and r.rank not in daemon_ranks for r in ranks
        )
    ):
        require(Level.WEIGHT)

    for change in changes:
        path = change.path
        if change.old == change.new and change.old is not None:
            continue
        try:
            validate_rel_path(path)
        except InvalidSourcePathError:
            refused.append(f"{path}: outside_package")
            require(Level.FULL_RESTART)
            continue

        for record in records:
            if any(key.split("::", 1)[0] == path for key in record.code_as_data):
                refused.append(f"{path}: code_as_data_changed")
                if record.role == ProcessRole.HTTP:
                    require(Level.FULL_RESTART)
                else:
                    require(
                        Level.WEIGHT
                        if record.role != ProcessRole.DETOKENIZER
                        else Level.WARM_RESTART
                    )

        if path.startswith("srt/entrypoints/"):
            require(Level.FULL_RESTART)  # route docstrings are HTTP metadata
        if not path.endswith(".py"):
            # No Python event can attest to native includes or binary assets.
            refused.append(f"{path}: non_python_asset")
            require(Level.FULL_RESTART)
            require(Level.WEIGHT)
            continue

        if change.old is None and change.new is None:
            refused.append(f"{path}: missing_python_source")
            require(Level.FULL_RESTART)
            require(Level.WEIGHT)
            continue
        diff = diff_source(change.old, change.new)
        if not (diff.changed or diff.refused or diff.kernel_functions):
            continue
        invalidate_archive = True
        # HTTP imports scheduler.py for shared types. A reviewed rank-only
        # method is safe despite this import, but never ignore evidence that
        # HTTP actually executed or registered the changed function.
        rank_only = (
            bool(diff.changed)
            and not diff.refused
            and not diff.kernel_functions
            and all((path, qual) in LIVE_ENTRIES for qual in diff.changed)
        )
        if path.startswith(_PARENT_HTTP_PREFIXES + _EXTERNAL_IN_PKG_PREFIXES) or (
            not rank_only and any(path in r.loaded_files for r in http)
        ):
            require(Level.FULL_RESTART)
        if path.startswith(_DETOK_PREFIXES) or (
            not rank_only and any(path in r.loaded_files for r in detok)
        ):
            require(Level.WARM_RESTART)
        if path.startswith(
            _WEIGHT_PRODUCER_PREFIXES + ("srt/configs/", "srt/layers/quantization/")
        ):
            require(Level.WEIGHT)

        if diff.refused:
            refused.extend(f"{path}::{reason}" for reason in diff.refused)
            # A structural change may alter registry discovery or a weight
            # producer whose qualified name no longer exists in the new tree.
            require(Level.WEIGHT)
            if any(
                any(
                    key.startswith(path + "::") for key in (*r.functions, *r.registered)
                )
                for r in http
            ):
                require(Level.FULL_RESTART)
            continue

        callers = (
            _build_intra_file_reverse_callers(change.old)
            if diff.kernel_functions
            else {}
        )
        edits = [(name, "") for name in diff.changed]
        for qual, family in [*edits, *diff.kernel_functions]:
            key = f"{path}::{qual}"
            if _stages(http, key) or any(key in r.registered for r in http):
                require(Level.FULL_RESTART)
            if _stages(detok, key):
                require(Level.WARM_RESTART)

            stages = _stages(ranks, key)
            if family:
                # A JIT helper may be compiled into its same-file launcher.
                for caller in _expand_intra_file_ancestors(qual, callers):
                    stages.update(_stages(ranks + daemons, f"{path}::{caller}"))
            contract = LIVE_ENTRIES.get((path, qual))
            if contract is not None and any(path in r.loaded_files for r in ranks):
                stages.setdefault(contract, ())
            if _stages(daemons, key) or _is_weight_fn_name(qual):
                stages.setdefault(Stage.WEIGHTS, ())

            required = Level.SWAP_ONLY
            for stage in stages:
                required = _max_level(required, STAGE_LEVEL[stage])
            if not stages or not ranks or source_tree is None:
                required = _max_level(required, Level.WARM_RESTART)
                if path.startswith(WEIGHT_BOUNDARY_PREFIXES) or weight_changed:
                    required = Level.WEIGHT

            if family:
                if required == Level.MODEL_FORWARD and any(
                    adapter.family == family and adapter.owns(path)
                    for adapter in kernels
                ):
                    kernel_families.add((path, family))
                else:
                    refused.append(f"{key}: kernel_requires_restart ({family})")
                    required = _max_level(required, Level.WARM_RESTART)
            else:
                functions.append(
                    FunctionPlan(function=key, level=required, stages=stages)
                )
                if Stage.SERVE in stages or (
                    required == Level.MODEL_FORWARD and contract is None
                ):
                    reenter = True
            rebuild_backends |= Stage.BACKENDS in stages
            require(required)

    if reenter and not allow_live_runtime:
        require(Level.WARM_RESTART)
    if level == Level.MODEL_FORWARD and not backend_certified:
        require(Level.WARM_RESTART)

    rerun = ()
    if level == Level.MODEL_FORWARD:
        rerun = (Stage.BACKENDS, Stage.GRAPHS) if rebuild_backends else (Stage.GRAPHS,)
    return Plan(
        level=level,
        functions=tuple(functions),
        rerun=rerun,
        kernel_paths=tuple(sorted({path for path, _ in kernel_families})),
        kernel_families=tuple(sorted(kernel_families)),
        reload_weights=reload_weights,
        invalidate_graph_archive=invalidate_archive,
        reenter_event_loop=reenter,
        refused=tuple(refused),
        stale=tuple(stale),
    )
