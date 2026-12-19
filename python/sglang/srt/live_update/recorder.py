"""Record the SGLang functions used to build persistent engine state.

Only synchronous @record_stage boundaries and explicit capture_scope blocks
enable Python events. No engine imports here: the launcher arms us early.
"""

from __future__ import annotations

import atexit
import contextlib
import contextvars
import dis
import enum
import inspect
import os
import sys
import threading
from collections import Counter, deque
from functools import wraps
from importlib.machinery import PathFinder
from pathlib import Path
from types import CodeType
from typing import Any, Callable, Iterator, Optional, ParamSpec, Sequence, TypeVar

import msgspec

SCHED = "srt/managers/scheduler.py"
LOADER = "srt/model_loader/loader.py"
LOAD_MODEL_UTILS = "srt/model_executor/model_runner_components/load_model_utils.py"
RUNNER = "srt/model_executor/model_runner.py"
EXPERT_PACK_LOADER = "srt/model_loader/expert_pack_loader.py"
IPC_LOADER = "srt/weight_cache/ipc_loader.py"
WEIGHT_DAEMON = "srt/weight_cache/daemon.py"
DETOKENIZER_MOD = "srt/managers/detokenizer_manager.py"


class ProcessRole(str, enum.Enum):
    """Role of a recorded process in an engine instance."""

    HTTP = "http"  # surviving parent process; edits here need FULL_RESTART
    DETOKENIZER = "detokenizer"  # restarted with the ranks on WARM_RESTART (Part 2.1)
    RANK = "rank"  # TP Scheduler worker
    WEIGHT_DAEMON = "weight_daemon"  # WeightCacheDaemon owner (Part 2.3 / #50943)


class Stage(str, enum.Enum):
    """Startup stages in the order a rank opens them, then the serving ones."""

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


# CI verifies these decorators in the source. Runtime discovery does not
# depend on matching filenames, wildcard methods or return/unwind events.
WORKER_MARKER = (SCHED, "Scheduler.init_model_worker")
FORWARD_MARKER = (RUNNER, "ModelRunner.forward")
STAGE_MARKERS = {
    (SCHED, "Scheduler.__init__"): Stage.SCHED_INIT,
    WORKER_MARKER: Stage.POST_CAPTURE,
    (SCHED, "Scheduler.init_tp_model_worker"): Stage.LOAD_OTHER,
    (LOADER, "_initialize_model"): Stage.CONSTRUCT,
    (LOAD_MODEL_UTILS, "load_model_with_memory_saver"): Stage.WEIGHTS,
    (WEIGHT_DAEMON, "WeightCacheDaemon.load"): Stage.WEIGHTS,
    (RUNNER, "ModelRunner.start_startup_weight_load"): Stage.WEIGHTS,
    (RUNNER, "ModelRunner.finalize_startup_weight_load"): Stage.WEIGHTS,
    (SCHED, "Scheduler.init_memory_pools"): Stage.POOLS,
    (SCHED, "Scheduler.init_all_attention_backends"): Stage.BACKENDS,
    (SCHED, "Scheduler.init_all_cuda_graphs"): Stage.GRAPHS,
    (
        "srt/model_executor/runner/decode_cuda_graph_runner.py",
        "DecodeCudaGraphRunner.capture",
    ): Stage.GRAPHS,
    (
        "srt/model_executor/runner/prefill_cuda_graph_runner.py",
        "PrefillCudaGraphRunner.capture",
    ): Stage.GRAPHS,
    (
        "srt/model_executor/runner/row_bucket_graph_runner.py",
        "RowBucketGraphRunner._capture",
    ): Stage.GRAPHS,
}

# Reviewed rank-only entry points. These contracts add obligations even
# when warmup never exercised a branch. Never wrap the serving hot path.
LIVE_ENTRIES = {
    (SCHED, "Scheduler.get_admission_cap"): Stage.SERVE,
    (
        "srt/managers/schedule_policies/planner.py",
        "SchedulePlanner.calc_priority",
    ): Stage.SERVE,
    FORWARD_MARKER: Stage.FWD,
    ("srt/layers/logits_processor.py", "LogitsProcessor._get_logits"): Stage.FWD,
}

_EXPECTED_RANK_STAGES = (
    Stage.SCHED_INIT,
    Stage.LOAD_OTHER,
    Stage.WEIGHTS,
    Stage.POOLS,
    Stage.BACKENDS,
    Stage.GRAPHS,
    Stage.POST_CAPTURE,
)
_RESOURCES = frozenset((Stage.WEIGHTS, Stage.BACKENDS, Stage.GRAPHS))


class StageRecord(msgspec.Struct, frozen=True, kw_only=True):
    """What one process ran, by stage; kept as ``<out_dir>/record-<pid>.json``."""

    pid: int
    role: ProcessRole
    rank: int = 0
    generation: int = 0
    coverage_complete: bool = False
    monitoring_gap: bool = False
    functions: dict[str, dict[Stage, tuple[str, ...]]] = {}
    registered: tuple[str, ...] = ()
    code_as_data: tuple[str, ...] = ()
    loaded_files: tuple[str, ...] = ()
    loaded_kernels: tuple[str, ...] = ()
    weight_manifest_version: str = ""
    graph_archive_digest: str = ""
    missing: tuple[Stage, ...] = ()

    @property
    def is_rank(self) -> bool:
        return self.role == ProcessRole.RANK


_SCOPES: contextvars.ContextVar[tuple[Stage, ...]] = contextvars.ContextVar(
    "live_update_scopes", default=()
)
_P = ParamSpec("_P")
_R = TypeVar("_R")


def record_stage(stage: Stage) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Mark a synchronous resource builder. Its own body is recorded too."""

    def decorate(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        if (
            inspect.iscoroutinefunction(fn)
            or inspect.isgeneratorfunction(fn)
            or inspect.isasyncgenfunction(fn)
        ):
            raise TypeError("record_stage requires a synchronous function")

        @wraps(fn)
        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            if _STATE is None or not _STATE.armed:
                return fn(*args, **kwargs)
            with capture_scope(stage):
                return fn(*args, **kwargs)

        return wrapped

    return decorate


class _RecorderState:
    def __init__(self, out_dir: str, pkg_root: str) -> None:
        self.out_dir = out_dir
        self.pkg_root = str(Path(pkg_root).resolve()) + "/"
        self.lock = threading.RLock()
        self.tool_id: Optional[int] = None
        self.armed = True
        self.armed_late = False
        self.sealed = False
        self.monitoring_gap = False
        self.role: Optional[ProcessRole] = None
        self.rank = int(os.environ.get("SGLANG_LIVE_UPDATE_RANK", "0") or "0")
        self.generation = int(os.environ.get("SGLANG_LIVE_UPDATE_GEN", "0") or "0")
        self.active: Counter[Stage] = Counter()
        self.completed: set[Stage] = set()
        self.functions: dict[str, dict[Stage, tuple[str, ...]]] = {}
        self.code_as_data: set[str] = set()
        self.loaded_kernels: set[str] = set()
        self.triton_launches: set[tuple] = set()
        self.triton_hook = None

    def stages(self) -> tuple[Stage, ...]:
        stack = _SCOPES.get()
        if not stack:
            # sys.monitoring spans threads. Conservatively include untagged
            # worker threads (including pre-existing pools) in all active
            # builds. Builders must join their work before returning.
            return tuple(self.active)
        # A pool task can open its own decorated scope while an enclosing
        # resource is built on the submitting thread. Charge both resources.
        return (
            stack[-1],
            *(s for s in self.active if s in _RESOURCES and s != stack[-1]),
        )

    def record(self, code: CodeType, stages: tuple[Stage, ...]) -> str | None:
        path = code.co_filename
        if not path.startswith(self.pkg_root) or "/srt/live_update/" in path:
            return None
        key = f"{path[len(self.pkg_root) :]}::{code.co_qualname}"
        evidence = self.functions.setdefault(key, {})
        for stage in stages:
            evidence.setdefault(stage, ())
        return key

    def on_start(self, code: CodeType, offset: int) -> Any:
        if not code.co_filename.startswith(self.pkg_root):
            return
        with self.lock:
            if self.active:
                self.record(code, self.stages())

    def to_record(self) -> StageRecord:
        with self.lock:
            role = self.role or ProcessRole.HTTP
            expected = {
                ProcessRole.RANK: _EXPECTED_RANK_STAGES,
                ProcessRole.WEIGHT_DAEMON: (Stage.WEIGHTS,),
            }.get(role, ())
            missing = tuple(s for s in expected if s not in self.completed)
            # Non-rank processes do not trace serving. Treat imported modules
            # as potential consumers even if no scoped call executed in them.
            loaded = {key.split("::", 1)[0] for key in self.functions}
            for name, module in sys.modules.copy().items():
                if name == "sglang" or name.startswith("sglang."):
                    path = getattr(module, "__file__", None)
                    if isinstance(path, str) and path.startswith(self.pkg_root):
                        loaded.add(path[len(self.pkg_root) :])
            return StageRecord(
                pid=os.getpid(),
                role=role,
                rank=self.rank,
                generation=self.generation,
                coverage_complete=(
                    self.sealed
                    and not self.armed_late
                    and not missing
                    and not self.active
                    and self.role is not None
                ),
                monitoring_gap=self.monitoring_gap,
                functions={k: v.copy() for k, v in self.functions.items()},
                code_as_data=tuple(sorted(self.code_as_data)),
                loaded_files=tuple(sorted(loaded)),
                loaded_kernels=tuple(sorted(self.loaded_kernels)),
                missing=missing,
            )

    def flush_to_disk(self) -> None:
        if not self.out_dir:
            return
        os.makedirs(self.out_dir, exist_ok=True)
        rec = self.to_record()
        out_path = os.path.join(self.out_dir, f"record-{rec.pid}.json")
        tmp_path = f"{out_path}.{os.getpid()}.{threading.get_ident()}.tmp"
        data = msgspec.json.encode(rec)
        with self.lock:
            with open(tmp_path, "wb") as f:
                f.write(data)
            os.replace(tmp_path, out_path)


_STATE: Optional[_RecorderState] = None


def _detect_pkg_root() -> str:
    # recorder.py lives at <pkg_root>/srt/live_update/recorder.py
    here = Path(__file__).resolve()
    return str(here.parents[2])


def record_code_as_data(path: str) -> None:
    """Remember a source path read as data for the next flush."""
    state = _STATE
    if state is not None:
        norm = os.path.normpath(path).replace("\\", "/")
        state.code_as_data.add(norm.removeprefix(state.pkg_root).lstrip("/"))


def clear_code_lookups() -> None:
    """No Python code-object cache survives a scope."""
    clear_triton_launch_cache()


def clear_triton_launch_cache() -> None:
    if _STATE is not None:
        _STATE.triton_launches.clear()


def _record_triton_launch(state: _RecorderState, jit: Any) -> None:
    stages = state.stages()
    code0 = getattr(getattr(jit, "fn", None), "__code__", None)
    launch = (id(jit), id(code0), stages)
    if launch in state.triton_launches:
        return
    state.triton_launches.add(launch)

    # Device helpers compile into their caller without emitting PY_START.
    queue = deque([(jit, 0)])
    seen = {id(jit)}
    while queue:
        cur, depth = queue.popleft()
        fn = getattr(cur, "fn", None)
        code = getattr(fn, "__code__", None)
        if code is None:
            continue
        key = state.record(code, stages)
        if key is None:
            continue
        state.loaded_kernels.add(key)
        if depth < 3:
            # Only follow actual global loads (`LOAD_GLOBAL`), never attribute
            # accesses (`tl.sum`) or unrelated sibling kernels in module globals.
            for ins in dis.get_instructions(code):
                if ins.opname != "LOAD_GLOBAL":
                    continue
                helper = fn.__globals__.get(ins.argval)
                if type(helper) is type(jit) and id(helper) not in seen:
                    seen.add(id(helper))
                    queue.append((helper, depth + 1))


_TRITON_JIT = "triton.runtime.jit"


class _TritonImportHook:
    """Run once after Triton initializes its JIT, without importing it ourselves."""

    @staticmethod
    def find_spec(fullname, path, target=None):
        if fullname != _TRITON_JIT:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def _exec_module(module):
            exec_module(module)
            state = _STATE
            if state is not None:
                with state.lock:
                    if state.active:
                        install_triton_provenance_hook()

        spec.loader.exec_module = _exec_module
        return spec


def install_triton_provenance_hook() -> None:
    """Wrap JITFunction.run for the active build, including a lazy import."""
    state = _STATE
    if state is None or state.tool_id is None:
        return
    module = sys.modules.get(_TRITON_JIT)
    if module is None:
        if _TritonImportHook not in sys.meta_path:
            sys.meta_path.insert(0, _TritonImportHook)
        return
    if _TritonImportHook in sys.meta_path:
        sys.meta_path.remove(_TritonImportHook)

    jit_cls = getattr(module, "JITFunction", None)
    run = getattr(jit_cls, "run", None)
    if run is None or getattr(run, "_sglang_provenance", False):
        return

    @wraps(run)
    def _run(self, *args, **kwargs):
        state = _STATE
        if state is not None and state.active:
            with state.lock:
                if state.active:
                    _record_triton_launch(state, self)
        return run(self, *args, **kwargs)

    _run._sglang_provenance = True
    state.triton_hook = (jit_cls, _run, run)
    jit_cls.run = _run


def _start_monitoring(state: _RecorderState) -> None:
    mon = sys.monitoring
    for tid in (3, 4, 2):
        try:
            mon.use_tool_id(tid, "sglang.live_update")
        except ValueError:
            continue
        state.tool_id = tid
        try:
            for event in (mon.events.PY_START, mon.events.PY_RESUME):
                mon.register_callback(tid, event, state.on_start)
            install_triton_provenance_hook()
            mon.set_events(tid, mon.events.PY_START | mon.events.PY_RESUME)
        except BaseException:
            _stop_monitoring(state)
            raise
        return
    raise RuntimeError("No free sys.monitoring tool_id available")


def _stop_monitoring(state: _RecorderState) -> None:
    mon = sys.monitoring
    tid = state.tool_id
    if tid is None:
        return
    mon.set_events(tid, 0)
    for event in (mon.events.PY_START, mon.events.PY_RESUME):
        mon.register_callback(tid, event, None)
    mon.free_tool_id(tid)
    state.tool_id = None
    if _TritonImportHook in sys.meta_path:
        sys.meta_path.remove(_TritonImportHook)
    if state.triton_hook is not None:
        cls, wrapper, original = state.triton_hook
        if cls.run is wrapper:
            cls.run = original
        state.triton_hook = None
    state.triton_launches.clear()


def arm(out_dir: str) -> None:
    """Enable decorated builders without tracing normal serving calls."""
    global _STATE
    if not hasattr(sys, "monitoring"):
        raise RuntimeError("--enable-live-update requires Python 3.12+")
    if _STATE is not None:
        _STATE.armed = True
        return
    root = os.environ.get("SGLANG_LIVE_UPDATE_PKG_ROOT") or _detect_pkg_root()
    state = _RecorderState(out_dir, root)
    state.armed_late = any(
        "sglang." + path[:-3].replace("/", ".") in sys.modules
        for path, _ in STAGE_MARKERS
    )
    _STATE = state
    atexit.register(state.flush_to_disk)


def bind_process(role: ProcessRole, rank: int = 0) -> None:
    """The launcher binds each process before sealing its record."""
    if _STATE is None or not _STATE.armed or _STATE.armed_late:
        raise RuntimeError("Live update must be armed before importing the engine")
    _STATE.role = role
    _STATE.rank = rank


def finish_warmup() -> bool:
    """Seal completed builds. An active or missing build is never complete."""
    state = _STATE
    if state is None:
        return False
    with state.lock:
        state.sealed = True
        state.flush_to_disk()
        return state.to_record().coverage_complete


def disarm() -> None:
    """Explicitly bypass decorators. Future updates must account for this gap."""
    state = _STATE
    if state is not None:
        with state.lock:
            state.armed = False
            state.monitoring_gap = True
            state.flush_to_disk()


@contextlib.contextmanager
def capture_scope(stage: Stage = Stage.GRAPHS) -> Iterator[None]:
    """Record one build, sharing Python events across overlapping scopes."""
    state = _STATE
    if state is None:
        yield
        return
    with state.lock:
        if not state.active:
            try:
                _start_monitoring(state)
            except BaseException:
                state.monitoring_gap = True
                raise
        state.active[stage] += 1
    token = _SCOPES.set((*_SCOPES.get(), stage))
    try:
        yield
    except BaseException:
        # A partially published resource could have escaped the builder.
        with state.lock:
            state.monitoring_gap = True
        raise
    else:
        with state.lock:
            state.completed.add(stage)
    finally:
        _SCOPES.reset(token)
        with state.lock:
            state.active[stage] -= 1
            if not state.active[stage]:
                del state.active[stage]
            if not state.active:
                _stop_monitoring(state)
                if state.sealed:
                    state.flush_to_disk()


def generation() -> int:
    if _STATE is None:
        raise RuntimeError("Live update recorder not initialized")
    return _STATE.generation


def serving_snapshot() -> StageRecord:
    """Requested by the parent after warmup, then on each planning pass."""
    if _STATE is None:
        raise RuntimeError("Live update recorder not initialized")
    if not _STATE.sealed:
        finish_warmup()
    return _STATE.to_record()


def snapshot() -> Optional[StageRecord]:
    """The current or sealed ``StageRecord`` of this process, or None if ``arm()`` never ran."""
    if _STATE is None:
        return None
    return _STATE.to_record()


def load_records(paths: Sequence[str]) -> list[StageRecord]:
    """Records from files, or from every ``record-*.json`` in a directory."""
    records: list[StageRecord] = []
    seen_files: set[Path] = set()
    for p_str in paths:
        p = Path(p_str)
        if p.is_dir():
            candidates = sorted(p.glob("record-*.json"))
        elif p.is_file():
            candidates = [p]
        else:
            continue
        for fp in candidates:
            rp = fp.resolve()
            if rp in seen_files:
                continue
            seen_files.add(rp)
            raw = rp.read_bytes()
            records.append(msgspec.json.decode(raw, type=StageRecord))
    return records
