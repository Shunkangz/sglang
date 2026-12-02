"""The stage table against the source, on CPU, without importing the engine.

STAGE_MARKERS (recorder.py) names functions of the scheduler and the model
loaders. When one is renamed, or a new step lands beside it, nothing fails at
runtime: the recorder files the code under whichever stage is still open, and
the planner trusts the record. These checks fail instead, in the change that
made the table stale, and say what to update:

1. every row names a function that exists;
2. init_model_worker calls the scheduler's stage markers once each, in order;
3. the serve row names the function the event-loop supervisor enters again;
4. the steps of the live stages, and what init_model_worker runs from the
   first live stage on, match REVIEWED_STEPS: a new function there runs again
   in a live update, or runs once after a stage a live update rebuilds;
5. every model loader's load_model opens the weights stage.

`python -m sglang.srt.live_update verify` runs them, and so does the unit test.
"""

import ast
import os
import re
from typing import Dict, Iterator, List, Optional, Tuple

from sglang.srt.live_update.recorder import (
    FORWARD_MARKER,
    SCHED,
    STAGE_MARKERS,
    STAGES,
    WORKER_MARKER,
)

# What each function calls as a statement, in order, from STEPS_FROM on.
# time.* and logger.* calls are left out. When a check names a new step,
# answer the question for its stage (QUESTIONS), then update the list.
REVIEWED_STEPS: Dict[Tuple[str, str], List[str]] = {
    (SCHED, "Scheduler.init_all_attention_backends"): [
        "tp_worker.init_attention_backends",
        "draft_worker.init_attention_backends",
    ],
    (SCHED, "Scheduler.init_all_cuda_graphs"): [
        "tp_worker.init_cuda_graphs",
        "draft_worker.init_cuda_graphs",
    ],
    (SCHED, "_dispatch_event_loop_once"): [
        "event_loop_pp",
        "event_loop_overlap_mlx",
        "event_loop_overlap",
        "event_loop_normal",
        "event_loop_pp_disagg_prefill",
        "event_loop_overlap_disagg_prefill",
        "event_loop_normal_disagg_prefill",
        "event_loop_pp_disagg_decode",
        "event_loop_overlap_disagg_decode",
        "event_loop_normal_disagg_decode",
    ],
    # From backend init on: the steps after capture keep what they built when
    # a live update re-runs backends or graphs.
    (SCHED, "Scheduler.init_model_worker"): [
        "init_all_attention_backends",
        "init_all_cuda_graphs",
        "kv_cache_builder.prepare_hicache_staging",
        "torch.get_device_module",
        "device_module.stream",
        "prewarm_graph_pool_borrow",
        "model_runner.prewarm_sampling",
        "draft_worker.prewarm_sampling",
        "model_runner.post_capture_resize_kv_pool",
        "kv_cache_builder.agree_on_stage_request_capacity",
        "tp_worker.finalize_startup_weight_load",
        "refresh_deep_gemm_layout_memory_budget",
        "model_runner.post_capture_elastic_ep_recover",
        "tp_worker.get_worker_info",
        "resolve_min_free_slots",
        "MinFreeSlotsDelayer",
        "get_context().override",
        "get_dp_tp_group",
        "tp_worker.get_pad_input_ids_func",
        "set_random_seed",
        "get_available_gpu_memory",
    ],
}
STEPS_FROM = {(SCHED, "Scheduler.init_model_worker"): "init_all_attention_backends"}
QUESTIONS = {
    "backends": "it runs again whenever a Model Forward update re-runs backend "
    "init. Can it run twice?",
    "graphs": "it runs again in every Model Forward update. Can it run twice?",
    "serve": "it runs again when a Runtime update enters the loop again. Can it "
    "run twice?",
    "post_capture": "a live update does not run it again. Does it read what "
    "backend init or capture built? If so, move it into that stage, or make the "
    "engines that run it take the warm restart.",
}
_IGNORED_STEPS = ("time.", "logger.", "logging.")
_LOADER_CLASS = re.compile(r"^\s*class\s+\w+\s*\([^)]*Loader", re.M)
_DEF = (ast.FunctionDef, ast.AsyncFunctionDef)


def package_root() -> str:
    """The sglang package directory, the root of the paths in STAGE_MARKERS."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _name(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_name(node.value)}.{node.attr}"
    if isinstance(node, ast.Call):
        return f"{_name(node.func)}()"
    if isinstance(node, ast.Subscript):
        return f"{_name(node.value)}[]"
    return "?"


def _callee(call: ast.Call) -> str:
    name = _name(call.func)
    for prefix in ("self.", "scheduler."):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def steps(fn) -> List[str]:
    """What `fn` calls as statements, in source order: `f()`, `x = f()`,
    `return f()` and `with f():`, inside if, for, while, try and with blocks."""
    out: List[str] = []

    def visit(body) -> None:
        for stmt in body:
            if isinstance(stmt, _DEF + (ast.ClassDef,)):
                continue
            calls = []
            if isinstance(
                stmt, (ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Return)
            ) and isinstance(stmt.value, ast.Call):
                calls.append(stmt.value)
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                calls += [
                    item.context_expr
                    for item in stmt.items
                    if isinstance(item.context_expr, ast.Call)
                ]
            out.extend(
                name
                for name in map(_callee, calls)
                if not name.startswith(_IGNORED_STEPS)
            )
            for block in ("body", "orelse", "finalbody"):
                visit(getattr(stmt, block, None) or [])
            for handler in getattr(stmt, "handlers", None) or []:
                visit(handler.body)
            for case in getattr(stmt, "cases", None) or []:
                visit(case.body)

    visit(fn.body)
    return out


class _Source:
    """Files under one package root, each read and parsed once."""

    def __init__(self, root: str):
        self.root = root
        self._text: Dict[str, Optional[str]] = {}
        self._trees: Dict[str, Optional[ast.Module]] = {}
        self._defs: Dict[str, Optional[Dict[str, list]]] = {}

    def text(self, path: str) -> Optional[str]:
        if path not in self._text:
            full = os.path.join(self.root, path)
            text = None
            if os.path.isfile(full):
                with open(full, encoding="utf-8") as f:
                    text = f.read()
            self._text[path] = text
        return self._text[path]

    def tree(self, path: str) -> Optional[ast.Module]:
        if path not in self._trees:
            text = self.text(path)
            self._trees[path] = None if text is None else ast.parse(text, path)
        return self._trees[path]

    def defs(self, path: str) -> Optional[Dict[str, list]]:
        """Qualified name, spelled as `co_qualname` spells it -> definitions."""
        if path not in self._defs:
            tree = self.tree(path)
            found: Optional[Dict[str, list]] = None if tree is None else {}

            def walk(node, prefix: str) -> None:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, _DEF):
                        found.setdefault(prefix + child.name, []).append(child)
                        walk(child, f"{prefix}{child.name}.<locals>.")
                    elif isinstance(child, ast.ClassDef):
                        walk(child, f"{prefix}{child.name}.")
                    elif isinstance(child, ast.stmt):
                        walk(child, prefix)

            if tree is not None:
                walk(tree, "")
            self._defs[path] = found
        return self._defs[path]

    def function(self, path: str, qualname: str):
        found = (self.defs(path) or {}).get(qualname, [])
        return found[0] if len(found) == 1 else None

    def python_files(self, under: str) -> Iterator[str]:
        for parent, dirs, files in os.walk(os.path.join(self.root, under)):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for name in sorted(files):
                if name.endswith(".py"):
                    full = os.path.join(parent, name)
                    yield os.path.relpath(full, self.root).replace(os.sep, "/")


def _rows():
    yield from STAGE_MARKERS.items()
    yield WORKER_MARKER, "rank marker"
    yield FORWARD_MARKER, "fwd"


def _check_rows(src: _Source) -> List[str]:
    problems = []
    for (path, qualname), stage in _rows():
        defs = src.defs(path)
        if defs is None:
            problems.append(
                f"{path} is gone, and STAGE_MARKERS names {qualname} there ({stage})"
            )
            continue
        if qualname.startswith("*."):
            found = any(q.rpartition(".")[2] == qualname[2:] for q in defs)
        else:
            found = qualname in defs
        if not found:
            problems.append(
                f"{path}::{qualname} ({stage}) no longer exists: find where that "
                "work moved and update STAGE_MARKERS"
            )
    return problems


def scheduler_markers() -> List[str]:
    """The Scheduler methods init_model_worker calls as stages, in stage order."""
    rows = sorted(
        (STAGES.index(stage), qualname.split(".", 1)[1])
        for (path, qualname), stage in STAGE_MARKERS.items()
        if path == SCHED
        and qualname.startswith("Scheduler.")
        and (path, qualname) != WORKER_MARKER
        and stage != "serve"
    )
    return [name for _, name in rows]


def _check_order(src: _Source) -> List[str]:
    fn = src.function(*WORKER_MARKER)
    if fn is None:
        return []
    expected = scheduler_markers()
    seen = [step for step in steps(fn) if step in expected]
    if seen == expected:
        return []
    return [
        f"{WORKER_MARKER[1]} calls {seen}, and STAGE_MARKERS expects {expected}, "
        "once each and in this order"
    ]


def _check_serve(src: _Source) -> List[str]:
    rows = [key for key, stage in STAGE_MARKERS.items() if stage == "serve"]
    if len(rows) != 1:
        return [f"STAGE_MARKERS has {len(rows)} serve rows, and needs exactly one"]
    path, qualname = rows[0]
    dispatch = src.function(path, "dispatch_event_loop")
    if dispatch is None:
        return [
            f"{path}::dispatch_event_loop is gone: make the serve row the function "
            "the event-loop supervisor enters again"
        ]
    module_functions = {n.name for n in src.tree(path).body if isinstance(n, _DEF)}
    entered = sorted(
        {
            n.id
            for n in ast.walk(dispatch)
            if isinstance(n, ast.Name) and n.id in module_functions
        }
    )
    if qualname in entered:
        return []
    return [
        f"the serve row names {qualname}, but dispatch_event_loop enters {entered}: "
        "serve must be the function a Runtime update enters again"
    ]


def current_steps(src: _Source, path: str, qualname: str) -> Optional[List[str]]:
    """The steps REVIEWED_STEPS keeps for one function, as the source has them."""
    fn = src.function(path, qualname)
    if fn is None:
        return None
    found = steps(fn)
    start = STEPS_FROM.get((path, qualname))
    if start is not None:
        found = found[found.index(start) :] if start in found else []
    return found


def _check_steps(src: _Source) -> List[str]:
    problems = []
    for (path, qualname), reviewed in REVIEWED_STEPS.items():
        current = current_steps(src, path, qualname)
        if current is None or current == reviewed:
            continue
        start = STEPS_FROM.get((path, qualname))
        if start is not None and not current:
            problems.append(
                f"{qualname} no longer calls {start}, where its review starts"
            )
            continue
        stage = STAGE_MARKERS.get((path, qualname), "?")
        added = [s for s in current if s not in reviewed]
        removed = [s for s in reviewed if s not in current]
        for step in added:
            problems.append(
                f"new step in {qualname}: {step} ({stage}). "
                f"{QUESTIONS.get(stage, 'Review it.')} Then add it to REVIEWED_STEPS"
            )
        for step in removed:
            problems.append(
                f"{qualname} no longer calls {step}: remove it from REVIEWED_STEPS"
            )
        if not added and not removed:
            problems.append(
                f"{qualname} calls its steps in a new order: check which stage each "
                "falls in, then update REVIEWED_STEPS"
            )
    return problems


def loader_classes(src: _Source) -> List[Tuple[str, str, bool]]:
    """(path, class, defines load_model) of every BaseModelLoader subclass in srt/."""
    classes: Dict[str, Tuple[str, List[str], bool]] = {}
    for path in src.python_files("srt"):
        if not _LOADER_CLASS.search(src.text(path)):
            continue
        for node in ast.walk(src.tree(path)):
            if isinstance(node, ast.ClassDef):
                bases = [_name(b).rpartition(".")[2] for b in node.bases]
                own = any(
                    isinstance(n, _DEF) and n.name == "load_model" for n in node.body
                )
                classes.setdefault(node.name, (path, bases, own))

    def is_loader(name: str, seen: Tuple[str, ...] = ()) -> bool:
        if name == "BaseModelLoader":
            return True
        if name not in classes or name in seen:
            return False
        return any(is_loader(base, seen + (name,)) for base in classes[name][1])

    return [
        (path, name, own)
        for name, (path, _, own) in classes.items()
        if name != "BaseModelLoader" and is_loader(name)
    ]


def _check_loaders(src: _Source) -> List[str]:
    weights = {key for key, stage in STAGE_MARKERS.items() if stage == "weights"}
    problems = []
    for path, name, own in loader_classes(src):
        method = f"{name}.load_model"
        if (
            own
            and (path, method) not in weights
            and (path, "*.load_model") not in weights
        ):
            problems.append(
                f"{path}: {method} does not open the weights stage: add "
                f"({path!r}, {method!r}): 'weights' to STAGE_MARKERS"
            )
    return problems


def check(root: str) -> List[str]:
    """Every way the stage table no longer matches the source under `root`."""
    src = _Source(root)
    return (
        _check_rows(src)
        + _check_order(src)
        + _check_serve(src)
        + _check_steps(src)
        + _check_loaders(src)
    )


def source_files(root: str) -> List[str]:
    """The files the checks read, relative to `root`."""
    src = _Source(root)
    files = {path for (path, _), _ in _rows()}
    files |= {path for path, _, _ in loader_classes(src)}
    return sorted(files)
