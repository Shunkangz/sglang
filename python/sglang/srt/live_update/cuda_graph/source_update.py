"""Rank-local routing of checked source edits, without a caller-supplied site map."""

from __future__ import annotations

import sys
from collections import defaultdict
from types import CodeType, FunctionType, ModuleType

import msgspec

from sglang.srt.live_update.cuda_graph import forward, rank
from sglang.srt.live_update.cuda_graph.operator_discovery import DiscoveredModule
from sglang.srt.live_update.cuda_graph.operator_replay import PreparedOperator
from sglang.srt.live_update.cuda_graph.operator_update import OperatorTransaction
from sglang.srt.live_update.cuda_graph.spec import (
    GraphRollbackError,
    GraphUpdateRefused,
    RegionSwap,
)
from sglang.srt.live_update.plan import Level
from sglang.srt.live_update.recorder import Stage


def _module(path):
    if not path.endswith(".py") or not all(
        p.isidentifier() for p in path[:-3].split("/")
    ):
        raise GraphUpdateRefused("expected package-relative Python sources")
    name = "sglang." + path[:-3].replace("/", ".")
    module = sys.modules.get(name)
    if type(module) is not ModuleType or vars(module).get("__name__") != name:
        raise GraphUpdateRefused(f"{path}: source module is not active")
    return module


def _methods(text, filename):
    """Compile only. Never evaluate a class body, annotation or default."""
    try:
        code = compile(text, filename, "exec", dont_inherit=True)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise GraphUpdateRefused("invalid forward source") from exc
    found = defaultdict(list)
    for parent in code.co_consts:
        if isinstance(parent, CodeType):
            for child in parent.co_consts:
                if isinstance(child, CodeType):
                    found[child.co_qualname].append(child)
    return found


def _forward(module, change, keys, registry):
    filename = vars(module).get("__file__") or change.path
    before, after = (_methods(text, filename) for text in (change.old, change.new))
    bindings = []
    for key in keys:
        name = key.partition("::")[2]
        cls, _, method = name.partition(".")
        owner = vars(module).get(cls)
        fn = vars(owner).get(method) if isinstance(owner, type) else None
        if (
            not isinstance(fn, FunctionType)
            or fn.__globals__ is not vars(module)
            or fn.__qualname__ != name
            or before[name] != [fn.__code__]
            or len(after[name]) != 1
            or fn.__code__.co_freevars != after[name][0].co_freevars
        ):
            raise GraphUpdateRefused(f"{key}: ambiguous or stale forward binding")
        bindings.append((cls, owner, method, fn, fn.__code__, after[name][0]))

    entries = registry.entries()
    generation = tuple((id(e), int(e.template), e.installed) for e in entries)
    prepared = {}
    for swap, launch in forward.source_swaps(keys, change.old, change.new, entries):
        name = swap.region if isinstance(swap, RegionSwap) else swap.op
        if name in prepared:
            raise GraphUpdateRefused(f"{name}: overlapping forward sites")
        prepared[name] = PreparedOperator(swap, launch, {})

    def switch(reverse):
        if _module(change.path) is not module:
            raise GraphUpdateRefused("forward module was reloaded")
        if not reverse and generation != tuple(
            (id(e), int(e.template), e.installed) for e in registry.entries()
        ):
            raise GraphUpdateRefused("forward graph generation changed")
        for cls, owner, method, fn, old, new in bindings:
            if (
                vars(module).get(cls) is not owner
                or vars(owner).get(method) is not fn
                or fn.__code__ is not (new if reverse else old)
            ):
                raise GraphUpdateRefused("forward changed after verification")
        changed = []
        try:
            for _, _, _, fn, old, new in bindings:
                fn.__code__ = old if reverse else new
                changed.append((fn, old, new))
        except Exception:
            for fn, old, new in reversed(changed):
                fn.__code__ = new if reverse else old
            raise

    return prepared, lambda: switch(False), lambda: switch(True)


def prepare_changes(step, plan, changes):
    """One atomic transaction for the complete FileChange set on a drained rank.

    Only checked providers may claim a source change. Unresolved edits raise
    GraphUpdateRefused before publication, allowing a unanimous fallback.
    """
    groups = defaultdict(list)
    for fn in plan.functions:
        path, sep, name = fn.function.partition("::")
        if (
            not sep
            or not name
            or not fn.swappable
            or fn.level is not Level.MODEL_FORWARD
            or Stage.GRAPHS not in fn.stages
            or set(fn.stages) - {Stage.GRAPHS, Stage.FWD}
        ):
            raise GraphUpdateRefused("uncovered function or lifecycle stage")
        groups[path].append(fn)
    changes = tuple(changes)
    if (
        not groups
        or plan.level is not Level.MODEL_FORWARD
        or plan.rerun != (Stage.GRAPHS,)
        or plan.stale
        or plan.refused
        or plan.reload_weights
        or plan.reenter_event_loop
        or len(groups) != len(changes)
        or set(groups) != {c.path for c in changes}
        or any(not c.old or not c.new for c in changes)
        or (len(groups) > 1 and (plan.kernel_paths or plan.kernel_families))
    ):
        raise GraphUpdateRefused("expected complete graph-only source changes")

    prepared, switches = {}, []
    registry = step.updater.registry
    for change in sorted(changes, key=lambda c: c.path):
        module = _module(change.path)
        functions = tuple(groups[change.path])
        keys = tuple(f.function for f in functions)
        if all(key == forward.FORWARD or forward.return_candidate(key) for key in keys):
            if plan.kernel_paths or plan.kernel_families:
                raise GraphUpdateRefused("kernel edit outside forward provider")
            local, activate, restore = _forward(module, change, keys, registry)
        else:
            discovered = DiscoveredModule.scan(module, change.old)
            local, activate, restore = discovered.prepare(
                msgspec.structs.replace(plan, functions=functions), change.new, registry
            )
        if not local or prepared.keys() & local.keys():
            raise GraphUpdateRefused("ambiguous provider coverage")
        prepared.update(local)
        switches.append((activate, restore))

    applied = []

    def undo():
        failures = []
        while applied:
            restore = applied.pop()
            try:
                restore()
            except Exception as exc:
                failures.append(str(exc))
        if failures:
            step.rollback_error = "; ".join(failures)
            raise GraphRollbackError(step.rollback_error)

    def publish():
        try:
            for activate, restore in switches:
                activate()
                applied.append(restore)
        except Exception:
            undo()
            raise

    return OperatorTransaction(step, plan, prepared, activate=publish, restore=undo)


def apply_changes(step, plan, changes, *, gather):
    """All ranks use identical inputs. None means rerun the normal capture stages."""
    transaction = None

    def decide():
        nonlocal transaction
        transaction = prepare_changes(step, plan, changes)
        return transaction.decision

    decision = rank.agree_graph_plans(step, decide, gather=gather)
    if decision.release_graphs:
        return None
    return rank.agree_apply_results(step, transaction.commit, gather=gather)
