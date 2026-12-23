"""Opt-in discovery for trusted, loaded modules of dense tensor launchers.

Scan once outside capture. Pass discovered.operators to registry.scope, then
use OperatorTransaction.from_discovered at a drained rank barrier. Never import
a module, run its initializer or infer locality from a kernel name.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from types import CodeType, FunctionType, ModuleType

from sglang.srt.live_update.cuda_graph.operator_mapping import map_operators
from sglang.srt.live_update.cuda_graph.operator_replay import prepare_operator
from sglang.srt.live_update.cuda_graph.operator_source import _definitions
from sglang.srt.live_update.cuda_graph.operator_update import (
    DispatchUpdate,
    serving_operators,
)
from sglang.srt.live_update.cuda_graph.operators import Operator
from sglang.srt.live_update.cuda_graph.pointwise import (
    Pointwise,
    expression,
    possible_launcher,
)
from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused
from sglang.srt.live_update.cuda_graph.triton_capture import (
    MOE_KEY,
    MOE_MODULE,
    MOE_PATH,
)
from sglang.srt.live_update.plan import Level
from sglang.srt.live_update.recorder import Stage


def loaded_operators():
    """Select observers once per outer serving capture, never during replay.

    Do not import files, inspect lazy modules or run a provider while walking.
    A bytecode hit permits observation only. Re-parse both source generations
    and match the exact function object before trusting any observed site.
    """
    enrolled = list(serving_operators())
    seen = {id(op.fn.__code__) for op in enrolled}
    roots = ("sglang.srt.layers.", "sglang.srt.models.", "sglang.kernels.")
    for path, module in sys.modules.copy().items():
        if type(module) is not ModuleType or not path.startswith(roots):
            continue
        ns = vars(module)
        if path != ns.get("__name__"):
            continue
        for name, fn in tuple(ns.items()):
            if (
                type(fn) is not FunctionType
                or fn.__globals__ is not ns
                or fn.__module__ != path
                or fn.__qualname__ != name
                or fn.__code__.co_qualname != name
                or fn.__defaults__
                or fn.__closure__
                or id(fn.__code__) in seen
                or not possible_launcher(fn.__code__)
            ):
                continue
            try:
                enrolled.append(Operator.from_function(fn, plain_tensors=True))
            except ValueError:
                continue
            seen.add(id(fn.__code__))
    return tuple(enrolled)


def _parse(source, filename):
    try:
        tree = ast.parse(source)
        code = compile(tree, filename, "exec", dont_inherit=True)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise GraphUpdateRefused("invalid operator source") from exc
    definitions = _definitions(tree)
    codes = {}
    for child in code.co_consts:
        if isinstance(child, CodeType) and child.co_qualname in definitions:
            if child.co_qualname in codes:
                raise GraphUpdateRefused("ambiguous operator definition")
            codes[child.co_qualname] = child
    return tree, definitions, codes


@dataclass(frozen=True)
class _RegionEdit:
    op: Operator
    name: str
    previous: CodeType
    target: CodeType
    old_count: int
    chain: Pointwise

    def probe_reference(self) -> FunctionType:
        # A scheduler-side canary is not a serving call. Only the private
        # copy gets a synthetic filename; publish the original target code.
        code = self.target.replace(co_filename="<live_update.pointwise_probe>")
        return FunctionType(code, {"__builtins__": {}})


def _pointwise_edits(selected, old, new, filename) -> list[_RegionEdit]:
    """Prove full source coverage before running any candidate on scratch data."""
    before, original, baseline = _parse(old, filename)
    after, updated, target = _parse(new, filename)
    edits = []
    for op in selected:
        name = op.fn.__qualname__
        if (
            name not in target
            or op != Operator.from_function(op.fn, plain_tensors=True)
            or op.fn.__code__ != baseline.get(name)
            or not (previous := expression(original[name]))
            or not (chain := expression(updated[name]))
            or ast.dump(original[name]) == ast.dump(updated[name])
        ):
            raise GraphUpdateRefused(f"{op.key}: unsupported or stale edit")
        edits.append(
            _RegionEdit(
                op, name, op.fn.__code__, target[name], len(previous.steps), chain
            )
        )
        updated[name].body = original[name].body
    # Restoring only the accepted bodies must leave the entire module
    # unchanged, including signatures, defaults, and unselected helpers.
    if ast.dump(before) != ast.dump(after):
        raise GraphUpdateRefused("uncovered module or signature edit")
    return edits


def _publish_generation(entries, selected, activate, restore):
    """Advance only the verified cohort; other graphs can share its capture dict."""
    previous = []

    def publish():
        if previous:
            raise GraphUpdateRefused("operator generation already active")
        activate()
        try:
            changes = {op.key: op.observation() for op in selected}
            for entry in entries:
                previous.append((entry, entry.observed_operators))
                entry.observed_operators = {**entry.observed_operators, **changes}
        except Exception:
            undo()
            raise

    def undo():
        restore()
        for entry, observation in previous:
            entry.observed_operators = observation
        previous.clear()

    return publish, undo


@dataclass(frozen=True)
class DiscoveredModule:
    module: ModuleType
    source: str
    operators: tuple[Operator, ...]

    @classmethod
    def scan(cls, module, source):
        """Enroll plain Tensor operations only; no custom dispatch or tensor subclasses."""
        namespace = vars(module)
        _, definitions, codes = _parse(source, namespace.get("__file__") or "<module>")
        operators = []
        # Reuse audited opaque providers only for their actual loaded module.
        # A same-name function or a Triton subscript alone is not a contract.
        if sys.modules.get(MOE_MODULE) is module:
            operators.extend(
                op
                for op in serving_operators()
                if op.fn.__globals__ is namespace
                and op.fn.__code__ == codes.get(op.fn.__qualname__)
            )
        for name, node in definitions.items():
            fn = namespace.get(name)
            if not expression(node) or not isinstance(fn, FunctionType):
                continue
            if (
                fn.__globals__ is not namespace
                or fn.__module__ != module.__name__
                or fn.__qualname__ != name
                or fn.__closure__
                or fn.__defaults__
                or fn.__code__ != codes.get(name)
            ):
                continue
            operators.append(Operator.from_function(fn, plain_tensors=True))
        return cls(module, source, tuple(operators))

    def prepare(self, plan, new, registry):
        if (
            plan.level is not Level.MODEL_FORWARD
            or plan.rerun != (Stage.GRAPHS,)
            or plan.refused
            or plan.stale
            or plan.reload_weights
            or not plan.functions
            or any(
                not f.swappable
                or f.level is not Level.MODEL_FORWARD
                or Stage.GRAPHS not in f.stages
                or set(f.stages) - {Stage.GRAPHS, Stage.FWD}
                for f in plan.functions
            )
        ):
            raise GraphUpdateRefused("expected a graph-only operator plan")
        requested = {f.function for f in plan.functions}
        selected = tuple(op for op in self.operators if op.key in requested)
        if len(selected) != len(plan.functions) or len(requested) != len(selected):
            raise GraphUpdateRefused("unobserved or duplicate source edit")

        entries = tuple(registry.entries())
        mapping = map_operators(selected, entries)

        def recheck():
            current = tuple(registry.entries())
            if tuple(map(id, entries)) != tuple(
                map(id, current)
            ) or mapping != map_operators(selected, current):
                raise GraphUpdateRefused("graph changed after operator verification")

        if any(op.output is not None for op in selected):
            if (
                requested != {MOE_KEY}
                or sys.modules.get(MOE_MODULE) is not self.module
                or selected != serving_operators()
                or (plan.kernel_paths and plan.kernel_paths != (MOE_PATH,))
                or any(path != MOE_PATH for path, _ in plan.kernel_families)
            ):
                raise GraphUpdateRefused("mixed or untrusted dispatch edit")
            update = DispatchUpdate.prepare(
                self.module, self.source, new, entries, kernel_paths=plan.kernel_paths
            )

            def publish():
                recheck()
                if (
                    sys.modules.get(MOE_MODULE) is not self.module
                    or selected != serving_operators()
                ):
                    raise GraphUpdateRefused("changed dispatch binding")
                update.commit(self.module)

            def restore_dispatch():
                if (
                    sys.modules.get(MOE_MODULE) is not self.module
                    or selected != serving_operators()
                    or selected[0].fn.__code__ is not update.target.code
                ):
                    raise GraphUpdateRefused("changed dispatch binding before undo")
                update.restore(self.module)

            return {MOE_KEY: update.prepared}, *_publish_generation(
                entries, selected, publish, restore_dispatch
            )

        if plan.kernel_paths or plan.kernel_families:
            raise GraphUpdateRefused("kernel edit outside pointwise regions")
        namespace = vars(self.module)
        module_name = self.module.__name__
        loaded = sys.modules.get(module_name)
        if loaded is not None and loaded is not self.module:
            raise GraphUpdateRefused("reloaded operator module")
        filename = namespace.get("__file__") or "<module>"
        edits = _pointwise_edits(selected, self.source, new, filename)

        def check(reverse=False):
            if sys.modules.get(module_name) is not loaded:
                raise GraphUpdateRefused("reloaded operator module")
            for edit in edits:
                fn = edit.op.fn
                if (
                    namespace.get(edit.name) is not fn
                    or fn.__code__ is not (edit.target if reverse else edit.previous)
                    or fn.__globals__ is not namespace
                    or fn.__defaults__
                ):
                    raise GraphUpdateRefused(f"{edit.name}: changed operator binding")

        check()
        for edit in edits:
            for call in mapping[edit.op.key]:
                if len(call.launches) != edit.old_count or len(set(call.layout)) != 1:
                    raise GraphUpdateRefused("unexpected pointwise launches or layout")
        prepared = {
            edit.op.key: prepare_operator(
                edit.op,
                edit.chain.launch,
                entries,
                region_reference=edit.probe_reference(),
            )
            for edit in edits
        }

        def switch(*, reverse):
            check(reverse)
            changed = []
            try:
                for edit in edits:
                    edit.op.fn.__code__ = edit.previous if reverse else edit.target
                    changed.append(edit)
            except Exception:
                for edit in reversed(changed):
                    edit.op.fn.__code__ = edit.target if reverse else edit.previous
                raise

        def activate():
            recheck()
            switch(reverse=False)

        return prepared, *_publish_generation(
            entries, selected, activate, lambda: switch(reverse=True)
        )
