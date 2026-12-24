"""Discover loaded tensor launchers without importing or executing candidate modules."""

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


def check_graph_plan(plan):
    """Both direct discovery and multi-file updates require graph-only edits."""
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


def switch_code(bindings, *, reverse):
    """Change validated function bodies together, preserving imported aliases."""
    changed = []
    try:
        for fn, old, new in bindings:
            fn.__code__ = old if reverse else new
            changed.append((fn, old, new))
    except Exception:
        for fn, old, new in reversed(changed):
            fn.__code__ = new if reverse else old
        raise


def _local_function(fn, namespace, name):
    return (
        type(fn) is FunctionType
        and fn.__globals__ is namespace
        and fn.__module__ == namespace["__name__"]
        and fn.__qualname__ == fn.__code__.co_qualname == name
        and not fn.__defaults__
        and not fn.__closure__
    )


def loaded_operators():
    """A bytecode match permits observation only; validate source before use."""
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
                not _local_function(fn, ns, name)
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

    def prepare(self, entries):
        # Do not attribute scratch calls to the published source generation.
        code = self.target.replace(co_filename="<live_update.pointwise_probe>")
        probe = FunctionType(code, {"__builtins__": {}})
        return prepare_operator(
            self.op, self.chain.launch, entries, region_reference=probe
        )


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


def _publish_generation(registry, entries, selected, mapping, switch):
    """Recheck the cohort at publication and advance only its observations."""
    previous = []

    def publish():
        if previous:
            raise GraphUpdateRefused("operator generation already active")
        current = tuple(registry.entries())
        if tuple(map(id, entries)) != tuple(
            map(id, current)
        ) or mapping != map_operators(selected, current):
            raise GraphUpdateRefused("graph changed after operator verification")
        switch(reverse=False)
        try:
            changes = {op.key: op.observation() for op in selected}
            for entry in entries:
                previous.append((entry, entry.observed_operators))
                entry.observed_operators = {**entry.observed_operators, **changes}
        except Exception:
            undo()
            raise

    def undo():
        switch(reverse=True)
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
            if (
                _local_function(fn, namespace, name)
                and fn.__code__ == codes.get(name)
                and expression(node)
            ):
                operators.append(Operator.from_function(fn, plain_tensors=True))
        return cls(module, source, tuple(operators))

    def prepare(self, plan, new, registry):
        check_graph_plan(plan)
        requested = {f.function for f in plan.functions}
        selected = tuple(op for op in self.operators if op.key in requested)
        if len(selected) != len(plan.functions) or len(requested) != len(selected):
            raise GraphUpdateRefused("unobserved or duplicate source edit")

        entries = tuple(registry.entries())
        mapping = map_operators(selected, entries)

        if any(op.output is not None for op in selected):
            prepared, switch = self._dispatch(plan, new, selected, entries)
        else:
            if plan.kernel_paths or plan.kernel_families:
                raise GraphUpdateRefused("kernel edit outside pointwise regions")
            prepared, switch = self._pointwise(new, selected, entries, mapping)
        return prepared, *_publish_generation(
            registry, entries, selected, mapping, switch
        )

    def _dispatch(self, plan, new, selected, entries):
        def check_binding():
            if (
                sys.modules.get(MOE_MODULE) is not self.module
                or selected != serving_operators()
            ):
                raise GraphUpdateRefused("changed dispatch binding")

        if (
            len(selected) != 1
            or selected[0].key != MOE_KEY
            or (plan.kernel_paths and plan.kernel_paths != (MOE_PATH,))
            or any(path != MOE_PATH for path, _ in plan.kernel_families)
        ):
            raise GraphUpdateRefused("mixed or untrusted dispatch edit")
        check_binding()
        update = DispatchUpdate.prepare(
            self.module, self.source, new, entries, kernel_paths=plan.kernel_paths
        )

        def switch(*, reverse):
            check_binding()
            if not reverse:
                update.commit(self.module)
            elif selected[0].fn.__code__ is update.target.code:
                update.restore(self.module)
            else:
                raise GraphUpdateRefused("changed dispatch binding before undo")

        return {MOE_KEY: update.prepared}, switch

    def _pointwise(self, new, selected, entries, mapping):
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

        def switch(*, reverse):
            check(reverse)
            switch_code(
                ((e.op.fn, e.previous, e.target) for e in edits), reverse=reverse
            )

        return {edit.op.key: edit.prepare(entries) for edit in edits}, switch
