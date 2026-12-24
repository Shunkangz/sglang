"""Resolve observed Python launchers to exact, rank-local template launches."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from types import FunctionType

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.operator_replay import observed_sites
from sglang.srt.live_update.cuda_graph.operators import (
    Operator,
    TensorRegion,
    dense_layout,
)
from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused, Launch


@dataclass(frozen=True)
class TritonLaunch:
    template: int
    node: int
    function: int
    launch: Launch


def map_triton_source(fn: FunctionType, entries) -> tuple[TritonLaunch, ...]:
    """Index the entire cohort: raw launches may reuse a CUfunction on another graph."""
    if type(fn) is not FunctionType:
        raise GraphUpdateRefused("expected a Triton kernel definition")
    entries = tuple(entries)
    handles, templates = set(), set()
    for entry in entries:
        template = int(entry.template)
        capture = entry.triton
        if not template or template in templates or entry.stale or capture.ambiguous:
            raise GraphUpdateRefused("stale or ambiguous Triton provenance")
        templates.add(template)
        for handle, (ref, code) in capture.sources.items():
            if ref() is fn:
                if fn.__code__ is not code:
                    raise GraphUpdateRefused("changed Triton source generation")
                handles.add(handle)
    if not handles:
        raise GraphUpdateRefused("no captured Triton specialization")
    result = []
    for entry in entries:
        capture = entry.triton
        counts = Counter()
        for k in driver.kernel_nodes(entry.template):
            if k.func not in handles:
                continue
            source = capture.sources.get(k.func)
            owner = capture.owners.get(k.func)
            if (
                source is None
                or source[0]() is not fn
                or owner is None
                or int(owner.function) != k.func
            ):
                raise GraphUpdateRefused("unobserved Triton specialization")
            counts[k.func] += 1
            result.append(
                TritonLaunch(int(entry.template), int(k.node), k.func, k.launch)
            )
        if any(counts[h] != capture.source_counts[h] for h in handles):
            raise GraphUpdateRefused("incomplete Triton launch coverage")
    if not result:
        raise GraphUpdateRefused("missing Triton graph nodes")
    return tuple(result)


@dataclass(frozen=True)
class MappedCall:
    operator: Operator
    template: int
    # Copy values, not CUDA_KERNEL_NODE_PARAMS: SetParams invalidates those.
    launches: tuple[tuple[int, int, Launch], ...]  # node, CUfunction, configuration
    layout: tuple
    nodes: tuple[int, ...]  # entire ordered region, including non-kernel nodes


def map_operators(operators, entries) -> dict[str, tuple[MappedCall, ...]]:
    """Index by observer identity. Recompute on the complete cohort before publication."""
    entries = tuple(entries)
    kernels = {}
    members = {}
    owners = {}
    for entry in entries:
        template = int(entry.template)
        if not template or entry.stale or template in owners:
            raise GraphUpdateRefused("stale or duplicate graph template")
        owners[template] = Counter(int(n) for s in entry.sites for n in s.nodes)

    result = {}
    for op in operators:
        if op.key in result:
            raise GraphUpdateRefused("duplicate source boundary")
        tensor_region = isinstance(op, TensorRegion)
        calls = []
        for entry, site in observed_sites(op, entries):
            template = int(entry.template)
            if template not in kernels:
                kernels[template] = {
                    int(k.node): k for k in driver.kernel_nodes(entry.template)
                }
            nodes = tuple(map(int, site.nodes))
            if not nodes or (op.output is not None and len(nodes) != 1):
                raise GraphUpdateRefused(f"{op.key}: invalid launch count")
            launches = []
            for node in nodes:
                if owners[template][node] != 1:
                    raise GraphUpdateRefused(f"{op.key}: missing or overlapping node")
                kernel = kernels[template].get(node)
                if kernel is not None:
                    launches.append((node, kernel.func, kernel.launch))
                    continue
                # Only tensor regions may span non-kernel nodes in this graph.
                if tensor_region and template not in members:
                    members[template] = set(map(int, driver.nodes(entry.template)))
                if not tensor_region or node not in members[template]:
                    raise GraphUpdateRefused(f"{op.key}: missing node")
            values = (*site.args, *site.kwargs.get("out", ()))
            layout = (
                tuple(t.layout_key() for t in values)
                if tensor_region
                else dense_layout(values, op.output)
            )
            calls.append(MappedCall(op, template, tuple(launches), layout, nodes))
        result[op.key] = tuple(calls)
    return result
