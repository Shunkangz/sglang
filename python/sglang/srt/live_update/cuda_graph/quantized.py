"""Prepare explicitly enrolled, stateless tensor regions with trusted domains."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.capture import _require_local, _same_bytes
from sglang.srt.live_update.cuda_graph.operator_mapping import map_operators
from sglang.srt.live_update.cuda_graph.operator_replay import PreparedOperator
from sglang.srt.live_update.cuda_graph.operators import TensorRegion
from sglang.srt.live_update.cuda_graph.quantized_domain import InputDomain
from sglang.srt.live_update.cuda_graph.region_record import (
    region_signature,
    region_site,
)
from sglang.srt.live_update.cuda_graph.region_swap import verify_region_swap
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    RegionSwap,
)
from sglang.srt.live_update.cuda_graph.triton_capture import observe_launches


def _inventory(key, entries, expected, device):
    """Check the independent call manifest before any private execution."""
    missing = dict(expected)
    signatures, unique = [], {}
    claimed, outside = set(), set()
    for entry in entries:
        domains = missing.pop(entry.graph(), None)
        sites = [s for s in entry.sites if s.op == key]
        if (
            domains is None
            or len(domains) != len(sites)
            or key in entry.record_errors
            or entry.stale
        ):
            raise GraphUpdateRefused(f"{key}: incomplete graph observation")
        kernels = {int(n.node): n.name for n in driver.kernel_nodes(entry.template)}
        seen = set()
        for site, domain in zip(sites, domains, strict=True):
            if (
                not isinstance(domain, InputDomain)
                or not site.region_signature
                or site.schedule_only
                or site.dispatch is not None
                or site.upload
                or site.child_signature
                or set(site.kwargs) != {"out"}
                or tuple((t.shape, t.dtype) for t in site.args) != domain.layout()
            ):
                raise GraphUpdateRefused(f"{key}: unsupported boundary or input domain")
            outputs = site.kwargs["out"]
            for t in (*site.args, *outputs):
                if (
                    t.device_index != device
                    or t.ptr % 16
                    or len(t.stride) != len(t.shape)
                    or any(n <= 0 for n in t.shape)
                    or any(
                        stride != math.prod(t.shape[i + 1 :])
                        for i, stride in enumerate(t.stride)
                    )
                ):
                    raise GraphUpdateRefused(f"{key}: unsupported device or layout")
            sig = region_signature(site.args, outputs)
            if sig != site.region_signature or unique.setdefault(sig, domain) != domain:
                raise GraphUpdateRefused(f"{key}: stale or ambiguous domain")
            signatures.append(sig)
            nodes = {int(n) for n in site.nodes}
            if not nodes.intersection(kernels) or nodes & seen:
                raise GraphUpdateRefused(f"{key}: missing or overlapping kernels")
            seen.update(nodes)
        for node, symbol in kernels.items():
            (claimed if node in seen else outside).add(symbol)
    if missing or not signatures or claimed & outside:
        raise GraphUpdateRefused(f"{key}: missing graph, site or unrecorded launch")
    return signatures, unique


def _warm(key, reference, candidate, sample, signature):
    args = tuple(t.clone() for t in sample)
    result = reference(*args)
    if region_site(key, (), args, result).region_signature != signature:
        raise GraphUpdateRefused(f"{key}: target changed output layout")
    want = result if isinstance(result, tuple) else (result,)
    if not all(_same_bytes(a, b) for a, b in zip(sample, args, strict=True)):
        raise GraphUpdateRefused(f"{key}: eager reference mutated inputs")
    if not all(torch.isfinite(t.float()).all().item() for t in want):
        raise GraphUpdateRefused(f"{key}: non-finite target")
    out = tuple(torch.empty_like(t) for t in want)
    for dst, src in zip(out, want, strict=True):
        dst.reshape(-1).view(torch.uint8).copy_(
            src.reshape(-1).view(torch.uint8).bitwise_not()
        )
    if (
        candidate(*args, out=out) is not None
        or not all(_same_bytes(a, b) for a, b in zip(sample, args, strict=True))
        or not all(_same_bytes(a, b) for a, b in zip(want, out, strict=True))
    ):
        raise GraphUpdateRefused(f"{key}: failed eager out canary")


def prepare_observed_domain(
    op: TensorRegion,
    reference: Callable,
    candidate: Callable,
    registry,
    domain_for: Callable[[tuple], InputDomain],
    *,
    communication: KernelCommunication,
) -> PreparedOperator:
    """Derive the full manifest from observation; only the input ABI is supplied.

    The resolver receives pointer-free input layouts, not graph storage. It must
    reject shapes for which it cannot prove the routing and scale constraints.
    """
    if not isinstance(op, TensorRegion):
        raise GraphUpdateRefused("expected a tracked tensor region")
    _require_local(communication, op.key, op.fn, reference, candidate)
    entries = registry.entries()
    map_operators((op,), entries)
    manifest = {}
    for entry in entries:
        graph = entry.graph()
        if graph is None or graph in manifest:
            raise GraphUpdateRefused("ambiguous graph generation")
        manifest[graph] = tuple(
            domain_for(tuple(t.layout_key() for t in site.args))
            for site in entry.sites
            if site.op == op.key
        )
    return prepare_domain_operator(
        op.key, reference, candidate, registry, manifest, communication=communication
    )


def prepare_domain_operator(
    key: str,
    reference: Callable,
    candidate: Callable,
    registry,
    expected: Mapping[torch.cuda.CUDAGraph, tuple[InputDomain, ...]],
    *,
    communication: KernelCommunication,
) -> PreparedOperator:
    """Verify a local semantic edit at an idle barrier, or refuse for recapture.

    Capture the old function with registry.record_region(key, old, *args).
    Independently declare the ordered domains for *each* graph (including ()).
    The trusted provider owns the shape/scale ABI, all index bounds and the
    target's eager semantics. No data-dependent host dispatch or hidden state.
    `candidate(*args, out=outputs)` must fully write the fresh outputs without
    allocating. This covers that Python boundary only, not a kernel source file.
    """
    _require_local(communication, key, reference, candidate)
    if reasons := registry.unpatchable():
        raise GraphUpdateRefused("; ".join(reasons))
    driver.forget_functions()
    device = torch.cuda.current_device()
    owners = {}

    def pin(jit, compiled, args, kwargs):
        owners[int(compiled.function)] = compiled

    try:
        signatures, unique = _inventory(key, registry.entries(), expected, device)
        with torch.no_grad(), registry.suspended(), observe_launches(pin):
            samples = []
            for signature, domain in unique.items():
                for phase in (1, 8):
                    sample = domain.sample(f"cuda:{device}", phase)
                    _warm(key, reference, candidate, sample, signature)
                    samples.append(sample)
            swap = verify_region_swap(
                RegionSwap(
                    region=key,
                    communication=communication,
                    expected_sites=len(signatures),
                    covered_functions=(key,),
                ),
                reference,
                candidate,
                samples,
            )
    except (ValueError, TypeError, RuntimeError) as exc:
        raise GraphUpdateRefused(f"{key}: {exc}") from exc
    if reason := swap.refusal(signatures):
        raise GraphUpdateRefused(f"{key}: {reason}")
    return PreparedOperator(swap, candidate, owners)
