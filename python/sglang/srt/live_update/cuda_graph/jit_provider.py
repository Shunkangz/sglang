"""Rank-local, dense JIT specializations for OperatorTransaction.

Use only at a drained barrier, with trusted, deterministic local kernels.
Build on private tensors; never retain those tensors or a serving address.
Stages use the exact operator ABI. For returned tensors the last positional
argument to the backend is the destination (the graph ABI is still out=).
"""

from __future__ import annotations

import math
import statistics
from collections import OrderedDict
from dataclasses import dataclass
from itertools import pairwise
from types import MappingProxyType
from typing import Callable, Iterable

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.capture import _require_local
from sglang.srt.live_update.cuda_graph.operator_replay import (
    PreparedOperator,
    _run_stage,
    _scratch,
    observed_sites,
    prepare_operator,
)
from sglang.srt.live_update.cuda_graph.operators import Operator, dense_layout
from sglang.srt.live_update.cuda_graph.recording import _freeze_value, _Unfreezable
from sglang.srt.live_update.cuda_graph.region_swap import _check_region_tensor
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
)

_LOCAL = KernelCommunication.LOCAL


@dataclass(frozen=True)
class JITKernel:
    """Fixed launch, with the actual owners of its CUDA code, not cache keys."""

    launch: Callable
    owners: tuple[object, ...]

    def __post_init__(self):
        if (
            not callable(self.launch)
            or not isinstance(self.owners, tuple)
            or not self.owners
            or any(
                o is None or isinstance(o, (torch.Tensor, int, str, bytes))
                for o in self.owners
            )
        ):
            raise GraphUpdateRefused("expected a preloaded JIT launcher and owners")
        _require_local(_LOCAL, self.launch)


@dataclass(frozen=True)
class JITVariant:
    """build(*scratch) may return None only for an unsupported layout."""

    name: str
    build: Callable[..., JITKernel | None]


def triton_variants(name, kernel, grid, **options) -> tuple[JITVariant, ...]:
    """Expand a pure @jit or @autotune into independently timed configurations.

    grid(flat_args, meta) computes the launch dimensions. Supply any trailing
    kernel arguments as explicit constants in options or triton.Config.
    Never call the Autotuner or rely on its (possibly coarser) mutable key.
    """
    from triton.runtime.autotuner import Autotuner
    from triton.runtime.jit import JITFunction

    configs = (None,)
    if isinstance(kernel, Autotuner):
        if any(
            getattr(kernel, attr, None)
            for attr in (
                "user_defined_pre_hook",
                "user_defined_post_hook",
                "reset_to_zero",
                "restore_value",
                "early_config_prune",
                "perf_model",
            )
        ):
            raise GraphUpdateRefused("unsupported Triton hooks or pruning")
        configs, kernel = tuple(kernel.configs), kernel.fn
    if (
        not isinstance(kernel, JITFunction)
        or not configs
        or getattr(kernel, "pre_run_hooks", ())
    ):
        raise GraphUpdateRefused("expected a pure Triton JIT function")
    _require_local(_LOCAL, kernel.fn)

    def variant(index, config):
        meta = dict(options)
        if config is not None:
            extra = config.all_kwargs()
            if config.pre_hook is not None or meta.keys() & extra.keys():
                raise GraphUpdateRefused("unsupported or conflicting Triton config")
            meta.update(extra)

        def build(*args):
            dims = tuple(grid(args, dict(meta)))
            if not 1 <= len(dims) <= 3 or any(
                type(n) is not int or n <= 0 for n in dims
            ):
                raise GraphUpdateRefused("invalid Triton grid")
            dims += (1,) * (3 - len(dims))
            params = kernel.arg_names
            if len(args) > len(params) or any(
                k not in meta for k in params[len(args) :]
            ):
                raise GraphUpdateRefused("incomplete Triton specialization")
            constants = tuple(meta[k] for k in params[len(args) :])
            compiled = kernel.warmup(*args, grid=dims, **meta)
            if len(compiled.src.signature) != len(params):
                raise GraphUpdateRefused("unsupported compiled Triton ABI")
            # CompiledKernel (Triton >= 3.3) takes all arguments, including
            # constexprs. Bypass both the JIT cache and the tuner during apply.
            invoke = compiled[dims]

            def launch(*values):
                invoke(*values, *constants)

            return JITKernel(launch, (compiled,))

        return JITVariant(name if config is None else f"{name}:{index}", build)

    return tuple(variant(i, c) for i, c in enumerate(configs))


def cutedsl_variant(name, host, *, options="") -> JITVariant:
    """Compile a @cute.jit host taking dense DLPack tensors and a trailing stream."""
    _require_local(_LOCAL, host)

    def arguments(values):
        from cuda.bindings import driver as cuda
        from cutlass.cute.runtime import from_dlpack

        tensors = tuple(from_dlpack(t.detach(), assumed_align=16) for t in values)
        return *tensors, cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def build(*args):
        import cutlass.cute as cute

        if not all(isinstance(t, torch.Tensor) for t in args):
            raise GraphUpdateRefused("CuTeDSL adapter expects tensor arguments")
        compiled = cute.compile(host, *arguments(args), options=options)

        def launch(*values):
            compiled(*arguments(values))

        return JITKernel(launch, (compiled,))

    return JITVariant(name, build)


def flashinfer_variant(name, spec, entry, *, arguments=tuple) -> JITVariant:
    """Load a FlashInfer JitSpec and bind its module export, not a lazy wrapper.

    arguments(flat_args) reorders the tensor slots and supplies fixed scalars
    for that export. Use a distinct JitSpec URI for different source builds.
    """
    _require_local(_LOCAL, entry, arguments)

    def build(*args):
        module = spec.build_and_load()
        invoke = getattr(module, entry)

        def launch(*values):
            invoke(*arguments(values))

        return JITKernel(launch, (module, invoke))

    return JITVariant(name, build)


@dataclass(frozen=True)
class _Choice:
    name: str
    kernel: JITKernel


class _Dispatch:
    """An immutable snapshot independent of cache eviction and subsequent tunes."""

    def __init__(self, output, choices):
        self._output = output
        self._choices = MappingProxyType(dict(choices))
        self.selections = MappingProxyType({k: v.name for k, v in choices.items()})

    def __call__(self, *args, out=None):
        if self._output is None:
            if not isinstance(out, tuple) or len(out) != 1:
                raise GraphUpdateRefused("missing JIT region output")
            args += out
        elif out is not None:
            raise GraphUpdateRefused("unexpected JIT stage output")
        try:
            layout = dense_layout(_freeze_value(args), self._output)
        except _Unfreezable as exc:
            raise GraphUpdateRefused("invalid JIT arguments") from exc
        if layout not in self._choices:
            raise GraphUpdateRefused("unverified JIT specialization")
        return self._choices[layout].kernel.launch(*args)


def _measure(launch, args):
    """Time replays, excluding Python dispatch, JIT and capture setup."""
    graph = torch.cuda.CUDAGraph()
    with get_registry().suspended(), torch.cuda.graph(graph):
        launch(*args)
    graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    events[0].record()
    for end in events[1:]:
        for _ in range(16):
            graph.replay()
        end.record()
    events[-1].synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in pairwise(events))


class JITProvider:
    """A bounded per-rank build cache. Never cache a swap or a graph decision.

    Construct a fresh provider for new backend objects. Change revision for
    any change to source, dependencies, ABI or tuning policy. Eviction drops
    only this cache's references; GraphStep owns committed code through undo.
    """

    def __init__(self, variants: Iterable[JITVariant], *, max_entries=64):
        variants = tuple(variants)
        if not variants or len({v.name for v in variants}) != len(variants):
            raise GraphUpdateRefused("missing or ambiguous JIT variants")
        for variant in variants:
            if not variant.name or not callable(variant.build):
                raise GraphUpdateRefused("invalid JIT variant")
            _require_local(_LOCAL, variant.name, variant.build)
        if type(max_entries) is not int or max_entries < 0:
            raise ValueError("expected a nonnegative JIT cache capacity")
        self._variants = variants
        self._capacity = max_entries
        self._cache = OrderedDict()

    def invalidate(self):
        """Discard all selections without invalidating pending or installed launches."""
        self._cache.clear()
        driver.forget_functions()

    def _tune(self, op, layout, reference, tolerance):
        args = _scratch(layout, 41)
        output = op.output
        if output is None:
            output = len(args) - 1
            want = reference(*(a.clone() for a in args[:-1]))
            if not isinstance(want, torch.Tensor) or (
                want.shape != args[-1].shape
                or want.dtype != args[-1].dtype
                or want.device != args[-1].device
                or want.stride() != args[-1].stride()
            ):
                raise GraphUpdateRefused("JIT reference changed output layout")
        else:
            want = _run_stage(op.fn, args, output, float("nan"))

        best, best_time = None, math.inf
        for variant in self._variants:
            private = tuple(
                a.clone() if isinstance(a, torch.Tensor) else a for a in args
            )
            kernel = variant.build(*private)
            if kernel is None:
                continue
            if not isinstance(kernel, JITKernel):
                raise GraphUpdateRefused(f"{variant.name}: missing JIT kernel owner")
            # A wrong specialization is a contract violation even if it loses
            # the timing race. Never benchmark it repeatedly on poisoned data.
            actual = _run_stage(kernel.launch, args, output, float("nan"))
            try:
                _check_region_tensor(actual, want, variant.name, tolerance)
            except ValueError as exc:
                raise GraphUpdateRefused(str(exc)) from exc
            elapsed = _measure(kernel.launch, private) if len(self._variants) > 1 else 0
            if elapsed < best_time:
                best, best_time = _Choice(variant.name, kernel), elapsed
        if best is None:
            raise GraphUpdateRefused(f"{op.key}: no eligible JIT specialization")
        return best

    def prepare(
        self,
        op: Operator,
        entries,
        *,
        revision: str,
        kernel_paths=(),
        tolerance=None,
        region_reference=None,
    ) -> PreparedOperator:
        """Return a verified operator for ``OperatorTransaction(step, plan, {op.key: p})``."""
        if type(op) is not Operator or not isinstance(revision, str) or not revision:
            raise GraphUpdateRefused("expected a dense operator and a JIT revision")
        if op.output is not None and (
            tolerance is not None or region_reference is not None
        ):
            raise GraphUpdateRefused("JIT stage must preserve exact semantics")
        if tolerance is not None and (
            not isinstance(tolerance, tuple)
            or len(tolerance) != 2
            or not all(
                type(v) in (int, float) and math.isfinite(v) and v >= 0
                for v in tolerance
            )
        ):
            raise GraphUpdateRefused("expected finite nonnegative (atol, rtol)")
        reference = op.fn if region_reference is None else region_reference
        _require_local(_LOCAL, op.key, op.fn, reference)
        entries = tuple(entries)
        layouts = {}
        for _, site in observed_sites(op, entries):
            out = site.kwargs.get("out", ())
            if op.output is None and len(out) != 1:
                raise GraphUpdateRefused("expected one JIT region output")
            args = (*site.args, *out)
            layouts.setdefault(dense_layout(args, op.output), args)

        driver.forget_functions()
        choices = {}
        prefix = (op.key, op.output, op.fn.__code__, revision)
        try:
            with torch.no_grad():
                for layout, args in layouts.items():
                    cached = self._cache.get((prefix, layout))
                    choices[layout] = cached or self._tune(
                        op, args, reference, tolerance
                    )
            # Always verify *this* frozen dispatch on both seeds, including
            # cache hits. The updater also checks every real launch at apply.
            prepared = prepare_operator(
                op,
                _Dispatch(op.output, choices),
                entries,
                kernel_paths=kernel_paths,
                tolerance=tolerance,
                equivalent=True,
                region_reference=region_reference,
            )
        except Exception:
            self.invalidate()
            raise
        for layout, choice in choices.items():
            for owner in choice.kernel.owners:
                prepared.owners["jit", id(owner)] = owner
            if self._capacity:
                key = (prefix, layout)
                self._cache[key] = choice
                self._cache.move_to_end(key)
                if len(self._cache) > self._capacity:
                    self._cache.popitem(last=False)
                    driver.forget_functions()
        return prepared
