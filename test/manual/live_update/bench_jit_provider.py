"""Run without arguments in a fresh single-GPU Python 3.12 process.

Real Triton Autotuner, CuTeDSL host and FlashInfer JitSpec. No backend is
skipped. Each case exercises recorded graphs, canaries, eviction, owner GC
pressure, commit and undo using the normal graph registry and graph step.
"""

import gc
import os
import time
from importlib.metadata import version

os.environ["SGLANG_LIVE_UPDATE_CUDA_GRAPH"] = "1"

import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cuda.bindings import driver as cuda

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.jit_provider import (
    JITProvider,
    cutedsl_variant,
    flashinfer_variant,
    triton_variants,
)
from sglang.srt.live_update.cuda_graph.operator_update import OperatorTransaction
from sglang.srt.live_update.cuda_graph.operators import Operator
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import GraphAction
from sglang.srt.live_update.cuda_graph.step import GraphStep
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan
from sglang.srt.live_update.recorder import Stage


@triton.jit
def _baseline(x, dst, n):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(dst + i, -tl.load(x + i, i < n, 0.0), i < n)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 128}, num_warps=2),
        triton.Config({"BLOCK": 512}, num_warps=4),
    ],
    key=["n"],
)
@triton.jit
def _tuned(x, dst, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + i, -tl.load(x + i, i < n, 0.0), i < n)


def stage(x, dst, n):
    _baseline[(triton.cdiv(n, 256),)](x, dst, n)


@cute.kernel
def _cute_neg(x: cute.Tensor, dst: cute.Tensor):
    tx, _, _ = cute.arch.thread_idx()
    bx, row, _ = cute.arch.block_idx()
    col = bx * 256 + tx
    dst[row, col] = -x[row, col]


@cute.jit
def _cute_host(x: cute.Tensor, dst: cute.Tensor, stream: cuda.CUstream):
    _cute_neg(x, dst).launch(
        grid=[x.shape[1] // 256, x.shape[0], 1], block=[256, 1, 1], stream=stream
    )


def absolute(x):
    return x.abs()


def negative(x):
    return x.neg()


def scale(x, weight):
    return x * weight


def rms(x, weight):
    return torch.nn.functional.rms_norm(x, (x.size(1),), weight, eps=1e-6)


def _capture(registry, op):
    graphs = []
    for rows in (1, 7, 32, 128, 7):
        x = torch.randn(rows, 1024, dtype=torch.float16, device="cuda")
        if op.output is not None:
            y = torch.empty_like(x)
            args = (x, y, x.numel())
        elif op.fn is scale:
            args = (x, torch.randn_like(x[0]))
        else:
            args = (x,)
        op.fn(*args)
        g = torch.cuda.CUDAGraph()
        with registry.scope("decode", operators=[op]), torch.cuda.graph(g):
            result = op.fn(*args)
        graphs.append((g, args, y if op.output is not None else result))
    return graphs


def _functions(registry):
    # The old and new Triton stages return exactly the same bytes. Prove
    # the actual graph changed, including at the duplicated layout.
    return tuple(
        tuple(k.func for k in driver.kernel_nodes(e.template))
        for e in registry.entries()
    )


def _check(graphs, reference, tolerance):
    for g, args, y in graphs:
        args[0].uniform_(-1, 1)
        y.fill_(float("nan"))
        g.replay()
        expected = reference(*args) if len(args) != 3 else -args[0]
        atol, rtol = tolerance or (0, 0)
        torch.testing.assert_close(y, expected, atol=atol, rtol=rtol)


def _run(name, op, variants, reference=None, tolerance=None):
    registry = get_registry()
    step = GraphStep()
    level = Level.MODEL_FORWARD
    plan = Plan(
        level=level,
        rerun=(Stage.GRAPHS,),
        functions=(
            FunctionPlan(function=op.key, level=level, stages={Stage.GRAPHS: ()}),
        ),
    )
    graphs = _capture(registry, op)
    original = _functions(registry)
    assert len(original) == len(graphs) and all(original)
    # Fewer entries than specializations: the first two are evicted before
    # commit. The repeated 7-row call must not trigger an extra tune.
    provider = JITProvider(variants, max_entries=2)
    for cycle in range(2):
        start = time.perf_counter()
        prepared = provider.prepare(
            op,
            registry.entries(),
            revision=str(cycle),
            region_reference=reference,
            tolerance=tolerance,
        )
        prepare_ms = (time.perf_counter() - start) * 1e3
        assert prepared.swap.expected_sites == len(graphs)
        selections = list(prepared.launch.selections.values())
        assert len(selections) == 4 and prepared.owners
        if op.fn is stage:
            assert len(prepared.swap.stage_launches) == 4
        else:
            assert len(prepared.swap.verified) == 4
        tx = OperatorTransaction(step, plan, {op.key: prepared})
        assert tx.decision.action in (GraphAction.PATCH, GraphAction.REINSTANTIATE), (
            tx.decision.reasons
        )
        provider.invalidate()
        if op.fn is stage:
            # Only the private test candidate, never the live baseline.
            assert not _tuned.cache
            _tuned.fn.device_caches.clear()
        del prepared
        gc.collect()
        apply_ms = tx.commit().apply_ms
        try:
            if not cycle:
                del tx  # GraphStep's receipt alone must own the installed code.
            gc.collect()
            installed = _functions(registry)
            assert all(old != new for old, new in zip(original, installed, strict=True))
            _check(graphs, reference, tolerance)
        finally:
            if cycle:
                tx.rollback()
                del tx
            else:
                step.undo()
        gc.collect()
        assert _functions(registry) == original
        _check(graphs, op.fn, None)
        assert not step.pending
        print(
            "VERIFIED",
            name,
            "cycle",
            cycle,
            "selected",
            selections,
            "prepare_ms",
            round(prepare_ms, 3),
            "apply_ms",
            round(apply_ms, 3),
            "allocated",
            torch.cuda.memory_allocated(),
            flush=True,
        )
    for graph, _, _ in graphs:
        graph.reset()
    registry.entries()


def main():
    print(
        torch.cuda.get_device_name(),
        torch.__version__,
        triton.__version__,
        version("nvidia-cutlass-dsl"),
        version("flashinfer-python"),
        flush=True,
    )
    _run(
        "triton",
        Operator.from_function(stage, output=1),
        triton_variants(
            "neg", _tuned, lambda args, meta: (triton.cdiv(args[2], meta["BLOCK"]),)
        ),
    )
    _run(
        "cutedsl",
        Operator.from_function(absolute),
        [cutedsl_variant("cute_neg", _cute_host)],
        negative,
    )
    try:
        from flashinfer.jit import gen_norm_module
    except ImportError:
        from flashinfer.jit.norm import gen_norm_module

    _run(
        "flashinfer",
        Operator.from_function(scale),
        [
            flashinfer_variant(
                "rmsnorm",
                gen_norm_module(),
                "rmsnorm",
                arguments=lambda a: (a[2], a[0], a[1], 1e-6, False),
            )
        ],
        rms,
        (1e-3, 3e-3),
    )


if __name__ == "__main__":
    main()
