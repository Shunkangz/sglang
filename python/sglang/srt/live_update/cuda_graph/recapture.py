"""Destructive decode recapture for the development activation-swap RPC."""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import ModuleType
from typing import Callable

from sglang.srt.live_update.cuda_graph import driver, rank
from sglang.srt.live_update.cuda_graph.spec import (
    GraphRollbackError,
    GraphUpdateRefused,
)
from sglang.srt.model_executor.runner_utils.recapture_warmup import decode_recapture


@dataclass(frozen=True)
class DecodeSwap:
    """Only built-in launchers: undo needs the Python binding, not old graph handles."""

    module: ModuleType
    attr: str
    before: Callable
    after: Callable
    old_func: int
    new_func: int

    def reverse(self):
        return DecodeSwap(
            self.module,
            self.attr,
            self.after,
            self.before,
            self.new_func,
            self.old_func,
        )


def _layout(model, warmup):
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )

    runner = model.decode_cuda_graph_runner
    if (
        model.device != "cuda"
        or model.is_draft_worker
        or model.spec_algorithm.is_speculative()
        or runner is None
        or runner is model.eager_runner
        or not isinstance(runner.backend, FullCudaGraphBackend)
        or runner.compile_bs
        or not runner.capture_bs
    ):
        raise GraphUpdateRefused("requires uncompiled full CUDA decode graphs")
    if (
        model.prefill_cuda_graph_runner is not None
        and model.prefill_cuda_graph_runner is not model.eager_runner
    ):
        raise GraphUpdateRefused("a decode recapture cannot update prefill graphs")
    if warmup < 2:
        hook = getattr(runner.attn_backend, "on_after_cuda_graph_warmup", None)
        if runner.enable_profile_cuda_graph or (
            hook is not None
            and getattr(hook, "__func__", None)
            is not AttentionBackend.on_after_cuda_graph_warmup
        ):
            raise GraphUpdateRefused(
                "profiling or stateful attention requires two warmups"
            )
    return type(runner.backend).__name__, tuple(runner.capture_bs), warmup


def _inventory(registry, swap):
    reasons = registry.unpatchable()
    if reasons:
        raise GraphUpdateRefused("; ".join(reasons))
    entries = registry.entries()
    if not entries or any(e.tag != "decode" for e in entries):
        raise GraphUpdateRefused("requires a decode-only graph registry")
    old = new = 0
    for entry in entries:
        for node in driver.kernel_nodes(entry.template):
            old += node.func == swap.old_func
            new += node.func == swap.new_func
    return len(entries), old, new


def recapture_decode(
    step, model, prepare: Callable[[], DecodeSwap], flush_cache, *, warmup=2
):
    """Vote before entering collective forwards; never undo a released executable."""
    error = layout = None
    try:
        swap = prepare()
        if getattr(swap.module, swap.attr) is not swap.before:
            raise GraphUpdateRefused("the activation binding changed")
        layout = _layout(model, warmup)
        graphs, old, new = _inventory(step.updater.registry, swap)
        if not old or new or swap.old_func == swap.new_func:
            raise GraphUpdateRefused(
                "expected only the source activation in decode graphs"
            )
    except Exception as exc:
        error = f"rank {rank.rank_id()}: {exc}"
    votes = rank.control_gather((layout, error))
    errors = [e for _, e in votes if e]
    if errors or any(other != layout for other, _ in votes):
        raise GraphUpdateRefused("; ".join(errors) or "ranks disagree on decode layout")

    # A rejected preflight must not flush only a subset of the TP workers.
    try:
        if not flush_cache():
            raise GraphUpdateRefused("could not flush caches before decode capture")
    except Exception as exc:
        error = f"rank {rank.rank_id()}: {exc}"
    errors = [e for e in rank.control_gather(error) if e]
    if errors:
        raise GraphUpdateRefused("; ".join(errors))

    # init_decode_cuda_graph releases the previous runner first. From this
    # point even peers that succeeded cannot fall back to their old graphs.
    step.rollback_error = "decode recapture interrupted; restart the engine"
    start = time.perf_counter()
    try:
        setattr(swap.module, swap.attr, swap.after)
        with decode_recapture(model, warmup) as stats:
            model.recapture_decode_cuda_graph()
        elapsed = (time.perf_counter() - start) * 1e3
        if _layout(model, warmup) != layout or _inventory(
            step.updater.registry, swap
        ) != (
            graphs,
            0,
            old,
        ):
            raise RuntimeError("decode graph coverage changed after capture")
    except Exception as exc:
        error = f"rank {rank.rank_id()}: {exc}"
    errors = [e for e in rank.control_gather(error) if e]
    if errors:
        step.rollback_error = (
            "decode recapture failed; restart the engine: " + "; ".join(errors)
        )
        raise GraphRollbackError(step.rollback_error)
    step.rollback_error = None
    return swap, graphs, old, elapsed, stats
