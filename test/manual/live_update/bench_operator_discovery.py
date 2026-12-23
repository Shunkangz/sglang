"""CUDA discovery -> multi-region update -> peer compensation, no manual sites."""

import argparse
import os
import sys
from types import ModuleType
from unittest.mock import patch

import torch

os.environ["SGLANG_LIVE_UPDATE_CUDA_GRAPH"] = "1"

from sglang.srt.live_update.cuda_graph import rank  # noqa: E402
from sglang.srt.live_update.cuda_graph.operator_discovery import (  # noqa: E402
    DiscoveredModule,
)
from sglang.srt.live_update.cuda_graph.operator_mapping import (  # noqa: E402
    map_operators,
)
from sglang.srt.live_update.cuda_graph.operator_update import (  # noqa: E402
    OperatorTransaction,
)
from sglang.srt.live_update.cuda_graph.registry import (  # noqa: E402
    get_registry,
    registered,
)
from sglang.srt.live_update.cuda_graph.source_update import apply_changes  # noqa: E402
from sglang.srt.live_update.cuda_graph.spec import GraphAction  # noqa: E402
from sglang.srt.live_update.cuda_graph.step import GraphStep  # noqa: E402
from sglang.srt.live_update.plan import (  # noqa: E402
    FileChange,
    FunctionPlan,
    Level,
    Plan,
)
from sglang.srt.live_update.recorder import Stage  # noqa: E402

OLD = """\
def first(x):
    return x.neg().abs()
def second(x, y):
    return x + y
"""
NEW = OLD.replace("x.neg().abs()", "x.neg()").replace("x + y", "(x - y).abs()")
NEXT = NEW.replace("return x.neg()", "gate = x.sigmoid()\n    return gate * x").replace(
    "(x - y).abs()", "(x + y).mul(0.5)"
)


def run(cycles):
    if cycles < 1:
        raise ValueError("--cycles must be positive")
    module = ModuleType("sglang.srt.layers.p1_example")
    module.__file__ = "/pkg/sglang/srt/layers/p1_example.py"
    exec(compile(OLD, module.__file__, "exec", dont_inherit=True), vars(module))
    captures = []
    sys.modules[module.__name__] = module
    try:
        _exercise(module, captures, cycles)
    finally:
        del sys.modules[module.__name__]
        for graph, *_ in captures:
            graph.reset()
        get_registry().entries()


def _exercise(module, captures, cycles):
    alias = module.first
    discovered = DiscoveredModule.scan(module, OLD)
    assert len(discovered.operators) == 2
    step, registry = GraphStep(), get_registry()
    level = Level.MODEL_FORWARD
    plan = Plan(
        level=level,
        rerun=(Stage.GRAPHS,),
        functions=tuple(
            FunctionPlan(function=op.key, level=level, stages={Stage.GRAPHS: ()})
            for op in discovered.operators
        ),
    )

    @registered("decode")
    def capture(x, y):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = module.second(alias(x), y)
        return graph, x, y, out

    for rows in (1, 8, 32):
        x = torch.randn(rows, 1024, device="cuda", dtype=torch.float16)
        y = torch.randn_like(x)
        module.second(alias(x), y)
        captures.append(capture(x, y))

    def check(version):
        for graph, x, y, out in captures:
            x.uniform_(-1, 1)
            y.uniform_(-1, 1)
            if version == OLD:
                expected = x.abs() + y
            elif version == NEW:
                expected = (-x - y).abs()
            else:
                assert version == NEXT
                expected = (x.sigmoid() * x + y) * 0.5
            out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(out, expected)
            assert torch.equal(module.second(alias(x), y), expected)

    def update(old, new):
        change = FileChange(path="srt/layers/p1_example.py", old=old, new=new)
        return apply_changes(step, plan, [change], gather=rank.gather)

    if rank.world_size() > 1:
        apply = step.updater.apply

        def inject(*args, **kwargs):
            if rank.rank_id() == 3:
                raise RuntimeError("rank 3 injection")
            return apply(*args, **kwargs)

        with patch.object(step.updater, "apply", inject):
            try:
                update(OLD, NEW)
            except RuntimeError as exc:
                assert "commit undone on every rank" in str(
                    exc
                ) and "rank 3 injection" in str(exc)
            else:
                raise AssertionError("missing peer compensation")
        assert not step.pending
        check(OLD)
        print("VERIFIED source compensation rank", rank.rank_id(), flush=True)

    a = update(OLD, NEW)
    assert a is not None, step.graph_plan.reasons
    check(NEW)
    b = update(NEW, NEXT)
    assert b is not None, step.graph_plan.reasons
    check(NEXT)
    step.undo(expected=b)
    check(NEW)
    step.undo(expected=a)
    check(OLD)
    assert update(OLD, NEW + "uncovered = 1\n") is None
    assert not step.pending
    check(OLD)
    print(
        "VERIFIED source 2 generations + double undo + refusal",
        rank.rank_id(),
        flush=True,
    )
    baseline = None
    for i in range(cycles):
        mapping = map_operators(discovered.operators, registry.entries())
        assert [len(calls) for calls in mapping.values()] == [3, 3]
        assert sum(len(c.launches) for calls in mapping.values() for c in calls) == 9
        tx = OperatorTransaction.from_discovered(step, plan, discovered, NEW)
        assert tx.decision.action is GraphAction.REINSTANTIATE, tx.decision.reasons
        receipt = tx.commit()
        try:
            check(NEW)
        finally:
            if i % 2:
                step.undo(expected=receipt)
            else:
                tx.rollback()
        check(OLD)
        assert not step.pending
        allocated = torch.cuda.memory_allocated()
        if baseline is None:
            baseline = allocated
    delta = allocated - baseline
    assert delta <= 0, f"live allocations grew by {delta} bytes"
    print("VERIFIED automatic regions", cycles, "cycles, allocated_delta", delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=10)
    distributed = int(os.getenv("WORLD_SIZE", "1")) > 1
    if distributed:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.distributed.init_process_group("gloo")
        assert rank.world_size() == 4
    try:
        run(parser.parse_args().cycles)
    finally:
        if distributed:
            torch.distributed.destroy_process_group()
