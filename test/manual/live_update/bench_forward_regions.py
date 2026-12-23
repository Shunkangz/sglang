"""Run without arguments on one GPU with CPython 3.12 and graph-enabled torch."""

import os
import sys
import time
from types import ModuleType
from unittest.mock import patch

import torch

os.environ["SGLANG_LIVE_UPDATE_CUDA_GRAPH"] = "1"

from sglang.srt.live_update.cuda_graph import forward, observer  # noqa: E402
from sglang.srt.live_update.cuda_graph.registry import get_registry  # noqa: E402
from sglang.srt.live_update.cuda_graph.source_update import (  # noqa: E402
    prepare_changes,
)
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    GraphUpdateRefused,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep  # noqa: E402
from sglang.srt.live_update.plan import (  # noqa: E402
    FileChange,
    FunctionPlan,
    Level,
    Plan,
)
from sglang.srt.live_update.recorder import Stage  # noqa: E402

PATH = "srt/speculative/bench_forward_regions.py"
KEYS = tuple(PATH + "::Block." + name for name in ("forward_decode", "forward"))
OLD = """class Block:
    def forward_decode(self, x, residual):
        mid = x.mul(residual).add(x)
        return mid.mul(0.5)

    def forward(self, x, residual):
        value = self.forward_decode(x, residual)
        return value.square().mul(0.5)
"""
NEW = (
    OLD.replace("x.mul(residual).add(x)", "x.addcmul(x, residual)")
    .replace("mid.mul(0.5)", "mid.sigmoid().mul(mid).add(-0.25)")
    .replace("value.square().mul(0.5)", "value.neg()")
)


def block(source, module=None):
    # Fixed benchmark fixtures only. The adapter never runs candidate code.
    namespace = vars(module) if module is not None else {}
    exec(compile(source, observer._ROOT + PATH, "exec"), namespace)
    return namespace["Block"]()


@torch.no_grad()
def run():
    module = ModuleType("sglang." + PATH[:-3].replace("/", "."))
    module.__file__ = observer._ROOT + PATH
    with patch.dict(sys.modules, {module.__name__: module}):
        exercise(block(OLD, module))


def exercise(live):
    registry, step = get_registry(), GraphStep()
    old, new = block(OLD), block(NEW)
    level = Level.MODEL_FORWARD
    plan = Plan(
        level=level,
        rerun=(Stage.GRAPHS,),
        functions=tuple(
            FunctionPlan(function=k, level=level, stages={Stage.GRAPHS: ()})
            for k in KEYS
        ),
    )
    captures = []
    for rows, dtype in ((1, torch.float16), (8, torch.bfloat16), (32, torch.float32)):
        x = torch.randn(rows, 1024, device="cuda", dtype=dtype)
        r = torch.randn_like(x)
        live.forward(x, r)
        new.forward(x, r)
        graph = torch.cuda.CUDAGraph()
        with registry.scope("decode"), torch.cuda.graph(graph):
            out = live.forward(x, r) + live.forward(r, x)
        captures.append((graph, x, r, out))

    def check(model):
        for graph, x, r, out in captures:
            x.uniform_(-1, 1)
            r.uniform_(-1, 1)
            saved = x.clone(), r.clone()
            expected = model.forward(x, r) + model.forward(r, x)
            assert torch.equal(live.forward(x, r) + live.forward(r, x), expected)
            out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(out, expected), (x.dtype, x.shape)
            assert torch.equal(x, saved[0]) and torch.equal(r, saved[1])

    def update(before, after, lengths):
        torch.cuda.synchronize()
        start = time.perf_counter()
        tx = prepare_changes(step, plan, [FileChange(path=PATH, old=before, new=after)])
        mapped = [p.swap for p in tx.prepared.values()]
        assert len(mapped) == 3
        assert all(s.expected_sites == 2 * len(captures) for s in mapped)
        decision = tx.decision
        assert decision.action is GraphAction.REINSTANTIATE, decision.reasons
        prepared = time.perf_counter()
        tx.commit()
        torch.cuda.synchronize()
        end = time.perf_counter()
        for entry in registry.entries():
            for swap, count in zip(mapped, lengths, strict=True):
                sites = [s for s in entry.sites if s.op == swap.region]
                assert len(sites) == 2 and all(len(s.nodes) == count for s in sites)
        print(
            f"nodes/site={lengths} prepare_ms={(prepared - start) * 1000:.2f} "
            f"install_ms={(end - prepared) * 1000:.2f}"
        )

    try:
        check(old)
        for keys, candidate in (
            (KEYS[:1], NEW),
            (KEYS, NEW.replace("mid.sigmoid()", "mid.normal_()")),
            (KEYS, NEW.replace("x.addcmul(x, residual)", "residual.mul(x)")),
        ):
            try:
                forward.source_swaps(keys, OLD, candidate, registry.entries())
            except GraphUpdateRefused:
                continue
            raise AssertionError("unsafe or partial source coverage")
        update(OLD, NEW, (1, 3, 1))
        check(new)
        update(NEW, OLD, (2, 1, 2))
        check(old)
        step.undo()
        check(new)
        step.undo()
        check(old)
        print("VERIFIED forward fusion/split, nested methods, 18 sites, two undos")
    finally:
        while step.pending:
            step.undo()
        for graph, *_ in captures:
            graph.reset()
        registry.entries()


if __name__ == "__main__":
    run()
