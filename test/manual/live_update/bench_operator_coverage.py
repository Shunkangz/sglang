"""Run without arguments on one CUDA GPU in a fresh process.

Synthetic layouts and inputs; real SGLang JIT, FlashInfer and Triton kernels.
This exercises operator transactions, not a loaded model or service.
"""

import os
import time
from functools import partial
from types import SimpleNamespace

os.environ["SGLANG_LIVE_UPDATE_CUDA_GRAPH"] = "1"

# ruff: noqa: E402
import torch
import torch.nn.functional as F
import triton.language as tl
from flashinfer.norm import rmsnorm

from sglang.kernels.ops.activation.activation import gelu_and_mul, silu_and_mul
from sglang.kernels.ops.attention.fused_qknorm_rope import fused_qk_norm_rope
from sglang.kernels.ops.moe.fused_moe_triton_kernels import fused_moe_kernel
from sglang.srt.live_update.cuda_graph.operator_mapping import (
    map_operators,
    map_triton_source,
)
from sglang.srt.live_update.cuda_graph.operator_update import OperatorTransaction
from sglang.srt.live_update.cuda_graph.operators import TensorRegion
from sglang.srt.live_update.cuda_graph.quantized import (
    prepare_domain_operator,
    prepare_observed_domain,
)
from sglang.srt.live_update.cuda_graph.quantized_domain import (
    InputDomain,
    Routing,
    TensorDomain,
)
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphUpdateRefused,
    KernelCommunication,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan
from sglang.srt.live_update.recorder import Stage

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn
INT8 = torch.int8


def activation(x, *, updated, out=None):
    fn = gelu_and_mul if updated else silu_and_mul
    if out is None:
        return fn(x)
    fn(x, out=out[0])


def activation_math(x, *, updated):
    gate, up = x.float().chunk(2, dim=-1)
    return (F.gelu(gate) if updated else F.silu(gate)) * up


def rms(x, weight, *, updated, out=None):
    result = rmsnorm(
        x,
        weight,
        eps=0.01 if updated else 1e-6,
        out=None if out is None else out[0],
        enable_pdl=False,
    )
    if out is None:
        return result


def rms_math(x, weight, *, updated):
    return F.rms_norm(
        x.float(), (x.size(-1),), weight.float(), 0.01 if updated else 1e-6
    )


def qk_rope(x, qw, kw, positions, *, updated, out=None):
    # The fused operator is in-place. Copy into the declared fresh output,
    # keeping the original input and the V heads intact on every replay.
    dst = x.clone() if out is None else out[0].copy_(x)
    fused_qk_norm_rope(
        dst,
        4,
        2,
        2,
        128,
        1e-6,
        qw,
        kw,
        10000.0,
        not updated,
        positions,
        1.0,
        0.0,
        0.0,
        1.0,
    )
    if out is None:
        return dst


def qk_math(x, qw, kw, positions, *, updated):
    q, k, v = x.float().view(-1, 8, 128).split([4, 2, 2], dim=1)
    freq = 10000.0 ** (-torch.arange(64, device=x.device).float() / 64)
    theta = positions.float()[:, None, None] * freq
    c, s = theta.cos(), theta.sin()

    def rotate(t, w):
        t = F.rms_norm(t, (128,), w.float(), 1e-6)
        if updated:
            a, b = t[..., ::2], t[..., 1::2]
            return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)
        a, b = t.chunk(2, dim=-1)
        return torch.cat((a * c - b * s, a * s + b * c), dim=-1)

    return torch.cat((rotate(q, qw), rotate(k, kw), v), dim=1).flatten(1)


BLOCK = 32


def moe_domain(rows, dtype):
    # Pre-quantized, per-output-channel weights and per-token A8 scales.
    weight = FP8 if dtype == FP8 else INT8
    inputs = (
        TensorDomain((rows, 128), dtype, "dense" if dtype == BF16 else "quantized"),
        TensorDomain((4, 128, 128), weight, "quantized"),
        TensorDomain((4, 128), torch.float32, "scale", scale_for=1),
    )
    if dtype != BF16:
        inputs += (TensorDomain((rows, 1), torch.float32, "scale", scale_for=0),)
    return InputDomain(inputs, Routing(rows, 4, 2, BLOCK))


def moe(a, b, bs, *rest, updated, out=None):
    # Call the same pre-quantized GEMM boundary for all three modes. Do not
    # run a dynamic quantizer (which allocates) inside an out-only launcher.
    weights, ids, experts, padded = rest[-4:]
    scale = None if a.dtype == BF16 else rest[0]
    n, k = b.shape[1:]
    dst = a.new_empty((*weights.shape, n), dtype=BF16) if out is None else out[0]
    grid = (ids.numel() // BLOCK * (n // 64),)
    fused_moe_kernel[grid](
        a,
        None,
        b,
        None,
        None,
        dst,
        scale,
        bs,
        weights,
        ids,
        experts,
        padded,
        None,
        n,
        k,
        ids.numel(),
        weights.numel(),
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(2),
        b.stride(1),
        0,
        0,
        dst.stride(-2),
        dst.stride(-1),
        scale.stride(0) if scale is not None else 0,
        scale.stride(1) if scale is not None else 0,
        bs.stride(0),
        0,
        bs.stride(1),
        0,
        0,
        BLOCK_SIZE_M=BLOCK,
        BLOCK_SIZE_N=64,
        BLOCK_SIZE_K=64,
        GROUP_SIZE_M=1,
        MUL_ROUTED_WEIGHT=updated,
        top_k=weights.size(1),
        compute_type=tl.bfloat16,
        use_fp8_w8a8=a.dtype == FP8,
        use_int8_w8a8=a.dtype == INT8,
        use_int8_w8a16=a.dtype == BF16,
        per_channel_quant=True,
        even_Ks=True,
        c_sorted=False,
        swap_ab=False,
        FUSE_ADD_TO_OUTPUT=False,
        MASK_OUTPUT=False,
        FUSE_SUM_ALL_REDUCE=False,
        ROUTER_TOPK=weights.size(1),
    )
    if out is None:
        return dst


def moe_math(a, b, bs, *rest, updated):
    weights, ids, experts, _ = rest[-4:]
    valid = ids < weights.numel()
    routes = torch.empty(weights.numel(), device=a.device, dtype=torch.long)
    routes[ids[valid].long()] = experts.repeat_interleave(BLOCK)[valid].long()
    x = a.float() if a.dtype == BF16 else a.float() * rest[0]
    w = b.float() * bs.unsqueeze(-1)
    x = x.repeat_interleave(weights.size(1), dim=0)
    y = torch.bmm(w[routes], x.unsqueeze(-1)).view(*weights.shape, -1)
    return y * weights.unsqueeze(-1) if updated else y


def run(name, domain_for, op, oracle):
    registry, step = get_registry(), GraphStep()
    key = f"bench_operator_coverage.py::{name}"
    level = Level.MODEL_FORWARD
    plan = Plan(
        level=level,
        rerun=(Stage.GRAPHS,),
        functions=(FunctionPlan(function=key, level=level, stages={Stage.GRAPHS: ()}),),
    )
    old, new = partial(op, updated=False), partial(op, updated=True)
    binding = SimpleNamespace(eager=old)
    captures, manifest = [], {}

    def forward(*inputs):
        return binding.eager(*inputs)

    boundary = TensorRegion(key, forward)

    def check(updated, phase):
        for graph, args, y in captures:
            (domain,) = manifest[graph]
            fresh = domain.sample("cuda", phase)
            for dst, src in zip(args, fresh, strict=True):
                dst.copy_(src)
            expected = (new if updated else old)(*fresh)
            other = (old if updated else new)(*fresh)
            assert not torch.equal(expected, other), f"{name}: identity edit"
            torch.testing.assert_close(
                expected.float(),
                oracle(*fresh, updated=updated),
                atol=0.002,
                rtol=0.009,
            )
            assert torch.equal(binding.eager(*args), expected)
            y.fill_(float("nan"))
            graph.replay()
            assert torch.equal(y, expected), (name, updated, y.shape)
            for dst, src in zip(args, fresh, strict=True):
                assert torch.equal(dst.view(torch.uint8), src.view(torch.uint8))

    def prepare(expected, launcher):
        return prepare_domain_operator(
            key,
            new,
            launcher,
            registry,
            expected,
            communication=KernelCommunication.LOCAL,
        )

    try:
        for rows in (1, 17, 79):
            domain = domain_for(rows)
            args = domain.sample("cuda", 2)
            with registry.suspended():
                old(*args)
                new(*args)
            graph = torch.cuda.CUDAGraph()
            with (
                registry.scope("decode", operators=(boundary,)),
                torch.cuda.graph(graph),
            ):
                y = forward(*args)
            manifest[graph] = (domain,)
            captures.append((graph, args, y))
        check(False, 3)
        if op is moe:
            entries = registry.entries()
            sources = map_triton_source(fused_moe_kernel.fn, entries)
            observed = map_operators((boundary,), entries)[key]
            assert len(sources) == len(captures)
            assert {(s.template, s.node, s.function, s.launch) for s in sources} == {
                (call.template, *launch)
                for call in observed
                for launch in call.launches
            }
        incomplete = manifest.copy()
        incomplete.popitem()
        try:
            prepare(incomplete, new)
        except GraphUpdateRefused as exc:
            assert "incomplete graph observation" in str(exc), exc
        else:
            raise AssertionError("accepted incomplete graph coverage")
        # A valid ABI and complete inventory alone must not authorize a stale
        # launcher. This deliberately fails on private inputs before commit.
        try:
            prepare(manifest, old)
        except GraphUpdateRefused as exc:
            assert "failed eager out canary" in str(exc), exc
        else:
            raise AssertionError("accepted old semantics for the new reference")
        start = time.perf_counter()
        prepared = prepare_observed_domain(
            boundary,
            new,
            new,
            registry,
            lambda layouts: domain_for(layouts[0][0][0]),
            communication=KernelCommunication.LOCAL,
        )
        prepare_ms = (time.perf_counter() - start) * 1000
        tx = OperatorTransaction(
            step,
            plan,
            {key: prepared},
            activate=lambda: setattr(binding, "eager", new),
            restore=lambda: setattr(binding, "eager", old),
        )
        assert tx.decision.action is GraphAction.REINSTANTIATE, tx.decision.reasons
        receipt = tx.commit()
        try:
            check(True, 3)
            check(True, 6)
        finally:
            tx.rollback()
        check(False, 6)
        assert not step.pending
        print(
            f"VERIFIED synthetic {name}: {len(captures)} graphs, "
            f"{len(prepared.swap.verified)} layouts, prepare_ms={prepare_ms:.2f}, "
            f"apply_ms={receipt.apply_ms:.2f}, eager/update/rollback matched",
            flush=True,
        )
    finally:
        for graph, _, _ in captures:
            graph.reset()
        registry.entries()


@torch.no_grad()
def main():
    run(
        "act_and_mul",
        lambda m: InputDomain((TensorDomain((m, 2048), BF16),)),
        activation,
        activation_math,
    )
    run(
        "rmsnorm",
        lambda m: InputDomain(
            (TensorDomain((m, 1024), BF16), TensorDomain((1024,), BF16))
        ),
        rms,
        rms_math,
    )
    run(
        "qk_norm_rope",
        lambda m: InputDomain(
            (
                TensorDomain((m, 1024), BF16),
                TensorDomain((128,), BF16),
                TensorDomain((128,), BF16),
                TensorDomain((m,), torch.int32, "index", 4096),
            )
        ),
        qk_rope,
        qk_math,
    )
    for name, dtype in (
        ("moe_fp8_w8a8", FP8),
        ("moe_int8_w8a8", INT8),
        ("moe_int8_w8a16", BF16),
    ):
        run(name, partial(moe_domain, dtype=dtype), moe, moe_math)


if __name__ == "__main__":
    main()
