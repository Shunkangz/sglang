"""Per-call latency of the pass-Q transports against NCCL.

Every rank owns the same number of query rows, sized so that each peer receives
``--sizes-kib`` of Q from the all-gather and of partial O from the exchange; the
exchange also moves the fp32 LSE (2 / Dv of the O bytes), the NCCL all-to-all
does not. Times are per call, max over ranks: ``eager`` includes the host launch
cost (calls back to back), ``graph`` replays the calls from a CUDA graph. Calls
reuse their sources, which stay in L2 where they fit, as in serving, where the
QKV GEMM and the attention kernel have just written them.

Usage:
    torchrun --nproc-per-node 8 benchmark/kernels/pass_q/benchmark_pass_q_comm.py
"""

import argparse
import os

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.pass_q_comm import (
    TRANSPORTS,
    PassQCommunicator,
)


def _time_per_call(fn, iters: int, graph: bool) -> float:
    """Microseconds per call of ``fn``, max over ranks."""
    for _ in range(3):
        fn()
    if graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph, stream=stream):
            for _ in range(iters):
                fn()
        cuda_graph.replay()
        run = cuda_graph.replay
    else:
        run = lambda: [fn() for _ in range(iters)]
    torch.cuda.synchronize()
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(5):
        run()
    end.record()
    end.synchronize()
    us = torch.tensor(start.elapsed_time(end) * 1e3 / (5 * iters), device="cuda")
    dist.all_reduce(us, op=dist.ReduceOp.MAX)
    return us.item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument(
        "--sizes-kib", type=int, nargs="+", default=[64, 256, 1024, 4096, 16384, 65536]
    )
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    world, rank = dist.get_world_size(), dist.get_rank()
    heads, dim = args.num_heads, args.head_dim
    row_bytes = heads * dim * 2
    max_rows = max(args.sizes_kib) * 1024 // row_bytes
    comm = PassQCommunicator(
        dist.group.WORLD,
        max_total_rows=world * max_rows,
        max_home_rows=max_rows,
        num_heads=heads,
        head_dim=dim,
        v_head_dim=dim,
    )

    if rank == 0:
        print(f"world={world} H={heads} D={dim}; us per call, max over ranks")
        cols = [f"{c}:{t}" for c in ("ag", "x") for t in (*TRANSPORTS, "nccl")]
        print(f"{'KiB/peer':>9} {'mode':>6} " + " ".join(f"{c:>9}" for c in cols))
    for kib in args.sizes_kib:
        n = kib * 1024 // row_bytes
        rows = [n] * world
        total = n * world
        q = torch.randn(n, heads, dim, device="cuda", dtype=torch.bfloat16)
        o = torch.randn(total, heads, dim, device="cuda", dtype=torch.bfloat16)
        lse = torch.randn(heads, total, device="cuda")
        gathered = torch.empty(total, heads, dim, device="cuda", dtype=torch.bfloat16)
        received = torch.empty_like(o)

        dist.all_gather_into_tensor(gathered, q)
        dist.all_to_all_single(received, o)
        for transport in TRANSPORTS:
            assert torch.equal(comm.all_gather_rows(q, rows, transport), gathered)
            o_recv, _ = comm.exchange_partials(o, lse, rows, transport)
            peers = [p for p in range(world) if p != rank]
            assert torch.equal(
                o_recv[peers], received.view(world, n, heads, dim)[peers]
            )

        fns = {
            f"ag:{t}": (lambda t=t: comm.all_gather_rows(q, rows, t))
            for t in TRANSPORTS
        }
        fns["ag:nccl"] = lambda: dist.all_gather_into_tensor(gathered, q)
        fns.update(
            {
                f"x:{t}": (lambda t=t: comm.exchange_partials(o, lse, rows, t))
                for t in TRANSPORTS
            }
        )
        fns["x:nccl"] = lambda: dist.all_to_all_single(received, o)
        for graph in (False, True):
            times = {
                name: _time_per_call(fn, args.iters, graph) for name, fn in fns.items()
            }
            if rank == 0:
                row = " ".join(f"{times[c]:9.1f}" for c in cols)
                print(f"{kib:>9} {'graph' if graph else 'eager':>6} {row}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
