"""Multi-GPU tests for the pass-Q symmetric-memory transports.

Real NCCL ranks (2 and 4) check, for both transports:

1. ``all_gather_rows`` and ``exchange_partials`` against NCCL's ``all_gather``
   and ``all_to_all_single``, called back to back with changing ``rows``
   (zeros, all-zero, uneven, one big sender) under alternating transports.
   Receive buffers are NaN-poisoned before each call, so a row the call misses
   shows up; the slots the exchange must not write keep a sentinel. Then the
   two collectives on two streams, skewed so that they would consume each
   other's signals if they shared any.
2. The pass-Q attention identity: every rank attends the gathered query rows
   over its stripe of a page-interleaved KV (FA4, non-causal), the partials go
   home, and merged with the home's causal partial over the new tokens they
   equal FA4 over the request's full KV. Covers an empty stripe (-inf LSE), a
   request without prefix, a partial last page and a home without requests.
"""

import itertools
import os
import random
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.device_communicators.pass_q_comm import (
    TRANSPORTS,
    PassQCommunicator,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=90, stage="base-c", runner_config="4-gpu-b200")

_HEADS = 8
_KV_HEADS = 2
_HEAD_DIM = 128
_PAGE_SIZE = 128


def _randn(*shape, seed, dtype=torch.bfloat16):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen).to(device="cuda", dtype=dtype)


def _init(rank, world, init_method):
    os.environ.setdefault("no_proxy", "127.0.0.1,localhost")
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=world,
        device_id=torch.device("cuda", rank),
    )


# =============================================================================
# Transports
# =============================================================================


def _schedule(world, big):
    """``(rows, transport)`` per step; every rows case runs under both transports."""
    rng = random.Random(0)
    sizes = [0, 1, 7, 64, 129, 300]
    cases = [[rng.choice(sizes) for _ in range(world)] for _ in range(12)] + [
        [0] * world,
        [0] * (world - 1) + [1],
        # One big sender (all-gather) or receiver (exchange): the other side
        # has nothing to do and, without the exit sync, would read while tens
        # of MiB are still in flight.
        [big] + [0] * (world - 1),
        [0] * (world - 1) + [big],
    ]
    return [(rows, transport) for rows in cases for transport in TRANSPORTS]


def _check_against_nccl(rows, inputs, results, msg):
    """The collectives' ``results`` on ``inputs`` must equal NCCL's, bit for bit."""
    rank, world = dist.get_rank(), len(rows)
    q, o_send, lse_send = inputs
    n, heads = rows[rank], lse_send.shape[0]
    q_all = [q.new_empty(r, *q.shape[1:]) for r in rows]
    dist.all_gather(q_all, q)
    splits = dict(output_split_sizes=[n] * world, input_split_sizes=list(rows))
    o_recv = o_send.new_empty(world * n, *o_send.shape[1:])
    dist.all_to_all_single(o_recv, o_send, **splits)
    lse_recv = lse_send.new_empty(world * n, heads)
    dist.all_to_all_single(lse_recv, lse_send.t().contiguous(), **splits)

    torch.testing.assert_close(results[0], torch.cat(q_all), atol=0, rtol=0, msg=msg)
    peers = [p for p in range(world) if p != rank]
    for got, expected in zip(results[1:], (o_recv, lse_recv)):
        expected = expected.view(world, n, *expected.shape[1:])
        torch.testing.assert_close(got[peers], expected[peers], atol=0, rtol=0, msg=msg)


def _check_two_streams(comm, rows, inputs, results):
    """The all-gather and the exchange may run on two streams.

    Rank 0 runs the all-gather first and the others the exchange: collectives
    sharing signals would pair up across ranks and return before the peers'
    writes landed.
    """
    rank = dist.get_rank()
    gathered, o_out, lse_out = results
    for ag_transport, x_transport in itertools.product(TRANSPORTS, repeat=2):
        for buf in (comm.q_all, comm.o_recv, comm.lse_recv):
            buf.fill_(float("nan"))
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(streams[0]):
            if rank != 0:
                torch.cuda._sleep(200_000_000)
            gathered.copy_(comm.all_gather_rows(inputs[0], rows, ag_transport))
        with torch.cuda.stream(streams[1]):
            if rank == 0:
                torch.cuda._sleep(200_000_000)
            o_recv, lse_recv = comm.exchange_partials(*inputs[1:], rows, x_transport)
            o_out.copy_(o_recv)
            lse_out.copy_(lse_recv)
        torch.cuda.synchronize()
        msg = f"two streams: all-gather {ag_transport}, exchange {x_transport}"
        _check_against_nccl(rows, inputs, results, msg)


def _run_transports(rank, world, init_method):
    _init(rank, world, init_method)
    big, head_dim, v_head_dim = 32768, 128, 64
    comm = PassQCommunicator(
        dist.group.WORLD,
        max_total_rows=big,
        max_home_rows=big,
        num_heads=_HEADS,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        extra_slots=2,
    )
    schedule = _schedule(world, big)

    def inputs_of(step, rows):
        q = _randn(rows[rank], _HEADS, head_dim, seed=1000 * step + rank)
        o = _randn(sum(rows), _HEADS, v_head_dim, seed=1000 * step + 100 + rank)
        # A column slice of a wider LSE, as FA returns it for a larger launch.
        lse = _randn(
            _HEADS, sum(rows) + 5, seed=1000 * step + 200 + rank, dtype=torch.float32
        )
        return q, o, lse[:, 5:]

    def late(step, collective):
        # Without the entry sync, peers' writes land before the late rank's
        # poisoning and are overwritten.
        if rank == (step + collective) % world:
            torch.cuda._sleep(200_000)

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, dtype=dtype, device="cuda")

    # Preallocated: an allocation between a collective and the read of its
    # result can wait for the peers' writes and hide a missing exit sync.
    def results_of(rows):
        return (
            empty(sum(rows), _HEADS, head_dim),
            empty(world + 2, rows[rank], _HEADS, v_head_dim),
            empty(world + 2, rows[rank], _HEADS, dtype=torch.float32),
        )

    inputs = [inputs_of(step, rows) for step, (rows, _) in enumerate(schedule)]
    results = [results_of(rows) for rows, _ in schedule]
    sentinel = 7.0
    torch.cuda.synchronize()
    dist.barrier()
    # Back to back on the GPU; references are checked afterwards.
    for step, (rows, transport) in enumerate(schedule):
        q, o_send, lse_send = inputs[step]
        gathered, o_out, lse_out = results[step]
        late(step, 0)
        comm.q_all.fill_(float("nan"))
        gathered.copy_(comm.all_gather_rows(q, rows, transport))
        late(step, 1)
        comm.o_recv.fill_(float("nan"))
        comm.lse_recv.fill_(float("nan"))
        for buf in (comm.o_recv, comm.lse_recv):
            buf[rank].fill_(sentinel)
            buf[world:].fill_(sentinel)
        o_recv, lse_recv = comm.exchange_partials(o_send, lse_send, rows, transport)
        assert o_recv.shape == o_out.shape and lse_recv.shape == lse_out.shape
        o_out.copy_(o_recv)
        lse_out.copy_(lse_recv)

    for step, (rows, transport) in enumerate(schedule):
        msg = f"step {step} rows {rows} transport {transport}"
        _check_against_nccl(rows, inputs[step], results[step], msg)
        _, o_recv, lse_recv = results[step]
        untouched = [rank, world, world + 1]
        assert (o_recv[untouched] == sentinel).all(), msg
        assert (lse_recv[untouched] == sentinel).all(), msg

    rows = [64] * world
    _check_two_streams(comm, rows, inputs_of(len(schedule), rows), results_of(rows))
    dist.barrier()
    dist.destroy_process_group()


# =============================================================================
# Pass-Q attention identity (FA4)
# =============================================================================


def _requests(world):
    """(home, prefix_len, new_len) per request, rank-major by home."""
    ps = _PAGE_SIZE
    return [
        (0, 3 * world * ps + 37, 96),  # partial last page
        (0, 0, 33),  # no prefix: every stripe is empty
        (1, ps + 5, 150),  # under one page per rank on 4 ranks: empty stripes
        (world - 1, 2 * world * ps, 1),  # on 4 ranks, home 2 has no requests
    ]


class _PagedPool:
    def __init__(self, num_pages):
        shape = (num_pages, _PAGE_SIZE, _KV_HEADS, _HEAD_DIM)
        self.k = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
        self.v = torch.zeros_like(self.k)
        self._next = 0

    def put(self, k, v):
        """Store token rows in fresh pages; returns their ids in position order."""
        pages = list(range(self._next, self._next + -(-k.shape[0] // _PAGE_SIZE)))
        self._next += len(pages)
        for i, page in enumerate(pages):
            rows = slice(i * _PAGE_SIZE, (i + 1) * _PAGE_SIZE)
            self.k[page, : k[rows].shape[0]] = k[rows]
            self.v[page, : v[rows].shape[0]] = v[rows]
        return pages


def _fa(q, pool, q_lens, page_lists, kv_lens, causal, out=None):
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    width = max(len(pages) for pages in page_lists)
    page_table = [pages + [0] * (width - len(pages)) for pages in page_lists]
    o, lse, *_ = flash_attn_varlen_func(
        q=q,
        k=pool.k,
        v=pool.v,
        cu_seqlens_q=_int32(list(itertools.accumulate(q_lens, initial=0))),
        seqused_k=_int32(kv_lens),
        max_seqlen_q=max(q_lens),
        max_seqlen_k=width * _PAGE_SIZE,
        page_table=_int32(page_table),
        softmax_scale=_HEAD_DIM**-0.5,
        causal=causal,
        return_softmax_lse=True,
        out=out,
    )
    return o, lse  # lse [H, total_q], base e


def _int32(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _run_attention(rank, world, init_method):
    _init(rank, world, init_method)
    reqs = _requests(world)
    rows = [sum(t for h, _, t in reqs if h == r) for r in range(world)]
    comm = PassQCommunicator(
        dist.group.WORLD,
        max_total_rows=sum(rows),
        max_home_rows=max(rows),
        num_heads=_HEADS,
        head_dim=_HEAD_DIM,
        v_head_dim=_HEAD_DIM,
    )
    kv = [
        [_randn(p + t, _KV_HEADS, _HEAD_DIM, seed=10 * j + s) for s in (0, 1)]
        for j, (_, p, t) in enumerate(reqs)
    ]
    qs = [
        _randn(t, _HEADS, _HEAD_DIM, seed=10 * j + 2)
        for j, (_, _, t) in enumerate(reqs)
    ]
    pool = _PagedPool(sum(3 * -(-(p + t) // _PAGE_SIZE) for _, p, t in reqs))

    # This rank's stripe of every prefix: logical page i of request j lives on
    # rank (i + j) % world, read in place in position order.
    stripe_pages, stripe_lens = [], []
    for j, (_, p, _) in enumerate(reqs):
        owned = [
            slice(i, min(i + _PAGE_SIZE, p))
            for i in range(0, p, _PAGE_SIZE)
            if (i // _PAGE_SIZE + j) % world == rank
        ]
        stripe_pages.append(
            sum((pool.put(kv[j][0][s], kv[j][1][s]) for s in owned), [])
        )
        stripe_lens.append(sum(s.stop - s.start for s in owned))
    # The home's new tokens, and its full sequences for the reference.
    mine = [j for j, (h, _, _) in enumerate(reqs) if h == rank]
    new_pages = [pool.put(kv[j][0][reqs[j][1] :], kv[j][1][reqs[j][1] :]) for j in mine]
    full_pages = [pool.put(kv[j][0], kv[j][1]) for j in mine]
    new_lens = [reqs[j][2] for j in mine]

    for transport in TRANSPORTS:
        q_local = torch.cat([qs[j] for j in mine]) if mine else qs[0][:0]
        q_all = comm.all_gather_rows(q_local, rows, transport)
        o_send = torch.empty_like(q_all)
        q_lens = [t for _, _, t in reqs]
        _, lse_send = _fa(
            q_all, pool, q_lens, stripe_pages, stripe_lens, causal=False, out=o_send
        )
        o_recv, lse_recv = comm.exchange_partials(o_send, lse_send, rows, transport)
        if not mine:
            continue
        lo, n = sum(rows[:rank]), rows[rank]
        o_recv[rank].copy_(o_send[lo : lo + n])
        lse_recv[rank].copy_(lse_send[:, lo : lo + n].t())
        _, lse_new = _fa(
            q_local, pool, new_lens, new_pages, new_lens, causal=True, out=o_recv[world]
        )
        lse_recv[world].copy_(lse_new.t())
        merged = comm.merge(o_recv, lse_recv)

        full_lens = [reqs[j][1] + reqs[j][2] for j in mine]
        expected, _ = _fa(q_local, pool, new_lens, full_pages, full_lens, causal=True)
        torch.testing.assert_close(
            merged, expected, atol=1e-2, rtol=1e-2, msg=f"rank {rank} {transport}"
        )
    dist.barrier()
    dist.destroy_process_group()


def _fa4_unsupported():
    from sglang.kernels.ops.attention.flash_attention_v4 import (
        is_flash_attention_v4_available,
    )

    if torch.cuda.get_device_capability()[0] != 10:
        return "FA4 paged attention runs on SM100"
    if not is_flash_attention_v4_available():
        return "FA4 is not installed"
    return None


class TestPassQComm(CustomTestCase):
    def _spawn(self, fn, world):
        if torch.cuda.device_count() < world:
            self.skipTest(f"needs {world} GPUs")
        with tempfile.TemporaryDirectory(prefix="sglang-pass-q-") as tmp:
            mp.spawn(
                fn, args=(world, f"file://{tmp}/rendezvous"), nprocs=world, join=True
            )

    def test_transports_two_gpu(self):
        self._spawn(_run_transports, 2)

    def test_transports_four_gpu(self):
        self._spawn(_run_transports, 4)

    def _attention(self, world):
        reason = _fa4_unsupported()
        if reason:
            self.skipTest(reason)
        self._spawn(_run_attention, world)

    def test_attention_two_gpu(self):
        self._attention(2)

    def test_attention_four_gpu(self):
        self._attention(4)


if __name__ == "__main__":
    unittest.main()
