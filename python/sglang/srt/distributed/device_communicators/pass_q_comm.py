# SPDX-License-Identifier: Apache-2.0
"""Symmetric-memory transports for pass-Q attention on a sharded KV pool.

Pass-Q attends a request where its KV lives instead of moving the KV: the
request's home rank all-gathers its query rows, every rank attends them over
its local KV stripe, and the partial outputs and LSEs go back to the home,
which merges them.

Query rows are rank-major: rank ``r`` owns ``rows[r]`` rows starting at
``sum(rows[:r])``, and every rank passes the same ``rows``. Both collectives
write straight into the peers' symmetric buffers on the current stream, either
from SMs (``"sm"``: one Triton kernel whose blocks handshake with their peer
before and after writing) or with copy engines (``"ce"``: framed by two
symmetric-memory barriers). The first sync waits until the peer is done reading
the previous call's contents, the second until every write has landed, so the
calls may run back to back with changing ``rows``. The two collectives
synchronize on separate signals, so they may also run on different streams;
the calls of one collective must stay stream-ordered.
"""

import itertools
import math
from typing import Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl
from torch.distributed import ProcessGroup

from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    _get_flat_tid,
    _send_signal,
    _send_signal_release,
    _sync_threads,
    _wait_signal,
    _wait_signal_acquire,
)

TRANSPORTS = ("sm", "ce")

# Elements one SM program moves per loop step, and the cap on programs per peer;
# the best of a sweep on 4x B200 from 1 to 64 MiB per peer.
_BLOCK = 8192
_MAX_BLOCKS_PER_PEER = 32
_NUM_WARPS = 8
# Alignment of each region of the buffer, in bytes.
_ALIGN = 256

# Signal-pad layout in rows of ``world_size`` uint32 slots. Each collective has
# its own barrier channel for the copy-engine transport and its own entry and
# exit groups of ``_MAX_BLOCKS_PER_PEER`` rows for the SM handshakes.
_ALL_GATHER_CE_CHANNEL = 0
_EXCHANGE_CE_CHANNEL = 1
_ALL_GATHER_SIGNALS = 2
_EXCHANGE_SIGNALS = _ALL_GATHER_SIGNALS + 2 * _MAX_BLOCKS_PER_PEER
_NUM_SIGNAL_ROWS = _EXCHANGE_SIGNALS + 2 * _MAX_BLOCKS_PER_PEER


@triton.jit
def _peer_base(peer_ptrs, peer, dtype: tl.constexpr):
    ptr = tl.load(peer_ptrs.to(tl.pointer_type(tl.uint64)) + peer)
    # Buffers are 16-byte aligned (asserted at construction): 128-bit stores.
    return tl.multiple_of(ptr.to(tl.pointer_type(dtype)), 16)


@triton.jit
def _handshake(
    signal_pads,
    peer,
    signal_row,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    RELEASE: tl.constexpr,
):
    """Signal the matching block on ``peer`` and wait for its signal."""
    pads = signal_pads.to(tl.pointer_type(tl.uint64))
    slot = signal_row * WORLD
    send = tl.load(pads + peer).to(tl.pointer_type(tl.uint32)) + slot + RANK
    wait = tl.load(pads + RANK).to(tl.pointer_type(tl.uint32)) + slot + peer
    _sync_threads()
    if _get_flat_tid() == 0:
        if RELEASE:
            _send_signal_release(send)
            _wait_signal_acquire(wait)
        else:
            _send_signal(send)
            _wait_signal(wait)
    _sync_threads()


@triton.jit
def _all_gather_kernel(
    src_ptr,
    peer_ptrs,
    signal_pads,
    numel,
    dst_offset,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    SIGNALS: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Program (peer, block) copies its share of this rank's rows to ``peer``."""
    peer = tl.program_id(0)
    block = tl.program_id(1)
    num_blocks = tl.num_programs(1)
    if peer != RANK:
        _handshake(signal_pads, peer, SIGNALS + block, RANK, WORLD, False)
    dst = _peer_base(peer_ptrs, peer, src_ptr.dtype.element_ty) + dst_offset
    for start in range(block * BLOCK, numel, num_blocks * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        tl.store(dst + offs, tl.load(src_ptr + offs, mask=mask), mask=mask)
    if peer != RANK:
        _handshake(signal_pads, peer, SIGNALS + MAX_BLOCKS + block, RANK, WORLD, True)


@triton.jit(do_not_specialize=["lse_src_stride"])
def _exchange_kernel(
    o_src_ptr,
    lse_src_ptr,
    lse_src_stride,
    peer_ptrs,
    signal_pads,
    row_bounds,
    o_dst_offset,
    lse_dst_offset,
    lse_dst_stride,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    ROW_NUMEL: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    PUSH_O: tl.constexpr,
    SYNC: tl.constexpr,
    SIGNALS: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Program (peer, block) sends its share of ``peer``'s rows to ``peer``.

    ``row_bounds`` holds the ``WORLD + 1`` element offsets of each home's rows
    in ``o_src``. As multiples of ``ROW_NUMEL`` (of 16 for real head sizes),
    they keep Triton's integer specialization to one variant whatever the rows.
    """
    peer = tl.program_id(0)
    if peer != RANK:
        block = tl.program_id(1)
        num_blocks = tl.num_programs(1)
        lo = 0
        hi = 0
        for p in tl.static_range(WORLD):
            lo = tl.where(peer == p, row_bounds[p], lo)
            hi = tl.where(peer == p, row_bounds[p + 1], hi)
        if SYNC:
            _handshake(signal_pads, peer, SIGNALS + block, RANK, WORLD, False)
        if PUSH_O:
            o_dst = _peer_base(peer_ptrs, peer, o_src_ptr.dtype.element_ty)
            o_dst += o_dst_offset
            for start in range(block * BLOCK, hi - lo, num_blocks * BLOCK):
                offs = start + tl.arange(0, BLOCK)
                mask = offs < hi - lo
                x = tl.load(o_src_ptr + lo + offs, mask=mask)
                tl.store(o_dst + offs, x, mask=mask)
        # LSE rows are strided ([H, rows] on both sides) and tiny: SM stores.
        rows = (hi - lo) // ROW_NUMEL
        lse_src = lse_src_ptr + lo // ROW_NUMEL
        lse_dst = _peer_base(peer_ptrs, peer, tl.float32) + lse_dst_offset
        for start in range(block * BLOCK, rows * NUM_HEADS, num_blocks * BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < rows * NUM_HEADS
            head = offs // rows
            row = offs - head * rows
            x = tl.load(lse_src + head * lse_src_stride + row, mask=mask)
            tl.store(lse_dst + head * lse_dst_stride + row, x, mask=mask)
        if SYNC:
            _handshake(
                signal_pads, peer, SIGNALS + MAX_BLOCKS + block, RANK, WORLD, True
            )


def _num_blocks(numel: int) -> int:
    return min(_MAX_BLOCKS_PER_PEER, max(1, triton.cdiv(numel, _BLOCK)))


def _buffer_layout(
    *,
    world_size: int,
    max_total_rows: int,
    max_home_rows: int,
    num_heads: int,
    head_dim: int,
    v_head_dim: int,
    q_dtype: torch.dtype = torch.bfloat16,
    o_dtype: torch.dtype = torch.bfloat16,
    extra_slots: int = 1,
):
    """``(regions, byte offsets, total bytes)`` of the symmetric allocation;
    each region is a ``(shape, dtype)`` of ``q_all``, ``o_recv``, ``lse_recv``."""
    num_slots = world_size + extra_slots
    regions = (
        ((max_total_rows, num_heads, head_dim), q_dtype),
        ((num_slots, max_home_rows, num_heads, v_head_dim), o_dtype),
        ((num_slots, num_heads, max_home_rows), torch.float32),
    )
    offsets, nbytes = [], 0
    for shape, dtype in regions:
        assert math.prod(shape) < 2**31, f"{shape} needs 64-bit indexing"
        offsets.append(nbytes)
        nbytes += triton.cdiv(math.prod(shape) * dtype.itemsize, _ALIGN) * _ALIGN
    return regions, offsets, nbytes


class PassQCommunicator:
    """Pass-Q all-gather of query rows and exchange of partial outputs.

    Owns three regions of one symmetric allocation (a single rendezvous at
    construction, which is collective over ``group``):

    - ``q_all [max_total_rows, H, D]``: the gathered query rows, rank-major.
    - ``o_recv [S, max_home_rows, H, Dv]`` and ``lse_recv [S, H, max_home_rows]``
      (fp32): slot ``p < world_size`` receives rank ``p``'s partial for this
      rank's rows. ``S = world_size + extra_slots``; the extra slots are local
      only, for partials the caller computes itself (e.g. over the new tokens),
      so that one :meth:`merge` sees every partial.
    """

    def __init__(
        self,
        group: ProcessGroup,
        *,
        max_total_rows: int,
        max_home_rows: int,
        num_heads: int,
        head_dim: int,
        v_head_dim: int,
        q_dtype: torch.dtype = torch.bfloat16,
        o_dtype: torch.dtype = torch.bfloat16,
        extra_slots: int = 1,
        device: Optional[torch.device] = None,
    ):
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.max_total_rows = max_total_rows
        self.max_home_rows = max_home_rows
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim
        device = device or torch.device("cuda", torch.cuda.current_device())

        regions, offsets, nbytes = _buffer_layout(
            world_size=self.world_size,
            max_total_rows=max_total_rows,
            max_home_rows=max_home_rows,
            num_heads=num_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            q_dtype=q_dtype,
            o_dtype=o_dtype,
            extra_slots=extra_slots,
        )

        pad_bytes = _NUM_SIGNAL_ROWS * self.world_size * 4
        symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), pad_bytes))
        with torch.inference_mode(False), torch.no_grad():
            buffer = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
        self._handle = symm_mem.rendezvous(buffer, group)
        assert self._handle.rank == self.rank, (
            f"symm_mem handle rank {self._handle.rank} != group rank {self.rank}"
        )
        assert all(ptr % 16 == 0 for ptr in self._handle.buffer_ptrs)

        # Region starts in elements of each region's dtype.
        self._q_offset, self._o_offset, self._lse_offset = (
            offset // dtype.itemsize for offset, (_, dtype) in zip(offsets, regions)
        )
        self.q_all, self.o_recv, self.lse_recv = (
            buffer[offset : offset + math.prod(shape) * dtype.itemsize]
            .view(dtype)
            .view(shape)
            for offset, (shape, dtype) in zip(offsets, regions)
        )
        # Peer views of the receive regions for the copy-engine transport.
        self._peer_q_all = [
            self._handle.get_buffer(p, self.q_all.shape, q_dtype, self._q_offset)
            for p in range(self.world_size)
        ]
        self._peer_o_recv = [
            self._handle.get_buffer(p, self.o_recv.shape, o_dtype, self._o_offset)
            for p in range(self.world_size)
        ]
        self._peer_lse_recv = [
            self._handle.get_buffer(
                p, self.lse_recv.shape, torch.float32, self._lse_offset
            )
            for p in range(self.world_size)
        ]
        # Copy-engine writes walk the peers from rank + 1, so that ranks start
        # on different destinations.
        self._peers = [
            (self.rank + i) % self.world_size for i in range(1, self.world_size)
        ]

    @staticmethod
    def buffer_bytes(*, world_size: int, **sizes) -> int:
        """Bytes of the symmetric allocation that a communicator constructed
        with the keyword arguments ``sizes`` over ``world_size`` ranks makes."""
        return _buffer_layout(world_size=world_size, **sizes)[2]

    def local_slot(self, slot: int, rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """``[rows, H, Dv]`` and fp32 ``[H, rows]`` views of receive slot
        ``slot``, for a partial the caller computes itself: slot ``rank`` or an
        extra slot. The LSE view has FlashAttention's varlen layout."""
        return self.o_recv[slot, :rows], self.lse_recv[slot, :, :rows]

    def direct_slot(self, home: int, rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Views to write this rank's partial directly at its query home.

        All ranks must complete an entry barrier after the previous merge
        before writing peer slots. The CE query gather provides this barrier.
        """
        assert 0 <= home < self.world_size
        assert 0 < rows <= self.max_home_rows
        return (
            self._peer_o_recv[home][self.rank, :rows],
            self._peer_lse_recv[home][self.rank, :, :rows],
        )

    def merge_direct(self, rows: int) -> torch.Tensor:
        """Wait for all peer stores, then combine one slot per producer."""
        assert 0 < rows <= self.max_home_rows
        self._handle.barrier(channel=_EXCHANGE_CE_CHANNEL)
        return self.merge(
            self.o_recv[: self.world_size, :rows],
            self.lse_recv[: self.world_size, :, :rows].transpose(1, 2),
        )

    def all_gather_rows(
        self, q_local: torch.Tensor, rows: Sequence[int], transport: str = "sm"
    ) -> torch.Tensor:
        """Gather every rank's query rows, rank-major.

        ``q_local`` is this rank's ``[rows[rank], H, D]`` block. Returns a
        ``[sum(rows), H, D]`` view of ``q_all``, valid until the next call.
        """
        total = self._check_rows(rows, transport)
        assert total <= self.max_total_rows, f"{total=} > {self.max_total_rows=}"
        offset = sum(rows[: self.rank])
        n = rows[self.rank]
        assert q_local.shape == (n, self.num_heads, self.head_dim), q_local.shape
        assert q_local.dtype == self.q_all.dtype and q_local.is_contiguous()
        if total == 0:
            return self.q_all[:0]

        if transport == "sm":
            row_numel = self.num_heads * self.head_dim
            _all_gather_kernel[(self.world_size, _num_blocks(max(rows) * row_numel))](
                q_local,
                self._handle.buffer_ptrs_dev,
                self._handle.signal_pad_ptrs_dev,
                n * row_numel,
                self._q_offset + offset * row_numel,
                RANK=self.rank,
                WORLD=self.world_size,
                SIGNALS=_ALL_GATHER_SIGNALS,
                MAX_BLOCKS=_MAX_BLOCKS_PER_PEER,
                BLOCK=_BLOCK,
                num_warps=_NUM_WARPS,
            )
        else:
            self._handle.barrier(channel=_ALL_GATHER_CE_CHANNEL)
            if n:
                for p in self._peers + [self.rank]:
                    self._peer_q_all[p][offset : offset + n].copy_(q_local)
            self._handle.barrier(channel=_ALL_GATHER_CE_CHANNEL)
        return self.q_all[:total]

    def exchange_partials(
        self,
        o_send: torch.Tensor,
        lse_send: torch.Tensor,
        rows: Sequence[int],
        transport: str = "sm",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Send each home the partial outputs and LSEs of its rows.

        ``o_send`` is ``[sum(rows), H, Dv]`` in row space, ``lse_send`` the fp32
        ``[H, >= sum(rows)]`` LSE in FA's varlen layout (a column slice is fine).
        This rank's rows for home ``h`` land in ``h``'s slot ``rank``.

        Returns views of this rank's receive slots, ``[S, rows[rank], H, Dv]``
        and ``[S, rows[rank], H]``, laid out for :meth:`merge`. The exchange
        leaves slot ``rank`` and the extra slots alone: the caller fills them
        before merging.
        """
        total = self._check_rows(rows, transport)
        n = rows[self.rank]
        heads, row_numel = self.num_heads, self.num_heads * self.v_head_dim
        assert max(rows) <= self.max_home_rows, f"{rows=} > {self.max_home_rows=}"
        assert o_send.shape == (total, heads, self.v_head_dim), o_send.shape
        assert o_send.dtype == self.o_recv.dtype and o_send.is_contiguous()
        assert lse_send.dtype == torch.float32 and lse_send.stride(-1) == 1
        assert lse_send.shape[0] == heads and lse_send.shape[1] >= total
        o_recv = self.o_recv[:, :n]
        lse_recv = self.lse_recv[:, :, :n].transpose(1, 2)
        if total == 0:
            return o_recv, lse_recv

        bounds = list(itertools.accumulate(rows, initial=0))
        sm = transport == "sm"
        if sm:
            # Every rank must launch the same grid: block (h, c) here handshakes
            # with block (rank, c) on home h.
            num_blocks = _num_blocks(max(rows) * row_numel)
        else:
            self._handle.barrier(channel=_EXCHANGE_CE_CHANNEL)
            num_blocks = _num_blocks(max(rows) * heads)
        _exchange_kernel[(self.world_size, num_blocks)](
            o_send,
            lse_send,
            lse_send.stride(0),
            self._handle.buffer_ptrs_dev,
            self._handle.signal_pad_ptrs_dev,
            tuple(b * row_numel for b in bounds),
            self._o_offset + self.rank * self.max_home_rows * row_numel,
            self._lse_offset + self.rank * heads * self.max_home_rows,
            self.max_home_rows,
            RANK=self.rank,
            WORLD=self.world_size,
            ROW_NUMEL=row_numel,
            NUM_HEADS=heads,
            PUSH_O=sm,
            SYNC=sm,
            SIGNALS=_EXCHANGE_SIGNALS,
            MAX_BLOCKS=_MAX_BLOCKS_PER_PEER,
            BLOCK=_BLOCK,
            num_warps=_NUM_WARPS,
        )
        if not sm:
            for p in self._peers:
                if rows[p]:
                    dst = self._peer_o_recv[p][self.rank, : rows[p]]
                    dst.copy_(o_send[bounds[p] : bounds[p + 1]])
            self._handle.barrier(channel=_EXCHANGE_CE_CHANNEL)
        return o_recv, lse_recv

    def merge(
        self,
        o_recv: torch.Tensor,
        lse_recv: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """LSE-merge every slot's partial into ``[rows, H, Dv]`` (``out`` if given).

        The LSEs are base e, as FlashAttention returns them. A partial whose
        LSE is -inf, such as an empty stripe (FA writes zeros and -inf for
        one), gets zero weight.
        """
        return dcp_lse_combine_triton(o_recv, lse_recv, out=out)[0]

    def _check_rows(self, rows: Sequence[int], transport: str) -> int:
        if transport not in TRANSPORTS:
            raise ValueError(f"Unknown pass-Q transport {transport!r}")
        assert len(rows) == self.world_size and min(rows) >= 0, rows
        return sum(rows)
