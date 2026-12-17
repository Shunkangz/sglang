"""Pass-Q sparse attention for QSA prefill CP on a KV-sharded pool.

BENCH HARNESS PATCH (not for upstream): the pass-Q arm of the Qwen3.8
KV-sharding benchmark, enabled by ``SGLANG_BENCH_KV_SHARD_PASS_Q=1``.

Under zigzag CP every rank holds query rows of every request, and the
page-interleave pool holds the pages of each cached prefix on their owners
only. Pass-KV (the default) all-gathers every prefix one layer ahead. Pass-Q
moves the queries instead, per QSA layer:

- each rank encodes its rows' top-k selection as compressed block ids plus
  the row's query position and request, and all-gathers them with its query
  rows (pass-Q 2/5's symmetric-memory ``PassQCommunicator``);
- every rank resolves every gathered row's selected tokens to those it owns:
  prefix tokens on its pages (read in place from its pool) and new tokens on
  pages of its own (read from the CP-gathered new K/V every rank holds);
- it attends them, returning the partial output and its base-e LSE (the
  selection is already causal, so the stripes need no mask);
- the partials go back to their home ranks, which LSE-merge them.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.distributed.device_communicators.pass_q_comm import (
    PassQCommunicator,
)

# Payload row: compressed block ids, then the query position and request row.
_PAYLOAD_EXTRA = 2
# (BLOCK_N, num_warps, num_stages) of the resolved sparse attention.
_PASS_Q_ATTN_CONFIG = (32, 4, 3)


def pass_q_enabled() -> bool:
    return os.environ.get("SGLANG_BENCH_KV_SHARD_PASS_Q", "0") == "1"


def inplace_enabled() -> bool:
    """The in-place control arm: no pack; the same resolve + attention kernels
    over every selected token of this rank's rows, from the pool or scratch."""
    return os.environ.get("SGLANG_BENCH_QSA_INPLACE", "0") == "1"


def pass_q_transport() -> str:
    return os.environ.get("SGLANG_BENCH_KV_SHARD_PASS_Q_TRANSPORT", "sm")


@triton.jit
def _pass_q_resolve_kernel(
    payload,
    slot_table,
    prefix_lens,
    seq_lens,
    new_base,
    phys,
    counts,
    slot_stride,
    PAYLOAD_WIDTH: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    RANK: tl.constexpr,
    SHARDS: tl.constexpr,
    PAGE: tl.constexpr,
    SINGLE_SOURCE: tl.constexpr,
):
    """Expand one gathered row's selection exactly as
    ``triton_expand_qsa_block_indices`` does and keep the tokens whose page
    this rank owns, compacted to the front of ``phys``: a pool row (>= 0) for
    a prefix token, ``-(new-token row) - 1`` for a new token."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    base = payload + row * PAYLOAD_WIDTH
    query = tl.load(base + BLOCK_TOPK)
    req = tl.load(base + BLOCK_TOPK + 1).to(tl.int64)
    seq = tl.load(seq_lens + req)
    prefix = tl.load(prefix_lens + req)
    first_new = tl.load(new_base + req)

    blocks = tl.load(base + cols // RATIO, mask=cols < TOKEN_TOPK, other=-1)
    token = blocks * RATIO + cols % RATIO
    in_blocks = (cols < TOKEN_TOPK) & (blocks >= 0) & (token < seq)
    visible = query + 1
    tail_start = (visible // RATIO) * RATIO
    tail_offset = cols - TOKEN_TOPK
    tail = tail_start + tail_offset
    in_tail = (
        (tail_offset >= 0)
        & (tail_offset < RATIO - 1)
        & (tail_offset < visible - tail_start)
        & (tail < seq)
    )
    token = tl.where(in_tail, tail, token)
    valid = in_blocks | in_tail

    slot = tl.load(slot_table + req * slot_stride + token, mask=valid, other=0).to(
        tl.int64
    )
    mine = valid & ((slot % (SHARDS * PAGE)) // PAGE == RANK)
    local_row = (slot // (SHARDS * PAGE)) * PAGE + slot % PAGE
    new_row = first_new + token - prefix
    if SINGLE_SOURCE:
        resolved = local_row.to(tl.int32)
    else:
        resolved = tl.where(token < prefix, local_row, -new_row - 1).to(tl.int32)
    mine_i = mine.to(tl.int32)
    position = tl.cumsum(mine_i, 0) - 1
    tl.store(phys + row * WIDTH + position, resolved, mask=mine)
    tl.store(counts + row, tl.sum(mine_i, 0))


@triton.jit
def _pass_q_sparse_attn_kernel(
    q,
    k_pool,
    v_pool,
    k_new,
    v_new,
    out,
    lse,
    phys,
    counts,
    scale,
    sq_m,
    sq_h: tl.constexpr,
    skp_n,
    skp_h: tl.constexpr,
    svp_n,
    svp_h: tl.constexpr,
    skn_n,
    skn_h: tl.constexpr,
    svn_n,
    svn_h: tl.constexpr,
    so_m,
    so_h: tl.constexpr,
    slse_h,
    WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TWO_SOURCES: tl.constexpr,
):
    """``_sparse_gqa_chunk_prefill`` over a resolved token list of
    ``counts[row]`` entries from two sources, also writing the base-e LSE.
    An empty list writes zeros and -inf, which the merge weighs zero."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    count = tl.load(counts + row)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    head_mask = offs_h < GROUP_SIZE
    heads = group * GROUP_SIZE + offs_h
    q_values = tl.load(
        q + row * sq_m + heads[:, None] * sq_h + offs_d[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    kp_base = k_pool + group * skp_h
    vp_base = v_pool + group * svp_h
    kn_base = k_new + group * skn_h
    vn_base = v_new + group * svn_h
    idx_row = phys + row * WIDTH
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    for start in range(0, count, BLOCK_N):
        current = start + offs_n
        valid = current < count
        entry = tl.load(idx_row + current, mask=valid, other=0).to(tl.int64)
        if TWO_SOURCES:
            is_new = entry < 0
            pool_row = tl.where(is_new, 0, entry)
            new_row = tl.where(is_new, -entry - 1, 0)
            from_pool = valid & ~is_new
            from_new = valid & is_new
            keys = tl.load(
                kp_base + pool_row[None, :] * skp_n + offs_d[:, None],
                mask=from_pool[None, :],
                other=0.0,
            ).to(q_values.dtype) + tl.load(
                kn_base + new_row[None, :] * skn_n + offs_d[:, None],
                mask=from_new[None, :],
                other=0.0,
            ).to(q_values.dtype)
            values = tl.load(
                vp_base + pool_row[:, None] * svp_n + offs_d[None, :],
                mask=from_pool[:, None],
                other=0.0,
            ).to(q_values.dtype) + tl.load(
                vn_base + new_row[:, None] * svn_n + offs_d[None, :],
                mask=from_new[:, None],
                other=0.0,
            ).to(q_values.dtype)
        else:
            keys = tl.load(
                kp_base + entry[None, :] * skp_n + offs_d[:, None],
                mask=valid[None, :],
                other=0.0,
            ).to(q_values.dtype)
            values = tl.load(
                vp_base + entry[:, None] * svp_n + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    nonempty = normalizer > 0
    output = tl.where(
        nonempty[:, None],
        accumulator / tl.where(nonempty, normalizer, 1.0)[:, None],
        0.0,
    )
    tl.store(
        out + row * so_m + heads[:, None] * so_h + offs_d[None, :],
        output,
        mask=head_mask[:, None],
    )
    # Scores are in log2 units (q carries log2(e)); FA-style LSE is base e.
    row_lse = tl.where(
        nonempty,
        (max_value + tl.math.log2(tl.where(nonempty, normalizer, 1.0)))
        * 0.6931471805599453,
        -float("inf"),
    )
    tl.store(lse + heads * slse_h + row, row_lse, mask=head_mask)


def pass_q_resolve(
    payload: torch.Tensor,
    slot_table: torch.Tensor,
    prefix_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    new_base: torch.Tensor,
    *,
    rank: int,
    shards: int,
    page_size: int,
    block_topk: int,
    compress_ratio: int,
    token_topk: int,
    single_source: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rows = payload.shape[0]
    width = token_topk + compress_ratio - 1
    phys = torch.empty((rows, width), dtype=torch.int32, device=payload.device)
    counts = torch.empty((rows,), dtype=torch.int32, device=payload.device)
    if rows:
        _pass_q_resolve_kernel[(rows,)](
            payload,
            slot_table,
            prefix_lens,
            seq_lens,
            new_base,
            phys,
            counts,
            slot_table.stride(0),
            PAYLOAD_WIDTH=payload.shape[1],
            BLOCK_TOPK=block_topk,
            RATIO=compress_ratio,
            TOKEN_TOPK=token_topk,
            WIDTH=width,
            BLOCK=triton.next_power_of_2(width),
            RANK=rank,
            SHARDS=shards,
            PAGE=page_size,
            SINGLE_SOURCE=single_source,
            num_warps=8,
        )
    return phys, counts


def pass_q_sparse_attention(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    phys: torch.Tensor,
    counts: torch.Tensor,
    scale: float,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> None:
    """``out [rows, H, D]`` and fp32 ``lse [H, >= rows]`` of every row of
    ``q`` over its resolved tokens. ``k_new is None``: every entry is a row of
    ``k_pool``/``v_pool``."""
    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = k_pool.shape[1]
    group_size = num_q_heads // num_kv_heads
    if rows == 0:
        return
    two_sources = k_new is not None
    if not two_sources:
        k_new, v_new = k_pool, v_pool
    for tensor in (q, k_pool, v_pool, k_new, v_new, out):
        assert tensor.stride(-1) == 1, tensor.stride()
    assert lse.stride(-1) == 1
    # One tile config for every arm: the best common one of a sweep on B200 at
    # B=32 x (128K + 1K) (in-place 8192 rows: 4.48 ms; pass-Q 32768 rows: 4.52 ms;
    # _get_best_config's (16, 1, 2): 6.31 / 5.89 ms).
    block_n, warps, stages = _PASS_Q_ATTN_CONFIG
    _pass_q_sparse_attn_kernel[(rows, num_kv_heads)](
        q,
        k_pool,
        v_pool,
        k_new,
        v_new,
        out,
        lse,
        phys,
        counts,
        scale,
        q.stride(0),
        q.stride(1),
        k_pool.stride(0),
        k_pool.stride(1),
        v_pool.stride(0),
        v_pool.stride(1),
        k_new.stride(0),
        k_new.stride(1),
        v_new.stride(0),
        v_new.stride(1),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        WIDTH=phys.shape[1],
        GROUP_SIZE=group_size,
        BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        TWO_SOURCES=two_sources,
        num_warps=warps,
        num_stages=stages,
    )


def encode_selection(
    indices: torch.Tensor,
    query_positions: torch.Tensor,
    payload: torch.Tensor,
    *,
    compress_ratio: int,
    token_topk: int,
) -> None:
    """Write the compressed block ids of expanded rows ``indices`` into
    ``payload[:, :block_topk]``; its last two columns are filled per forward.

    Expanded rows hold each valid block's tokens at ``4k..4k+3`` and the
    query's own partial block (the tail, at or past ``tail_start``) after
    them, so column ``4k`` is block ``k``'s first token unless it is a tail
    token or padding."""
    first = indices[:, :token_topk:compress_ratio]
    tail_start = (
        torch.div(query_positions + 1, compress_ratio, rounding_mode="floor")
        * compress_ratio
    )
    is_block = (first >= 0) & (first < tail_start[:, None])
    blocks = torch.div(first, compress_ratio, rounding_mode="floor")
    payload[:, : first.shape[1]] = blocks.masked_fill_(~is_block, -1)


class QSAPassQ:
    """Per-backend pass-Q state: the communicators (built at the first pass-Q
    layer, collectively) and the per-forward tables."""

    def __init__(
        self, *, rank: int, shards: int, page_size: int, group, inplace: bool = False
    ):
        self.rank = rank
        self.shards = shards
        self.page_size = page_size
        self.group = group
        # In-place control arm: rank 0 of a one-shard "group", so the resolve
        # keeps every selected token and maps a slot to itself.
        self.inplace = inplace
        self.transport = pass_q_transport()
        self.max_total_rows = int(
            os.environ.get("SGLANG_BENCH_KV_SHARD_PASS_Q_MAX_ROWS", "73728")
        )
        self.gather_stream = None
        self.q_comm: Optional[PassQCommunicator] = None
        self.payload_comm: Optional[PassQCommunicator] = None
        self.forward: Optional[dict] = None

    def ensure_comms(self, *, num_heads: int, head_dim: int, block_topk: int):
        if self.q_comm is not None:
            return
        max_total = self.max_total_rows
        max_home = -(-max_total // self.shards)
        self.q_comm = PassQCommunicator(
            self.group,
            max_total_rows=max_total,
            max_home_rows=max_home,
            num_heads=num_heads,
            head_dim=head_dim,
            v_head_dim=head_dim,
            extra_slots=0,
        )
        if (self.q_comm.rank, self.q_comm.world_size) != (self.rank, self.shards):
            raise RuntimeError("QSA CP ranks and KV shard ownership must agree")
        payload_width = block_topk + _PAYLOAD_EXTRA
        assert payload_width % 2 == 0
        # int32 payload rows travel as bf16 pairs.
        self.payload_comm = PassQCommunicator(
            self.group,
            max_total_rows=max_total,
            max_home_rows=1,
            num_heads=1,
            head_dim=payload_width * 2,
            v_head_dim=1,
            extra_slots=0,
        )

    def begin_forward(
        self,
        *,
        rows: List[int],
        query_positions: torch.Tensor,
        request_rows: torch.Tensor,
        seq_lens: torch.Tensor,
        extend_lens: torch.Tensor,
        block_topk: int,
    ) -> None:
        """Per-forward tables, built on the device without a host sync."""
        n = rows[self.rank]
        device = seq_lens.device
        payload = torch.empty(
            (n, block_topk + _PAYLOAD_EXTRA), dtype=torch.int32, device=device
        )
        payload[:, block_topk] = query_positions[:n]
        payload[:, block_topk + 1] = request_rows[:n]
        extend_lens = extend_lens.to(device=device, dtype=torch.int32)
        seq_lens = seq_lens.to(torch.int32)
        self.forward = dict(
            rows=list(rows),
            payload=payload,
            query_positions=query_positions[:n],
            seq_lens=seq_lens,
            prefix_lens=seq_lens - extend_lens,
            new_base=torch.cumsum(extend_lens, 0, dtype=torch.int32) - extend_lens,
        )

    def end_forward(self) -> None:
        self.forward = None

    def attend(
        self,
        q: torch.Tensor,
        indices: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        slot_table: torch.Tensor,
        *,
        scale: float,
        block_topk: int,
        compress_ratio: int,
        token_topk: int,
        new_tokens_stored: bool = True,
    ) -> torch.Tensor:
        """Attention output of this rank's ``q [rows[rank], H, D]`` rows."""
        fwd = self.forward
        rows = fwd["rows"]
        n = rows[self.rank]
        offset = sum(rows[: self.rank])
        total = sum(rows)
        payload = fwd["payload"]
        encode_selection(
            indices,
            fwd["query_positions"],
            payload,
            compress_ratio=compress_ratio,
            token_topk=token_topk,
        )
        if self.transport == "direct":
            return self._attend_direct(
                q,
                k_pool,
                v_pool,
                None if new_tokens_stored else k_new,
                None if new_tokens_stored else v_new,
                slot_table,
                scale,
                block_topk,
                compress_ratio,
                token_topk,
            )
        q_all = self.q_comm.all_gather_rows(q, rows, transport=self.transport)
        payload_all = (
            self.payload_comm.all_gather_rows(
                payload.view(torch.bfloat16).view(n, 1, -1),
                rows,
                transport=self.transport,
            )
            .view(torch.int32)
            .view(total, -1)
        )
        phys, counts = pass_q_resolve(
            payload_all,
            slot_table,
            fwd["prefix_lens"],
            fwd["seq_lens"],
            fwd["new_base"],
            rank=self.rank,
            shards=self.shards,
            page_size=self.page_size,
            block_topk=block_topk,
            compress_ratio=compress_ratio,
            token_topk=token_topk,
            single_source=new_tokens_stored,
        )
        heads, head_dim = q.shape[1], q.shape[2]
        o_send = q.new_empty((total, heads, head_dim))
        lse_send = torch.empty((heads, total), dtype=torch.float32, device=q.device)
        if new_tokens_stored:
            # This rank's pages of the new tokens are in its pool (owner-filtered
            # write), so every resolved entry is a pool row.
            k_new = v_new = None
        pass_q_sparse_attention(
            q_all, k_pool, v_pool, k_new, v_new, phys, counts, scale, o_send, lse_send
        )
        o_own, lse_own = self.q_comm.local_slot(self.rank, n)
        o_own.copy_(o_send[offset : offset + n])
        lse_own.copy_(lse_send[:, offset : offset + n])
        o_recv, lse_recv = self.q_comm.exchange_partials(
            o_send, lse_send, rows, transport=self.transport
        )
        return self.q_comm.merge(o_recv, lse_recv)

    def _attend_direct(
        self,
        q,
        k_pool,
        v_pool,
        k_new,
        v_new,
        slot_table,
        scale,
        block_topk,
        compress_ratio,
        token_topk,
    ) -> torch.Tensor:
        """Overlap query exchange with local work, then store directly at home."""
        fwd = self.forward
        payload, rows = fwd["payload"], fwd["rows"]
        n = q.shape[0]
        comm = self.q_comm
        assert 0 < n <= comm.max_home_rows and rows == [n] * self.shards
        if self.gather_stream is None:
            self.gather_stream = torch.cuda.Stream(device=q.device)
        main, side = torch.cuda.current_stream(q.device), self.gather_stream

        # Order the CE entry barrier after the previous merge on every rank.
        # Until the gather joins, only the local slot is safe to write.
        side.wait_stream(main)
        with torch.cuda.stream(side):
            queries = comm.all_gather_rows(q, rows, transport="ce")
            selections = (
                self.payload_comm.all_gather_rows(
                    payload.view(torch.bfloat16).view(n, 1, -1), rows, transport="ce"
                )
                .view(torch.int32)
                .view(n * self.shards, -1)
            )

        def partial(query, selection, output, lse):
            phys, counts = pass_q_resolve(
                selection,
                slot_table,
                fwd["prefix_lens"],
                fwd["seq_lens"],
                fwd["new_base"],
                rank=self.rank,
                shards=self.shards,
                page_size=self.page_size,
                block_topk=block_topk,
                compress_ratio=compress_ratio,
                token_topk=token_topk,
                single_source=k_new is None,
            )
            pass_q_sparse_attention(
                query, k_pool, v_pool, k_new, v_new, phys, counts, scale, output, lse
            )

        partial(q, payload, *comm.local_slot(self.rank, n))
        main.wait_stream(side)
        for step in range(1, self.shards):
            home = (self.rank + step) % self.shards
            segment = slice(home * n, (home + 1) * n)
            partial(queries[segment], selections[segment], *comm.direct_slot(home, n))
        return comm.merge_direct(n)

    def attend_local(
        self,
        q: torch.Tensor,
        indices: torch.Tensor,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        slot_table: torch.Tensor,
        *,
        scale: float,
        block_topk: int,
        compress_ratio: int,
        token_topk: int,
        new_tokens_stored: bool = True,
    ) -> torch.Tensor:
        """In-place arm: this rank's rows over all their selected tokens,
        prefix rows read where ``slot_table`` points (pool or scratch)."""
        assert self.inplace and self.shards == 1
        fwd = self.forward
        payload = fwd["payload"]
        encode_selection(
            indices,
            fwd["query_positions"],
            payload,
            compress_ratio=compress_ratio,
            token_topk=token_topk,
        )
        phys, counts = pass_q_resolve(
            payload,
            slot_table,
            fwd["prefix_lens"],
            fwd["seq_lens"],
            fwd["new_base"],
            rank=0,
            shards=1,
            page_size=self.page_size,
            block_topk=block_topk,
            compress_ratio=compress_ratio,
            token_topk=token_topk,
            single_source=new_tokens_stored,
        )
        out = torch.empty_like(q)
        lse = torch.empty(
            (q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device
        )
        if new_tokens_stored:
            # The new tokens were written where slot_table points (pool or scratch).
            k_new = v_new = None
        pass_q_sparse_attention(
            q, k_src, v_src, k_new, v_new, phys, counts, scale, out, lse
        )
        return out


__all__ = [
    "QSAPassQ",
    "encode_selection",
    "inplace_enabled",
    "pass_q_enabled",
    "pass_q_resolve",
    "pass_q_sparse_attention",
]
