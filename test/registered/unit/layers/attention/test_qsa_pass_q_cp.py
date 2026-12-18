"""CPU checks for QSA Pass-Q selection packing and per-forward state."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.distributed.device_communicators.pass_q_comm import PassQCommunicator
from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend
from sglang.srt.layers.attention.qsa.pass_q import QSAPassQ, encode_selection
from sglang.srt.layers.attention.qsa.shard_dispatch import ShardDispatch
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_encode_blocks_excludes_tail_and_padding():
    ctx = QSAPassQ(rank=0, shards=2, page_size=64, group=None, max_total_rows=8)
    positions = torch.tensor([2, 9, 15])
    ctx.begin_forward(
        rows=[3, 3],
        query_positions=positions,
        request_rows=torch.tensor([0, 1, 1]),
        seq_lens=torch.tensor([3, 16]),
        extend_lens=torch.tensor([3, 3]),
        block_topk=2,
    )
    indices = torch.tensor(
        [
            [0, 1, 2, -1, -1, -1, -1, -1],
            [4, 5, 6, 7, 8, 9, -1, -1],
            [12, 13, 14, 15, 0, 1, 2, 3],
        ],
        dtype=torch.int32,
    )
    encode_selection(
        indices, positions, ctx.forward.payload, compress_ratio=4, token_topk=8
    )
    assert ctx.forward.payload.tolist() == [
        [-1, -1, 2, 0],
        [1, -1, 9, 1],
        [3, 0, 15, 1],
    ]
    assert ctx.forward.prefix_lens.tolist() == [0, 13]
    assert ctx.forward.new_base.tolist() == [0, 3]
    ctx.end_forward()
    assert ctx.forward is None
    assert ctx.q_comm is None


def test_local_extend_invalidates_owner_plan_for_reused_locations():
    pool = PageInterleaveKVPoolMixin()
    pool._epoch = 3
    pool._shard_extend_active = True
    pool._translate_cache = {"previous": 1}
    pool.shard_rank = 0
    pool.placement = SimpleNamespace(
        local_mask=lambda loc, rank: loc % 2 == rank,
        local_index=lambda loc: loc // 2,
    )
    pool._write_plan_key = None
    loc = torch.tensor([2, 5])
    for epoch, expected in [(4, [0]), (5, [1])]:
        pool.begin_local_shard_extend()
        assert not pool._shard_extend_active
        assert not pool._translate_cache
        assert pool._epoch == epoch
        owned, _ = pool._get_write_plan(loc)
        assert owned.tolist() == expected
        loc.add_(1)


@pytest.mark.parametrize("rows, use_q", [([2, 2], True), ([1, 3], False)])
def test_choose_before_gather_and_clear_on_idle(monkeypatch, rows, use_q):
    impl = QwenSparseAttnBackend()
    impl._kv_shard_pool = Mock()
    impl._kv_shard_pool.translate_loc_to_scratch.side_effect = lambda x: x + 10
    impl._pass_q = QSAPassQ(
        rank=0, shards=2, page_size=64, group=None, max_total_rows=4
    )
    impl._dispatch = ShardDispatch(
        mode="auto",
        min_ratio=32,
        max_rows=4,
        shards=2,
        page_size=64,
        max_prefix_tokens=128,
        chunk_tokens=64,
    )
    meta = SimpleNamespace(
        bs=1,
        per_rank_logical_token=rows,
        per_rank_actual_token=[2, 2],
        total_q_prev_tokens=1,
        total_q_next_tokens=1,
    )
    batch = SimpleNamespace(
        attn_cp_metadata=meta,
        forward_mode=ForwardMode.EXTEND,
        extend_prefix_lens_cpu=[64],
        extend_seq_lens_cpu=[4],
        seq_lens_cpu=[68],
        extend_seq_lens=torch.tensor([4]),
        positions=torch.arange(64, 68),
        req_pool_indices=torch.tensor([0]),
    )
    impl.qsa_profile = SimpleNamespace(block_topk=2)
    metadata = backend.QwenSparseAttnMetadata(
        indexer_metadata=None,
        token_to_batch_idx=torch.zeros(4, dtype=torch.int32),
        sequence_lengths=torch.tensor([68]),
        token_slot_table=torch.arange(68)[None, :],
    )
    impl._metadata_from_forward_batch = Mock(return_value=metadata)
    monkeypatch.setattr(backend, "is_cp_active", lambda batch: True)
    monkeypatch.setattr(backend, "cp_shard_position_ids", lambda x, batch: x[[0, 3]])
    monkeypatch.setattr(backend, "cp_shard_hidden_states", lambda x, batch: x[[0, 3]])
    impl.init_forward_metadata(batch)
    pool = impl._kv_shard_pool
    if use_q:
        pool.begin_shard_extend.assert_not_called()
        pool.translate_loc_to_scratch.assert_not_called()
        pool.begin_local_shard_extend.assert_called_once()
        assert impl._pass_q.forward.query_positions.tolist() == [64, 67]
    else:
        pool.begin_shard_extend.assert_called_once()
        pool.translate_loc_to_scratch.assert_called_once()
        pool.begin_local_shard_extend.assert_not_called()
        assert impl._pass_q.forward.use_kv_scratch
        torch.testing.assert_close(
            impl.forward_metadata.kv_shard_slot_table,
            metadata.token_slot_table.int() + 10,
        )
    assert impl._pass_q.forward.use_kv_scratch == (not use_q)
    # A cold batch must clear the preceding route even without an idle gap.
    batch.extend_prefix_lens_cpu = [0]
    impl.init_forward_metadata(batch)
    assert impl._pass_q.forward is None
    assert pool.begin_shard_extend.call_count == (1 if use_q else 2)
    impl.init_forward_metadata(SimpleNamespace(forward_mode=ForwardMode.IDLE))
    assert impl._pass_q.forward is None
    pool.end_shard_extend.assert_called_once()


def test_direct_views_use_producer_slot_and_keep_lse_stride():
    # CPU stand-ins for the symmetric peer allocations, including one spare slot.
    comm = PassQCommunicator.__new__(PassQCommunicator)
    comm.world_size, comm.rank, comm.max_home_rows = 2, 1, 7
    comm._peer_o_recv = torch.zeros(2, 3, 7, 4, 8)
    comm._peer_lse_recv = torch.zeros(2, 3, 4, 7)
    out, lse = comm.direct_slot(home=0, rows=3)
    out.fill_(1)
    lse.fill_(2)
    assert comm._peer_o_recv[0, 1, :3].eq(1).all()
    assert comm._peer_o_recv.count_nonzero() == out.numel()
    assert comm._peer_lse_recv[0, 1, :, :3].eq(2).all()
    assert comm._peer_lse_recv.count_nonzero() == lse.numel()
    assert lse.stride() == (7, 1)

    comm.o_recv = comm._peer_o_recv[0]
    comm.lse_recv = comm._peer_lse_recv[0]
    comm._handle = Mock()

    def merge(outputs, lses):
        comm._handle.barrier.assert_called_once()
        assert outputs.shape == (2, 3, 4, 8)
        assert lses.shape == (2, 3, 4)
        torch.testing.assert_close(lses[1], lse.T)
        return outputs[1]

    comm.merge = merge
    torch.testing.assert_close(comm.merge_direct(3), out)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
