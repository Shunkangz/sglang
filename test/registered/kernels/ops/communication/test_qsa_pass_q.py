"""Sharded QSA Pass-Q output against unsharded FP32 attention, including empty stripes."""

import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.layers.attention.qsa.pass_q import QSAPassQ
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-c", runner_config="4-gpu-b200")


def _check_pass_q(rank, world, init_method):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=world, init_method=init_method, device_id=device
    )
    page, heads, dim, ratio = 64, 24, 256, 4
    blocks = world + page // ratio
    ctx = QSAPassQ(
        rank=rank,
        shards=world,
        page_size=page,
        group=dist.group.WORLD,
        max_total_rows=16 * world,
    )
    prefixes = [0, world * page]
    capacity = (world + 1) * page
    slots = torch.arange(2 * capacity, dtype=torch.int32, device=device).view(2, -1)
    # Reuse the same peer slots as the batch shrinks and grows. Each LSE
    # view retains the original capacity as its head stride.
    for step, (count, stored) in enumerate(((8, True), (3, False), (5, True))):
        # Two requests. The cold request has only one nonempty owner.
        # The other selects one block per prefix page plus the causal extension.
        length = count * world
        gen = torch.Generator(device=device).manual_seed(123 + step)
        full = torch.randn(
            (2, 2 * capacity, 2, dim),
            device=device,
            dtype=torch.bfloat16,
            generator=gen,
        )
        new = torch.cat(
            [
                full[:, i * capacity + p : i * capacity + p + length]
                for i, p in enumerate(prefixes)
            ],
            dim=1,
        )
        pool = full.reshape(2, -1, page, 2, dim)[:, rank::world].contiguous()
        if not stored:
            # Fail loudly if any new token is loaded from the pool.
            for i, p in enumerate(prefixes):
                pos = i * capacity + p
                if pos // page % world == rank:
                    pool[:, pos // (page * world), :length].fill_(float("nan"))
        pool = pool.view(2, -1, 2, dim)
        n = 2 * count
        gen.manual_seed(1000 + rank + step * world)
        q = torch.randn(
            (n, heads, dim), device=device, dtype=torch.bfloat16, generator=gen
        )
        positions, requests, selected, expected = [], [], [], []
        for i, p in enumerate(prefixes):
            history = [j + k for j in range(0, p, page) for k in range(ratio)]
            for t in range(rank * count, (rank + 1) * count):
                pos = p + t
                indices = history + list(range(p, pos + 1))
                # The kernel reconstructs the incomplete trailing block from pos.
                selected.append(indices + [-1] * (blocks * ratio - len(indices)))
                k, v = full[:, [i * capacity + j for j in indices]].float().unbind()
                query = q[len(positions)].float().view(2, heads // 2, dim)
                scores = torch.einsum("hgd,shd->hgs", query, k) * dim**-0.5
                ref = torch.einsum("hgs,shd->hgd", scores.softmax(-1), v)
                expected.append(ref.reshape(heads, dim))
                requests.append(i)
                positions.append(pos)

        def ints(values):
            return torch.tensor(values, device=device, dtype=torch.int32)

        # Mimic the gather's remapping into scratch. Poison the unwritten
        # chunk for the two-source path so only k_new/v_new can supply it.
        scratch = full.roll(page, dims=1)
        translated = (slots + page) % (2 * capacity)
        if not stored:
            for i, p in enumerate(prefixes):
                scratch[:, translated[i, p : p + length].long()] = float("nan")
        for use_kv_scratch in (True, False):
            source, table = (scratch, translated) if use_kv_scratch else (pool, slots)
            ctx.begin_forward(
                rows=[n] if use_kv_scratch else [n] * world,
                use_kv_scratch=use_kv_scratch,
                query_positions=ints(positions),
                request_rows=ints(requests),
                seq_lens=ints([p + length for p in prefixes]),
                extend_lens=ints([length, length]),
                block_topk=blocks,
            )
            actual = ctx.attend(
                q,
                ints(selected),
                source[0],
                source[1],
                new[0],
                new[1],
                table,
                scale=dim**-0.5,
                block_topk=blocks,
                compress_ratio=ratio,
                token_topk=ratio * blocks,
                new_tokens_stored=stored,
            ).float()
            ctx.end_forward()
            ref = torch.stack(expected)
            error = (actual - ref).norm() / ref.norm()
            assert torch.isfinite(actual).all() and error < 0.012, (
                step,
                rank,
                use_kv_scratch,
                error,
            )
    dist.barrier()
    dist.destroy_process_group()


class TestQSAPassQ(unittest.TestCase):
    def test_pass_q_output(self):
        world = 4
        if torch.cuda.device_count() < world:
            self.skipTest("needs four peer-connected GPUs")
        with tempfile.TemporaryDirectory(prefix="qsa-pass-q-") as tmp:
            mp.spawn(
                _check_pass_q,
                args=(world, f"file://{tmp}/init"),
                nprocs=world,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
