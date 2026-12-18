import sys
from dataclasses import replace

import pytest

from sglang.srt.layers.attention.qsa.shard_dispatch import ShardDispatch
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

K = 1024
POLICY = ShardDispatch(
    mode="auto",
    min_ratio=128,
    max_rows=48 * K,
    shards=8,
    page_size=64,
    max_prefix_tokens=8192 * K,
    chunk_tokens=48 * K,
)


@pytest.mark.parametrize(
    "prefix,expected",
    [
        ([0] * 32, "kv"),
        ([64 * K] * 32, "kv"),
        ([128 * K] * 32, "q"),
        ([256 * K] * 32, "q"),
        ([64 * K, 128 * K] * 16, "kv"),
        ([64 * K, 256 * K] * 16, "q"),
        ([0, 256 * K] * 16, "q"),
        ([0, 256 * K - 512] * 16, "kv"),
        ([0, 256 * K - 64] * 16, "q"),
    ],
)
def test_batch_ratio(prefix, expected):
    assert POLICY.choose(prefix, [K] * 32, [4096] * 8) == expected


def test_new_tokens_and_threshold():
    prefix = [128 * K] * 2
    assert POLICY.choose(prefix, [512, 1536], [256] * 8) == "q"
    assert POLICY.choose(prefix, [512, 1552], [258] * 8) == "kv"
    assert replace(POLICY, min_ratio=129).choose(prefix, [K, K], [256] * 8) == "kv"


@pytest.mark.parametrize(
    "rows", [[129] + [128] * 7, [0, 256] + [128] * 6, [], [128] * 7]
)
def test_unbalanced_or_incomplete_rank_metadata(rows):
    for mode in ("auto", "q"):
        assert replace(POLICY, mode=mode).choose([256 * K], [K], rows) == "kv"


def test_scratch_and_communicator_limits():
    # Round per request, including the final incomplete page of each chunk.
    policy = replace(POLICY, max_prefix_tokens=512)
    assert policy.choose([64, 64], [K, K], [256] * 8) == "q"
    assert replace(POLICY, chunk_tokens=128).choose([64, 64], [65, 63], [16] * 8) == "q"
    assert replace(POLICY, max_rows=1023).choose([256 * K], [K], [128] * 8) == "kv"
    for invalid in (replace(policy, mode="kv"), replace(policy, max_rows=1023)):
        with pytest.raises(RuntimeError, match="No safe"):
            invalid.choose([64, 64], [K, K], [256] * 8)


def test_forced_controls_and_alternating_shapes():
    assert replace(POLICY, mode="q").choose([K], [K], [128] * 8) == "q"
    assert replace(POLICY, mode="kv").choose([256 * K], [K], [128] * 8) == "kv"
    assert [POLICY.choose([p * K], [K], [128] * 8) for p in (64, 256, 64)] == [
        "kv",
        "q",
        "kv",
    ]


def test_invalid_config_or_lengths():
    for kw in (
        {"mode": "unknown"},
        {"min_ratio": 0},
        {"max_rows": 0},
        {"page_size": 0},
        {"shards": 0},
    ):
        with pytest.raises(ValueError):
            replace(POLICY, **kw)
    for p, t in (([1], [K]), ([K], [-1]), ([K], []), ([], [])):
        with pytest.raises(ValueError):
            POLICY.choose(p, t, [128] * 8)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
