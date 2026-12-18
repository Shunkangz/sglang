"""One QSA transfer decision per sharded CP extend, before any collective."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ShardDispatch:
    """All inputs must be CPU values mirrored across the shard group.

    Keep the existing KV scratch reservation on admission. The threshold
    compares the actual padded gather span with the number of new queries.
    Equal-length prefixes and equal extension lengths are not required.
    """

    mode: str
    min_ratio: int
    max_rows: int
    shards: int
    page_size: int
    max_prefix_tokens: int
    chunk_tokens: int

    def __post_init__(self):
        if self.mode not in ("auto", "kv", "q"):
            raise ValueError("SGLANG_QSA_KV_SHARD_DISPATCH must be off, auto, kv or q")
        if self.shards < 1 or self.page_size < 1:
            raise ValueError("QSA shard count and page size must be positive")
        if self.min_ratio < 1 or self.max_rows < 1:
            raise ValueError("QSA pass-Q ratio and row capacity must be positive")

    def choose(
        self, prefixes: Sequence[int], extensions: Sequence[int], rows: Sequence[int]
    ) -> str:
        if len(prefixes) != len(extensions) or len(prefixes) == 0:
            raise ValueError("Expected one prefix and extension per request")
        page = self.page_size
        stripe = page * self.shards
        gather = chunk = total = 0
        for p, t in zip(prefixes, extensions):
            p, t = int(p), int(t)
            if p < 0 or p % page or t < 0:
                raise ValueError("Invalid QSA lengths or unaligned cached prefix")
            gather += -(-p // stripe) * stripe
            chunk += -(-t // page) * page
            total += t

        # Use real rank lengths, never the equalized CP padding. Positive,
        # equal rows plus the total bound also guarantee the home-slot bound.
        direct_ok = (
            gather > 0
            and 0 < total <= self.max_rows
            and len(rows) == self.shards
            and all(int(n) * self.shards == total for n in rows)
        )
        kv_ok = gather <= self.max_prefix_tokens and chunk <= self.chunk_tokens
        if direct_ok and (
            self.mode == "q"
            or (self.mode == "auto" and (not kv_ok or gather >= self.min_ratio * total))
        ):
            return "q"
        if not kv_ok:
            raise RuntimeError(
                "No safe QSA route within the KV scratch and pass-Q limits"
            )
        return "kv"
