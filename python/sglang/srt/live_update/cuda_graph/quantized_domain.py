"""Explicit, pointer-free domains for local operator probes.

The provider, not dtype inference, specifies the semantics of each argument.
Only construct samples from audited shapes and bounds, never graph contents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class Routing:
    """Balanced top-k assignments, with one expert per padded row block."""

    tokens: int
    experts: int
    top_k: int
    block: int

    def __post_init__(self):
        if (
            any(
                type(n) is not int or n <= 0
                for n in (self.tokens, self.experts, self.top_k, self.block)
            )
            or self.top_k > self.experts
            or self.experts >= 2**31
            or self.padded >= 2**31
        ):
            raise ValueError("invalid int32 routing domain")

    @property
    def padded(self):
        full, extra = divmod(self.tokens * self.top_k, self.experts)
        block = self.block
        return (
            extra * ((full + block) // block)
            + (self.experts - extra) * ((full + block - 1) // block)
        ) * block

    def indices(self, phase):
        """Return every flattened token/choice once; only `valid` is padding."""
        valid = self.tokens * self.top_k
        ids, experts = [], []
        for first in range(min(valid, self.experts)):
            rows = range(first, valid, self.experts)
            # Vary the permutation too, while keeping every block homogeneous.
            ids.extend(reversed(rows) if phase % 2 else rows)
            ids.extend([valid] * (-len(rows) % self.block))
            blocks = (len(rows) + self.block - 1) // self.block
            experts.extend([(first + phase) % self.experts] * blocks)
        return ids, experts

    def layout(self):
        import torch

        return (
            ((self.tokens, self.top_k), torch.float32),
            ((self.padded,), torch.int32),
            ((self.padded // self.block,), torch.int32),
            ((1,), torch.int32),
        )

    def sample(self, device, phase):
        import torch

        ids, experts = self.indices(phase)
        slots = torch.arange(self.tokens * self.top_k, device=device)
        weights = (1 + (slots + phase) % 11).float().view(self.tokens, self.top_k)
        weights = weights / weights.sum(dim=1, keepdim=True)
        return (
            weights,
            torch.tensor(ids, device=device, dtype=torch.int32),
            torch.tensor(experts, device=device, dtype=torch.int32),
            torch.tensor([len(ids)], device=device, dtype=torch.int32),
        )


@dataclass(frozen=True)
class TensorDomain:
    shape: tuple[int, ...]
    dtype: torch.dtype
    role: str = "dense"
    # Exclusive upper bound; required for indices, forbidden otherwise.
    limit: int | None = None
    # Positional argument dequantized with this per-row/channel scale.
    scale_for: int | None = None

    def __post_init__(self):
        import torch

        floating = (torch.float16, torch.bfloat16, torch.float32)
        allowed = {
            "dense": floating,
            "scale": floating,
            "quantized": (torch.int8, torch.float8_e4m3fn),
            "index": (torch.int32, torch.int64),
        }
        if (
            not self.shape
            or any(type(n) is not int or n <= 0 for n in self.shape)
            or self.dtype not in allowed.get(self.role, ())
        ):
            raise ValueError("unsupported tensor domain")
        if self.role == "index":
            if (
                type(self.limit) is not int
                or not 0 < self.limit <= torch.iinfo(self.dtype).max
            ):
                raise ValueError("missing or invalid index bound")
        elif self.limit is not None:
            raise ValueError("only indices accept a bound")
        if self.role == "scale":
            if type(self.scale_for) is not int or self.scale_for < 0:
                raise ValueError("scale requires an input slot")
        elif self.scale_for is not None:
            raise ValueError("only scales accept a target slot")

    def sample(self, device, phase):
        import torch

        i = torch.arange(math.prod(self.shape), device=device).reshape(self.shape)
        if self.role == "index":
            values = (i + phase) % self.limit
        elif self.role == "scale":
            values = (1 + (i + phase) % 5).float() / 128
        elif self.role == "quantized":
            # Exact finite codes in both signed INT8 and E4M3, not arbitrary bytes.
            values = ((i * 13 + phase) % 31 - 15).float()
        else:
            values = ((i * 37 + phase) % 127 - 63).float() / 64
        return values.to(self.dtype)


@dataclass(frozen=True)
class InputDomain:
    """Optional routed suffix: weights, sorted IDs, block experts, padded count."""

    inputs: tuple[TensorDomain, ...]
    routing: Routing | None = None

    def __post_init__(self):
        if not self.inputs:
            raise ValueError("empty input domain")
        unscaled = {i for i, t in enumerate(self.inputs) if t.role == "quantized"}
        for t in self.inputs:
            if t.role != "scale":
                continue
            if t.scale_for not in unscaled:
                raise ValueError("unknown or duplicate scale target")
            rows = self.inputs[t.scale_for].shape[:-1]
            if t.shape not in (rows, (*rows, 1)):
                raise ValueError("scale does not match quantized rows")
            unscaled.remove(t.scale_for)
        if unscaled:
            raise ValueError("quantized inputs require explicit scales")
        if self.routing and (
            len(self.inputs) < 2
            or self.inputs[0].shape[0] != self.routing.tokens
            or self.inputs[1].shape[0] != self.routing.experts
        ):
            raise ValueError("routing does not match token and expert axes")

    def layout(self):
        suffix = self.routing.layout() if self.routing else ()
        return tuple((t.shape, t.dtype) for t in self.inputs) + suffix

    def sample(self, device, phase):
        suffix = self.routing.sample(device, phase) if self.routing else ()
        return (
            tuple(t.sample(device, phase + 7 * i) for i, t in enumerate(self.inputs))
            + suffix
        )
