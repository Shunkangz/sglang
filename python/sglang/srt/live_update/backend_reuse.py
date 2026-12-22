"""Prove that a factory edit preserves this rank's CUDA attention backend.

Never call a candidate constructor on a live runner. A different dispatch,
allocator, workspace or backend class still needs a new graph generation.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass

from sglang.srt.live_update.plan import Level
from sglang.srt.live_update.recorder import Stage

FACTORY = "srt/model_executor/model_runner_components/attention_backend_setup.py"
_BUILD = "build_attention_backends"
_DEVICE = ast.dump(ast.parse("model_runner.device", mode="eval").body)


def _device_guard(node):
    """Evaluate only built-in string comparisons on a known CUDA runner."""
    if (
        not isinstance(node, ast.Compare)
        or len(node.ops) != 1
        or ast.dump(node.left) != _DEVICE
    ):
        return node
    op, other = node.ops[0], node.comparators[0]
    if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(other, ast.Constant):
        if type(other.value) is str:
            return ast.Constant((other.value == "cuda") == isinstance(op, ast.Eq))
    if isinstance(op, (ast.In, ast.NotIn)) and isinstance(other, ast.Tuple):
        if all(
            isinstance(x, ast.Constant) and type(x.value) is str for x in other.elts
        ):
            hit = any(x.value == "cuda" for x in other.elts)
            return ast.Constant(hit == isinstance(op, ast.In))
    return node


def _cuda_factory(source):
    tree = ast.parse(source)
    matches = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == _BUILD
    ]
    if len(matches) != 1 or matches[0].decorator_list:
        return None
    fn = matches[0]
    # Only discard a single-store, never-read local literal. Do not change
    # argument bindings, closure cells, names used via reflection or imports.
    used = Counter(n.id for n in ast.walk(fn) if isinstance(n, ast.Name))
    bound = {n.arg for n in ast.walk(fn) if isinstance(n, ast.arg)}
    for n in ast.walk(fn):
        if isinstance(n, (ast.Nonlocal, ast.Global, ast.Yield, ast.YieldFrom)):
            return None
        if isinstance(n, ast.Name) and n.id in {
            "locals",
            "vars",
            "exec",
            "eval",
            "dir",
            "super",
        }:
            return None
        if isinstance(n, ast.alias):
            bound.add(n.asname or n.name.partition(".")[0])
    if used["model_runner"] == 0 or any(
        isinstance(n, ast.Name)
        and n.id == "model_runner"
        and not isinstance(n.ctx, ast.Load)
        for n in ast.walk(fn)
    ):
        return None
    kept = []
    for stmt in fn.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id not in bound
            and used[stmt.targets[0].id] == 1
            and isinstance(stmt.value, ast.Constant)
            and type(stmt.value.value) in (int, bool, str, type(None))
        ):
            continue
        if isinstance(stmt, ast.If):
            stmt.test = _device_guard(stmt.test)
        kept.append(stmt)
    fn.body = kept
    return ast.dump(tree)


def equivalent_factory(plan, old, new):
    if (
        plan.level is not Level.MODEL_FORWARD
        or plan.rerun != (Stage.BACKENDS, Stage.GRAPHS)
        or not old
        or not new
        or set(old) != {FACTORY}
        or set(new) != {FACTORY}
        or not old[FACTORY]
        or not new[FACTORY]
        or old == new
        or plan.kernel_paths
        or plan.kernel_families
        or plan.reload_weights
        or plan.refused
        or plan.stale
        or len(plan.functions) != 1
    ):
        return False
    fn = plan.functions[0]
    if (
        fn.function != FACTORY + "::" + _BUILD
        or fn.level is not Level.MODEL_FORWARD
        or not fn.swappable
        or set(fn.stages) != {Stage.BACKENDS}
    ):
        return False
    before = _cuda_factory(old[FACTORY])
    return before is not None and before == _cuda_factory(new[FACTORY])


@dataclass(eq=False)
class BackendLease:
    """Keep the graph's actual owners alive and recheck identities, not values."""

    owners: tuple
    layout: tuple

    @classmethod
    def capture(cls, runner):
        import torch

        backend = getattr(runner, "attn_backend", None)
        if (
            type(getattr(runner, "device", None)) is not str
            or runner.device != "cuda"
            or type(backend).__module__
            != "sglang.srt.layers.attention.flashattention_backend"
            or type(backend).__name__ != "FlashAttentionBackend"
            or getattr(runner, "decode_cuda_graph_runner", None) is None
            or getattr(runner, "is_draft_worker", True)
            or getattr(backend, "use_mla", True)
            or getattr(backend, "has_swa", True)
            or getattr(backend, "local_attn_builder", None) is not None
        ):
            return None
        meta = getattr(backend, "decode_cuda_graph_metadata", None)
        if (
            type(meta) is not dict
            or not {"cache_seqlens", "cu_seqlens_q", "cu_seqlens_k", "page_table"}
            <= meta.keys()
        ):
            return None
        owners = [backend, runner.decode_cuda_graph_runner, meta]
        for name in ("req_to_token_pool", "token_to_kv_pool"):
            pool = getattr(runner, name, None)
            if pool is None or pool is not getattr(backend, name, None):
                return None
            owners.append(pool)
        tensors = {k: v for k, v in meta.items() if isinstance(k, str)}
        # Integer keys are views held by the per-batch replay metadata.
        # A replaced view is unsafe even if the parent allocation survived.
        for bs in sorted(k for k in meta if type(k) is int):
            batch = meta[bs]
            owners.append(batch)
            for field in (
                "cache_seqlens_int32",
                "cu_seqlens_q",
                "cu_seqlens_k",
                "page_table",
            ):
                tensors[f"{bs}:{field}"] = getattr(batch, field, None)
        tensors["req_to_token"] = getattr(backend, "req_to_token", None)
        if tensors["req_to_token"] is not getattr(
            runner.req_to_token_pool, "req_to_token", None
        ):
            return None
        if getattr(backend, "_sched_meta_buf", None) is not None:
            tensors["scheduler"] = backend._sched_meta_buf
        layout = []
        for key, value in sorted(tensors.items()):
            if (
                not isinstance(value, torch.Tensor)
                or not value.is_cuda
                or not value.data_ptr()
            ):
                return None
            owners.append(value)
            layout.append(
                (
                    key,
                    value.data_ptr(),
                    value.shape,
                    value.stride(),
                    value.dtype,
                    value.device,
                )
            )
        return cls(tuple(owners), tuple(layout))

    def matches(self, runner):
        other = self.capture(runner)
        return (
            other is not None
            and self.layout == other.layout
            and len(self.owners) == len(other.owners)
            and all(a is b for a, b in zip(self.owners, other.owners))
        )
