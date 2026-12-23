"""Keep a CUDA attention graph across a proven factory edit or FA refresh.

Only the installed FA constructor runs, on a detached view. Never execute
candidate source on the runner or replace a graph-bound allocation.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from types import CodeType, FunctionType, SimpleNamespace

from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused
from sglang.srt.live_update.plan import Level, Plan
from sglang.srt.live_update.recorder import Stage

FACTORY = "srt/model_executor/model_runner_components/attention_backend_setup.py"
_BUILD = "build_attention_backends"
_DEVICE = ast.dump(ast.parse("model_runner.device", mode="eval").body)
REFRESH = Plan(level=Level.MODEL_FORWARD, rerun=(Stage.BACKENDS, Stage.GRAPHS))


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
    if [arg.arg for arg in fn.args.kwonlyargs] != ["model_runner"] or any(
        isinstance(n, ast.Name)
        and n.id == "model_runner"
        and not isinstance(n.ctx, ast.Load)
        for n in ast.walk(fn)
    ):
        return None
    # Normalize only the initial CUDA guard, before the factory dispatches.
    # Do not discard stores, or assume the runner stays unchanged after calls.
    for stmt in fn.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if (
            isinstance(stmt, ast.ImportFrom)
            and stmt.module == "sglang.srt.configs.model_config"
        ):
            if all(
                alias.name == "AttentionArch" and not alias.asname
                for alias in stmt.names
            ):
                continue
        if isinstance(stmt, ast.If):
            stmt.test = _device_guard(stmt.test)
        break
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
    try:
        before = _cuda_factory(old[FACTORY])
        return before is not None and before == _cuda_factory(new[FACTORY])
    except (SyntaxError, ValueError, TypeError):
        return False


@dataclass(eq=False)
class BackendLease:
    """Keep the graph's actual owners alive and recheck identities, not values."""

    owners: tuple
    layout: tuple

    @classmethod
    def capture(cls, runner, *, replacement=False, backend=None):
        import torch

        if backend is None:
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
            or any(type(k) not in (int, str) for k in meta)
            or not any(type(k) is int for k in meta)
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
        tensors = {"meta:" + k: v for k, v in meta.items() if isinstance(k, str)}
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
            if getattr(batch, "scheduler_metadata", None) is not None:
                tensors[f"{bs}:scheduler"] = batch.scheduler_metadata
        tensors["req_to_token"] = getattr(backend, "req_to_token", None)
        if tensors["req_to_token"] is not getattr(
            runner.req_to_token_pool, "req_to_token", None
        ):
            return None
        if getattr(backend, "_sched_meta_buf", None) is not None:
            tensors["scheduler"] = backend._sched_meta_buf
        layout = []
        if replacement:
            if not _capture_decode(runner, backend, owners, tensors, layout):
                return None
        for key, value in sorted(tensors.items()):
            if (
                not isinstance(value, torch.Tensor)
                or not value.is_cuda
                or not value.data_ptr()
                or (replacement and value.device != backend.req_to_token.device)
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
        return self.same_buffers(other) and self.owners[0] is other.owners[0]

    def same_buffers(self, other):
        return (
            other is not None
            and self.layout == other.layout
            and len(self.owners) == len(other.owners)
            and all(a is b for a, b in zip(self.owners[1:], other.owners[1:]))
        )


@dataclass(frozen=True)
class BackendReuse:
    """One drained, single-runner rank. The source coordinator swaps the code."""

    runner: object
    lease: BackendLease
    factory: FunctionType
    previous: CodeType
    target: CodeType

    @classmethod
    def prepare(cls, runner, plan, old, new):
        if not equivalent_factory(plan, old, new):
            return None
        module = sys.modules.get("sglang." + FACTORY[:-3].replace("/", "."))
        fn = vars(module).get(_BUILD) if module is not None else None
        if not isinstance(fn, FunctionType) or fn.__globals__ is not vars(module):
            return None
        codes = []
        for source in (old[FACTORY], new[FACTORY]):
            try:
                code = compile(
                    source, fn.__code__.co_filename, "exec", dont_inherit=True
                )
            except (SyntaxError, ValueError, TypeError):
                return None
            matches = [
                c
                for c in code.co_consts
                if isinstance(c, CodeType) and c.co_qualname == _BUILD
            ]
            if len(matches) != 1:
                return None
            codes.append(matches[0])
        lease = BackendLease.capture(runner)
        if lease is None or codes[0] != fn.__code__:
            return None
        return cls(runner, lease, fn, fn.__code__, codes[1])

    def verify(self, *, installed):
        module = sys.modules.get("sglang." + FACTORY[:-3].replace("/", "."))
        if (
            module is None
            or vars(module).get(_BUILD) is not self.factory
            or self.factory.__code__ != (self.target if installed else self.previous)
            or not self.lease.matches(self.runner)
        ):
            raise GraphUpdateRefused("attention factory or graph buffers changed")

    def activate(self):
        self.verify(installed=True)

    def restore(self):
        self.verify(installed=False)


def _exact(obj, module, name):
    return type(obj) is getattr(sys.modules.get("sglang.srt." + module), name, None)


def _capture_decode(runner, backend, owners, tensors, layout):
    """Additional proof for rebinding both users of a plain, full decode FA."""
    import torch

    decode = runner.decode_cuda_graph_runner
    kv = runner.token_to_kv_pool
    ids = runner.runner_ids
    name = f"fa{backend.fa_impl_ver}"
    if (
        not _exact(
            backend, "layers.attention.flashattention_backend", "FlashAttentionBackend"
        )
        or not _exact(
            decode,
            "model_executor.runner.decode_cuda_graph_runner",
            "DecodeCudaGraphRunner",
        )
        or not _exact(
            decode.backend,
            "model_executor.runner_backend.full_cuda_graph_backend",
            "FullCudaGraphBackend",
        )
        or not _exact(kv, "mem_cache.memory_pool", "MHATokenToKVPool")
        or decode.model_runner is not runner
        or decode.attn_backend is not runner.attn_backend
        or vars(runner).get("attn_backend") is not runner.attn_backend
        or vars(decode).get("attn_backend") is not decode.attn_backend
        or decode._metadata_glue is not None
        or not decode.capture_forward_mode.is_decode()
        or (
            runner.prefill_cuda_graph_runner is not None
            and runner.prefill_cuda_graph_runner is not runner.eager_runner
        )
        or backend.fa_impl_ver not in (3, 4)
        or any(
            obj.prefill_attention_backend_str != name
            or obj.decode_attention_backend_str != name
            for obj in (runner, backend)
        )
        or backend.is_encoder_decoder
        or backend.use_sliding_window_kv_pool
        or backend.is_prefill_aware_swa
        or backend._kv_shard_pool is not None
        or backend.attn_cp_size != 1
        or backend.runner_ids is not ids
        or ids.is_translating
        or ids.req_to_token is not backend.req_to_token
        or runner.token_to_kv_pool_allocator is None
        or kv.page_size != backend.page_size
        or runner.page_size != backend.page_size
        or runner.kv_cache_dtype != backend.kv_cache_dtype
        or runner.kv_cache_dtype_str != backend.kv_cache_dtype_str
        or kv.dtype != backend.kv_cache_dtype
        or kv.dtype not in (torch.bfloat16, torch.float16)
        or kv.k_scale_buffer is not None
        or kv.v_scale_buffer is not None
        or not kv.layer_num
        or (backend._sched_meta_buf is None)
        != (backend._get_scheduler_metadata is None)
    ):
        return False

    owners.extend(
        (ids, runner.token_to_kv_pool_allocator, kv.layer_router, runner.model_config)
    )
    for field in ("k_buffer", "v_buffer", "_kv_fused"):
        buffers = getattr(kv, field)
        if field == "_kv_fused" and buffers is None:
            continue
        if type(buffers) not in (list, tuple) or len(buffers) != kv.layer_num:
            return False
        owners.append(buffers)
        tensors.update({f"{field}:{i}": buf for i, buf in enumerate(buffers)})
    for field in ("k_data_ptrs", "v_data_ptrs", "data_ptrs", "data_strides"):
        tensors[field] = getattr(kv, field)

    return _capture_graphs(
        decode, backend, owners, tensors, layout
    ) and _capture_config(backend, owners, layout)


def _capture_graphs(decode, backend, owners, tensors, layout):
    full = decode.backend
    meta = backend.decode_cuda_graph_metadata
    sizes = {key.size for key in full._graphs}
    if (
        full._pool is None
        or full._cuda_graph_runner is not decode
        or len(sizes) != len(full._graphs)
        or sizes != set(decode.capture_bs)
        or sizes != {k for k in meta if type(k) is int}
        or full._graphs.keys() != full._outputs.keys()
        or full._graphs.keys() != full._capture_inputs.keys()
    ):
        return False
    owners.extend(
        (
            decode.buffers,
            full,
            full._pool,
            full._graphs,
            full._outputs,
            full._capture_inputs,
        )
    )
    for field in (
        "req_pool_indices",
        "seq_lens",
        "out_cache_loc",
        "positions",
        "input_ids",
    ):
        tensors["input:" + field] = getattr(decode.buffers, field)
    for key, graph in full._graphs.items():
        handle = int(graph.raw_cuda_graph_exec())
        if not handle:
            return False
        owners.extend((key, graph, full._outputs[key], full._capture_inputs[key]))
        layout.append((key.size, handle))
        batch = meta[key.size]
        for field, value in vars(batch).items():
            if (
                value is None
                or type(value) in (bool, int, float)
                or (type(value) is tuple and all(type(x) is int for x in value))
            ):
                continue
            # Reject additional caches, nested metadata or unknown tensor fields.
            if field == "scheduler_metadata":
                parent = backend._sched_meta_buf
            elif field in (
                "cache_seqlens_int32",
                "cu_seqlens_q",
                "cu_seqlens_k",
                "page_table",
            ):
                parent = meta[
                    "cache_seqlens" if field == "cache_seqlens_int32" else field
                ]
            else:
                return False
            if (
                value.data_ptr() != parent.data_ptr()
                or value.stride() != parent.stride()
                or value.dtype != parent.dtype
                or value.shape[1:] != parent.shape[1:]
                or value.shape[0] > parent.shape[0]
                or (
                    field != "scheduler_metadata"
                    and value.shape[0] != key.size + int(field.startswith("cu_"))
                )
            ):
                return False
    return True


def _capture_config(backend, owners, layout):
    import torch

    # Compare all constructor decisions, including kernel and runtime policy
    # identities. Only the eager forward scratch is intentionally reset.
    for field, value in sorted(vars(backend).items()):
        if field in (
            "forward_metadata",
            "forward_metadata_spec_decode_expand",
            "strided_indices",
            "req_to_token",
            "req_to_token_pool",
            "token_to_kv_pool",
            "runner_ids",
            "decode_cuda_graph_metadata",
            "_sched_meta_buf",
        ):
            continue
        if field in (
            "encoder_metadata",
            "target_verify_metadata",
            "_anchor_window_cache",
            "_anchor_first_layer",
        ):
            if type(value) is not dict or value:
                return False
        elif field == "_fa_kernels":
            for version, kernels in sorted(value.items()):
                layout.append((field, version))
                owners.extend(kernels)
        elif field in ("_get_scheduler_metadata", "_get_fa_runtime_policy"):
            owners.append(value)
        elif (
            value is None
            or type(value) in (bool, int, float, str, torch.dtype)
            or (type(value) is tuple and all(type(x) is int for x in value))
        ):
            layout.append((field, type(value), value))
        else:
            return False
    return True


def _decode_lease(runner, backend):
    try:
        return BackendLease.capture(runner, replacement=True, backend=backend)
    except (AttributeError, LookupError, RuntimeError, TypeError, ValueError):
        # Missing owners or a reset torch executable cannot authorize KEEP.
        return None


@dataclass(frozen=True, eq=False)
class BackendReplacement:
    """An idle-rank transaction. The receipt owns rollback, not the graph.

    REFRESH is a source-free instance rebuild. A simultaneous factory edit
    still requires the original source proof and coordinator ordering.
    """

    runner: object
    lease: BackendLease
    candidate: object
    source: BackendReuse | None

    @classmethod
    def prepare(cls, runner, plan, old, new):
        source = None
        if plan != REFRESH or old is not None or new is not None:
            source = BackendReuse.prepare(runner, plan, old, new)
            if source is None:
                return None
        previous = getattr(runner, "attn_backend", None)
        lease = _decode_lease(runner, previous)
        if lease is None:
            return None
        # No model, graph runner or live backend on the constructor's view.
        # Do not call init_cuda_graph_state: it allocates new replay addresses.
        view = SimpleNamespace(
            device=runner.device,
            is_draft_worker=False,
            model_config=runner.model_config,
            sliding_window_size=runner.sliding_window_size,
            prefill_aware_swa=getattr(runner, "prefill_aware_swa", False),
            runner_ids=runner.runner_ids,
            req_to_token_pool=runner.req_to_token_pool,
            token_to_kv_pool=runner.token_to_kv_pool,
            page_size=runner.page_size,
            kv_cache_dtype=runner.kv_cache_dtype,
            kv_cache_dtype_str=runner.kv_cache_dtype_str,
        )
        candidate = type(previous)(view, fa_impl_ver=previous.fa_impl_ver)
        if (
            candidate is previous
            or type(candidate) is not type(previous)
            or candidate.decode_cuda_graph_metadata
            or getattr(candidate, "_sched_meta_buf", None) is not None
        ):
            return None
        candidate.prefill_attention_backend_str = runner.prefill_attention_backend_str
        candidate.decode_attention_backend_str = runner.decode_attention_backend_str
        candidate.decode_cuda_graph_metadata = previous.decode_cuda_graph_metadata
        candidate._sched_meta_buf = previous._sched_meta_buf
        candidate.encoder_metadata = {}
        runner.runner_ids.bind_and_verify_backends([candidate])
        if not lease.same_buffers(_decode_lease(runner, candidate)):
            return None
        return cls(runner, lease, candidate, source)

    def _switch(self, current, target):
        import torch

        runner = self.runner
        if (
            runner.attn_backend is not current
            or not self.lease.same_buffers(_decode_lease(runner, current))
            or not self.lease.same_buffers(_decode_lease(runner, target))
        ):
            raise GraphUpdateRefused(
                "stale FlashAttention binding, KV, workspace or graph"
            )
        torch.cuda.synchronize(current.req_to_token.device)
        # Both are plain instance fields; publish only after all fallible
        # work, on a drained runner with the scheduler stopped.
        decode = runner.decode_cuda_graph_runner
        try:
            runner.attn_backend = target
            decode.attn_backend = target
            if runner.attn_backend is not target or decode.attn_backend is not target:
                raise GraphUpdateRefused("incomplete FlashAttention publication")
        except Exception:
            # Also compensate a setter that raised *after* storing its value.
            vars(decode)["attn_backend"] = current
            vars(runner)["attn_backend"] = current
            raise

    def activate(self):
        if self.source is not None:
            self.source.verify(installed=True)
        self._switch(self.lease.owners[0], self.candidate)

    def restore(self):
        self._switch(self.candidate, self.lease.owners[0])
        if self.source is not None:
            self.source.verify(installed=False)

    def verify_release(self):
        # A newer refresh may be active. It must still own the entire lease.
        active = self.runner.attn_backend
        if not self.lease.same_buffers(_decode_lease(self.runner, active)):
            raise GraphUpdateRefused("cannot retire a stale FlashAttention lease")
