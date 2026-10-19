"""BENCH HARNESS PATCH (not for upstream): named NVTX ranges for Qwen4-Exp prefill.

``SGLANG_BENCH_NVTX_LAYERS=1`` wraps a handful of methods in ``torch.cuda.nvtx``
ranges named by layer id: each decoder layer, its attention prepare (PLE,
hyper-connection mix, CP entry gather), the GDN core, the QSA indexer and
sparse-attention core, the MoE stage, and the KV-shard prefix-gather issue.
Unlike ``--enable-layerwise-nvtx-marker`` it does not hook every module, so a
forward pays about ten push/pop pairs per layer.
"""

import functools

import torch


def _wrap(cls, method, label):
    fn = cls.__dict__.get(method)
    if fn is None or getattr(fn, "_bench_nvtx", False):
        return

    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        torch.cuda.nvtx.range_push(label(self, args, kwargs))
        try:
            return fn(self, *args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    wrapped._bench_nvtx = True
    setattr(cls, method, wrapped)


def _layer_arg(args, kwargs):
    layer = kwargs.get("layer", args[3] if len(args) > 3 else None)
    return getattr(layer, "layer_id", "?")


def install(qwen4_exp) -> None:
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QwenSparseAttnBackend,
    )
    from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    q = qwen4_exp
    _wrap(
        q.Qwen4ExpLinearDecoderLayer,
        "forward",
        lambda s, a, k: f"L{s.layer_id} GDN layer",
    )
    _wrap(
        q.Qwen4ExpAttentionDecoderLayer,
        "forward",
        lambda s, a, k: f"L{s.layer_id} QSA layer",
    )
    _wrap(
        q.Qwen4ExpLayerExtensionMixin,
        "_prepare_attn_stage",
        lambda s, a, k: f"L{s.layer_id} attn prepare",
    )
    _wrap(
        q.Qwen4ExpLayerExtensionMixin,
        "_add_ple_embedding",
        lambda s, a, k: f"L{s.layer_id} PLE",
    )
    _wrap(
        Qwen3_5GatedDeltaNet, "forward", lambda s, a, k: f"L{s.layer_id} GDN attention"
    )
    _wrap(
        q.Qwen4ExpAttentionDecoderLayer,
        "_compute_qsa_topk_indices",
        lambda s, a, k: f"L{s.layer_id} QSA indexer",
    )
    _wrap(
        QwenSparseAttnBackend,
        "forward_extend",
        lambda s, a, k: f"L{_layer_arg(a, k)} QSA attention core",
    )
    _wrap(
        q.Qwen4ExpLayerExtensionMixin,
        "_run_ffn_stage",
        lambda s, a, k: f"L{s.layer_id} MoE",
    )
    _wrap(
        PageInterleaveKVPoolMixin,
        "_prefetch_layer",
        lambda s, a, k: (
            f"kv-shard gather issue (layer {a[0] if a else k.get('layer_id')})"
        ),
    )
    _wrap(
        PageInterleaveKVPoolMixin,
        "begin_shard_extend",
        lambda s, a, k: "kv-shard begin_shard_extend",
    )
