# SPDX-License-Identifier: Apache-2.0
"""Post-load tensor contracts for GLM DSA with DeepGEMM block FP8.

The daemon and the meta model derive these contracts independently. A name,
an int32 dtype or a claim by the sender alone must not relax IPC validation.
"""

from dataclasses import dataclass

import torch

_PACKED = "deepgemm_ue8m0_128x128"
_ABSORBED = "mla_absorbed_bf16"


@dataclass(frozen=True)
class Layout:
    kind: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]

    @property
    def is_scale(self):
        return self.kind == _PACKED

    def check(self, name, tensor, is_param):
        dtype = torch.int32 if self.is_scale else torch.bfloat16
        if (
            is_param is not self.is_scale
            or tensor.dtype != dtype
            or tuple(tensor.shape) != self.shape
            or tensor.stride() != self.stride
        ):
            raise RuntimeError(
                f"Invalid {self.kind} layout for {name}: expected "
                f"{self.shape}/{dtype}/{self.stride}, got "
                f"{tuple(tensor.shape)}/{tensor.dtype}/{tensor.stride()}"
            )


def _packed_linear(layer):
    from sglang.srt.layers.quantization.fp8 import (
        Fp8LinearMethod,
        deepgemm_w8a8_block_fp8_linear_with_fallback,
    )
    from sglang.srt.model_loader.utils import should_deepgemm_weight_requant_ue8m0

    method = getattr(layer, "quant_method", None)
    if not isinstance(method, Fp8LinearMethod):
        return False
    runner = method.w8a8_block_fp8_linear
    return (
        method.weight_block_size == [128, 128]
        and not method.use_mxfp8
        and not method.use_marlin
        and getattr(runner, "func", runner)
        is deepgemm_w8a8_block_fp8_linear_with_fallback
        and layer.weight.dtype == torch.float8_e4m3fn
        and layer.weight.ndim == 2
        and should_deepgemm_weight_requant_ue8m0(
            weight_block_size=method.weight_block_size,
            output_dtype=layer.orig_dtype,
            weight_shape=layer.weight.shape,
        )
    )


def glm_fp8_layouts(model):
    """Use local model geometry, never dimensions supplied by the peer."""
    if (
        getattr(model, "fused_shared_experts_architecture", None)
        != "GlmMoeDsaForCausalLM"
    ):
        return {}
    layouts = {}
    for path, layer in model.named_modules(remove_duplicate=False):
        if "weight_scale_inv" not in layer._parameters or not _packed_linear(layer):
            continue
        n, k = layer.weight.shape
        scale = layer.weight_scale_inv
        if scale.is_meta and (
            scale.dtype != torch.float32
            or scale.shape != ((n + 127) // 128, (k + 127) // 128)
        ):
            raise RuntimeError(f"Unexpected checkpoint scale geometry: {path}")
        layouts[f"{path}.weight_scale_inv"] = Layout(
            _PACKED, (n, (k + 511) // 512), (1, n)
        )
        if not path.endswith(".self_attn.kv_b_proj"):
            continue
        parent = path.rsplit(".", 1)[0]
        attn = model.get_submodule(parent)
        q, v = attn.qk_nope_head_dim, attn.v_head_dim
        heads, remainder = divmod(n, q + v)
        if remainder or not heads or attn.use_deep_gemm_bmm:
            raise RuntimeError(f"Unsupported absorbed MLA layout: {path}")
        # DeepseekV2WeightLoaderMixin splits KV *before* dense requantization.
        # Re-deriving these projections from packed weights changes numerics.
        layouts[f"{parent}.w_kc"] = Layout(_ABSORBED, (heads, q, k), (q * k, 1, q))
        # For one local head, contiguous() is a no-op on the V slice.
        v_stride = (q + v) * k if heads == 1 else v * k
        layouts[f"{parent}.w_vc"] = Layout(_ABSORBED, (heads, k, v), (v_stride, 1, k))
    return layouts


def export_glm_fp8(model, state_tensors):
    layouts = glm_fp8_layouts(model)
    for name, layout in layouts.items():
        if layout.is_scale:
            if getattr(model.get_parameter(name), "format_ue8m0", False) is not True:
                raise RuntimeError(f"Missing UE8M0 format marker: {name}")
        else:
            path, attr = name.rsplit(".", 1)
            tensor = getattr(model.get_submodule(path), attr)
            if not isinstance(tensor, torch.Tensor) or name in state_tensors:
                raise RuntimeError(f"Missing or ambiguous MLA projection: {name}")
            state_tensors[name] = (tensor.detach(), False)
        layout.check(name, *state_tensors[name])
    return layouts


def validate_glm_fp8(model, entries):
    layouts = glm_fp8_layouts(model)
    expected = {name: layout.kind for name, layout in layouts.items()}
    actual = {
        name: entry["fp8_layout"]
        for name, entry in entries.items()
        if "fp8_layout" in entry
    }
    if expected != actual:
        raise RuntimeError("Weight cache FP8 layouts disagree; rebuild the daemon")
    return layouts


def restore_glm_fp8(model, layouts):
    if not layouts:
        return
    from sglang.kernels.ops.gemm.fused_a_gemm import fp8_small_m_eligible
    from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

    for name, layout in layouts.items():
        if layout.is_scale:
            layer = model.get_submodule(name.rsplit(".", 1)[0])
            layer.weight_scale_inv.format_ue8m0 = True
            layer.small_m_w8a16 = fp8_small_m_eligible(
                layer=layer, weight_block_size=layer.quant_method.weight_block_size
            )

    # The daemon's per-expert activation constants and dispatcher configuration
    # are plain Python attributes, not part of the exported state_dict.
    for layer in model.modules():
        # DeepseekV2MoE stores the gate parameter in a plain TopKConfig at
        # construction time. Replacing the parameter leaves that alias on meta.
        config = getattr(getattr(layer, "topk", None), "topk_config", None)
        bias = getattr(config, "correction_bias", None)
        if bias is not None and bias.is_meta:
            mapped = layer.gate.e_score_correction_bias
            if (
                mapped.is_meta
                or mapped.shape != bias.shape
                or mapped.dtype != bias.dtype
            ):
                raise RuntimeError("Invalid GLM MoE routing bias binding")
            config.correction_bias = mapped
            if getattr(layer, "correction_bias", None) is not None:
                layer.correction_bias = mapped.detach()
        method = getattr(layer, "quant_method", None)
        if isinstance(method, Fp8MoEMethod) and method._owns_moe_runner:
            method.initialize_runner_metadata(layer)
