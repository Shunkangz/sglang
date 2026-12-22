# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.weight_cache import fp8_layout as layout
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

SCALE = "model.self_attn.kv_b_proj.weight_scale_inv"


def skeleton(n=256, k=512, *, meta=True):
    model = nn.Module()
    model.fused_shared_experts_architecture = "GlmMoeDsaForCausalLM"
    model.model = nn.Module()
    attn = model.model.self_attn = nn.Module()
    attn.qk_nope_head_dim = 128
    attn.v_head_dim = 128
    attn.use_deep_gemm_bmm = False
    layer = attn.kv_b_proj = nn.Module()
    layer.weight = nn.Parameter(
        torch.empty(n, k, device="meta", dtype=torch.float8_e4m3fn), False
    )
    if meta:
        scale = torch.empty((n + 127) // 128, k // 128, device="meta")
    else:
        scale = torch.empty((k + 511) // 512, n, dtype=torch.int32).t()
        kv = torch.empty(n // 256, 256, k, dtype=torch.bfloat16)
        kc, vc = kv.chunk(2, dim=1)
        attn.w_kc = kc.transpose(1, 2).contiguous().transpose(1, 2)
        attn.w_vc = vc.contiguous().transpose(1, 2)
    layer.weight_scale_inv = nn.Parameter(scale, False)
    layer.weight_scale_inv.format_ue8m0 = not meta
    return model


class TestFP8Layout(CustomTestCase):
    @patch.object(layout, "_packed_linear", return_value=True)
    def test_attached_views_and_packed_geometry(self, _):
        model = skeleton(meta=False)
        tensors = {SCALE: (model.get_parameter(SCALE).data, True)}
        layouts = layout.export_glm_fp8(model, tensors)
        self.assertEqual(len(layouts), 3)
        self.assertEqual(layouts[SCALE].shape, (256, 1))
        self.assertEqual(layouts[SCALE].stride, (1, 256))
        entries = {k: {"fp8_layout": v.kind} for k, v in layouts.items()}
        self.assertEqual(layout.validate_glm_fp8(skeleton(), entries), layouts)
        for name in ("w_kc", "w_vc"):
            view, is_param = tensors["model.self_attn." + name]
            self.assertFalse(is_param)
            self.assertEqual(
                view.data_ptr(), getattr(model.model.self_attn, name).data_ptr()
            )
        for name in entries:
            missing = entries.copy()
            del missing[name]
            with self.assertRaises(RuntimeError):
                layout.validate_glm_fp8(skeleton(), missing)
        with self.assertRaises(RuntimeError):
            layout.validate_glm_fp8(nn.Module(), entries)
        with self.assertRaises(RuntimeError):
            layout.validate_glm_fp8(
                skeleton(), {**entries, SCALE: {"fp8_layout": "raw"}}
            )

    @patch.object(layout, "_packed_linear", return_value=True)
    def test_reject_unmarked_or_invalid_views(self, _):
        model = skeleton(meta=False)
        scale = model.get_parameter(SCALE)
        scale.format_ue8m0 = False
        with self.assertRaises(RuntimeError):
            layout.export_glm_fp8(model, {SCALE: (scale, True)})
        specs = layout.glm_fp8_layouts(skeleton())
        for candidate in (
            scale.float(),
            scale[:128],
            scale.as_strided((256, 1), (1, 1)),
        ):
            with self.assertRaises(RuntimeError):
                specs[SCALE].check(SCALE, candidate, True)
        with self.assertRaises(RuntimeError):
            specs[SCALE].check(SCALE, scale, False)
        with self.assertRaises(RuntimeError):
            layout.glm_fp8_layouts(skeleton(n=320))

    @patch.object(layout, "_packed_linear", return_value=True)
    def test_partial_output_block(self, _):
        model = skeleton(n=2624, k=6144)
        model.proj = model.model.self_attn.kv_b_proj
        del model.model
        spec = layout.glm_fp8_layouts(model)["proj.weight_scale_inv"]
        self.assertEqual(spec.shape, (2624, 12))
        self.assertEqual(spec.stride, (1, 2624))


if __name__ == "__main__":
    unittest.main()
